//! Zero-dependency end-user Nintendo Switch SD card setup (`setup-switch` / `sm3dl-switch-setup`).
//!
//! Turns a user's own decrypted 3DS game dump + prebuilt dump-free `<slug>.nro`
//! into a complete, ready-to-copy `<sd_dir>/` SD card tree in `< 1 s`
//! with ZERO Docker, Podman, devkitPro, Python, CMake, or internet required:
//!   1. Extracts & verifies `game/{code.bin, exheader.bin, romfs.bin, exefs/*}`.
//!   2. Emits `game/<process_manifest_name>` (relative paths).
//!   3. Discovers functions + compiles & links `game/<plugin_name>` (`ET_DYN`)
//!      directly in memory via `starboard_ctr_discover` + `starboard_arm32_to_a64`.
//!   4. Packs `resources.o2r` (embedded `default.shader.glsl`).
//!   5. Copies `<nro_name>` + writes `version.txt`, `logs/build-info.txt`, and
//!      default `config/*` settings (preserving any existing user config files).
//!
//! All title-specific metadata (hashes, AOT external-access overrides, excluded
//! literal ranges, SD paths, default config files) is loaded from
//! `starboard-game.json` (`--game-config <path>`, or the embedded SM3DL manifest
//! by default).

use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Instant;

use starboard_arm32_to_a64::game_config::{load_game_config, StarboardGameConfig};
use starboard_arm32_to_a64::ir::build_ir_from_program;
use starboard_arm32_to_a64::shard::{
    compile_program_to_switch_plugin, CompileOptions, SwitchPluginOutput,
};
use starboard_ctr_discover::{
    discover_program_with_options, parse_exheader_segments, DiscoverOptions,
};

use crate::ctr_extract::{
    load_supported_versions, prepare_dump_for_setup, program_id_from_exheader, SupportedVersion,
};
use crate::ips::{
    apply_ips_patch, discover_code_patch_detailed, find_code_patch_hint_in_dir,
    looks_like_code_patch_archive, looks_like_companion_romfs_archive,
    missing_hd_hud_overlay_error, patch_exheader_for_code_patch,
    resolve_explicit_code_patch_in_dirs, IpsPatchStats, ResolvedCodePatch,
};
use crate::manifest::{build_process_manifest, build_process_manifest_with_source_paths};
use crate::shader_pack::{
    build_precompile_stamp, compile_shader_bundle_coordinated, compress_elf_plugin_seekable,
    compute_extra_fragment_states_fingerprint_from_bytes, existing_pack_entry_count,
    extract_shader_jobs_with_extra, query_tool_info, tool_supports_zstd_elf, ShaderPackResult,
    WorkerReleaseGate, DEFAULT_ZSTD_ELF_FRAME_BYTES, DEFAULT_ZSTD_ELF_LEVEL,
    EXTRA_FRAGMENT_STATES_FILE,
};
use crate::ui::Theme;
use crate::zip_store::build_store_zip;

#[cfg(has_embedded_game_config)]
const EMBEDDED_GAME_CONFIG_JSON: &str =
    include_str!(concat!(env!("OUT_DIR"), "/embedded_game_config.json"));

#[cfg(has_embedded_default_shader)]
const EMBEDDED_DEFAULT_SHADER_GLSL: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/default.shader.glsl"));
#[cfg(not(has_embedded_default_shader))]
const EMBEDDED_DEFAULT_SHADER_GLSL: &[u8] = b"";

#[cfg(has_embedded_extra_fragment_states)]
fn embedded_extra_fragment_states() -> Option<&'static [u8]> {
    let bytes: &'static [u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/embedded_extra_fragment_states.txt"));
    if bytes.is_empty() {
        None
    } else {
        Some(bytes)
    }
}

#[cfg(not(has_embedded_extra_fragment_states))]
fn embedded_extra_fragment_states() -> Option<&'static [u8]> {
    None
}

/// Subdirectory inside `game/` where side-by-side patched payloads are staged.
pub const CODE_PATCH_SUBDIR: &str = "patches/code_patch";
/// Optional companion subdirectory inside `game/` for dual-variant HD HUD code patches.
pub const CODE_PATCH_HDHUD_SUBDIR: &str = "patches/code_patch_hdhud";
/// Config toggle file inside `config/` controlling whether the code patch slot is active.
pub const CODE_PATCH_ENABLED_CONFIG: &str = "code_patch_enabled";

pub struct SwitchSetupOptions {
    pub dump_path: PathBuf,
    pub nro_path: Option<PathBuf>,
    pub out_sd_root: PathBuf,
    pub game_config_path: Option<PathBuf>,
    pub supported_path: Option<PathBuf>,
    pub ips_patch_path: Option<PathBuf>,
    /// Additional directories to search during zero-terminal code patch auto-discovery
    /// (e.g. `cwd` and the setup executable's folder). `<out_sd_root>/<sd_dir>/` is
    /// always searched automatically as well.
    pub extra_patch_search_dirs: Vec<PathBuf>,
    /// When `true` (default in `*-switch-setup`), keeps `game/` vanilla and writes the
    /// patched code + AOT plugin + manifest + optional RomFS overlay side-by-side into
    /// `game/patches/code_patch/` so the user can toggle the patch Off/On in-game.
    /// When `false`, overwrites `game/code.bin` and `game/<plugin_name>` in place.
    pub dual_payload: bool,
    pub allow_any: bool,
    pub jobs: usize,
    pub sample_profile: bool,
    pub version_override: Option<String>,
    pub shader_pack_tool: Option<PathBuf>,
    pub extra_fragment_states_path: Option<PathBuf>,
    pub skip_shaders: bool,
    pub compress_plugin: bool,
}

pub struct SwitchPatchInstallOptions {
    pub install_dir: PathBuf,
    pub out_sd_root: PathBuf,
    pub game_config_path: Option<PathBuf>,
    pub ips_patch_path: Option<PathBuf>,
    pub extra_patch_search_dirs: Vec<PathBuf>,
    pub jobs: usize,
    pub sample_profile: bool,
    pub shader_pack_tool: Option<PathBuf>,
    pub compress_plugin: bool,
}

pub struct SwitchSetupSummary {
    pub display_name: String,
    pub sd_dir: String,
    pub nro_name: String,
    pub sm3dl_dir: PathBuf,
    pub plugin_path: PathBuf,
    pub plugin_bytes: usize,
    pub plugin_compressed: bool,
    pub nro_copied: bool,
    pub icon_patched: bool,
    pub ips_patch_applied: Option<(String, usize)>,
    pub code_patch_slot_dir: Option<PathBuf>,
    pub code_patch_plugin_path: Option<PathBuf>,
    pub code_patch_plugin_bytes: usize,
    pub code_patch_plugin_compressed: bool,
    pub code_patch_functions: usize,
    pub code_patch_name: Option<String>,
    pub code_patch_variant: Option<String>,
    pub code_patch_romfs_files: usize,
    pub code_patch_texture_files: usize,
    pub code_patch_companion_romfs: Option<String>,
    pub code_patch_hdhud_slot_dir: Option<PathBuf>,
    pub code_patch_hdhud_plugin_path: Option<PathBuf>,
    pub code_patch_hdhud_plugin_bytes: usize,
    pub code_patch_hdhud_functions: usize,
    pub code_patch_hdhud_romfs_files: usize,
    pub code_patch_hdhud_texture_files: usize,
    pub skipped_code_patches: Vec<String>,
    pub skipped_missing_romfs_patches: Vec<String>,
    pub patch_only_fast_path: bool,
    pub total_functions: usize,
    pub shaders_compiled: usize,
    pub shaders_reused: bool,
    pub shader_pack_bytes: u64,
    pub elapsed_secs: f64,
}

/// Auto-detect `starboard-game.json` next to the executable or in `cwd`.
pub fn find_default_game_config(exe_dir: Option<&Path>, cwd: &Path) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(d) = exe_dir {
        candidates.push(d.join("starboard-game.json"));
    }
    candidates.push(cwd.join("starboard-game.json"));
    candidates.into_iter().find(|p| p.is_file())
}

/// Load a `starboard-game.json` from an explicit path, auto-discovered local
/// file, or the compile-time embedded title manifest.
pub fn resolve_game_config(path: Option<&Path>) -> Result<StarboardGameConfig, String> {
    if let Some(p) = path {
        return load_game_config(p);
    }
    #[cfg(has_embedded_game_config)]
    {
        starboard_arm32_to_a64::game_config::parse_game_config_str(
            EMBEDDED_GAME_CONFIG_JSON,
            "embedded starboard-game.json",
        )
    }
    #[cfg(not(has_embedded_game_config))]
    {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()));
        if let Some(found) = find_default_game_config(exe_dir.as_deref(), &cwd) {
            return load_game_config(&found);
        }
        Err("no embedded game config and no starboard-game.json found; pass --game-config <path>".into())
    }
}

/// Resolve optional `extra_fragment_states.txt` bytes for Switch shader
/// precompilation and `shadercache/extra_fragment_states.txt` staging.
///
/// Resolution order:
/// 1. Explicit `opts.extra_fragment_states_path` (errors if unreadable; empty -> `None`).
/// 2. Sibling `extra_fragment_states.txt` next to `opts.game_config_path` (empty -> `None`).
/// 3. Sibling `extra_fragment_states.txt` next to `opts.supported_path` (empty -> `None`).
/// 4. When `opts.game_config_path` is `None`: compile-time embedded
///    `extra_fragment_states.txt` (if non-empty), or sibling of an auto-discovered
///    `starboard-game.json` when no config is embedded.
pub fn resolve_extra_fragment_states_bytes(
    opts: &SwitchSetupOptions,
) -> Result<Option<Vec<u8>>, String> {
    let read_non_empty = |path: &Path| -> Result<Option<Vec<u8>>, String> {
        let bytes = fs::read(path)
            .map_err(|e| format!("read extra fragment states {}: {e}", path.display()))?;
        if bytes.is_empty() {
            Ok(None)
        } else {
            Ok(Some(bytes))
        }
    };

    if let Some(ref explicit) = opts.extra_fragment_states_path {
        return read_non_empty(explicit);
    }

    if let Some(ref cfg_path) = opts.game_config_path {
        if let Some(parent) = cfg_path.parent() {
            let sibling = parent.join(EXTRA_FRAGMENT_STATES_FILE);
            if sibling.is_file() {
                return read_non_empty(&sibling);
            }
        }
    }

    if let Some(ref sup_path) = opts.supported_path {
        if let Some(parent) = sup_path.parent() {
            let sibling = parent.join(EXTRA_FRAGMENT_STATES_FILE);
            if sibling.is_file() {
                return read_non_empty(&sibling);
            }
        }
    }

    if opts.game_config_path.is_none() {
        if let Some(embedded) = embedded_extra_fragment_states() {
            return Ok(Some(embedded.to_vec()));
        }
        #[cfg(not(has_embedded_game_config))]
        {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let exe_dir = std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(|d| d.to_path_buf()));
            if let Some(found_cfg) = find_default_game_config(exe_dir.as_deref(), &cwd) {
                if let Some(parent) = found_cfg.parent() {
                    let sibling = parent.join(EXTRA_FRAGMENT_STATES_FILE);
                    if sibling.is_file() {
                        return read_non_empty(&sibling);
                    }
                }
            }
        }
    }

    Ok(None)
}

/// Stages `extra_fragment_states.txt` into `<shadercache_dir>/extra_fragment_states.txt`
/// when `bytes` is `Some` and non-empty, returning `(staged_path, fingerprint)`.
/// Writes raw bytes (never copying macOS extended attributes) and skips rewriting when
/// the destination already holds identical bytes.
fn stage_extra_fragment_states(
    shadercache_dir: &Path,
    bytes: Option<&[u8]>,
) -> Result<Option<(PathBuf, u64)>, String> {
    let Some(raw) = bytes.filter(|b| !b.is_empty()) else {
        return Ok(None);
    };
    let fp = compute_extra_fragment_states_fingerprint_from_bytes(raw);
    if fp == 0 {
        return Ok(None);
    }
    fs::create_dir_all(shadercache_dir)
        .map_err(|e| format!("create {}: {e}", shadercache_dir.display()))?;
    let dst = shadercache_dir.join(EXTRA_FRAGMENT_STATES_FILE);
    let already_matches = fs::read(&dst).is_ok_and(|existing| existing.as_slice() == raw);
    if !already_matches {
        fs::write(&dst, raw).map_err(|e| format!("write {}: {e}", dst.display()))?;
    }
    Ok(Some((dst, fp)))
}

/// Copies only a file's bytes. `fs::copy` on macOS also copies extended
/// attributes (such as the download quarantine flag), which a later copy to the
/// FAT-formatted SD card turns into a `._` file beside the NRO.
fn copy_file_contents(src: &Path, dst: &Path) -> std::io::Result<u64> {
    let mut reader = fs::File::open(src)?;
    let mut writer = fs::File::create(dst)?;
    let copied = std::io::copy(&mut reader, &mut writer)?;
    writer.sync_all()?;
    Ok(copied)
}

/// Validate a Switch NRO file (`NRO0` magic at +0x10 and valid header size) and
/// optionally extract its NACP display version string if an `ASET` section is present.
pub fn inspect_nro_file(path: &Path) -> Result<Option<String>, String> {
    let data = fs::read(path).map_err(|e| format!("read NRO {}: {e}", path.display()))?;
    if data.len() < 0x80 {
        return Err(format!("{} is too small to be a Switch NRO", path.display()));
    }
    if &data[0x10..0x14] != b"NRO0" {
        return Err(format!(
            "{} is not a valid Switch NRO (missing NRO0 magic)",
            path.display()
        ));
    }
    let nro_size = u32::from_le_bytes(data[0x18..0x1C].try_into().unwrap()) as usize;
    if nro_size < 0x80 || nro_size > data.len() {
        return Err(format!(
            "{} has invalid NRO0 size {nro_size} (file size {})",
            path.display(),
            data.len()
        ));
    }
    // Extract display version from ASET -> NACP (+0x3060, 16-byte NUL-terminated string).
    if nro_size + 0x38 <= data.len() && &data[nro_size..nro_size + 4] == b"ASET" {
        let nacp_off =
            u64::from_le_bytes(data[nro_size + 0x18..nro_size + 0x20].try_into().unwrap())
                as usize;
        let nacp_sz =
            u64::from_le_bytes(data[nro_size + 0x20..nro_size + 0x28].try_into().unwrap())
                as usize;
        let abs_nacp = nro_size.saturating_add(nacp_off);
        if nacp_sz >= 0x3070 && abs_nacp.saturating_add(0x3070) <= data.len() {
            let ver_raw = &data[abs_nacp + 0x3060..abs_nacp + 0x3070];
            let end = ver_raw.iter().position(|&b| b == 0).unwrap_or(ver_raw.len());
            let ver = String::from_utf8_lossy(&ver_raw[..end]).trim().to_string();
            if !ver.is_empty() {
                return Ok(Some(ver));
            }
        }
    }
    Ok(None)
}

const NRO_ASET_HEADER_SIZE: usize = 0x38;
const MIN_ICON_JPEG_BYTES: usize = 128;
const MAX_ICON_JPEG_BYTES: usize = 128 * 1024;

fn validate_icon_jpeg(icon_jpg: &[u8]) -> Result<(), String> {
    if icon_jpg.len() < MIN_ICON_JPEG_BYTES || icon_jpg.len() > MAX_ICON_JPEG_BYTES {
        return Err(format!(
            "icon JPEG size {} is outside allowed bounds ({MIN_ICON_JPEG_BYTES}..={MAX_ICON_JPEG_BYTES} bytes)",
            icon_jpg.len()
        ));
    }
    if icon_jpg[0] != 0xFF
        || icon_jpg[1] != 0xD8
        || icon_jpg[icon_jpg.len() - 2] != 0xFF
        || icon_jpg[icon_jpg.len() - 1] != 0xD9
    {
        return Err("icon file is not a valid JPEG (missing SOI/EOI markers)".into());
    }
    Ok(())
}

/// Replace the Homebrew Menu JPEG icon inside a Switch NRO's trailing `ASET`
/// section while keeping the NRO0 executable image byte-identical and
/// preserving the existing `NACP` and `RomFS` payloads.
pub fn patch_nro_aset_icon(nro: &[u8], icon_jpg: &[u8]) -> Result<Vec<u8>, String> {
    validate_icon_jpeg(icon_jpg)?;

    if nro.len() < 0x80 || &nro[0x10..0x14] != b"NRO0" {
        return Err("input is not a valid Switch NRO (missing NRO0 magic)".into());
    }
    let nro_size = u32::from_le_bytes(nro[0x18..0x1C].try_into().unwrap()) as usize;
    if nro_size < 0x80 || nro_size > nro.len() {
        return Err(format!(
            "invalid NRO0 size {nro_size} (file size {})",
            nro.len()
        ));
    }
    let aset_end = nro_size
        .checked_add(NRO_ASET_HEADER_SIZE)
        .ok_or_else(|| "NRO size overflow".to_string())?;
    if aset_end > nro.len() || &nro[nro_size..nro_size + 4] != b"ASET" {
        return Err("NRO does not contain a trailing ASET header".into());
    }

    let aset = &nro[nro_size..];
    let version = u32::from_le_bytes(aset[0x04..0x08].try_into().unwrap());
    let nacp_off = u64::from_le_bytes(aset[0x18..0x20].try_into().unwrap());
    let nacp_sz = u64::from_le_bytes(aset[0x20..0x28].try_into().unwrap());
    let romfs_off = u64::from_le_bytes(aset[0x28..0x30].try_into().unwrap());
    let romfs_sz = u64::from_le_bytes(aset[0x30..0x38].try_into().unwrap());

    let extract_section = |name: &str, off: u64, sz: u64| -> Result<&[u8], String> {
        if sz == 0 {
            return Ok(&[]);
        }
        let off_usize = usize::try_from(off).map_err(|_| format!("ASET {name} offset overflow"))?;
        let sz_usize = usize::try_from(sz).map_err(|_| format!("ASET {name} size overflow"))?;
        let end = off_usize
            .checked_add(sz_usize)
            .ok_or_else(|| format!("ASET {name} range overflow"))?;
        if off_usize < NRO_ASET_HEADER_SIZE || end > aset.len() {
            return Err(format!("ASET {name} section exceeds NRO bounds"));
        }
        Ok(&aset[off_usize..end])
    };

    let nacp = extract_section("NACP", nacp_off, nacp_sz)?;
    let romfs = extract_section("RomFS", romfs_off, romfs_sz)?;

    let new_icon_off: u64 = NRO_ASET_HEADER_SIZE as u64;
    let new_icon_sz: u64 = icon_jpg.len() as u64;
    let mut cursor = new_icon_off
        .checked_add(new_icon_sz)
        .ok_or_else(|| "ASET icon size overflow".to_string())?;
    let new_nacp_off: u64 = if !nacp.is_empty() {
        let off = cursor;
        cursor = cursor
            .checked_add(nacp.len() as u64)
            .ok_or_else(|| "ASET NACP size overflow".to_string())?;
        off
    } else {
        0
    };
    let new_romfs_off: u64 = if !romfs.is_empty() {
        let off = cursor;
        cursor = cursor
            .checked_add(romfs.len() as u64)
            .ok_or_else(|| "ASET RomFS size overflow".to_string())?;
        off
    } else {
        0
    };

    let total_len = nro_size
        .checked_add(usize::try_from(cursor).map_err(|_| "NRO output size overflow".to_string())?)
        .ok_or_else(|| "NRO output size overflow".to_string())?;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&nro[..nro_size]);
    out.extend_from_slice(b"ASET");
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&new_icon_off.to_le_bytes());
    out.extend_from_slice(&new_icon_sz.to_le_bytes());
    out.extend_from_slice(&new_nacp_off.to_le_bytes());
    out.extend_from_slice(&(nacp.len() as u64).to_le_bytes());
    out.extend_from_slice(&new_romfs_off.to_le_bytes());
    out.extend_from_slice(&(romfs.len() as u64).to_le_bytes());
    out.extend_from_slice(icon_jpg);
    out.extend_from_slice(nacp);
    out.extend_from_slice(romfs);
    Ok(out)
}

/// Patch `nro_path` in place with the local JPEG at `icon_path`. Returns
/// `Ok(false)` when `icon_path` does not exist, or `Ok(true)` once atomically
/// replaced with rollback protection.
pub fn patch_nro_aset_icon_file(nro_path: &Path, icon_path: &Path) -> Result<bool, String> {
    if !icon_path.is_file() {
        return Ok(false);
    }
    let icon_jpg =
        fs::read(icon_path).map_err(|e| format!("read icon {}: {e}", icon_path.display()))?;
    let nro = fs::read(nro_path).map_err(|e| format!("read NRO {}: {e}", nro_path.display()))?;
    let patched = patch_nro_aset_icon(&nro, &icon_jpg)?;

    let mut tmp_name = nro_path.as_os_str().to_os_string();
    tmp_name.push(".icon.tmp");
    let tmp_path = PathBuf::from(tmp_name);
    {
        let mut f = fs::File::create(&tmp_path)
            .map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
        f.write_all(&patched)
            .map_err(|e| format!("write {}: {e}", tmp_path.display()))?;
        f.sync_all()
            .map_err(|e| format!("sync {}: {e}", tmp_path.display()))?;
    }

    #[cfg(windows)]
    {
        let mut bak_name = nro_path.as_os_str().to_os_string();
        bak_name.push(".icon.bak");
        let bak_path = PathBuf::from(bak_name);
        let _ = fs::remove_file(&bak_path);
        fs::rename(nro_path, &bak_path).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            format!("backup {}: {e}", nro_path.display())
        })?;
        if let Err(e) = fs::rename(&tmp_path, nro_path) {
            let _ = fs::rename(&bak_path, nro_path);
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("replace {}: {e}", nro_path.display()));
        }
        let _ = fs::remove_file(&bak_path);
    }

    #[cfg(not(windows))]
    {
        if let Err(e) = fs::rename(&tmp_path, nro_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("replace {}: {e}", nro_path.display()));
        }
    }

    Ok(true)
}

/// Whether `dir` looks like an extracted 3DS dump folder (`code.bin`,
/// `exheader.bin`, `romfs.bin`, and `exefs/icon`).
pub fn is_extracted_dump_dir(dir: &Path) -> bool {
    dir.is_dir()
        && dir.join("code.bin").is_file()
        && dir.join("exheader.bin").is_file()
        && dir.join("romfs.bin").is_file()
        && dir.join("exefs").join("icon").is_file()
}

/// Auto-detect a single decrypted 3DS dump file (`.3ds`/`.cci`/`.cia`/`.cxi`)
/// or extracted dump folder in `dir`. Ignores macOS AppleDouble (`._*`) files.
pub fn find_single_dump_in_dir(dir: &Path) -> Result<Option<PathBuf>, String> {
    let mut matches = Vec::new();
    let entries = fs::read_dir(dir).map_err(|e| format!("read dir {}: {e}", dir.display()))?;
    for ent in entries.flatten() {
        let fname = ent.file_name();
        let fname_lossy = fname.to_string_lossy();
        if fname_lossy.starts_with("._") {
            continue;
        }
        let p = ent.path();
        if p.is_file() {
            let ext = p
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            if matches!(ext.as_str(), "3ds" | "cci" | "cia" | "cxi") {
                matches.push(p);
            }
        } else if p.is_dir() && !fname_lossy.starts_with('.') {
            let lower = fname_lossy.to_ascii_lowercase();
            if !matches!(lower.as_str(), "sd" | "tools" | "licenses") && is_extracted_dump_dir(&p) {
                matches.push(p);
            }
        }
    }
    matches.sort();
    match matches.len() {
        0 => Ok(None),
        1 => Ok(Some(matches.remove(0))),
        n => {
            let names: Vec<String> = matches
                .iter()
                .filter_map(|p| p.file_name().map(|f| f.to_string_lossy().into_owned()))
                .collect();
            Err(format!(
                "found {n} dumps in {} ({}); pass the dump path explicitly",
                dir.display(),
                names.join(", ")
            ))
        }
    }
}

/// The dump to use when none was named: the only one in the current folder,
/// else the only one next to this program. `true` with the second: the
/// output then goes next to the program too (a macOS Finder double-click
/// starts the tool in the home folder, where `./sd` would be unexpected).
pub fn locate_dump(cwd: &Path, exe_dir: Option<&Path>) -> Result<Option<(PathBuf, bool)>, String> {
    if let Some(found) = find_single_dump_in_dir(cwd)? {
        return Ok(Some((found, false)));
    }
    let Some(dir) = exe_dir else {
        return Ok(None);
    };
    if dir == cwd {
        return Ok(None);
    }
    match find_single_dump_in_dir(dir) {
        Ok(Some(found)) => Ok(Some((found, true))),
        Ok(None) => Ok(None),
        // Surface multi-dump conflicts in exe_dir instead of masking them as "no dump found";
        // ignore read errors on restricted system directories.
        Err(e) if e.starts_with("found ") => Err(e),
        Err(_) => Ok(None),
    }
}

fn looks_like_release_bundle_zip(fname_lower: &str) -> bool {
    fname_lower.ends_with(".zip")
        && fname_lower.contains("-switch-")
        && (fname_lower.contains("-windows-")
            || fname_lower.contains("-macos-")
            || fname_lower.contains("-linux-"))
}

fn find_unextracted_archive_in_dir(dir: &Path) -> Option<String> {
    let entries = fs::read_dir(dir).ok()?;
    let mut archives = Vec::new();
    for ent in entries.flatten() {
        let fname = ent.file_name();
        let fname_str = fname.to_string_lossy();
        if fname_str.starts_with("._") || fname_str.starts_with('.') {
            continue;
        }
        let p = ent.path();
        if !p.is_file() {
            continue;
        }
        let lower = fname_str.to_ascii_lowercase();
        if looks_like_release_bundle_zip(&lower) {
            continue;
        }
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if matches!(ext.as_str(), "zip" | "7z" | "rar") {
            if matches!(ext.as_str(), "zip" | "7z")
                && (looks_like_code_patch_archive(&p) || looks_like_companion_romfs_archive(&p))
            {
                continue;
            }
            archives.push(fname_str.into_owned());
        }
    }
    archives.sort();
    archives.into_iter().next()
}

fn find_compressed_z3ds_in_dir(dir: &Path) -> Option<String> {
    let entries = fs::read_dir(dir).ok()?;
    let mut found = Vec::new();
    for ent in entries.flatten() {
        let fname = ent.file_name();
        let fname_str = fname.to_string_lossy();
        if fname_str.starts_with('.') {
            continue;
        }
        let p = ent.path();
        if !p.is_file() {
            continue;
        }
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if matches!(ext.as_str(), "z3ds" | "zcci" | "zcia" | "zcxi") {
            found.push(fname_str.into_owned());
        }
    }
    found.sort();
    found.into_iter().next()
}

/// Whether `dir` is a folder that an archive program unpacks a single file to
/// when that file is opened from inside the archive: Windows Explorer
/// (`%TEMP%\Temp1_<archive>.zip\...`), 7-Zip (`%TEMP%\7zO<hex>`), WinRAR
/// (`%TEMP%\Rar$EX...`) or GNOME File Roller (`/tmp/.fr-...`). The runtime NRO
/// and the user's dump are then not next to the program.
pub fn inside_archive_temp_dir(dir: &Path) -> bool {
    dir.components().any(|c| {
        let name = c.as_os_str().to_string_lossy().to_ascii_lowercase();
        let explorer = name
            .strip_prefix("temp")
            .and_then(|rest| rest.split_once('_'))
            .is_some_and(|(n, archive)| {
                !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()) && archive.ends_with(".zip")
            });
        let seven_zip = name
            .strip_prefix("7zo")
            .is_some_and(|hex| !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit()));
        explorer || seven_zip || name.starts_with("rar$ex") || name.starts_with(".fr-")
    })
}

/// Derive the end-user PC setup executable name from a title slug (e.g. `"sm3dl"` -> `"sm3dl-switch-setup"`).
pub fn setup_tool_name(slug: &str) -> String {
    let trimmed = slug.trim();
    if trimmed.is_empty() {
        "sm3dl-switch-setup".to_string()
    } else {
        format!("{trimmed}-switch-setup")
    }
}

/// The error when no dump was named and none was found, naming `tool_name` and
/// optionally checking `cwd` / `exe_dir` for unextracted `.zip`/`.7z`/`.rar` files.
pub fn no_dump_found_message_for_tool_in_dirs(
    cwd: Option<&Path>,
    exe_dir: Option<&Path>,
    tool_name: &str,
) -> String {
    let tool = if tool_name.trim().is_empty() {
        "sm3dl-switch-setup"
    } else {
        tool_name.trim()
    };
    if let Some(dir) = exe_dir.filter(|d| inside_archive_temp_dir(d)) {
        return format!(
            "this program was started from inside the downloaded archive, so only the\n\
             program itself was unpacked (to {}).\n\
             Extract the whole archive first (on Windows: right-click it, then Extract All),\n\
             put your decrypted dump in the extracted folder and run {tool} there.",
            dir.display()
        );
    }
    let extra_hint = cwd
        .and_then(find_unextracted_archive_in_dir)
        .or_else(|| exe_dir.and_then(find_unextracted_archive_in_dir))
        .map(|name| {
            format!(
                "\nFound archive '{name}': extract your decrypted .3ds / .cci / .cia / .cxi dump from it first."
            )
        })
        .or_else(|| {
            cwd.and_then(find_compressed_z3ds_in_dir)
                .or_else(|| exe_dir.and_then(find_compressed_z3ds_in_dir))
                .map(|name| {
                    format!(
                        "\nFound compressed Z3DS image '{name}': decompress it to a standard decrypted .3ds / .cci / .cia / .cxi first."
                    )
                })
        })
        .or_else(|| {
            cwd.and_then(find_code_patch_hint_in_dir)
                .or_else(|| exe_dir.and_then(find_code_patch_hint_in_dir))
                .map(|name| {
                    format!(
                        "\nFound code patch '{name}': place your decrypted dump here, or pass\n  {tool} --out <path-to-your-switch-sd-card> to add it to an existing Switch install."
                    )
                })
        })
        .unwrap_or_default();
    format!(
        "no game dump supplied or found in the current folder.\n\
         Pass your decrypted .3ds / .cci / .cia / .cxi file (or extracted dump folder):\n\
         \x20 {tool} <path-to-your-dump.3ds>{extra_hint}"
    )
}

/// The error when no dump was named and none was found, naming `tool_name`.
pub fn no_dump_found_message_for_tool(exe_dir: Option<&Path>, tool_name: &str) -> String {
    no_dump_found_message_for_tool_in_dirs(None, exe_dir, tool_name)
}

/// The error when no dump was named and none was found.
pub fn no_dump_found_message(exe_dir: Option<&Path>) -> String {
    no_dump_found_message_for_tool(exe_dir, "sm3dl-switch-setup")
}

/// Resolve `<nro_name>` from an explicit path or next to the executable / cwd.
pub fn find_default_nro_named(exe_dir: Option<&Path>, cwd: &Path, nro_name: &str) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(d) = exe_dir {
        candidates.push(d.join(nro_name));
    }
    candidates.push(cwd.join(nro_name));
    candidates.into_iter().find(|p| p.is_file())
}

/// Resolve `sm3dl.nro` from an explicit path or next to the executable / cwd.
pub fn find_default_nro(exe_dir: Option<&Path>, cwd: &Path) -> Option<PathBuf> {
    find_default_nro_named(exe_dir, cwd, "sm3dl.nro")
}

/// Whether the tool should wait for Enter before it exits, from the number of
/// processes attached to its Windows console (`0` when that is unknown).
/// A console that only this process uses was opened for it by Explorer
/// (double-click, or a dump dropped onto the program) and closes when the
/// program ends, so the result would vanish before it can be read.
pub fn wait_before_console_closes(console_processes: u32, started_without_arguments: bool) -> bool {
    match console_processes {
        0 => started_without_arguments,
        1 => true,
        _ => false,
    }
}

/// The default output folder: `sd` in the current folder, except when the
/// file manager started the tool (the current folder is then not one the user
/// chose, for example the profile or system folder after a drag and drop),
/// where it goes next to the program.
pub fn default_out_sd_root(cwd: &Path, exe_dir: Option<&Path>, started_by_file_manager: bool) -> PathBuf {
    match exe_dir {
        Some(dir) if started_by_file_manager => dir.join("sd"),
        _ => cwd.join("sd"),
    }
}

fn join_sd_dir(root: &Path, sd_dir: &str) -> PathBuf {
    let mut out = root.to_path_buf();
    for seg in sd_dir.split('/') {
        if !seg.is_empty() {
            out.push(seg);
        }
    }
    out
}

/// Whether `install_dir` (e.g. `<sd_root>/switch/<slug>`) contains an existing
/// Switch SD card installation (`game/code.bin`, `game/exheader.bin`, `game/romfs.bin`,
/// plus a manifest, AOT plugin, or `exefs/icon`).
pub fn is_existing_switch_install_dir(install_dir: &Path, game_cfg: &StarboardGameConfig) -> bool {
    let game_dir = install_dir.join("game");
    if !game_dir.is_dir() {
        return false;
    }
    let code_path = game_dir.join("code.bin");
    let exheader_path = game_dir.join("exheader.bin");
    let romfs_path = game_dir.join("romfs.bin");
    if !code_path.is_file() || !exheader_path.is_file() || !romfs_path.is_file() {
        return false;
    }
    if fs::metadata(&exheader_path).map(|m| m.len()).unwrap_or(0) < 0x400 {
        return false;
    }
    game_dir.join(&game_cfg.process_manifest_name).is_file()
        || game_dir.join(&game_cfg.plugin_name).is_file()
        || game_dir.join("exefs").join("icon").is_file()
}

/// If `path` points at an existing Switch SD card root (`<path>/<sd_dir>/game/...`)
/// or directly at an existing title folder (`<path>/game/...`) -- and is not an
/// extracted 3DS dump directory itself -- return `(out_sd_root, install_dir)`.
pub fn resolve_existing_switch_install_target(
    path: &Path,
    game_cfg: &StarboardGameConfig,
) -> Option<(PathBuf, PathBuf)> {
    if !path.is_dir() || is_extracted_dump_dir(path) {
        return None;
    }
    let nested = join_sd_dir(path, &game_cfg.sd_dir);
    if is_existing_switch_install_dir(&nested, game_cfg) {
        return Some((path.to_path_buf(), nested));
    }
    if is_existing_switch_install_dir(path, game_cfg) {
        return Some((path.to_path_buf(), path.to_path_buf()));
    }
    None
}

/// Locate an existing Switch SD card installation when no `.3ds`/`.cci`/`.cia`/`.cxi`
/// dump is supplied, returning `(out_sd_root, install_dir)`.
///
/// Checks explicit `--out` first (both `<out>/<sd_dir>` and `<out>` directly),
/// otherwise searches default `sd/<sd_dir>`, direct SD root `<dir>/<sd_dir>`, and
/// `<dir>` itself across `cwd` and `exe_dir`.
pub fn find_existing_switch_install(
    explicit_out: Option<&Path>,
    cwd: &Path,
    exe_dir: Option<&Path>,
    started_by_file_manager: bool,
    game_cfg: &StarboardGameConfig,
) -> Option<(PathBuf, PathBuf)> {
    let mut candidates: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut push_root = |sd_root: PathBuf, install_dir: PathBuf| {
        if !candidates.iter().any(|(_, d)| d == &install_dir) {
            candidates.push((sd_root, install_dir));
        }
    };

    if let Some(out) = explicit_out {
        push_root(out.to_path_buf(), join_sd_dir(out, &game_cfg.sd_dir));
        push_root(out.to_path_buf(), out.to_path_buf());
    } else {
        let def_sd = default_out_sd_root(cwd, exe_dir, started_by_file_manager);
        push_root(def_sd.clone(), join_sd_dir(&def_sd, &game_cfg.sd_dir));

        let cwd_sd = cwd.join("sd");
        push_root(cwd_sd.clone(), join_sd_dir(&cwd_sd, &game_cfg.sd_dir));
        push_root(cwd.to_path_buf(), join_sd_dir(cwd, &game_cfg.sd_dir));
        push_root(cwd.to_path_buf(), cwd.to_path_buf());

        if let Some(exe) = exe_dir {
            let exe_sd = exe.join("sd");
            push_root(exe_sd.clone(), join_sd_dir(&exe_sd, &game_cfg.sd_dir));
            push_root(exe.to_path_buf(), join_sd_dir(exe, &game_cfg.sd_dir));
            push_root(exe.to_path_buf(), exe.to_path_buf());
        }
    }

    candidates
        .into_iter()
        .find(|(_, install_dir)| is_existing_switch_install_dir(install_dir, game_cfg))
}

struct PreparedPatchBuffers {
    code_bytes: Vec<u8>,
    exheader_bytes: Vec<u8>,
    stats: IpsPatchStats,
    ips_sha: String,
    extended_code_range: Option<(u32, u32)>,
    exheader_modified: bool,
}

fn prepare_patched_buffers(
    vanilla_code: &[u8],
    vanilla_exheader: &[u8],
    resolved: &ResolvedCodePatch,
) -> Result<PreparedPatchBuffers, String> {
    let mut patched_code = vanilla_code.to_vec();
    let stats = apply_ips_patch(&mut patched_code, &resolved.patch_bytes)
        .map_err(|e| format!("apply code patch {}: {e}", resolved.patch_file))?;
    let mut patched_exheader = vanilla_exheader.to_vec();
    let ex_outcome = patch_exheader_for_code_patch(
        &mut patched_exheader,
        resolved.companion_exheader.as_deref(),
        vanilla_code,
        &patched_code,
    )?;

    // Ensure patched `code.bin` matches the ExHeader's page-aligned initialized
    // image size (`(text_pages + ro_pages + data_pages) * 0x1000`) so manifest
    // validation and runtime segment loading always succeed even when a patch
    // extends `.data` by a non-page-aligned byte count.
    if patched_exheader.len() >= 0x40 {
        let text_pages =
            u32::from_le_bytes(patched_exheader[0x14..0x18].try_into().unwrap()) as usize;
        let ro_pages =
            u32::from_le_bytes(patched_exheader[0x24..0x28].try_into().unwrap()) as usize;
        let data_pages =
            u32::from_le_bytes(patched_exheader[0x34..0x38].try_into().unwrap()) as usize;
        let total_mapped = (text_pages + ro_pages + data_pages) * 0x1000;
        if patched_code.len() < total_mapped {
            patched_code.resize(total_mapped, 0);
        }
    }

    let ips_sha = starboard_arm32::sha256::sha256_hex(&resolved.patch_bytes);
    Ok(PreparedPatchBuffers {
        code_bytes: patched_code,
        exheader_bytes: patched_exheader,
        stats,
        ips_sha,
        extended_code_range: ex_outcome.extended_code_range,
        exheader_modified: ex_outcome.exheader_modified,
    })
}

struct AotCompileRequest<'a> {
    code_bytes: &'a [u8],
    ex_bytes: &'a [u8],
    vanilla_code_hash: &'a str,
    extended_code_range: Option<(u32, u32)>,
    game_cfg: &'a StarboardGameConfig,
    plugin_path: &'a Path,
    jobs: usize,
    sample_profile: bool,
    compress_tool: Option<&'a Path>,
}

struct CompiledSwitchPlugin {
    output: SwitchPluginOutput,
    compressed: bool,
}

fn compile_switch_aot_plugin(req: &AotCompileRequest<'_>) -> Result<CompiledSwitchPlugin, String> {
    let segs = parse_exheader_segments(req.ex_bytes)?;
    let mut disc_opts = DiscoverOptions::for_aot();
    disc_opts.extended_code_range = req.extended_code_range;
    let (disc, _) = discover_program_with_options(req.code_bytes, req.ex_bytes, "ctr", disc_opts)?;

    let closed_entries: HashSet<u32> = disc
        .functions
        .iter()
        .filter(|f| f.closed_static_cfg)
        .map(|f| f.entry)
        .collect();
    let mut ext_set: BTreeSet<u32> = BTreeSet::new();
    for f in &disc.functions {
        if f.closed_static_cfg {
            for &(_, tgt) in &f.direct_calls {
                if !closed_entries.contains(&tgt) {
                    ext_set.insert(tgt);
                }
            }
        }
    }
    let ext_entries: Vec<u32> = ext_set.into_iter().collect();
    let excluded_empty: HashSet<u32> = HashSet::new();
    let ir_funcs = build_ir_from_program(&disc, req.code_bytes, None, &excluded_empty);

    // The matched release's own tables when its addresses differ (another region).
    let (external, excluded) = req.game_cfg.tables_for_code_sha256(req.vanilla_code_hash);
    let mut compile_opts = CompileOptions {
        code_base: segs.text.address,
        jobs: req.jobs.max(1),
        external_access: external,
        excluded_literal_ranges: excluded,
        ..CompileOptions::default()
    };
    compile_opts.emit.sample_profile = req.sample_profile;

    let literal_bytes: &[u8] = if segs.text.size > 0 && segs.text.size <= req.code_bytes.len() {
        &req.code_bytes[..segs.text.size]
    } else {
        &[]
    };
    let mut output = compile_program_to_switch_plugin(
        &ir_funcs,
        &ext_entries,
        literal_bytes,
        req.plugin_path,
        &compile_opts,
    )?;
    let mut compressed = false;
    if let Some(tool) = req.compress_tool {
        match compress_elf_plugin_seekable(
            tool,
            req.plugin_path,
            DEFAULT_ZSTD_ELF_LEVEL,
            DEFAULT_ZSTD_ELF_FRAME_BYTES,
            req.jobs,
        ) {
            Ok(Some(res)) => {
                output.elf_stats.total_bytes = res.compressed_bytes as usize;
                compressed = true;
            }
            Ok(None) => {}
            Err(err) => {
                eprintln!(
                    "warning: keeping uncompressed {} ({err})",
                    req.plugin_path.display()
                );
            }
        }
    }
    Ok(CompiledSwitchPlugin { output, compressed })
}

fn code_patch_slot_dir(game_dir: &Path) -> PathBuf {
    let mut p = game_dir.to_path_buf();
    for seg in CODE_PATCH_SUBDIR.split('/') {
        p.push(seg);
    }
    p
}

fn code_patch_hdhud_slot_dir(game_dir: &Path) -> PathBuf {
    let mut p = game_dir.to_path_buf();
    for seg in CODE_PATCH_HDHUD_SUBDIR.split('/') {
        p.push(seg);
    }
    p
}

fn remove_code_patch_slot(slot_dir: &Path) {
    if slot_dir.exists() {
        let _ = fs::remove_dir_all(slot_dir);
    }
    if let Some(patches_parent) = slot_dir.parent() {
        if fs::read_dir(patches_parent)
            .map(|mut it| it.next().is_none())
            .unwrap_or(false)
        {
            let _ = fs::remove_dir(patches_parent);
        }
    }
}

fn swap_staged_code_patch_slot(staging_dir: &Path, slot_dir: &Path) -> Result<(), String> {
    let mut bak_name = slot_dir.as_os_str().to_os_string();
    bak_name.push(".bak");
    let bak_dir = PathBuf::from(bak_name);
    if bak_dir.exists() {
        let _ = fs::remove_dir_all(&bak_dir);
    }
    let had_existing = slot_dir.exists();
    if had_existing {
        fs::rename(slot_dir, &bak_dir).map_err(|e| {
            let _ = fs::remove_dir_all(staging_dir);
            format!("backup {}: {e}", slot_dir.display())
        })?;
    }
    if let Err(e) = fs::rename(staging_dir, slot_dir) {
        if had_existing {
            let _ = fs::rename(&bak_dir, slot_dir);
        }
        let _ = fs::remove_dir_all(staging_dir);
        return Err(format!("activate {}: {e}", slot_dir.display()));
    }
    if had_existing {
        let _ = fs::remove_dir_all(&bak_dir);
    }
    Ok(())
}

fn copy_romfs_overlays(overlays: &[(String, PathBuf)], dest_romfs: &Path) -> Result<usize, String> {
    if overlays.is_empty() {
        return Ok(0);
    }
    fs::create_dir_all(dest_romfs)
        .map_err(|e| format!("create {}: {e}", dest_romfs.display()))?;
    let mut copied = 0usize;
    for (rel, src) in overlays {
        if rel.is_empty() || rel.contains('\0') {
            continue;
        }
        let mut dst = dest_romfs.to_path_buf();
        for seg in rel.split('/') {
            if seg.is_empty() || seg == "." || seg == ".." {
                return Err(format!("invalid RomFS overlay relative path: {rel}"));
            }
            dst.push(seg);
        }
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        copy_file_contents(src, &dst)
            .map_err(|e| format!("copy RomFS overlay {rel}: {e}"))?;
        copied += 1;
    }
    Ok(copied)
}

fn prepare_slot_dir_and_inputs(
    slot_dir: &Path,
    prepared: &PreparedPatchBuffers,
) -> Result<(), String> {
    if slot_dir.exists() {
        fs::remove_dir_all(slot_dir)
            .map_err(|e| format!("clean {}: {e}", slot_dir.display()))?;
    }
    fs::create_dir_all(slot_dir)
        .map_err(|e| format!("create {}: {e}", slot_dir.display()))?;
    fs::write(slot_dir.join("code.bin"), &prepared.code_bytes)
        .map_err(|e| format!("write patched code.bin: {e}"))?;
    fs::write(slot_dir.join("exheader.bin"), &prepared.exheader_bytes)
        .map_err(|e| format!("write patched exheader.bin: {e}"))?;
    Ok(())
}

fn finalize_code_patch_slot(
    game_dir: &Path,
    config_dir: &Path,
    slot_dir: &Path,
    game_cfg: &StarboardGameConfig,
    resolved: &ResolvedCodePatch,
    prepared: &PreparedPatchBuffers,
    write_default_enabled_cfg: bool,
) -> Result<(usize, usize), String> {
    let romfs_path = game_dir.join("romfs.bin");
    let exefs_dir = game_dir.join("exefs");
    let exefs_opt = if exefs_dir.is_dir() {
        Some(exefs_dir.as_path())
    } else {
        None
    };
    let manifest_built = build_process_manifest_with_source_paths(
        &slot_dir.join("exheader.bin"),
        &slot_dir.join("code.bin"),
        &romfs_path,
        exefs_opt,
        Some((
            "exheader.bin",
            "code.bin",
            "../../romfs.bin",
            exefs_opt.map(|_| "../../exefs"),
        )),
    )?;
    fs::write(
        slot_dir.join(&game_cfg.process_manifest_name),
        manifest_built.json.as_bytes(),
    )
    .map_err(|e| format!("write patched {}: {e}", game_cfg.process_manifest_name))?;

    let romfs_count = copy_romfs_overlays(&resolved.romfs_overlays, &slot_dir.join("romfs"))?;
    let tex_count = copy_romfs_overlays(&resolved.texture_overlays, &slot_dir.join("textures"))?;
    let patch_json = resolved.format_patch_json(&prepared.ips_sha);
    fs::write(slot_dir.join("patch.json"), patch_json.as_bytes())
        .map_err(|e| format!("write patch.json: {e}"))?;

    if write_default_enabled_cfg {
        // Enable the newly installed code patch by default ONLY when the user has
        // not already written `config/code_patch_enabled`.
        fs::create_dir_all(config_dir)
            .map_err(|e| format!("create {}: {e}", config_dir.display()))?;
        let toggle_path = config_dir.join(CODE_PATCH_ENABLED_CONFIG);
        if !toggle_path.exists() {
            fs::write(&toggle_path, b"1\n")
                .map_err(|e| format!("write config/{CODE_PATCH_ENABLED_CONFIG}: {e}"))?;
        }
    }
    Ok((romfs_count, tex_count))
}

/// Fast `< 1 s` patch-only install against an existing Switch SD card installation
/// (no `.3ds`/`.cci`/`.cia`/`.cxi` ROM dump required!).
///
/// Reads vanilla `game/code.bin` + `game/exheader.bin` directly from the existing
/// install, compiles ONLY `game/patches/code_patch/`, copies any companion `romfs/`
/// overlay files, and sets `config/code_patch_enabled` = `1\n` if unset -- never
/// modifying `game/code.bin`, `game/romfs.bin`, `savedata/`, `textures/`, or
/// `shadercache/`.
pub fn run_switch_patch_install(
    opts: &SwitchPatchInstallOptions,
) -> Result<SwitchSetupSummary, String> {
    let t0 = Instant::now();
    let theme = Theme::for_stdout();
    let game_cfg = resolve_game_config(opts.game_config_path.as_deref())?;

    if !is_existing_switch_install_dir(&opts.install_dir, &game_cfg) {
        return Err(format!(
            "no existing Switch game install found at {}",
            opts.install_dir.display()
        ));
    }

    let game_dir = opts.install_dir.join("game");
    let config_dir = opts.install_dir.join("config");
    let vanilla_code = fs::read(game_dir.join("code.bin"))
        .map_err(|e| format!("read existing game/code.bin: {e}"))?;
    let vanilla_exheader = fs::read(game_dir.join("exheader.bin"))
        .map_err(|e| format!("read existing game/exheader.bin: {e}"))?;
    let vanilla_code_hash = starboard_arm32::sha256::sha256_hex(&vanilla_code);
    let program_id = program_id_from_exheader(&vanilla_exheader);

    let in_place_hint = if !game_cfg.supported_versions.is_empty()
        && !game_cfg
            .supported_versions
            .iter()
            .any(|v| v.code_sha256.eq_ignore_ascii_case(&vanilla_code_hash))
    {
        "\n(note: existing game/code.bin does not match a known vanilla release; if it was \
         previously modified with --in-place-patch, re-run setup with your unpatched dump first)"
    } else {
        ""
    };

    let mut search_dirs = opts.extra_patch_search_dirs.clone();
    search_dirs.push(opts.install_dir.clone());
    let (resolved, resolved_hd_hud) = match opts.ips_patch_path {
        Some(ref explicit) => (
            resolve_explicit_code_patch_in_dirs(
                explicit,
                None,
                &search_dirs,
                &vanilla_code,
                program_id,
            )
            .map_err(|e| format!("{e}{in_place_hint}"))?,
            None,
        ),
        None => {
            let discovery =
                discover_code_patch_detailed(None, &search_dirs, &vanilla_code, program_id)?;
            match discovery.matched {
                Some(patch) => (patch, discovery.matched_hd_hud),
                None if !discovery.skipped_missing_romfs.is_empty() => {
                    return Err(missing_hd_hud_overlay_error(
                        &discovery.skipped_missing_romfs.join(", "),
                    ));
                }
                None if !discovery.skipped_incompatible.is_empty() => {
                    let code_crc = crate::zip_store::crc32_ieee(&vanilla_code);
                    let tid_note = program_id
                        .map(|id| format!(", title {id:016X}"))
                        .unwrap_or_default();
                    let noun = if discovery.skipped_incompatible.len() == 1 {
                        "code patch"
                    } else {
                        "code patches"
                    };
                    return Err(format!(
                        "existing Switch install found at {}, and found {noun} ({}), \
                         but none match this install's code.bin ({} bytes, CRC-32 0x{code_crc:08X}{tid_note}); \
                         this patch likely targets a different game region or revision.{in_place_hint}",
                        opts.install_dir.display(),
                        discovery.skipped_incompatible.join(", "),
                        vanilla_code.len(),
                    ));
                }
                None => {
                    return Err(format!(
                        "existing Switch install found at {}, but no code patch (.bps, .ips, patch folder, or patch .zip/.7z) was found.\n\
                         Place a code patch next to this tool (or pass --patch <PATH>) and run it again.",
                        opts.install_dir.display()
                    ));
                }
            }
        }
    };

    theme.print_banner(
        &game_cfg.display_name,
        "Nintendo Switch code patch setup",
    );

    let s1 = Instant::now();
    theme.print_step_progress(1, 2, "Reading existing install and applying code patch...", 20);
    let prepared_patch = prepare_patched_buffers(&vanilla_code, &vanilla_exheader, &resolved)
        .map_err(|e| format!("{e}{in_place_hint}"))?;
    let prepared_hd_hud = match resolved_hd_hud {
        Some(ref hd) => Some(
            prepare_patched_buffers(&vanilla_code, &vanilla_exheader, hd)
                .map_err(|e| format!("{e}{in_place_hint}"))?,
        ),
        None => None,
    };
    let slot_dir = code_patch_slot_dir(&game_dir);
    let slot_plugin_path = slot_dir.join(&game_cfg.plugin_name);
    let hdhud_slot_dir = code_patch_hdhud_slot_dir(&game_dir);
    let hdhud_slot_plugin_path = hdhud_slot_dir.join(&game_cfg.plugin_name);
    let staging_dir = slot_dir
        .parent()
        .unwrap_or(&game_dir)
        .join(".code_patch.staging");
    let staging_plugin_path = staging_dir.join(&game_cfg.plugin_name);
    let hdhud_staging_dir = hdhud_slot_dir
        .parent()
        .unwrap_or(&game_dir)
        .join(".code_patch_hdhud.staging");
    let hdhud_staging_plugin_path = hdhud_staging_dir.join(&game_cfg.plugin_name);
    prepare_slot_dir_and_inputs(&staging_dir, &prepared_patch)?;
    if let Some(ref prep_hd) = prepared_hd_hud {
        prepare_slot_dir_and_inputs(&hdhud_staging_dir, prep_hd)?;
    }
    theme.print_step_done(
        1,
        2,
        "Verified existing install and prepared code patch",
        s1.elapsed().as_secs_f64(),
    );
    theme.print_detail(&format!(
        "{} ({}, {} {}, {} bytes, variant={})",
        resolved.name,
        prepared_patch.stats.format,
        prepared_patch.stats.records,
        if prepared_patch.stats.records == 1 {
            "record"
        } else {
            "records"
        },
        prepared_patch.stats.bytes_written,
        resolved.variant,
    ));

    let s2 = Instant::now();
    theme.print_step_progress(2, 2, "Compiling patched AOT plugin...", 60);
    let compress_tool = if opts.compress_plugin {
        opts.shader_pack_tool
            .as_deref()
            .filter(|p| p.is_file() && tool_supports_zstd_elf(p))
    } else {
        None
    };
    struct StagedSlotArtifacts {
        plugin: CompiledSwitchPlugin,
        romfs_files: usize,
        texture_files: usize,
    }
    let stage_result =
        (|| -> Result<(StagedSlotArtifacts, Option<StagedSlotArtifacts>), String> {
            let patch_plugin_out = compile_switch_aot_plugin(&AotCompileRequest {
                code_bytes: &prepared_patch.code_bytes,
                ex_bytes: &prepared_patch.exheader_bytes,
                vanilla_code_hash: &vanilla_code_hash,
                extended_code_range: prepared_patch.extended_code_range,
                game_cfg: &game_cfg,
                plugin_path: &staging_plugin_path,
                jobs: opts.jobs,
                sample_profile: opts.sample_profile,
                compress_tool,
            })?;
            let (romfs_files, texture_files) = finalize_code_patch_slot(
                &game_dir,
                &config_dir,
                &staging_dir,
                &game_cfg,
                &resolved,
                &prepared_patch,
                true,
            )?;
            let hd_hud_out = if let (Some(ref hd_resolved), Some(ref hd_prep)) =
                (&resolved_hd_hud, &prepared_hd_hud)
            {
                let hd_plugin_out = compile_switch_aot_plugin(&AotCompileRequest {
                    code_bytes: &hd_prep.code_bytes,
                    ex_bytes: &hd_prep.exheader_bytes,
                    vanilla_code_hash: &vanilla_code_hash,
                    extended_code_range: hd_prep.extended_code_range,
                    game_cfg: &game_cfg,
                    plugin_path: &hdhud_staging_plugin_path,
                    jobs: opts.jobs,
                    sample_profile: opts.sample_profile,
                    compress_tool,
                })?;
                let (hd_romfs, hd_tex) = finalize_code_patch_slot(
                    &game_dir,
                    &config_dir,
                    &hdhud_staging_dir,
                    &game_cfg,
                    hd_resolved,
                    hd_prep,
                    false,
                )?;
                Some(StagedSlotArtifacts {
                    plugin: hd_plugin_out,
                    romfs_files: hd_romfs,
                    texture_files: hd_tex,
                })
            } else {
                None
            };
            Ok((
                StagedSlotArtifacts {
                    plugin: patch_plugin_out,
                    romfs_files,
                    texture_files,
                },
                hd_hud_out,
            ))
        })();
    let (primary_staged, hd_hud_staged) = match stage_result {
        Ok(res) => {
            swap_staged_code_patch_slot(&staging_dir, &slot_dir)?;
            if res.1.is_some() {
                swap_staged_code_patch_slot(&hdhud_staging_dir, &hdhud_slot_dir)?;
            } else if hdhud_slot_dir.exists() {
                remove_code_patch_slot(&hdhud_slot_dir);
            }
            res
        }
        Err(e) => {
            let _ = fs::remove_dir_all(&staging_dir);
            let _ = fs::remove_dir_all(&hdhud_staging_dir);
            return Err(e);
        }
    };
    let StagedSlotArtifacts {
        plugin: patch_plugin_out,
        romfs_files,
        texture_files,
    } = primary_staged;
    let hd_hud_staged = hd_hud_staged.map(|s| (s.plugin, s.romfs_files, s.texture_files));
    theme.print_step_done(
        2,
        2,
        &format!(
            "Installed side-by-side code patch ({} {})",
            crate::ui::format_count(patch_plugin_out.output.total_functions),
            if patch_plugin_out.output.total_functions == 1 {
                "function"
            } else {
                "functions"
            },
        ),
        s2.elapsed().as_secs_f64(),
    );
    if romfs_files > 0 {
        let paired_note = resolved
            .companion_romfs_source
            .as_deref()
            .map(|src| format!(" (paired from {src})"))
            .unwrap_or_default();
        theme.print_detail(&format!(
            "Staged {romfs_files} companion RomFS overlay {} in game/{CODE_PATCH_SUBDIR}/romfs{paired_note}",
            if romfs_files == 1 { "file" } else { "files" },
        ));
    }
    if texture_files > 0 {
        theme.print_detail(&format!(
            "Staged {texture_files} companion texture {} in game/{CODE_PATCH_SUBDIR}/textures",
            if texture_files == 1 { "file" } else { "files" },
        ));
    }
    let (
        hdhud_slot_out,
        hdhud_plugin_out_path,
        hdhud_plugin_bytes,
        hdhud_functions,
        hdhud_romfs_files,
        hdhud_texture_files,
    ) = if let Some((ref hd_out, hd_romfs, hd_tex)) = hd_hud_staged {
        theme.print_detail(&format!(
            "Staged companion HD HUD slot in game/{CODE_PATCH_HDHUD_SUBDIR} ({} functions, {hd_romfs} RomFS files)",
            crate::ui::format_count(hd_out.output.total_functions),
        ));
        (
            Some(hdhud_slot_dir),
            Some(hdhud_slot_plugin_path),
            hd_out.output.elf_stats.total_bytes,
            hd_out.output.total_functions,
            hd_romfs,
            hd_tex,
        )
    } else {
        (None, None, 0, 0, 0, 0)
    };

    let vanilla_plugin_path = game_dir.join(&game_cfg.plugin_name);
    let vanilla_plugin_bytes = fs::metadata(&vanilla_plugin_path)
        .map(|m| m.len() as usize)
        .unwrap_or(0);
    let nro_copied = opts.install_dir.join(&game_cfg.nro_name).is_file();

    Ok(SwitchSetupSummary {
        display_name: game_cfg.display_name,
        sd_dir: game_cfg.sd_dir,
        nro_name: game_cfg.nro_name,
        sm3dl_dir: opts.install_dir.clone(),
        plugin_path: vanilla_plugin_path,
        plugin_bytes: vanilla_plugin_bytes,
        plugin_compressed: false,
        nro_copied,
        icon_patched: false,
        ips_patch_applied: Some((resolved.patch_filename.clone(), prepared_patch.stats.records)),
        code_patch_slot_dir: Some(slot_dir),
        code_patch_plugin_path: Some(slot_plugin_path),
        code_patch_plugin_bytes: patch_plugin_out.output.elf_stats.total_bytes,
        code_patch_plugin_compressed: patch_plugin_out.compressed,
        code_patch_functions: patch_plugin_out.output.total_functions,
        code_patch_name: Some(resolved.name),
        code_patch_variant: Some(resolved.variant),
        code_patch_romfs_files: romfs_files,
        code_patch_texture_files: texture_files,
        code_patch_companion_romfs: resolved.companion_romfs_source,
        code_patch_hdhud_slot_dir: hdhud_slot_out,
        code_patch_hdhud_plugin_path: hdhud_plugin_out_path,
        code_patch_hdhud_plugin_bytes: hdhud_plugin_bytes,
        code_patch_hdhud_functions: hdhud_functions,
        code_patch_hdhud_romfs_files: hdhud_romfs_files,
        code_patch_hdhud_texture_files: hdhud_texture_files,
        skipped_code_patches: Vec::new(),
        skipped_missing_romfs_patches: Vec::new(),
        patch_only_fast_path: true,
        total_functions: patch_plugin_out.output.total_functions,
        shaders_compiled: 0,
        shaders_reused: false,
        shader_pack_bytes: 0,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

pub fn run_switch_setup(opts: &SwitchSetupOptions) -> Result<SwitchSetupSummary, String> {
    let t0 = Instant::now();
    let theme = Theme::for_stdout();
    let game_cfg = resolve_game_config(opts.game_config_path.as_deref())?;
    let extra_fragment_states_bytes = resolve_extra_fragment_states_bytes(opts)?;

    let sm3dl_dir = join_sd_dir(&opts.out_sd_root, &game_cfg.sd_dir);

    // Validate NRO upfront before touching output directory if provided (or if
    // already installed at <sd_dir>/<nro_name> on an existing Switch SD card).
    let dest_nro = sm3dl_dir.join(&game_cfg.nro_name);
    let nro_version = if let Some(ref nro) = opts.nro_path {
        inspect_nro_file(nro)?
    } else if dest_nro.is_file() {
        inspect_nro_file(&dest_nro).ok().flatten()
    } else {
        None
    };

    theme.print_banner(
        &game_cfg.display_name,
        "Nintendo Switch SD card setup",
    );

    let game_dir = sm3dl_dir.join("game");
    let config_dir = sm3dl_dir.join("config");
    let logs_dir = sm3dl_dir.join("logs");
    let savedata_dir = sm3dl_dir.join("savedata");
    let shadercache_dir = sm3dl_dir.join("shadercache");

    let active_shader_tool = if opts.skip_shaders {
        None
    } else {
        opts.shader_pack_tool.as_deref().filter(|p| p.is_file())
    };
    let compress_tool = if opts.compress_plugin {
        opts.shader_pack_tool
            .as_deref()
            .filter(|p| p.is_file() && tool_supports_zstd_elf(p))
    } else {
        None
    };
    let total_steps: usize = if active_shader_tool.is_some() { 4 } else { 3 };
    let fast_shaders = match fs::read(config_dir.join("shader_fast")) {
        Ok(bytes) => bytes.first().copied() != Some(b'0'),
        Err(_) => true,
    };

    // 1. Verify & extract small files first (fail fast on bad/encrypted dumps
    //    before copying RomFS), then overlap RomFS copy + icon + manifest +
    //    shader extraction concurrently with AOT compilation!
    let s1 = Instant::now();
    theme.print_step_progress(1, total_steps, "Verifying and extracting dump...", 10);
    let supported = if opts.allow_any {
        None
    } else if let Some(ref sp) = opts.supported_path {
        Some(load_supported_versions(sp)?)
    } else if !game_cfg.supported_versions.is_empty() {
        Some(
            game_cfg
                .supported_versions
                .iter()
                .map(|v| SupportedVersion {
                    name: v.name.clone(),
                    code_sha256: v.code_sha256.clone(),
                    exheader_sha256: v.exheader_sha256.clone(),
                })
                .collect::<Vec<_>>(),
        )
    } else {
        None
    };
    fs::create_dir_all(&sm3dl_dir)
        .map_err(|e| format!("create {}: {e}", sm3dl_dir.display()))?;
    let prepared = prepare_dump_for_setup(&opts.dump_path, &game_dir, supported.as_deref())?;
    let code_path = game_dir.join("code.bin");
    let exheader_path = game_dir.join("exheader.bin");
    let romfs_path = game_dir.join("romfs.bin");
    let exefs_dir = game_dir.join("exefs");
    let manifest_path = game_dir.join(&game_cfg.process_manifest_name);
    let plugin_path = game_dir.join(&game_cfg.plugin_name);

    enum ShaderOutcome {
        Disabled,
        Reused(ShaderPackResult),
        Compiled(ShaderPackResult),
        Warn(String, f64),
    }

    let pending_io = prepared.pending;
    let mut code_bytes_buf = prepared.code_bytes;
    let mut ex_bytes_buf = prepared.exheader_bytes;
    // Keep the unpatched code SHA-256 so region-specific AOT tables still match
    // even when a user supplies an optional code.ips / code.bps patch.
    let code_hash = &prepared.code_hash;
    let program_id = program_id_from_exheader(&ex_bytes_buf);

    // Optional Luma3DS-compatible BPS1 / IPS / IPS32 code patch (explicit --ips/--patch
    // or zero-terminal auto-discovered flat files, extracted folders, or `.zip`/`.7z` archives).
    let mut patch_search_dirs = opts.extra_patch_search_dirs.clone();
    patch_search_dirs.push(sm3dl_dir.clone());
    let (resolved_patch, resolved_hd_hud, skipped_code_patches, skipped_missing_romfs_patches) =
        match opts.ips_patch_path {
            Some(ref explicit) => (
                Some(resolve_explicit_code_patch_in_dirs(
                    explicit,
                    Some(&opts.dump_path),
                    &patch_search_dirs,
                    &code_bytes_buf,
                    program_id,
                )?),
                None,
                Vec::new(),
                Vec::new(),
            ),
            None => {
                let discovery = discover_code_patch_detailed(
                    Some(&opts.dump_path),
                    &patch_search_dirs,
                    &code_bytes_buf,
                    program_id,
                )?;
                (
                    discovery.matched,
                    discovery.matched_hd_hud,
                    discovery.skipped_incompatible,
                    discovery.skipped_missing_romfs,
                )
            }
        };

    let mut in_place_extended_code_range: Option<(u32, u32)> = None;
    let mut dual_patch_prepared: Option<PreparedPatchBuffers> = None;
    let mut dual_hdhud_prepared: Option<PreparedPatchBuffers> = None;
    let mut applied_ips: Option<(String, IpsPatchStats, String)> = None;
    let mut cleared_stale_patch_slot = false;
    let slot_dir = code_patch_slot_dir(&game_dir);
    let slot_plugin_path = slot_dir.join(&game_cfg.plugin_name);
    let hdhud_slot_dir = code_patch_hdhud_slot_dir(&game_dir);
    let hdhud_slot_plugin_path = hdhud_slot_dir.join(&game_cfg.plugin_name);

    if let Some(ref resolved) = resolved_patch {
        let prepared_patch = prepare_patched_buffers(&code_bytes_buf, &ex_bytes_buf, resolved)?;
        applied_ips = Some((
            resolved.patch_filename.clone(),
            prepared_patch.stats.clone(),
            prepared_patch.ips_sha.clone(),
        ));
        if opts.dual_payload {
            // Keep vanilla `game/code.bin` & `game/exheader.bin` untouched and stage
            // the patched code + ExHeader inside `game/patches/code_patch/`.
            prepare_slot_dir_and_inputs(&slot_dir, &prepared_patch)?;
            dual_patch_prepared = Some(prepared_patch);
            if let Some(ref hd_resolved) = resolved_hd_hud {
                let prepared_hd =
                    prepare_patched_buffers(&code_bytes_buf, &ex_bytes_buf, hd_resolved)?;
                prepare_slot_dir_and_inputs(&hdhud_slot_dir, &prepared_hd)?;
                dual_hdhud_prepared = Some(prepared_hd);
            } else if hdhud_slot_dir.exists() {
                remove_code_patch_slot(&hdhud_slot_dir);
            }
        } else {
            // Legacy single-payload mode: overwrite `game/code.bin` & `game/exheader.bin`
            // directly in place, removing any stale side-by-side patch slot so it cannot
            // shadow the in-place build.
            remove_code_patch_slot(&slot_dir);
            remove_code_patch_slot(&hdhud_slot_dir);
            in_place_extended_code_range = prepared_patch.extended_code_range;
            code_bytes_buf = prepared_patch.code_bytes;
            ex_bytes_buf = prepared_patch.exheader_bytes;
            fs::write(&code_path, &code_bytes_buf)
                .map_err(|e| format!("write patched code.bin: {e}"))?;
            if prepared_patch.exheader_modified {
                fs::write(&exheader_path, &ex_bytes_buf)
                    .map_err(|e| format!("write patched exheader.bin: {e}"))?;
            }
        }
    } else if slot_dir.exists() || hdhud_slot_dir.exists() {
        // Removing a code patch and re-running full setup cleanly removes any stale
        // side-by-side patch slots so no mismatched AOT binary lingers.
        remove_code_patch_slot(&slot_dir);
        remove_code_patch_slot(&hdhud_slot_dir);
        cleared_stale_patch_slot = true;
    }

    let code_bytes: &[u8] = &code_bytes_buf;
    let ex_bytes: &[u8] = &ex_bytes_buf;
    let code_size = code_bytes.len() as u64;

    if theme.supports_live_progress() {
        theme.print_step_progress(
            1,
            total_steps,
            "Extracting game data & compiling AOT...",
            28,
        );
    }

    let ui_lock = Mutex::new(());
    let aot_gate = WorkerReleaseGate::new();
    let aot_printed = AtomicBool::new(false);
    // When building shaders alongside a fresh dump, split the core budget so AOT and immediate
    // shader workers never oversubscribe the CPU; the moment AOT finishes, `aot_gate.release()`
    // hands the remaining cores directly to the shader pool.
    let total_jobs = opts.jobs.max(1);
    let aot_jobs = if active_shader_tool.is_some() && !prepared.info.reused && total_jobs >= 4 {
        (total_jobs / 3).clamp(2, 6)
    } else {
        total_jobs
    };
    let deferred_shader_workers = if aot_jobs < total_jobs { aot_jobs } else { 0 };
    // Signals `(io_elapsed_secs, io_failed)` as soon as dump extraction + manifest finish so
    // the main thread can report steps 1 & 2 immediately when AOT completes while shaders finish.
    let io_done_pair = (Mutex::new(None::<Result<f64, ()>>), Condvar::new());

    let (shader_res, aot_res) = std::thread::scope(|scope| {
        let io_handle = scope.spawn(|| -> Result<ShaderOutcome, String> {
            let t_io = Instant::now();
            let io_step = (|| -> Result<f64, String> {
                if let Some(pending) = pending_io {
                    pending.finish()?;
                }
                let manifest_built = build_process_manifest(
                    &exheader_path,
                    &code_path,
                    &romfs_path,
                    if exefs_dir.is_dir() {
                        Some(exefs_dir.as_path())
                    } else {
                        None
                    },
                    true,
                )?;
                fs::write(&manifest_path, manifest_built.json.as_bytes())
                    .map_err(|e| format!("write {}: {e}", game_cfg.process_manifest_name))?;
                Ok(t_io.elapsed().as_secs_f64())
            })();

            let io_sec = match io_step {
                Ok(sec) => {
                    *io_done_pair.0.lock().unwrap() = Some(Ok(sec));
                    io_done_pair.1.notify_all();
                    sec
                }
                Err(e) => {
                    *io_done_pair.0.lock().unwrap() = Some(Err(()));
                    io_done_pair.1.notify_all();
                    return Err(e);
                }
            };
            let _ = io_sec;

            // Stage optional kit `extra_fragment_states.txt` into `shadercache/`
            // even when PC shader precompilation is skipped so on-console precompile
            // picks it up directly. When absent or empty, touch nothing.
            let staged_extra = stage_extra_fragment_states(
                &shadercache_dir,
                extra_fragment_states_bytes.as_deref(),
            )?;

            // Immediately start shader extraction & multi-core compilation concurrently with AOT
            // so idle cores during CFG discovery, fixpoint analysis, and linking are saturated.
            let Some(tool) = active_shader_tool else {
                return Ok(ShaderOutcome::Disabled);
            };
            let t_sh = Instant::now();
            let romfs_size = fs::metadata(&romfs_path).map(|m| m.len()).unwrap_or(0);
            let (uam_id, recipe_ver) = match query_tool_info(tool) {
                Ok(v) => v,
                Err(e) => return Ok(ShaderOutcome::Warn(e, t_sh.elapsed().as_secs_f64())),
            };
            let (staged_extra_path, extra_fp) = match staged_extra {
                Some((path, fp)) => (Some(path), fp),
                None => (None, 0),
            };
            let expected_stamp = build_precompile_stamp(
                &uam_id,
                fast_shaders,
                romfs_size,
                code_size,
                recipe_ver,
                extra_fp,
            );
            if let Some((pack_path, stamp_path, count, bytes)) =
                existing_pack_entry_count(&shadercache_dir, fast_shaders, &expected_stamp)
            {
                return Ok(ShaderOutcome::Reused(ShaderPackResult {
                    pack_path,
                    stamp_path,
                    total_jobs: count,
                    compiled_count: count,
                    failed_count: 0,
                    pack_bytes: bytes,
                    reused: true,
                    elapsed_secs: 0.0,
                }));
            }
            let bundle = match extract_shader_jobs_with_extra(
                tool,
                &romfs_path,
                &code_path,
                fast_shaders,
                staged_extra_path.as_deref(),
            ) {
                Ok(b) => b,
                Err(e) => return Ok(ShaderOutcome::Warn(e, t_sh.elapsed().as_secs_f64())),
            };
            let compile_res = compile_shader_bundle_coordinated(
                tool,
                &bundle,
                &shadercache_dir,
                total_jobs,
                deferred_shader_workers,
                if deferred_shader_workers > 0 {
                    Some(&aot_gate)
                } else {
                    None
                },
                |done, total| {
                    if theme.supports_live_progress() {
                        if let Ok(_guard) = ui_lock.try_lock() {
                            let pct = ((done * 100) / total.max(1)).min(100) as u8;
                            if aot_printed.load(Ordering::Acquire) {
                                theme.print_step_progress(
                                    3,
                                    total_steps,
                                    &format!(
                                        "Precompiling shaders ({}/{})...",
                                        crate::ui::format_count(done),
                                        crate::ui::format_count(total),
                                    ),
                                    pct,
                                );
                            } else {
                                theme.print_step_progress(
                                    2,
                                    total_steps,
                                    &format!(
                                        "Compiling AOT & shaders ({}/{})...",
                                        crate::ui::format_count(done),
                                        crate::ui::format_count(total),
                                    ),
                                    pct,
                                );
                            }
                        }
                    }
                },
            );
            match compile_res {
                Ok(mut res) => {
                    res.elapsed_secs = t_sh.elapsed().as_secs_f64();
                    Ok(ShaderOutcome::Compiled(res))
                }
                Err(e) => Ok(ShaderOutcome::Warn(e, t_sh.elapsed().as_secs_f64())),
            }
        });

        let t_aot = Instant::now();
        let aot_out: Result<
            (
                CompiledSwitchPlugin,
                Option<CompiledSwitchPlugin>,
                Option<CompiledSwitchPlugin>,
            ),
            String,
        > = (|| {
            let main_out = compile_switch_aot_plugin(&AotCompileRequest {
                code_bytes,
                ex_bytes,
                vanilla_code_hash: code_hash,
                extended_code_range: in_place_extended_code_range,
                game_cfg: &game_cfg,
                plugin_path: &plugin_path,
                jobs: aot_jobs,
                sample_profile: opts.sample_profile,
                compress_tool,
            })?;
            let patched_out = if let Some(ref dp) = dual_patch_prepared {
                Some(compile_switch_aot_plugin(&AotCompileRequest {
                    code_bytes: &dp.code_bytes,
                    ex_bytes: &dp.exheader_bytes,
                    vanilla_code_hash: code_hash,
                    extended_code_range: dp.extended_code_range,
                    game_cfg: &game_cfg,
                    plugin_path: &slot_plugin_path,
                    jobs: aot_jobs,
                    sample_profile: opts.sample_profile,
                    compress_tool,
                })?)
            } else {
                None
            };
            let hdhud_out = if let Some(ref hp) = dual_hdhud_prepared {
                Some(compile_switch_aot_plugin(&AotCompileRequest {
                    code_bytes: &hp.code_bytes,
                    ex_bytes: &hp.exheader_bytes,
                    vanilla_code_hash: code_hash,
                    extended_code_range: hp.extended_code_range,
                    game_cfg: &game_cfg,
                    plugin_path: &hdhud_slot_plugin_path,
                    jobs: aot_jobs,
                    sample_profile: opts.sample_profile,
                    compress_tool,
                })?)
            } else {
                None
            };
            Ok((main_out, patched_out, hdhud_out))
        })();
        let aot_sec = t_aot.elapsed().as_secs_f64();
        // Release reserved cores to the shader worker pool immediately (even on error, so no
        // deferred worker can ever block waiting for `aot_gate`).
        aot_gate.release();

        // Wait for dump extraction + manifest (normally already finished well before AOT) so
        // Steps 1 & 2 print cleanly while shader workers finish Step 3.
        let io_status = {
            let (lock, cvar) = &io_done_pair;
            let mut guard = lock.lock().unwrap();
            while guard.is_none() {
                guard = cvar.wait(guard).unwrap();
            }
            guard.unwrap()
        };
        if let (Ok(io_sec), Ok((ref plugin_out, ref patched_out, ref _hdhud_out))) =
            (io_status, &aot_out)
        {
            let _ui = ui_lock.lock().unwrap();
            theme.print_step_done(
                1,
                total_steps,
                "Verified and extracted game dump",
                io_sec,
            );
            theme.print_detail(&if prepared.info.reused {
                format!("{} (reused)", prepared.info.version_name)
            } else {
                prepared.info.version_name.clone()
            });
            if let Some((ref ips_name, ref ips_stats, _)) = applied_ips {
                let mode_note = if dual_patch_prepared.is_some() {
                    format!(" -> game/{CODE_PATCH_SUBDIR}")
                } else {
                    String::new()
                };
                theme.print_detail(&format!(
                    "Applied {} code patch: {} ({} {}, {} bytes){mode_note}",
                    ips_stats.format,
                    ips_name,
                    ips_stats.records,
                    if ips_stats.records == 1 { "record" } else { "records" },
                    ips_stats.bytes_written,
                ));
                if let Some(src) = resolved_patch
                    .as_ref()
                    .and_then(|r| r.companion_romfs_source.as_deref())
                {
                    theme.print_detail(&format!("Paired companion RomFS overlay: {src}"));
                }
            } else {
                if cleared_stale_patch_slot {
                    theme.print_detail("Code patch slot cleared");
                }
                if !skipped_missing_romfs_patches.is_empty() {
                    theme.print_detail(&format!(
                        "Skipped HD HUD code patch without companion RomFS layout: {} (built vanilla)",
                        skipped_missing_romfs_patches.join(", "),
                    ));
                }
                if !skipped_code_patches.is_empty() {
                    let noun = if skipped_code_patches.len() == 1 {
                        "patch"
                    } else {
                        "patches"
                    };
                    theme.print_detail(&format!(
                        "Skipped incompatible code {noun}: {} (targets a different region/revision; built vanilla)",
                        skipped_code_patches.join(", "),
                    ));
                }
            }
            let step2_msg = if let Some(ref po) = patched_out {
                format!(
                    "Compiled {} ({} vanilla + {} patched functions)",
                    game_cfg.plugin_name,
                    crate::ui::format_count(plugin_out.output.total_functions),
                    crate::ui::format_count(po.output.total_functions),
                )
            } else {
                format!(
                    "Compiled {} ({} functions)",
                    game_cfg.plugin_name,
                    crate::ui::format_count(plugin_out.output.total_functions),
                )
            };
            theme.print_step_done(2, total_steps, &step2_msg, aot_sec);
            aot_printed.store(true, Ordering::Release);
        }

        let shader_res = io_handle.join().expect("dump/shader worker thread");
        (shader_res, aot_out)
    });

    let shader_outcome = match shader_res {
        Ok(v) => v,
        Err(e) => {
            if dual_patch_prepared.is_some() {
                remove_code_patch_slot(&slot_dir);
            }
            if dual_hdhud_prepared.is_some() {
                remove_code_patch_slot(&hdhud_slot_dir);
            }
            return Err(e);
        }
    };
    let (plugin_out, patched_plugin_out, hdhud_plugin_out) = match aot_res {
        Ok(v) => v,
        Err(e) => {
            if dual_patch_prepared.is_some() {
                remove_code_patch_slot(&slot_dir);
            }
            if dual_hdhud_prepared.is_some() {
                remove_code_patch_slot(&hdhud_slot_dir);
            }
            return Err(e);
        }
    };
    let _ = s1;

    // 3. Report multi-core Switch shader precompilation result.
    let mut shaders_compiled = 0usize;
    let mut shaders_reused = false;
    let mut shader_pack_bytes = 0u64;
    match shader_outcome {
        ShaderOutcome::Reused(res) => {
            shaders_compiled = res.compiled_count;
            shaders_reused = true;
            shader_pack_bytes = res.pack_bytes;
            theme.print_step_done(
                3,
                total_steps,
                &format!(
                    "Switch shaders ready ({} cached)",
                    crate::ui::format_count(res.compiled_count),
                ),
                res.elapsed_secs,
            );
        }
        ShaderOutcome::Compiled(res) => {
            shaders_compiled = res.compiled_count;
            shader_pack_bytes = res.pack_bytes;
            theme.print_step_done(
                3,
                total_steps,
                &format!(
                    "Precompiled {} Switch shaders",
                    crate::ui::format_count(res.compiled_count),
                ),
                res.elapsed_secs,
            );
        }
        ShaderOutcome::Warn(err, sec) => {
            theme.print_step_done(
                3,
                total_steps,
                "Skipped PC shader precompile (Switch will build)",
                sec,
            );
            theme.print_detail(&format!("note: {err}"));
        }
        ShaderOutcome::Disabled => {}
    }

    // Final step: dual-payload patch manifest/RomFS/config, resources.o2r, <nro_name>, config defaults, dirs.
    let s4 = Instant::now();
    theme.print_step_progress(total_steps, total_steps, "Writing Switch SD card files...", 92);
    for dir in [&config_dir, &logs_dir, &savedata_dir, &shadercache_dir] {
        fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    }

    let mut code_patch_slot_out: Option<PathBuf> = None;
    let mut code_patch_plugin_out_path: Option<PathBuf> = None;
    let mut code_patch_plugin_bytes = 0usize;
    let mut code_patch_functions = 0usize;
    let mut code_patch_name: Option<String> = None;
    let mut code_patch_variant: Option<String> = None;
    let mut code_patch_romfs_files = 0usize;
    let mut code_patch_texture_files = 0usize;
    let mut code_patch_companion_romfs: Option<String> = None;
    let mut code_patch_hdhud_slot_out: Option<PathBuf> = None;
    let mut code_patch_hdhud_plugin_out_path: Option<PathBuf> = None;
    let mut code_patch_hdhud_plugin_bytes = 0usize;
    let mut code_patch_hdhud_functions = 0usize;
    let mut code_patch_hdhud_romfs_files = 0usize;
    let mut code_patch_hdhud_texture_files = 0usize;
    if let (Some(ref resolved), Some(ref dp), Some(ref po)) =
        (&resolved_patch, &dual_patch_prepared, &patched_plugin_out)
    {
        let (romfs_cnt, tex_cnt) = finalize_code_patch_slot(
            &game_dir,
            &config_dir,
            &slot_dir,
            &game_cfg,
            resolved,
            dp,
            true,
        )?;
        code_patch_romfs_files = romfs_cnt;
        code_patch_texture_files = tex_cnt;
        code_patch_slot_out = Some(slot_dir.clone());
        code_patch_plugin_out_path = Some(slot_plugin_path.clone());
        code_patch_plugin_bytes = po.output.elf_stats.total_bytes;
        code_patch_functions = po.output.total_functions;
        code_patch_name = Some(resolved.name.clone());
        code_patch_variant = Some(resolved.variant.clone());
        code_patch_companion_romfs = resolved.companion_romfs_source.clone();
    }
    if let (Some(ref hd_resolved), Some(ref hp), Some(ref hpo)) =
        (&resolved_hd_hud, &dual_hdhud_prepared, &hdhud_plugin_out)
    {
        let (hd_romfs, hd_tex) = finalize_code_patch_slot(
            &game_dir,
            &config_dir,
            &hdhud_slot_dir,
            &game_cfg,
            hd_resolved,
            hp,
            false,
        )?;
        code_patch_hdhud_romfs_files = hd_romfs;
        code_patch_hdhud_texture_files = hd_tex;
        code_patch_hdhud_slot_out = Some(hdhud_slot_dir.clone());
        code_patch_hdhud_plugin_out_path = Some(hdhud_slot_plugin_path.clone());
        code_patch_hdhud_plugin_bytes = hpo.output.elf_stats.total_bytes;
        code_patch_hdhud_functions = hpo.output.total_functions;
    }

    let o2r_bytes = build_store_zip(&[
        ("shaders/", &[]),
        ("shaders/opengl/", &[]),
        (
            "shaders/opengl/default.shader.glsl",
            EMBEDDED_DEFAULT_SHADER_GLSL,
        ),
    ]);
    fs::write(sm3dl_dir.join("resources.o2r"), &o2r_bytes)
        .map_err(|e| format!("write resources.o2r: {e}"))?;

    let mut nro_copied = false;
    let mut icon_patched = false;
    let icon_path = game_dir.join("icon.jpg");
    if let Some(ref nro) = opts.nro_path {
        let dest = sm3dl_dir.join(&game_cfg.nro_name);
        if fs::canonicalize(nro).ok() != fs::canonicalize(&dest).ok() {
            // Splice the locally extracted 3DS game icon (game/icon.jpg) in a
            // single write pass (no redundant 21 MB copy+rewrite, no macOS xattrs,
            // and leaves the distributed source NRO untouched and dump-free).
            let mut wrote_patched = false;
            if icon_path.is_file() {
                if let (Ok(nro_bytes), Ok(icon_jpg)) = (fs::read(nro), fs::read(&icon_path)) {
                    match patch_nro_aset_icon(&nro_bytes, &icon_jpg) {
                        Ok(patched) => {
                            let mut writer = fs::File::create(&dest)
                                .map_err(|e| format!("create {}: {e}", dest.display()))?;
                            writer
                                .write_all(&patched)
                                .map_err(|e| format!("write {}: {e}", dest.display()))?;
                            writer
                                .sync_all()
                                .map_err(|e| format!("sync {}: {e}", dest.display()))?;
                            wrote_patched = true;
                            icon_patched = true;
                        }
                        Err(err) => {
                            eprintln!("warning: keeping default icon in {} ({err})", dest.display());
                        }
                    }
                }
            }
            if !wrote_patched {
                copy_file_contents(nro, &dest)
                    .map_err(|e| format!("copy {}: {e}", game_cfg.nro_name))?;
            }
        } else if icon_path.is_file() {
            match patch_nro_aset_icon_file(&dest, &icon_path) {
                Ok(patched) => icon_patched = patched,
                Err(err) => {
                    eprintln!("warning: keeping default icon in {} ({err})", dest.display());
                }
            }
        }
        nro_copied = true;
    } else if dest_nro.is_file() {
        // Re-running setup directly against a Switch SD card that already has
        // <sd_dir>/<nro_name>: keep it in place and embed the extracted 3DS icon.
        if icon_path.is_file() {
            match patch_nro_aset_icon_file(&dest_nro, &icon_path) {
                Ok(patched) => icon_patched = patched,
                Err(err) => {
                    eprintln!("warning: keeping default icon in {} ({err})", dest_nro.display());
                }
            }
        }
        nro_copied = true;
    }

    let version_str = opts
        .version_override
        .clone()
        .or(nro_version)
        .unwrap_or_else(|| "0.1.0".to_string());
    fs::write(sm3dl_dir.join("version.txt"), format!("{version_str}\n").as_bytes())
        .map_err(|e| format!("write version.txt: {e}"))?;

    let plugin_fmt = if plugin_out.compressed {
        "ET_DYN, seekable ZSTD-6"
    } else {
        "ET_DYN"
    };
    let mut build_info = format!(
        "version: {version_str}\n\
         game: {} ({})\n\
         game code: AOT Switch plugin ({})\n\
         functions: {}\n\
         plugin mode: 1 ({plugin_fmt}, {} bytes, {} imports)\n",
        game_cfg.display_name,
        game_cfg.slug,
        game_cfg.plugin_name,
        plugin_out.output.total_functions,
        plugin_out.output.elf_stats.total_bytes,
        plugin_out.output.elf_stats.import_count,
    );
    if let Some((ref ips_name, ref ips_stats, ref ips_sha)) = applied_ips {
        build_info.push_str(&format!(
            "code patch: {ips_name} ({}, {} records, {} bytes, sha256={ips_sha})\n",
            ips_stats.format, ips_stats.records, ips_stats.bytes_written,
        ));
    }
    if let (Some(ref name), Some(ref variant)) = (&code_patch_name, &code_patch_variant) {
        build_info.push_str(&format!(
            "code patch slot: game/{CODE_PATCH_SUBDIR} (name={name}, variant={variant}, romfs_files={code_patch_romfs_files}, functions={code_patch_functions}, bytes={code_patch_plugin_bytes})\n",
        ));
    }
    fs::write(logs_dir.join("build-info.txt"), build_info.as_bytes())
        .map_err(|e| format!("write logs/build-info.txt: {e}"))?;

    for (name, contents) in &game_cfg.default_config {
        let cfg_path = config_dir.join(name);
        if !cfg_path.exists() {
            fs::write(&cfg_path, contents.as_bytes())
                .map_err(|e| format!("write config/{name}: {e}"))?;
        }
    }
    theme.print_step_done(
        total_steps,
        total_steps,
        if icon_patched {
            "Prepared SD card files and 3DS icon"
        } else {
            "Prepared SD card files"
        },
        s4.elapsed().as_secs_f64(),
    );

    let elapsed = t0.elapsed().as_secs_f64();
    Ok(SwitchSetupSummary {
        display_name: game_cfg.display_name,
        sd_dir: game_cfg.sd_dir,
        nro_name: game_cfg.nro_name,
        sm3dl_dir,
        plugin_path,
        plugin_bytes: plugin_out.output.elf_stats.total_bytes,
        plugin_compressed: plugin_out.compressed,
        nro_copied,
        icon_patched,
        ips_patch_applied: applied_ips.map(|(name, stats, _)| (name, stats.records)),
        code_patch_slot_dir: code_patch_slot_out,
        code_patch_plugin_path: code_patch_plugin_out_path,
        code_patch_plugin_bytes,
        code_patch_plugin_compressed: patched_plugin_out.as_ref().is_some_and(|p| p.compressed),
        code_patch_functions,
        code_patch_name,
        code_patch_variant,
        code_patch_romfs_files,
        code_patch_texture_files,
        code_patch_companion_romfs,
        code_patch_hdhud_slot_dir: code_patch_hdhud_slot_out,
        code_patch_hdhud_plugin_path: code_patch_hdhud_plugin_out_path,
        code_patch_hdhud_plugin_bytes,
        code_patch_hdhud_functions,
        code_patch_hdhud_romfs_files,
        code_patch_hdhud_texture_files,
        skipped_code_patches,
        skipped_missing_romfs_patches,
        patch_only_fast_path: false,
        total_functions: plugin_out.output.total_functions,
        shaders_compiled,
        shaders_reused,
        shader_pack_bytes,
        elapsed_secs: elapsed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waits_for_enter_only_when_the_console_closes_with_the_tool() {
        // Explorer double-click or drag and drop: only this process on the console.
        assert!(wait_before_console_closes(1, false));
        assert!(wait_before_console_closes(1, true));
        // Started from cmd or PowerShell: the shell is attached too.
        assert!(!wait_before_console_closes(2, false));
        assert!(!wait_before_console_closes(3, true));
        // Unknown (not Windows, or no console): only a start without arguments waits.
        assert!(wait_before_console_closes(0, true));
        assert!(!wait_before_console_closes(0, false));
    }

    #[test]
    fn a_dump_found_next_to_the_program_sends_the_output_there() {
        let root = std::env::temp_dir().join(format!("sm3dl-setup-locate-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let cwd = root.join("home");
        let exe = root.join("tool");
        fs::create_dir_all(&cwd).unwrap();
        fs::create_dir_all(&exe).unwrap();

        assert_eq!(locate_dump(&cwd, Some(&exe)).unwrap(), None);

        // Only next to the program (Finder double-click: cwd is the home folder).
        fs::write(exe.join("game.cci"), b"x").unwrap();
        let (found, next_to_tool) = locate_dump(&cwd, Some(&exe)).unwrap().unwrap();
        assert_eq!(found, exe.join("game.cci"));
        assert!(next_to_tool);
        assert_eq!(default_out_sd_root(&cwd, Some(&exe), next_to_tool), exe.join("sd"));

        // The current folder wins, and the output stays there.
        fs::write(cwd.join("mine.3ds"), b"x").unwrap();
        let (found, next_to_tool) = locate_dump(&cwd, Some(&exe)).unwrap().unwrap();
        assert_eq!(found, cwd.join("mine.3ds"));
        assert!(!next_to_tool);

        // Started in the program's own folder: that is the current folder.
        assert_eq!(locate_dump(&exe, Some(&exe)).unwrap(), Some((exe.join("game.cci"), false)));

        // Two dumps in the current folder: name one.
        fs::write(cwd.join("other.cia"), b"x").unwrap();
        assert!(locate_dump(&cwd, Some(&exe)).is_err());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_program_opened_inside_an_archive_says_to_extract_it() {
        let temp = Path::new("Users").join("me").join("AppData").join("Local").join("Temp");
        for unpacked in [
            temp.join("Temp1_sm3dl-switch-1.0.0-windows-x64.zip"),
            temp.join("Temp2_SM3DL.ZIP").join("sm3dl-switch-windows-x64"),
            temp.join("7zO8A1B2C3D"),
            temp.join("Rar$EXa1234.5678"),
            Path::new("tmp").join(".fr-AbC123"),
        ] {
            assert!(inside_archive_temp_dir(&unpacked), "{}", unpacked.display());
            let message = no_dump_found_message(Some(&unpacked));
            assert!(message.contains("Extract the whole archive first"), "{message}");
            assert!(message.contains(&unpacked.display().to_string()), "{message}");
        }
        for extracted in [
            Path::new("Users").join("me").join("Downloads").join("sm3dl-switch-1.0.0-windows-x64"),
            temp.clone(),
            temp.join("Temp_sm3dl.zip"),
            temp.join("Templates_old.zip"),
            temp.join("7zip"),
            Path::new("home").join("me").join("7zO-notes"),
        ] {
            assert!(!inside_archive_temp_dir(&extracted), "{}", extracted.display());
            let message = no_dump_found_message(Some(&extracted));
            assert!(message.starts_with("no game dump supplied"), "{message}");
        }
        assert!(no_dump_found_message(None).starts_with("no game dump supplied"));
        assert_eq!(setup_tool_name("sm3dl"), "sm3dl-switch-setup");
        assert_eq!(setup_tool_name("demo"), "demo-switch-setup");
        assert_eq!(setup_tool_name(" "), "sm3dl-switch-setup");

        let custom_missing = no_dump_found_message_for_tool(None, "demo-switch-setup");
        assert!(custom_missing.contains("demo-switch-setup <path-to-your-dump.3ds>"), "{custom_missing}");
        assert!(!custom_missing.contains("sm3dl-switch-setup"), "{custom_missing}");

        let custom_zip = no_dump_found_message_for_tool(
            Some(&temp.join("Temp1_demo-switch-0.1.0-windows-x64.zip")),
            "demo-switch-setup",
        );
        assert!(custom_zip.contains("run demo-switch-setup there."), "{custom_zip}");
        assert!(!custom_zip.contains("sm3dl-switch-setup"), "{custom_zip}");
    }

    #[test]
    fn file_manager_starts_write_next_to_the_program() {
        let cwd = Path::new("cwd");
        let exe = Path::new("tool");
        assert_eq!(default_out_sd_root(cwd, Some(exe), true), exe.join("sd"));
        assert_eq!(default_out_sd_root(cwd, Some(exe), false), cwd.join("sd"));
        assert_eq!(default_out_sd_root(cwd, None, true), cwd.join("sd"));
    }

    /// Whatever title's manifest this build embeds (SM3DL or another port):
    /// its supported releases are well formed, so each can match a dump.
    #[cfg(has_embedded_game_config)]
    #[test]
    fn embedded_game_config_supported_versions_are_well_formed() {
        let cfg = resolve_game_config(None).expect("resolve embedded starboard-game.json");
        assert!(!cfg.supported_versions.is_empty(), "{}: no supported_versions", cfg.slug);
        let problems = cfg.supported_version_problems();
        assert!(problems.is_empty(), "{}: {problems:#?}", cfg.slug);
        assert_eq!(cfg.sd_dir, format!("switch/{}", cfg.slug));
        assert_eq!(cfg.nro_name, format!("{}.nro", cfg.slug));
        assert_eq!(cfg.plugin_name, format!("{}_title_aot.so", cfg.slug));
    }

    #[cfg(has_embedded_game_config)]
    #[test]
    fn embedded_sm3dl_game_config_matches_builtin_aot_tables() {
        use starboard_arm32_to_a64::abi::{
            sm3dl_default_excluded_literal_ranges, sm3dl_default_external_access,
        };
        let cfg = resolve_game_config(None).expect("resolve embedded starboard-game.json");
        if cfg.slug != "sm3dl" {
            // Another title's build: the built-in tables name SM3DL addresses only,
            // and none of its releases may pick them up.
            for version in &cfg.supported_versions {
                assert!(
                    starboard_arm32_to_a64::abi::builtin_title_tables_for_sha256(&version.code_sha256)
                        .is_none(),
                    "{}: {} matches a built-in SM3DL table",
                    cfg.slug,
                    version.name
                );
            }
            return;
        }
        assert_eq!(cfg.sd_dir, "switch/sm3dl");
        assert_eq!(cfg.nro_name, "sm3dl.nro");
        assert_eq!(cfg.plugin_name, "sm3dl_title_aot.so");
        assert!(!cfg.default_config.is_empty(), "sm3dl default_config must not be empty");
        assert!(cfg.default_config.iter().any(|(k, _)| k == "renderer"));
        assert!(cfg.default_config.iter().any(|(k, _)| k == "fps60"));
        // Each supported release's tables (its own, or the top-level ones) are the
        // built-in tables for its code: a release whose addresses differ must carry them.
        assert!(cfg
            .supported_versions
            .iter()
            .any(|v| v.code_sha256.eq_ignore_ascii_case(starboard_arm32_to_a64::abi::SM3DL_EU_V0_CODE_SHA256)));
        for version in &cfg.supported_versions {
            let (builtin_external, mut builtin_excluded) =
                starboard_arm32_to_a64::abi::builtin_title_tables_for_sha256(&version.code_sha256)
                    .unwrap_or_else(|| panic!("{} has no built-in SM3DL tables", version.name));
            let (external, mut excluded) = cfg.tables_for_code_sha256(&version.code_sha256);
            assert_eq!(external, builtin_external, "{}: external_access", version.name);
            excluded.sort_unstable();
            builtin_excluded.sort_unstable();
            assert_eq!(excluded, builtin_excluded, "{}: excluded_literal_ranges", version.name);
        }
        assert_eq!(cfg.external_access.len(), sm3dl_default_external_access().len());
        assert_eq!(
            cfg.excluded_literal_ranges,
            sm3dl_default_excluded_literal_ranges()
        );
    }

    fn make_synthetic_jpeg(len: usize, fill: u8) -> Vec<u8> {
        let mut v = vec![fill; len];
        v[0] = 0xFF;
        v[1] = 0xD8;
        v[2] = 0xFF;
        v[3] = 0xE0;
        v[len - 2] = 0xFF;
        v[len - 1] = 0xD9;
        v
    }

    fn make_synthetic_nro_with_aset(
        nro_size: usize,
        icon: &[u8],
        nacp_version: Option<&str>,
        romfs: &[u8],
    ) -> Vec<u8> {
        let mut nro = vec![0x5Au8; nro_size];
        nro[0x10..0x14].copy_from_slice(b"NRO0");
        nro[0x18..0x1C].copy_from_slice(&(nro_size as u32).to_le_bytes());

        let mut nacp = Vec::new();
        if let Some(ver) = nacp_version {
            nacp.resize(0x4000, 0);
            let vb = ver.as_bytes();
            nacp[0x3060..0x3060 + vb.len()].copy_from_slice(vb);
        }

        let icon_off: u64 = if !icon.is_empty() { NRO_ASET_HEADER_SIZE as u64 } else { 0 };
        let mut cursor: u64 = NRO_ASET_HEADER_SIZE as u64 + icon.len() as u64;
        let nacp_off: u64 = if !nacp.is_empty() {
            let off = cursor;
            cursor += nacp.len() as u64;
            off
        } else {
            0
        };
        let romfs_off: u64 = if !romfs.is_empty() {
            cursor
        } else {
            0
        };

        nro.extend_from_slice(b"ASET");
        nro.extend_from_slice(&0u32.to_le_bytes());
        nro.extend_from_slice(&icon_off.to_le_bytes());
        nro.extend_from_slice(&(icon.len() as u64).to_le_bytes());
        nro.extend_from_slice(&nacp_off.to_le_bytes());
        nro.extend_from_slice(&(nacp.len() as u64).to_le_bytes());
        nro.extend_from_slice(&romfs_off.to_le_bytes());
        nro.extend_from_slice(&(romfs.len() as u64).to_le_bytes());
        nro.extend_from_slice(icon);
        nro.extend_from_slice(&nacp);
        nro.extend_from_slice(romfs);
        nro
    }

    #[test]
    fn patch_nro_aset_icon_preserves_image_nacp_and_romfs() {
        let old_icon = make_synthetic_jpeg(256, 0x11);
        let new_icon = make_synthetic_jpeg(512, 0x77);
        let romfs = b"ROMFS_PAYLOAD_SAMPLE_12345678";
        let orig = make_synthetic_nro_with_aset(0x200, &old_icon, Some("0.1.0"), romfs);

        let patched = patch_nro_aset_icon(&orig, &new_icon).expect("patch ASET icon");
        assert_eq!(&patched[..0x200], &orig[..0x200], "NRO0 body must stay byte-identical");

        let aset = &patched[0x200..];
        assert_eq!(&aset[0..4], b"ASET");
        let ico_off = u64::from_le_bytes(aset[0x08..0x10].try_into().unwrap()) as usize;
        let ico_sz = u64::from_le_bytes(aset[0x10..0x18].try_into().unwrap()) as usize;
        let nacp_off = u64::from_le_bytes(aset[0x18..0x20].try_into().unwrap()) as usize;
        let nacp_sz = u64::from_le_bytes(aset[0x20..0x28].try_into().unwrap()) as usize;
        let rom_off = u64::from_le_bytes(aset[0x28..0x30].try_into().unwrap()) as usize;
        let rom_sz = u64::from_le_bytes(aset[0x30..0x38].try_into().unwrap()) as usize;

        assert_eq!(ico_off, NRO_ASET_HEADER_SIZE);
        assert_eq!(ico_sz, new_icon.len());
        assert_eq!(&aset[ico_off..ico_off + ico_sz], new_icon.as_slice());
        assert_eq!(nacp_off, ico_off + ico_sz);
        assert_eq!(nacp_sz, 0x4000);
        assert_eq!(&aset[nacp_off + 0x3060..nacp_off + 0x3065], b"0.1.0");
        assert_eq!(rom_off, nacp_off + nacp_sz);
        assert_eq!(rom_sz, romfs.len());
        assert_eq!(&aset[rom_off..rom_off + rom_sz], romfs);

        // Verify inspect_nro_file still parses version cleanly after patching on disk.
        let root = std::env::temp_dir().join(format!("sm3dl-aset-patch-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let nro_path = root.join("sm3dl.nro");
        let icon_path = root.join("icon.jpg");
        fs::write(&nro_path, &orig).unwrap();
        fs::write(&icon_path, &new_icon).unwrap();

        assert!(!patch_nro_aset_icon_file(&nro_path, &root.join("missing.jpg")).unwrap());
        assert!(patch_nro_aset_icon_file(&nro_path, &icon_path).unwrap());
        assert_eq!(inspect_nro_file(&nro_path).unwrap(), Some("0.1.0".to_string()));
        assert_eq!(fs::read(&nro_path).unwrap(), patched);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn patch_nro_aset_icon_rejects_invalid_inputs() {
        let valid_icon = make_synthetic_jpeg(256, 0x22);
        let valid_nro = make_synthetic_nro_with_aset(0x200, &valid_icon, Some("0.1.0"), &[]);

        // Non-JPEG, too small, too large.
        assert!(patch_nro_aset_icon(&valid_nro, &vec![0x00; 256]).is_err());
        assert!(patch_nro_aset_icon(&valid_nro, &make_synthetic_jpeg(64, 0x22)).is_err());
        assert!(patch_nro_aset_icon(&valid_nro, &make_synthetic_jpeg(MAX_ICON_JPEG_BYTES + 1, 0x22)).is_err());

        // Missing ASET header or bad NRO0 magic.
        assert!(patch_nro_aset_icon(&valid_nro[..0x200], &valid_icon).is_err());
        let mut bad_magic = valid_nro.clone();
        bad_magic[0x10] = b'X';
        assert!(patch_nro_aset_icon(&bad_magic, &valid_icon).is_err());
    }

    #[test]
    fn appledouble_metadata_files_are_ignored_during_dump_detection() {
        let root = std::env::temp_dir().join(format!("sm3dl-setup-appledouble-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        fs::write(root.join("game.3ds"), b"x").unwrap();
        fs::write(root.join("._game.3ds"), b"appledouble").unwrap();
        fs::write(root.join("._other.cia"), b"appledouble").unwrap();

        let found = find_single_dump_in_dir(&root).unwrap().unwrap();
        assert_eq!(found, root.join("game.3ds"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn extracted_dump_folder_is_auto_detected() {
        let root = std::env::temp_dir().join(format!("sm3dl-setup-extdir-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dump_dir = root.join("my_dump");
        fs::create_dir_all(dump_dir.join("exefs")).unwrap();
        fs::write(dump_dir.join("code.bin"), b"c").unwrap();
        fs::write(dump_dir.join("exheader.bin"), b"e").unwrap();
        fs::write(dump_dir.join("romfs.bin"), b"r").unwrap();
        fs::write(dump_dir.join("exefs").join("icon"), b"i").unwrap();

        // Unrelated `sd` folder is ignored even if it has files.
        fs::create_dir_all(root.join("sd")).unwrap();

        let found = find_single_dump_in_dir(&root).unwrap().unwrap();
        assert_eq!(found, dump_dir);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn multiple_dumps_next_to_program_surface_conflict_error() {
        let root = std::env::temp_dir().join(format!("sm3dl-setup-multi-exe-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let cwd = root.join("home");
        let exe = root.join("tool");
        fs::create_dir_all(&cwd).unwrap();
        fs::create_dir_all(&exe).unwrap();

        fs::write(exe.join("a.3ds"), b"a").unwrap();
        fs::write(exe.join("b.cia"), b"b").unwrap();

        let err = locate_dump(&cwd, Some(&exe)).unwrap_err();
        assert!(err.contains("found 2 dumps"), "{err}");
        assert!(err.contains("a.3ds") && err.contains("b.cia"), "{err}");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn unextracted_rom_archive_triggers_hint_but_release_zip_does_not() {
        let root = std::env::temp_dir().join(format!("sm3dl-setup-archhint-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        // A downloaded Starboard release zip in the same folder should not trigger a false hint.
        fs::write(root.join("sm3dl-switch-0.1.3-windows-x64.zip"), b"zip").unwrap();
        let msg = no_dump_found_message_for_tool_in_dirs(Some(&root), Some(&root), "sm3dl-switch-setup");
        assert!(!msg.contains("Found archive"), "{msg}");

        // A code patch zip should not trigger a false "extract ROM" hint, and should
        // instead explain how to add it to a dump or existing Switch SD install.
        let patch_zip = build_store_zip(&[("v110/3ds/code.bps", b"BPS1stub")]);
        fs::write(root.join("example_patch_v1.zip"), &patch_zip).unwrap();
        let msg = no_dump_found_message_for_tool_in_dirs(Some(&root), Some(&root), "sm3dl-switch-setup");
        assert!(!msg.contains("Found archive"), "{msg}");
        assert!(msg.contains("Found code patch 'example_patch_v1.zip'"), "{msg}");
        assert!(msg.contains("--out <path-to-your-switch-sd-card>"), "{msg}");
        fs::remove_file(root.join("example_patch_v1.zip")).unwrap();

        // A code patch .7z and companion RomFS layout .7z should likewise NOT trigger
        // a false "extract ROM" hint, and should surface the code patch .7z cleanly.
        let patch_7z = crate::sevenz_read::build_store_7z(&[("v110/3ds/code.bps", b"BPS1stub")]);
        let layout_7z =
            crate::sevenz_read::build_store_7z(&[("romfs/layout/hud.gar", b"LAYOUT_DATA")]);
        fs::write(root.join("example_patch_v1.7z"), &patch_7z).unwrap();
        fs::write(root.join("example_layout_v1.7z"), &layout_7z).unwrap();
        let msg = no_dump_found_message_for_tool_in_dirs(Some(&root), Some(&root), "sm3dl-switch-setup");
        assert!(!msg.contains("Found archive"), "{msg}");
        assert!(msg.contains("Found code patch 'example_patch_v1.7z'"), "{msg}");

        // A compressed Azahar Z3DS image should produce a decompress hint.
        fs::write(root.join("MyGame.z3ds"), b"Z3DS").unwrap();
        let msg = no_dump_found_message_for_tool_in_dirs(Some(&root), Some(&root), "sm3dl-switch-setup");
        assert!(msg.contains("Found compressed Z3DS image 'MyGame.z3ds'"), "{msg}");

        // An unextracted game archive should produce a clear hint.
        fs::write(root.join("MyGame.7z"), b"7z").unwrap();
        let msg = no_dump_found_message_for_tool_in_dirs(Some(&root), Some(&root), "sm3dl-switch-setup");
        assert!(msg.contains("Found archive 'MyGame.7z'"), "{msg}");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn resolve_existing_switch_install_target_accepts_sd_root_and_title_dir_only() {
        let root = std::env::temp_dir().join(format!("sm3dl-setup-exinst-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let cfg = starboard_arm32_to_a64::game_config::parse_game_config_str(
            r#"{ "slug": "demo", "display_name": "Demo" }"#,
            "demo",
        )
        .unwrap();

        let sd_root = root.join("sd");
        let title_dir = sd_root.join("switch").join("demo");
        let game_dir = title_dir.join("game");
        fs::create_dir_all(game_dir.join("exefs")).unwrap();
        fs::write(game_dir.join("code.bin"), b"c").unwrap();
        fs::write(game_dir.join("exheader.bin"), vec![0u8; 0x800]).unwrap();
        fs::write(game_dir.join("romfs.bin"), b"r").unwrap();
        fs::write(game_dir.join("exefs").join("icon"), b"i").unwrap();

        assert_eq!(
            resolve_existing_switch_install_target(&sd_root, &cfg),
            Some((sd_root.clone(), title_dir.clone()))
        );
        assert_eq!(
            resolve_existing_switch_install_target(&title_dir, &cfg),
            Some((title_dir.clone(), title_dir.clone()))
        );
        // An extracted dump folder itself must NOT be misclassified as an existing Switch install.
        assert_eq!(resolve_existing_switch_install_target(&game_dir, &cfg), None);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn resolve_extra_fragment_states_checks_explicit_kit_and_empty() {
        let root = std::env::temp_dir().join(format!(
            "sm3dl-setup-extra-states-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let kit_a = root.join("kit_a");
        let kit_b = root.join("kit_b");
        fs::create_dir_all(&kit_a).unwrap();
        fs::create_dir_all(&kit_b).unwrap();

        let cfg_a = kit_a.join("starboard-game.json");
        let sup_b = kit_b.join("supported.json");
        fs::write(&cfg_a, b"{}").unwrap();
        fs::write(&sup_b, b"{}").unwrap();

        let base_opts = |cfg: Option<PathBuf>, sup: Option<PathBuf>, explicit: Option<PathBuf>| {
            SwitchSetupOptions {
                dump_path: root.join("dump.cxi"),
                nro_path: None,
                out_sd_root: root.join("sd"),
                game_config_path: cfg,
                supported_path: sup,
                ips_patch_path: None,
                extra_patch_search_dirs: Vec::new(),
                dual_payload: true,
                allow_any: false,
                jobs: 1,
                sample_profile: false,
                version_override: None,
                shader_pack_tool: None,
                extra_fragment_states_path: explicit,
                skip_shaders: true,
                compress_plugin: false,
            }
        };

        // Absent in kit_a -> None.
        assert_eq!(
            resolve_extra_fragment_states_bytes(&base_opts(Some(cfg_a.clone()), None, None))
                .unwrap(),
            None
        );

        // Empty 0-byte file in kit_a -> None.
        let extra_a = kit_a.join(EXTRA_FRAGMENT_STATES_FILE);
        fs::write(&extra_a, b"").unwrap();
        assert_eq!(
            resolve_extra_fragment_states_bytes(&base_opts(Some(cfg_a.clone()), None, None))
                .unwrap(),
            None
        );

        // Non-empty sibling of game_config_path -> resolved.
        fs::write(&extra_a, b"080=1 0e0=5 explicit_depth=1\n").unwrap();
        assert_eq!(
            resolve_extra_fragment_states_bytes(&base_opts(Some(cfg_a.clone()), None, None))
                .unwrap(),
            Some(b"080=1 0e0=5 explicit_depth=1\n".to_vec())
        );

        // Sibling of supported_path resolves when game_config dir has none.
        let extra_b = kit_b.join(EXTRA_FRAGMENT_STATES_FILE);
        fs::write(&extra_b, b"080=3 0e0=5 explicit_depth=1\n").unwrap();
        fs::remove_file(&extra_a).unwrap();
        assert_eq!(
            resolve_extra_fragment_states_bytes(&base_opts(
                Some(cfg_a.clone()),
                Some(sup_b.clone()),
                None
            ))
            .unwrap(),
            Some(b"080=3 0e0=5 explicit_depth=1\n".to_vec())
        );

        // Explicit path wins over sibling and errors when missing.
        let explicit_ok = root.join("custom_states.txt");
        fs::write(&explicit_ok, b"custom\n").unwrap();
        assert_eq!(
            resolve_extra_fragment_states_bytes(&base_opts(
                Some(cfg_a.clone()),
                Some(sup_b.clone()),
                Some(explicit_ok)
            ))
            .unwrap(),
            Some(b"custom\n".to_vec())
        );
        assert!(resolve_extra_fragment_states_bytes(&base_opts(
            Some(cfg_a),
            None,
            Some(root.join("no_such_file.txt"))
        ))
        .is_err());

        let _ = fs::remove_dir_all(&root);
    }
}
