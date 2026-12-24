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
use starboard_arm32_to_a64::shard::{compile_program_to_switch_plugin, CompileOptions};
use starboard_ctr_discover::{
    discover_program_with_options, parse_exheader_segments, DiscoverOptions,
};

use crate::ctr_extract::{
    load_supported_versions, prepare_dump_for_setup, program_id_from_exheader, SupportedVersion,
};
use crate::ips::{
    apply_ips_patch, find_code_ips_patch, find_companion_exheader, patch_exheader_for_code_patch,
    resolve_code_patch_in_dir,
    IpsPatchStats,
};
use crate::manifest::build_process_manifest;
use crate::shader_pack::{
    build_precompile_stamp, compile_shader_bundle_coordinated, existing_pack_entry_count,
    extract_shader_jobs, query_tool_info, ShaderPackResult, WorkerReleaseGate,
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

pub struct SwitchSetupOptions {
    pub dump_path: PathBuf,
    pub nro_path: Option<PathBuf>,
    pub out_sd_root: PathBuf,
    pub game_config_path: Option<PathBuf>,
    pub supported_path: Option<PathBuf>,
    pub ips_patch_path: Option<PathBuf>,
    pub allow_any: bool,
    pub jobs: usize,
    pub sample_profile: bool,
    pub version_override: Option<String>,
    pub shader_pack_tool: Option<PathBuf>,
    pub skip_shaders: bool,
}

pub struct SwitchSetupSummary {
    pub display_name: String,
    pub sd_dir: String,
    pub nro_name: String,
    pub sm3dl_dir: PathBuf,
    pub plugin_path: PathBuf,
    pub plugin_bytes: usize,
    pub nro_copied: bool,
    pub icon_patched: bool,
    pub ips_patch_applied: Option<(String, usize)>,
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
            archives.push(fname_str.into_owned());
        }
    }
    archives.sort();
    archives.into_iter().next()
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
    let archive_hint = cwd
        .and_then(find_unextracted_archive_in_dir)
        .or_else(|| exe_dir.and_then(find_unextracted_archive_in_dir))
        .map(|name| {
            format!(
                "\nFound archive '{name}': extract your decrypted .3ds / .cci / .cia / .cxi dump from it first."
            )
        })
        .unwrap_or_default();
    format!(
        "no game dump supplied or found in the current folder.\n\
         Pass your decrypted .3ds / .cci / .cia / .cxi file (or extracted dump folder):\n\
         \x20 {tool} <path-to-your-dump.3ds>{archive_hint}"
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

pub fn run_switch_setup(opts: &SwitchSetupOptions) -> Result<SwitchSetupSummary, String> {
    let t0 = Instant::now();
    let theme = Theme::for_stdout();
    let game_cfg = resolve_game_config(opts.game_config_path.as_deref())?;

    let mut sm3dl_dir = opts.out_sd_root.clone();
    for seg in game_cfg.sd_dir.split('/') {
        sm3dl_dir.push(seg);
    }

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

    // Optional Luma3DS-compatible BPS1 / IPS / IPS32 code patch (explicit --ips or
    // auto-discovered <TITLE_ID>.bps/.ips, luma/titles/<TITLE_ID>/code.bps/.ips,
    // or code.bps/.ips) plus optional companion exheader.bin segment merge.
    let resolved_ips_path = match opts.ips_patch_path {
        Some(ref explicit) => {
            if explicit.is_dir() {
                Some(resolve_code_patch_in_dir(explicit, &code_bytes_buf)?)
            } else if explicit.is_file() {
                Some(explicit.clone())
            } else {
                return Err(format!("code patch not found: {}", explicit.display()));
            }
        }
        None => find_code_ips_patch(&opts.dump_path, program_id_from_exheader(&ex_bytes_buf)),
    };
    let mut extended_code_range: Option<(u32, u32)> = None;
    let applied_ips: Option<(String, IpsPatchStats, String)> = if let Some(ref ips_path) = resolved_ips_path {
        let orig_code_snapshot = code_bytes_buf.clone();
        let ips_bytes = fs::read(ips_path)
            .map_err(|e| format!("read code patch {}: {e}", ips_path.display()))?;
        let stats = apply_ips_patch(&mut code_bytes_buf, &ips_bytes)
            .map_err(|e| format!("apply code patch {}: {e}", ips_path.display()))?;
        let companion_ex_bytes = find_companion_exheader(
            ips_path,
            &opts.dump_path,
            program_id_from_exheader(&ex_bytes_buf),
        )
        .map(|p| {
            fs::read(&p).map_err(|e| format!("read companion exheader {}: {e}", p.display()))
        })
        .transpose()?;
        let ex_outcome = patch_exheader_for_code_patch(
            &mut ex_bytes_buf,
            companion_ex_bytes.as_deref(),
            &orig_code_snapshot,
            &code_bytes_buf,
        )?;
        extended_code_range = ex_outcome.extended_code_range;
        fs::write(&code_path, &code_bytes_buf)
            .map_err(|e| format!("write patched code.bin: {e}"))?;
        if ex_outcome.exheader_modified {
            fs::write(&exheader_path, &ex_bytes_buf)
                .map_err(|e| format!("write patched exheader.bin: {e}"))?;
        }
        let label = ips_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| ips_path.display().to_string());
        let ips_sha = starboard_arm32::sha256::sha256_hex(&ips_bytes);
        Some((label, stats, ips_sha))
    } else {
        None
    };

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
            let expected_stamp = build_precompile_stamp(
                &uam_id,
                fast_shaders,
                romfs_size,
                code_size,
                recipe_ver,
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
            let bundle = match extract_shader_jobs(tool, &romfs_path, &code_path, fast_shaders) {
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
        let aot_out = (|| {
            let segs = parse_exheader_segments(ex_bytes)?;
            let mut disc_opts = DiscoverOptions::for_aot();
            disc_opts.extended_code_range = extended_code_range;
            let (disc, _) = discover_program_with_options(code_bytes, ex_bytes, "ctr", disc_opts)?;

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
            let ir_funcs = build_ir_from_program(&disc, code_bytes, None, &excluded_empty);

            let mut compile_opts = CompileOptions::default();
            compile_opts.code_base = segs.text.address;
            compile_opts.jobs = aot_jobs;
            compile_opts.emit.sample_profile = opts.sample_profile;
            // The matched release's own tables when its addresses differ (another region).
            let (external, excluded) = game_cfg.tables_for_code_sha256(code_hash);
            compile_opts.external_access = external;
            compile_opts.excluded_literal_ranges = excluded;

            let literal_bytes: &[u8] = if segs.text.size > 0 && segs.text.size <= code_bytes.len() {
                &code_bytes[..segs.text.size]
            } else {
                &[]
            };
            compile_program_to_switch_plugin(
                &ir_funcs,
                &ext_entries,
                literal_bytes,
                &plugin_path,
                &compile_opts,
            )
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
        if let (Ok(io_sec), Ok(ref plugin_out)) = (io_status, &aot_out) {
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
                theme.print_detail(&format!(
                    "Applied {} code patch: {} ({} {}, {} bytes)",
                    ips_stats.format,
                    ips_name,
                    ips_stats.records,
                    if ips_stats.records == 1 { "record" } else { "records" },
                    ips_stats.bytes_written,
                ));
            }
            theme.print_step_done(
                2,
                total_steps,
                &format!(
                    "Compiled {} ({} functions)",
                    game_cfg.plugin_name,
                    crate::ui::format_count(plugin_out.total_functions),
                ),
                aot_sec,
            );
            aot_printed.store(true, Ordering::Release);
        }

        let shader_res = io_handle.join().expect("dump/shader worker thread");
        (shader_res, aot_out)
    });

    let shader_outcome = shader_res?;
    let plugin_out = aot_res?;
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

    // Final step: resources.o2r, <nro_name>, config defaults, dirs.
    let s4 = Instant::now();
    theme.print_step_progress(total_steps, total_steps, "Writing Switch SD card files...", 92);
    for dir in [&config_dir, &logs_dir, &savedata_dir, &shadercache_dir] {
        fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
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

    let mut build_info = format!(
        "version: {version_str}\n\
         game: {} ({})\n\
         game code: AOT Switch plugin ({})\n\
         functions: {}\n\
         plugin mode: 1 (ET_DYN, {} bytes, {} imports)\n",
        game_cfg.display_name,
        game_cfg.slug,
        game_cfg.plugin_name,
        plugin_out.total_functions,
        plugin_out.elf_stats.total_bytes,
        plugin_out.elf_stats.import_count,
    );
    if let Some((ref ips_name, ref ips_stats, ref ips_sha)) = applied_ips {
        build_info.push_str(&format!(
            "code patch: {ips_name} ({}, {} records, {} bytes, sha256={ips_sha})\n",
            ips_stats.format, ips_stats.records, ips_stats.bytes_written,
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
        plugin_bytes: plugin_out.elf_stats.total_bytes,
        nro_copied,
        icon_patched,
        ips_patch_applied: applied_ips.map(|(name, stats, _)| (name, stats.records)),
        total_functions: plugin_out.total_functions,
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
        assert_eq!(cfg.default_config.len(), 10);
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
            let off = cursor;
            off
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

        assert_eq!(patch_nro_aset_icon_file(&nro_path, &root.join("missing.jpg")).unwrap(), false);
        assert_eq!(patch_nro_aset_icon_file(&nro_path, &icon_path).unwrap(), true);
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

        // An unextracted game archive should produce a clear hint.
        fs::write(root.join("MyGame.7z"), b"7z").unwrap();
        let msg = no_dump_found_message_for_tool_in_dirs(Some(&root), Some(&root), "sm3dl-switch-setup");
        assert!(msg.contains("Found archive 'MyGame.7z'"), "{msg}");

        let _ = fs::remove_dir_all(&root);
    }
}
