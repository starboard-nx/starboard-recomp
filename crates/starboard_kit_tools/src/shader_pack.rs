//! Cross-platform multi-core PC shader precompilation (`DKP1` pack writer + UAM worker pool).
//!
//! Coordinates the companion `starboard-shader-pack[.exe]` host CLI (built from
//! `starboard-ctr/tools/sm3dl/shader_pack_cli`) so PC setup can precompile a
//! Switch `shadercache/deko3d-fast.pack` and `precompile-fast.stamp` across all
//! host CPU cores in ~3 seconds instead of waiting several minutes on the console.
//!
//! Works with zero external Rust crates (uses `std::process::Command` and
//! `std::thread::scope`) and matches `starboard-ctr`'s `DKP1` binary format,
//! `DkshPerWarpScratchBytes` validation, and `BuildShaderPrecompileStamp`
//! byte-for-byte.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

pub const SPJB_MAGIC: u32 = 0x424A_5053; // "SPJB"
pub const SPJB_VERSION: u32 = 1;
pub const DKP1_MAGIC: u32 = 0x3150_4B44; // "DKP1"
pub const DKP1_VERSION: u32 = 1;
pub const DKSH_MAGIC: u32 = 0x4853_4B44; // "DKSH"
pub const PER_WARP_SCRATCH_LIMIT: u32 = 16 * 1024;
pub const EXTRA_FRAGMENT_STATES_FILE: &str = "extra_fragment_states.txt";
pub const DEFAULT_ZSTD_ELF_LEVEL: u32 = 6;
pub const DEFAULT_ZSTD_ELF_FRAME_BYTES: u32 = 2 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderPackToolInfo {
    pub uam_identity: String,
    pub recipe_version: u32,
    pub zstd_elf: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompressedElfResult {
    pub original_bytes: u64,
    pub compressed_bytes: u64,
    pub frames: u32,
    pub already_compressed: bool,
}

#[derive(Debug, Clone)]
pub struct ShaderJob {
    pub stage: u8, // 0 = Vertex, 1 = Fragment
    pub key: u64,
    pub glsl: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct ShaderJobBundle {
    pub recipe_version: u32,
    pub fast_math: bool,
    pub uam_identity: String,
    pub romfs_size: u64,
    pub code_size: u64,
    pub extra_states_fingerprint: u64,
    pub jobs: Vec<ShaderJob>,
}

#[derive(Debug, Clone)]
pub struct CompiledShaderEntry {
    pub stage: u8,
    pub key: u64,
    pub dksh: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct ShaderPackResult {
    pub pack_path: PathBuf,
    pub stamp_path: PathBuf,
    pub total_jobs: usize,
    pub compiled_count: usize,
    pub failed_count: usize,
    pub pack_bytes: u64,
    pub reused: bool,
    pub elapsed_secs: f64,
}

/// Auto-discover `starboard-shader-pack[.exe]` next to the setup executable,
/// in `<exe_dir>/tools/`, in `cwd`, or in `<cwd>/tools/`.
pub fn find_shader_pack_tool(exe_dir: Option<&Path>, cwd: &Path) -> Option<PathBuf> {
    let bin_name = if cfg!(windows) {
        "starboard-shader-pack.exe"
    } else {
        "starboard-shader-pack"
    };
    let mut candidates = Vec::with_capacity(4);
    if let Some(d) = exe_dir {
        candidates.push(d.join(bin_name));
        candidates.push(d.join("tools").join(bin_name));
    }
    candidates.push(cwd.join(bin_name));
    candidates.push(cwd.join("tools").join(bin_name));
    candidates.into_iter().find(|p| p.is_file())
}

/// Auto-discover an optional non-empty `extra_fragment_states.txt` next to the
/// setup executable, in `<exe_dir>/tools/`, in `<exe_dir>/kit/`, in `cwd`,
/// in `<cwd>/tools/`, or in `<cwd>/kit/`.
pub fn find_extra_fragment_states(exe_dir: Option<&Path>, cwd: &Path) -> Option<PathBuf> {
    let mut candidates = Vec::with_capacity(6);
    if let Some(d) = exe_dir {
        candidates.push(d.join(EXTRA_FRAGMENT_STATES_FILE));
        candidates.push(d.join("tools").join(EXTRA_FRAGMENT_STATES_FILE));
        candidates.push(d.join("kit").join(EXTRA_FRAGMENT_STATES_FILE));
    }
    candidates.push(cwd.join(EXTRA_FRAGMENT_STATES_FILE));
    candidates.push(cwd.join("tools").join(EXTRA_FRAGMENT_STATES_FILE));
    candidates.push(cwd.join("kit").join(EXTRA_FRAGMENT_STATES_FILE));
    candidates
        .into_iter()
        .find(|p| fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() > 0))
}

/// Exact Rust mirror of `Sm3dlNativeGame::ComputeExtraFragmentStatesFingerprintFromBytes`.
///
/// Computes 64-bit FNV-1a over `content` followed by the 8 little-endian bytes of
/// `content.len() as u64`. Returns `0` for empty input so absent or empty
/// `extra_fragment_states.txt` files omit the optional `extra=` stamp field, and
/// maps a colliding `0` digest to `1`.
pub fn compute_extra_fragment_states_fingerprint_from_bytes(content: &[u8]) -> u64 {
    if content.is_empty() {
        return 0;
    }
    const FNV_OFFSET_BASIS: u64 = 14_695_981_039_346_656_037;
    const FNV_PRIME: u64 = 1_099_511_628_211;
    let mut hash = FNV_OFFSET_BASIS;
    for &ch in content {
        hash ^= u64::from(ch);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    let size = content.len() as u64;
    for byte in size.to_le_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    if hash == 0 {
        1
    } else {
        hash
    }
}

/// Exact Rust mirror of `Sm3dlNativeGame::ComputeExtraFragmentStatesFingerprint`.
///
/// Returns `0` when `path` is empty, unreadable, or refers to a 0-byte file.
pub fn compute_extra_fragment_states_fingerprint(path: &Path) -> u64 {
    if path.as_os_str().is_empty() {
        return 0;
    }
    match fs::read(path) {
        Ok(bytes) => compute_extra_fragment_states_fingerprint_from_bytes(&bytes),
        Err(_) => 0,
    }
}

/// Exact Rust mirror of `Sm3dlNativeGame::BuildShaderPrecompileStamp`.
///
/// Omits the optional ` extra=<16-hex>` suffix when `extra_states_fingerprint == 0`
/// so builds without `extra_fragment_states.txt` produce byte-identical stamps.
pub fn build_precompile_stamp(
    uam_identity: &str,
    fast_math: bool,
    romfs_size: u64,
    code_size: u64,
    recipe_version: u32,
    extra_states_fingerprint: u64,
) -> String {
    let uam = if uam_identity.is_empty() {
        "none"
    } else {
        uam_identity
    };
    let fast = if fast_math { 1 } else { 0 };
    if extra_states_fingerprint != 0 {
        format!(
            "recipe={recipe_version} uam={uam} fast={fast} romfs={romfs_size} code={code_size} extra={extra_states_fingerprint:016x}\n"
        )
    } else {
        format!(
            "recipe={recipe_version} uam={uam} fast={fast} romfs={romfs_size} code={code_size}\n"
        )
    }
}

/// Returns the pack and stamp filenames inside `shadercache/` for `fast_math`.
pub fn pack_and_stamp_paths(shadercache_dir: &Path, fast_math: bool) -> (PathBuf, PathBuf) {
    if fast_math {
        (
            shadercache_dir.join("deko3d-fast.pack"),
            shadercache_dir.join("precompile-fast.stamp"),
        )
    } else {
        (
            shadercache_dir.join("deko3d.pack"),
            shadercache_dir.join("precompile-exact.stamp"),
        )
    }
}

/// Exact Rust mirror of `Fast::Deko3d::DkshPerWarpScratchBytes`.
pub fn dksh_per_warp_scratch_bytes(dksh: &[u8]) -> Option<u32> {
    const HEADER_BYTES: usize = 24;
    const PROGRAM_HEADER_MIN_BYTES: usize = 24;
    const MAX_PROGRAMS: u64 = 16;
    if dksh.len() < HEADER_BYTES {
        return None;
    }
    let magic = u32::from_le_bytes(dksh[0..4].try_into().ok()?);
    let header_sz = u32::from_le_bytes(dksh[4..8].try_into().ok()?) as u64;
    let control_sz = u32::from_le_bytes(dksh[8..12].try_into().ok()?) as u64;
    let code_sz = u32::from_le_bytes(dksh[12..16].try_into().ok()?) as u64;
    let programs_off = u32::from_le_bytes(dksh[16..20].try_into().ok()?) as u64;
    let num_programs = u32::from_le_bytes(dksh[20..24].try_into().ok()?) as u64;

    if magic != DKSH_MAGIC
        || header_sz < HEADER_BYTES as u64
        || header_sz > control_sz
        || code_sz == 0
        || control_sz.checked_add(code_sz)? > dksh.len() as u64
        || num_programs == 0
        || num_programs > MAX_PROGRAMS
        || programs_off < header_sz
        || programs_off.checked_add(PROGRAM_HEADER_MIN_BYTES as u64)? > control_sz
    {
        return None;
    }
    let off = usize::try_from(programs_off).ok()?;
    let scratch = u32::from_le_bytes(dksh[off + 20..off + 24].try_into().ok()?);
    Some(scratch)
}

/// Parses an `SPJB` v1 binary stream emitted by `starboard-shader-pack --extract`.
pub fn parse_job_bundle(bytes: &[u8]) -> Result<ShaderJobBundle, String> {
    let mut pos = 0usize;
    let read_u8 = |pos: &mut usize| -> Result<u8, String> {
        if *pos + 1 > bytes.len() {
            return Err("truncated SPJB header".into());
        }
        let v = bytes[*pos];
        *pos += 1;
        Ok(v)
    };
    let read_u32 = |pos: &mut usize| -> Result<u32, String> {
        if *pos + 4 > bytes.len() {
            return Err("truncated SPJB u32".into());
        }
        let v = u32::from_le_bytes(bytes[*pos..*pos + 4].try_into().unwrap());
        *pos += 4;
        Ok(v)
    };
    let read_u64 = |pos: &mut usize| -> Result<u64, String> {
        if *pos + 8 > bytes.len() {
            return Err("truncated SPJB u64".into());
        }
        let v = u64::from_le_bytes(bytes[*pos..*pos + 8].try_into().unwrap());
        *pos += 8;
        Ok(v)
    };

    let magic = read_u32(&mut pos)?;
    if magic != SPJB_MAGIC {
        return Err(format!("invalid SPJB magic 0x{magic:08x}"));
    }
    let version = read_u32(&mut pos)?;
    if version != SPJB_VERSION {
        return Err(format!("unsupported SPJB version {version}"));
    }
    let recipe_version = read_u32(&mut pos)?;
    let fast_math = read_u8(&mut pos)? != 0;
    let uam_len = read_u8(&mut pos)? as usize;
    if pos + uam_len > bytes.len() {
        return Err("truncated SPJB uam identity".into());
    }
    let uam_identity = String::from_utf8(bytes[pos..pos + uam_len].to_vec())
        .map_err(|_| "non-UTF8 uam identity in SPJB".to_string())?;
    pos += uam_len;

    let romfs_size = read_u64(&mut pos)?;
    let code_size = read_u64(&mut pos)?;
    let job_count = read_u32(&mut pos)? as usize;
    let mut jobs = Vec::with_capacity(job_count.min(65_536));
    for _ in 0..job_count {
        let stage = read_u8(&mut pos)?;
        if stage > 1 {
            return Err(format!("invalid shader stage {stage} in SPJB"));
        }
        let key = read_u64(&mut pos)?;
        let glsl_len = read_u32(&mut pos)? as usize;
        if pos + glsl_len > bytes.len() {
            return Err("truncated SPJB shader GLSL body".into());
        }
        let glsl = bytes[pos..pos + glsl_len].to_vec();
        pos += glsl_len;
        jobs.push(ShaderJob { stage, key, glsl });
    }

    Ok(ShaderJobBundle {
        recipe_version,
        fast_math,
        uam_identity,
        romfs_size,
        code_size,
        extra_states_fingerprint: 0,
        jobs,
    })
}

/// Checks if an existing `deko3d[-fast].pack` + stamp already matches `expected_stamp`
/// and starts with a valid `DKP1` header.
pub fn existing_pack_entry_count(
    shadercache_dir: &Path,
    fast_math: bool,
    expected_stamp: &str,
) -> Option<(PathBuf, PathBuf, usize, u64)> {
    let (pack_path, stamp_path) = pack_and_stamp_paths(shadercache_dir, fast_math);
    let stamp = fs::read_to_string(&stamp_path).ok()?;
    if stamp != expected_stamp {
        return None;
    }
    let meta = fs::metadata(&pack_path).ok()?;
    if !meta.is_file() || meta.len() < 16 {
        return None;
    }
    let mut f = File::open(&pack_path).ok()?;
    let mut hdr = [0u8; 16];
    f.read_exact(&mut hdr).ok()?;
    let magic = u32::from_le_bytes(hdr[0..4].try_into().ok()?);
    let ver = u32::from_le_bytes(hdr[4..8].try_into().ok()?);
    let count = u32::from_le_bytes(hdr[8..12].try_into().ok()?) as usize;
    if magic != DKP1_MAGIC || ver != DKP1_VERSION || count == 0 {
        return None;
    }
    Some((pack_path, stamp_path, count, meta.len()))
}

/// Queries `starboard-shader-pack --info` for compiler identity, recipe version,
/// and optional seekable ZSTD ELF compression support (`zstd_elf=1`).
pub fn query_tool_info_detailed(tool_path: &Path) -> Result<ShaderPackToolInfo, String> {
    let output = Command::new(tool_path)
        .arg("--info")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .map_err(|e| format!("run {} --info: {e}", tool_path.display()))?;
    if !output.status.success() {
        return Err(format!("{} --info exited with {}", tool_path.display(), output.status));
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut uam_id = None;
    let mut recipe = None;
    let mut zstd_elf = false;
    for line in text.lines() {
        if let Some(v) = line.strip_prefix("uam_identity=") {
            uam_id = Some(v.trim().to_string());
        } else if let Some(v) = line.strip_prefix("recipe_version=") {
            recipe = v.trim().parse::<u32>().ok();
        } else if let Some(v) = line.strip_prefix("zstd_elf=") {
            zstd_elf = v.trim() == "1";
        }
    }
    match (uam_id, recipe) {
        (Some(uam_identity), Some(recipe_version)) if !uam_identity.is_empty() => {
            Ok(ShaderPackToolInfo {
                uam_identity,
                recipe_version,
                zstd_elf,
            })
        }
        _ => Err("invalid output from starboard-shader-pack --info".into()),
    }
}

/// Queries `starboard-shader-pack --info` to obtain `(uam_identity, recipe_version)`
/// cheaply before running extraction so existing up-to-date packs are reused in < 5 ms.
pub fn query_tool_info(tool_path: &Path) -> Result<(String, u32), String> {
    query_tool_info_detailed(tool_path).map(|info| (info.uam_identity, info.recipe_version))
}

/// Returns `true` iff `tool_path --info` advertises `zstd_elf=1`.
pub fn tool_supports_zstd_elf(tool_path: &Path) -> bool {
    query_tool_info_detailed(tool_path).is_ok_and(|info| info.zstd_elf)
}

/// Compresses an AArch64 Switch `.so` plugin in place into RFC 8878 seekable ZSTD
/// via `starboard-shader-pack --compress-elf`.
///
/// Returns `Ok(None)` when the tool is absent, when a legacy binary does not recognize
/// `--compress-elf`, or when the ELF is skipped (`SkippedTooSmall` / `SkippedLowGain`),
/// leaving the uncompressed `.so` intact.
pub fn compress_elf_plugin_seekable(
    tool_path: &Path,
    plugin_path: &Path,
    level: u32,
    frame_bytes: u32,
    jobs: usize,
) -> Result<Option<CompressedElfResult>, String> {
    let out = match Command::new(tool_path)
        .args(["--compress-elf", "--in"])
        .arg(plugin_path)
        .args([
            "--level",
            &level.to_string(),
            "--frame-bytes",
            &frame_bytes.to_string(),
            "--jobs",
            &jobs.max(1).to_string(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
    {
        Ok(out) => out,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("spawn {} --compress-elf: {e}", tool_path.display())),
    };
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let lower = err.to_ascii_lowercase();
        if lower.contains("unknown") || lower.contains("usage:") {
            return Ok(None);
        }
        return Err(format!("compress-elf failed ({}): {}", out.status, err.trim()));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let (mut status, mut orig, mut comp, mut frames) = (None::<u32>, 0u64, 0u64, 0u32);
    for tok in text.split_whitespace() {
        if let Some(v) = tok.strip_prefix("status=") {
            status = v.parse().ok();
        } else if let Some(v) = tok.strip_prefix("orig=") {
            orig = v.parse().unwrap_or(0);
        } else if let Some(v) = tok.strip_prefix("comp=") {
            comp = v.parse().unwrap_or(0);
        } else if let Some(v) = tok.strip_prefix("frames=") {
            frames = v.parse().unwrap_or(0);
        }
    }
    match status {
        Some(0) if comp > 0 => Ok(Some(CompressedElfResult {
            original_bytes: orig,
            compressed_bytes: comp,
            frames,
            already_compressed: false,
        })),
        Some(1) if comp > 0 => Ok(Some(CompressedElfResult {
            original_bytes: orig,
            compressed_bytes: comp,
            frames,
            already_compressed: true,
        })),
        Some(2) | Some(5) => Ok(None),
        _ => Err(format!("unexpected --compress-elf output: {}", text.trim())),
    }
}

fn run_extract_command(
    tool_path: &Path,
    romfs_path: &Path,
    code_path: &Path,
    fast_math: bool,
    extra_fragment_states: Option<&Path>,
) -> Result<std::process::Output, String> {
    let mut cmd = Command::new(tool_path);
    cmd.arg("--extract")
        .arg("--romfs")
        .arg(romfs_path)
        .arg("--code")
        .arg(code_path)
        .arg("--fast")
        .arg(if fast_math { "1" } else { "0" });
    if let Some(extra_path) = extra_fragment_states {
        cmd.arg("--extra-fragment-states").arg(extra_path);
    }
    cmd.arg("--out")
        .arg("-")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("spawn {} --extract: {e}", tool_path.display()))
}

fn stderr_rejects_extra_fragment_states_flag(stderr: &str) -> bool {
    let lower = stderr.to_ascii_lowercase();
    lower.contains("--extra-fragment-states")
        && (lower.contains("unknown argument")
            || lower.contains("unknown option")
            || lower.contains("unrecognized"))
}

/// Runs `starboard-shader-pack --extract` and parses its binary `SPJB` output.
pub fn extract_shader_jobs(
    tool_path: &Path,
    romfs_path: &Path,
    code_path: &Path,
    fast_math: bool,
) -> Result<ShaderJobBundle, String> {
    extract_shader_jobs_with_extra(tool_path, romfs_path, code_path, fast_math, None)
}

/// Runs `starboard-shader-pack --extract` with an optional `extra_fragment_states.txt`
/// file and parses its binary `SPJB` output.
///
/// When `extra_fragment_states` is absent or empty, omits `--extra-fragment-states`
/// and produces `extra_states_fingerprint == 0`. If a legacy `starboard-shader-pack`
/// binary rejects `--extra-fragment-states`, falls back cleanly without it and leaves
/// `extra_states_fingerprint == 0` so the console stamp stays accurate.
pub fn extract_shader_jobs_with_extra(
    tool_path: &Path,
    romfs_path: &Path,
    code_path: &Path,
    fast_math: bool,
    extra_fragment_states: Option<&Path>,
) -> Result<ShaderJobBundle, String> {
    let extra_fp = extra_fragment_states
        .map(compute_extra_fragment_states_fingerprint)
        .unwrap_or(0);
    let active_extra = if extra_fp != 0 {
        extra_fragment_states
    } else {
        None
    };

    let output = run_extract_command(tool_path, romfs_path, code_path, fast_math, active_extra)?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if active_extra.is_some() && stderr_rejects_extra_fragment_states_flag(&stderr) {
            let fallback = run_extract_command(tool_path, romfs_path, code_path, fast_math, None)?;
            if !fallback.status.success() {
                let fb_stderr = String::from_utf8_lossy(&fallback.stderr);
                return Err(format!(
                    "{} --extract failed ({}): {}",
                    tool_path.display(),
                    fallback.status,
                    fb_stderr.trim()
                ));
            }
            return parse_job_bundle(&fallback.stdout);
        }
        return Err(format!(
            "{} --extract failed ({}): {}",
            tool_path.display(),
            output.status,
            stderr.trim()
        ));
    }
    let mut bundle = parse_job_bundle(&output.stdout)?;
    bundle.extra_states_fingerprint = extra_fp;
    Ok(bundle)
}

/// Atomically writes a `DKP1` v1 shader pack matching `WriteDeko3dShaderPack` byte-for-byte.
pub fn write_deko3d_shader_pack(
    pack_path: &Path,
    entries: Vec<CompiledShaderEntry>,
) -> Result<(usize, u64), String> {
    let mut valid: Vec<CompiledShaderEntry> = entries
        .into_iter()
        .filter(|e| {
            e.stage <= 1
                && dksh_per_warp_scratch_bytes(&e.dksh)
                    .is_some_and(|s| s <= PER_WARP_SCRATCH_LIMIT)
        })
        .collect();
    valid.sort_by_key(|e| e.key);
    valid.dedup_by_key(|e| e.key);

    let count = valid.len();
    let header_bytes: u64 = 16;
    let table_bytes: u64 = (count as u64) * 24;
    let mut cursor: u64 = header_bytes + table_bytes;

    let mut table: Vec<u8> = Vec::with_capacity(table_bytes as usize);
    for entry in &valid {
        if cursor > u32::MAX as u64 || entry.dksh.len() > u32::MAX as usize {
            return Err("shader pack exceeds 4 GiB".into());
        }
        table.extend_from_slice(&entry.key.to_le_bytes());
        table.extend_from_slice(&(cursor as u32).to_le_bytes());
        table.extend_from_slice(&(entry.dksh.len() as u32).to_le_bytes());
        table.extend_from_slice(&(entry.stage as u32).to_le_bytes());
        table.extend_from_slice(&0u32.to_le_bytes());
        cursor += entry.dksh.len() as u64;
    }

    if let Some(parent) = pack_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let mut tmp_name = pack_path.as_os_str().to_os_string();
    tmp_name.push(".tmp");
    let tmp_path = PathBuf::from(tmp_name);
    {
        let f = File::create(&tmp_path)
            .map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
        let mut w = BufWriter::with_capacity(256 * 1024, f);
        w.write_all(&DKP1_MAGIC.to_le_bytes())
            .and_then(|_| w.write_all(&DKP1_VERSION.to_le_bytes()))
            .and_then(|_| w.write_all(&(count as u32).to_le_bytes()))
            .and_then(|_| w.write_all(&0u32.to_le_bytes()))
            .and_then(|_| w.write_all(&table))
            .map_err(|e| format!("write header/table {}: {e}", tmp_path.display()))?;
        for entry in &valid {
            w.write_all(&entry.dksh)
                .map_err(|e| format!("write blob {}: {e}", tmp_path.display()))?;
        }
        w.flush()
            .map_err(|e| format!("flush {}: {e}", tmp_path.display()))?;
    }

    atomic_replace(&tmp_path, pack_path)?;
    Ok((count, cursor))
}

fn atomic_replace(tmp_path: &Path, dest_path: &Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        if dest_path.exists() {
            let mut bak_name = dest_path.as_os_str().to_os_string();
            bak_name.push(".bak");
            let bak_path = PathBuf::from(bak_name);
            let _ = fs::remove_file(&bak_path);
            fs::rename(dest_path, &bak_path).map_err(|e| {
                let _ = fs::remove_file(tmp_path);
                format!("backup {}: {e}", dest_path.display())
            })?;
            if let Err(e) = fs::rename(tmp_path, dest_path) {
                let _ = fs::rename(&bak_path, dest_path);
                let _ = fs::remove_file(tmp_path);
                return Err(format!("replace {}: {e}", dest_path.display()));
            }
            let _ = fs::remove_file(&bak_path);
            return Ok(());
        }
    }
    fs::rename(tmp_path, dest_path).map_err(|e| {
        let _ = fs::remove_file(tmp_path);
        format!("rename {} -> {}: {e}", tmp_path.display(), dest_path.display())
    })
}

/// Gate allowing a subset of shader workers to wait until a concurrent phase (e.g. AOT
/// compilation) finishes before spawning, avoiding CPU oversubscription while still
/// saturating idle cores immediately.
pub struct WorkerReleaseGate {
    done: AtomicBool,
    pair: (Mutex<bool>, Condvar),
}

impl Default for WorkerReleaseGate {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkerReleaseGate {
    pub fn new() -> Self {
        Self {
            done: AtomicBool::new(false),
            pair: (Mutex::new(false), Condvar::new()),
        }
    }

    pub fn release(&self) {
        self.done.store(true, Ordering::Release);
        let mut ready = self.pair.0.lock().unwrap();
        *ready = true;
        self.pair.1.notify_all();
    }

    pub fn is_released(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }

    pub fn wait(&self) {
        if self.done.load(Ordering::Acquire) {
            return;
        }
        let mut ready = self.pair.0.lock().unwrap();
        while !*ready {
            ready = self.pair.1.wait(ready).unwrap();
        }
    }
}

/// Compiles all jobs in `bundle` in parallel across `jobs` persistent
/// `starboard-shader-pack --uam-worker` processes and atomically writes
/// `shadercache/deko3d[-fast].pack` + `precompile-{fast|exact}.stamp`.
pub fn compile_shader_bundle<F>(
    tool_path: &Path,
    bundle: &ShaderJobBundle,
    shadercache_dir: &Path,
    jobs: usize,
    on_progress: F,
) -> Result<ShaderPackResult, String>
where
    F: Fn(usize, usize) + Sync,
{
    compile_shader_bundle_coordinated(
        tool_path,
        bundle,
        shadercache_dir,
        jobs,
        0,
        None,
        on_progress,
    )
}

/// Like `compile_shader_bundle`, but holds `deferred_workers` threads behind `release_gate`
/// until an overlapping CPU phase (such as AOT compilation) releases its cores.
pub fn compile_shader_bundle_coordinated<F>(
    tool_path: &Path,
    bundle: &ShaderJobBundle,
    shadercache_dir: &Path,
    jobs: usize,
    deferred_workers: usize,
    release_gate: Option<&WorkerReleaseGate>,
    on_progress: F,
) -> Result<ShaderPackResult, String>
where
    F: Fn(usize, usize) + Sync,
{
    let t0 = Instant::now();
    let expected_stamp = build_precompile_stamp(
        &bundle.uam_identity,
        bundle.fast_math,
        bundle.romfs_size,
        bundle.code_size,
        bundle.recipe_version,
        bundle.extra_states_fingerprint,
    );
    if let Some((pack_path, stamp_path, count, bytes)) =
        existing_pack_entry_count(shadercache_dir, bundle.fast_math, &expected_stamp)
    {
        return Ok(ShaderPackResult {
            pack_path,
            stamp_path,
            total_jobs: bundle.jobs.len(),
            compiled_count: count,
            failed_count: 0,
            pack_bytes: bytes,
            reused: true,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        });
    }

    let total = bundle.jobs.len();
    if total == 0 {
        return Err("shader job bundle is empty".into());
    }

    let worker_count = jobs.clamp(1, 32).min(total);
    // Longest-Processing-Time-First (LPT) dispatch: compile largest GLSL shaders first so
    // heavy fragment shaders never straggle at the tail of the worker pool. Output pack
    // ordering remains 100% deterministic because `write_deko3d_shader_pack` sorts by key.
    let mut order: Vec<usize> = (0..total).collect();
    order.sort_unstable_by(|&a, &b| {
        bundle.jobs[b]
            .glsl
            .len()
            .cmp(&bundle.jobs[a].glsl.len())
            .then_with(|| a.cmp(&b))
    });
    let order = &order;
    let next_idx = AtomicUsize::new(0);
    let done_count = AtomicUsize::new(0);
    let failed_count = AtomicUsize::new(0);
    let compiled_all: Mutex<Vec<CompiledShaderEntry>> = Mutex::new(Vec::with_capacity(total));
    let worker_err: Mutex<Option<String>> = Mutex::new(None);
    let last_ui = Mutex::new(Instant::now() - Duration::from_millis(100));

    let immediate_workers = if release_gate.is_some() {
        worker_count.saturating_sub(deferred_workers).max(1)
    } else {
        worker_count
    };

    let next_idx_ref = &next_idx;
    let done_count_ref = &done_count;
    let failed_count_ref = &failed_count;
    let compiled_all_ref = &compiled_all;
    let worker_err_ref = &worker_err;
    let last_ui_ref = &last_ui;
    let on_progress_ref = &on_progress;

    std::thread::scope(|scope| {
        for worker_idx in 0..worker_count {
            let defer = worker_idx >= immediate_workers;
            scope.spawn(move || {
                if defer {
                    if let Some(gate) = release_gate {
                        gate.wait();
                    }
                    // Don't spawn an extra worker process if the immediate pool already
                    // drained (or nearly drained) the queue.
                    if next_idx_ref.load(Ordering::Relaxed) + 4 >= total {
                        return;
                    }
                }
                let mut child = match Command::new(tool_path)
                    .arg("--uam-worker")
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::null())
                    .spawn()
                {
                    Ok(c) => c,
                    Err(e) => {
                        let mut err = worker_err_ref.lock().unwrap();
                        if err.is_none() {
                            *err = Some(format!("spawn {} --uam-worker: {e}", tool_path.display()));
                        }
                        return;
                    }
                };
                let mut stdin = BufWriter::with_capacity(64 * 1024, child.stdin.take().unwrap());
                let mut stdout = BufReader::with_capacity(64 * 1024, child.stdout.take().unwrap());
                let mut local: Vec<CompiledShaderEntry> = Vec::with_capacity(total / worker_count + 16);

                loop {
                    let pos = next_idx_ref.fetch_add(1, Ordering::Relaxed);
                    if pos >= total {
                        break;
                    }
                    let job = &bundle.jobs[order[pos]];
                    let mut req = [0u8; 5];
                    req[0] = job.stage;
                    req[1..5].copy_from_slice(&(job.glsl.len() as u32).to_le_bytes());
                    if stdin.write_all(&req).is_err()
                        || stdin.write_all(&job.glsl).is_err()
                        || stdin.flush().is_err()
                    {
                        failed_count_ref.fetch_add(1, Ordering::Relaxed);
                        break;
                    }

                    let mut resp = [0u8; 5];
                    if stdout.read_exact(&mut resp).is_err() {
                        failed_count_ref.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                    let ok = resp[0] != 0;
                    let dksh_len = u32::from_le_bytes(resp[1..5].try_into().unwrap()) as usize;
                    if dksh_len > 4 * 1024 * 1024 {
                        failed_count_ref.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                    let mut dksh = vec![0u8; dksh_len];
                    if dksh_len > 0 && stdout.read_exact(&mut dksh).is_err() {
                        failed_count_ref.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                    if ok && !dksh.is_empty() {
                        local.push(CompiledShaderEntry {
                            stage: job.stage,
                            key: job.key,
                            dksh,
                        });
                    } else {
                        failed_count_ref.fetch_add(1, Ordering::Relaxed);
                    }

                    let done = done_count_ref.fetch_add(1, Ordering::Relaxed) + 1;
                    if done == total || (done & 7) == 0 {
                        if let Ok(mut last) = last_ui_ref.try_lock() {
                            if done == total || last.elapsed() >= Duration::from_millis(60) {
                                *last = Instant::now();
                                on_progress_ref(done, total);
                            }
                        }
                    }
                }

                drop(stdin);
                drop(stdout);
                let _ = child.wait();
                if !local.is_empty() {
                    compiled_all_ref.lock().unwrap().extend(local);
                }
            });
        }
    });

    if let Some(err) = worker_err.into_inner().unwrap() {
        return Err(err);
    }

    let entries = compiled_all.into_inner().unwrap();
    if entries.is_empty() {
        return Err("all shader precompile workers produced 0 valid shaders".into());
    }

    let (pack_path, stamp_path) = pack_and_stamp_paths(shadercache_dir, bundle.fast_math);
    let (written_count, pack_bytes) = write_deko3d_shader_pack(&pack_path, entries)?;
    fs::write(&stamp_path, expected_stamp.as_bytes())
        .map_err(|e| format!("write {}: {e}", stamp_path.display()))?;

    // Clean any stale partial Switch precompile logs so console never reads old partials.
    let part_name = if bundle.fast_math {
        "deko3d-fast.pack.part"
    } else {
        "deko3d.pack.part"
    };
    let _ = fs::remove_file(shadercache_dir.join(part_name));

    Ok(ShaderPackResult {
        pack_path,
        stamp_path,
        total_jobs: total,
        compiled_count: written_count,
        failed_count: failed_count.load(Ordering::Relaxed),
        pack_bytes,
        reused: false,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_dksh(scratch: u32, tag: u8) -> Vec<u8> {
        let mut dksh = vec![tag; 96];
        dksh[0..4].copy_from_slice(&DKSH_MAGIC.to_le_bytes());
        dksh[4..8].copy_from_slice(&24u32.to_le_bytes()); // header_sz
        dksh[8..12].copy_from_slice(&64u32.to_le_bytes()); // control_sz
        dksh[12..16].copy_from_slice(&32u32.to_le_bytes()); // code_sz
        dksh[16..20].copy_from_slice(&24u32.to_le_bytes()); // programs_off
        dksh[20..24].copy_from_slice(&1u32.to_le_bytes()); // num_programs
        dksh[44..48].copy_from_slice(&scratch.to_le_bytes()); // per_warp_scratch_sz
        dksh
    }

    #[test]
    fn extra_fragment_states_fingerprint_matches_cpp_fnv1a64_vectors() {
        assert_eq!(compute_extra_fragment_states_fingerprint_from_bytes(b""), 0);
        assert_eq!(
            compute_extra_fragment_states_fingerprint_from_bytes(b"a"),
            0xdedf_9f98_2e43_402d
        );
        assert_eq!(
            compute_extra_fragment_states_fingerprint_from_bytes(b"hello\n"),
            0x7e67_7548_fac3_9155
        );
        assert_eq!(
            compute_extra_fragment_states_fingerprint_from_bytes(
                b"080=1 0e0=5 explicit_depth=1\n"
            ),
            0x1381_e438_5a22_822d
        );
        assert_eq!(
            compute_extra_fragment_states_fingerprint_from_bytes(
                b"080=3 0e0=5 explicit_depth=1\n"
            ),
            0xdfce_e2b0_77f2_3593
        );
        assert_eq!(
            compute_extra_fragment_states_fingerprint_from_bytes(&[0x00, 0xFF, 0x80, 0x7F]),
            0x17e8_005e_6cff_a909
        );

        let dir = std::env::temp_dir().join(format!(
            "starboard_extra_fp_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let missing = dir.join("missing.txt");
        let empty = dir.join("empty.txt");
        let populated = dir.join("extra_fragment_states.txt");
        fs::write(&empty, b"").unwrap();
        fs::write(&populated, b"080=1 0e0=5 explicit_depth=1\n").unwrap();

        assert_eq!(compute_extra_fragment_states_fingerprint(Path::new("")), 0);
        assert_eq!(compute_extra_fragment_states_fingerprint(&missing), 0);
        assert_eq!(compute_extra_fragment_states_fingerprint(&empty), 0);
        assert_eq!(
            compute_extra_fragment_states_fingerprint(&populated),
            0x1381_e438_5a22_822d
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stamp_format_matches_cpp_runtime() {
        assert_eq!(
            build_precompile_stamp("e876af5a8ae43fb2", true, 300_000_000, 3_200_000, 2, 0),
            "recipe=2 uam=e876af5a8ae43fb2 fast=1 romfs=300000000 code=3200000\n"
        );
        assert_eq!(
            build_precompile_stamp("", false, 0, 100, 1, 0),
            "recipe=1 uam=none fast=0 romfs=0 code=100\n"
        );
        // Zero-padded 16-digit lowercase hex when non-zero (matching C++ " extra=%016llx").
        assert_eq!(
            build_precompile_stamp("abc123", true, 300, 100, 13, 1),
            "recipe=13 uam=abc123 fast=1 romfs=300 code=100 extra=0000000000000001\n"
        );
        assert_eq!(
            build_precompile_stamp(
                "e876af5a8ae43fb2",
                true,
                300_000_000,
                3_200_000,
                13,
                0x1381_e438_5a22_822d
            ),
            "recipe=13 uam=e876af5a8ae43fb2 fast=1 romfs=300000000 code=3200000 extra=1381e4385a22822d\n"
        );
    }

    #[test]
    fn find_extra_fragment_states_respects_precedence_and_skips_empty() {
        let root = std::env::temp_dir().join(format!(
            "starboard_find_extra_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let exe = root.join("exe");
        let cwd = root.join("cwd");
        fs::create_dir_all(exe.join("tools")).unwrap();
        fs::create_dir_all(cwd.join("kit")).unwrap();

        assert_eq!(find_extra_fragment_states(Some(&exe), &cwd), None);

        // Empty 0-byte file must be skipped.
        fs::write(exe.join(EXTRA_FRAGMENT_STATES_FILE), b"").unwrap();
        assert_eq!(find_extra_fragment_states(Some(&exe), &cwd), None);

        // Non-empty cwd/kit/extra_fragment_states.txt is discovered.
        let cwd_kit = cwd.join("kit").join(EXTRA_FRAGMENT_STATES_FILE);
        fs::write(&cwd_kit, b"080=1\n").unwrap();
        assert_eq!(find_extra_fragment_states(Some(&exe), &cwd), Some(cwd_kit));

        // exe/tools/extra_fragment_states.txt takes priority over cwd/kit/.
        let exe_tools = exe.join("tools").join(EXTRA_FRAGMENT_STATES_FILE);
        fs::write(&exe_tools, b"080=2\n").unwrap();
        assert_eq!(find_extra_fragment_states(Some(&exe), &cwd), Some(exe_tools));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn dksh_scratch_validation_and_dkp1_roundtrip() {
        let ok_v = synthetic_dksh(1024, 0x11);
        let ok_f = synthetic_dksh(4096, 0x22);
        let too_big = synthetic_dksh(PER_WARP_SCRATCH_LIMIT + 512, 0x33);

        assert_eq!(dksh_per_warp_scratch_bytes(&ok_v), Some(1024));
        assert_eq!(dksh_per_warp_scratch_bytes(&too_big), Some(PER_WARP_SCRATCH_LIMIT + 512));
        assert_eq!(dksh_per_warp_scratch_bytes(&[0u8; 16]), None);

        let dir = std::env::temp_dir().join(format!("starboard_shader_pack_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let (pack_path, stamp_path) = pack_and_stamp_paths(&dir, true);

        let entries = vec![
            CompiledShaderEntry { stage: 1, key: 0x9000, dksh: ok_f.clone() },
            CompiledShaderEntry { stage: 0, key: 0x1000, dksh: ok_v.clone() },
            CompiledShaderEntry { stage: 0, key: 0x1000, dksh: ok_v.clone() }, // dup
            CompiledShaderEntry { stage: 1, key: 0x5000, dksh: too_big },       // rejected
        ];
        let (count, bytes) = write_deko3d_shader_pack(&pack_path, entries).unwrap();
        assert_eq!(count, 2);
        let raw = fs::read(&pack_path).unwrap();
        assert_eq!(raw.len() as u64, bytes);
        assert_eq!(&raw[0..4], b"DKP1");
        assert_eq!(u32::from_le_bytes(raw[4..8].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 2);
        // Sorted keys: 0x1000 then 0x9000
        let k0 = u64::from_le_bytes(raw[16..24].try_into().unwrap());
        let off0 = u32::from_le_bytes(raw[24..28].try_into().unwrap()) as usize;
        let sz0 = u32::from_le_bytes(raw[28..32].try_into().unwrap()) as usize;
        let st0 = u32::from_le_bytes(raw[32..36].try_into().unwrap());
        let k1 = u64::from_le_bytes(raw[40..48].try_into().unwrap());
        assert_eq!((k0, off0, sz0, st0), (0x1000, 16 + 48, 96, 0));
        assert_eq!(k1, 0x9000);
        assert_eq!(&raw[off0..off0 + sz0], ok_v.as_slice());

        let stamp = build_precompile_stamp("e876af5a8ae43fb2", true, 123, 456, 2, 0);
        fs::write(&stamp_path, stamp.as_bytes()).unwrap();
        let reuse = existing_pack_entry_count(&dir, true, &stamp).unwrap();
        assert_eq!(reuse.2, 2);
        assert_eq!(reuse.3, bytes);
        assert!(existing_pack_entry_count(&dir, true, "different\n").is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_spjb_bundle_roundtrip() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&SPJB_MAGIC.to_le_bytes());
        buf.extend_from_slice(&SPJB_VERSION.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes()); // recipe
        buf.push(1); // fast_math
        let id = b"e876af5a8ae43fb2";
        buf.push(id.len() as u8);
        buf.extend_from_slice(id);
        buf.extend_from_slice(&123456u64.to_le_bytes());
        buf.extend_from_slice(&7890u64.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        for (stage, key, glsl) in [(0u8, 0x1111u64, b"void main(){}".as_slice()), (1u8, 0x2222u64, b"// frag".as_slice())] {
            buf.push(stage);
            buf.extend_from_slice(&key.to_le_bytes());
            buf.extend_from_slice(&(glsl.len() as u32).to_le_bytes());
            buf.extend_from_slice(glsl);
        }
        let bundle = parse_job_bundle(&buf).unwrap();
        assert_eq!(bundle.recipe_version, 2);
        assert!(bundle.fast_math);
        assert_eq!(bundle.uam_identity, "e876af5a8ae43fb2");
        assert_eq!(bundle.romfs_size, 123456);
        assert_eq!(bundle.code_size, 7890);
        assert_eq!(bundle.extra_states_fingerprint, 0);
        assert_eq!(bundle.jobs.len(), 2);
        assert_eq!(bundle.jobs[0].stage, 0);
        assert_eq!(bundle.jobs[0].key, 0x1111);
        assert_eq!(bundle.jobs[1].glsl, b"// frag");
    }

    #[test]
    fn worker_release_gate_wakes_waiters() {
        let gate = WorkerReleaseGate::new();
        assert!(!gate.is_released());
        let woke = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    gate.wait();
                    woke.fetch_add(1, Ordering::SeqCst);
                });
            }
            std::thread::sleep(Duration::from_millis(5));
            assert_eq!(woke.load(Ordering::SeqCst), 0);
            gate.release();
        });
        assert!(gate.is_released());
        assert_eq!(woke.load(Ordering::SeqCst), 4);
        // Waiting after release returns immediately.
        gate.wait();
    }

    #[cfg(unix)]
    #[test]
    fn extract_shader_jobs_passes_extra_states_and_falls_back_for_legacy_tool() {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!(
            "starboard_extract_extra_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let mut spjb = Vec::new();
        spjb.extend_from_slice(&SPJB_MAGIC.to_le_bytes());
        spjb.extend_from_slice(&SPJB_VERSION.to_le_bytes());
        spjb.extend_from_slice(&13u32.to_le_bytes());
        spjb.push(1);
        let id = b"testuam123456789";
        spjb.push(id.len() as u8);
        spjb.extend_from_slice(id);
        spjb.extend_from_slice(&4096u64.to_le_bytes());
        spjb.extend_from_slice(&1024u64.to_le_bytes());
        spjb.extend_from_slice(&1u32.to_le_bytes());
        spjb.push(1);
        spjb.extend_from_slice(&0x5555u64.to_le_bytes());
        let glsl = b"void main(){}";
        spjb.extend_from_slice(&(glsl.len() as u32).to_le_bytes());
        spjb.extend_from_slice(glsl);

        let spjb_path = dir.join("bundle.spjb");
        let args_log = dir.join("args.log");
        let romfs_path = dir.join("romfs.bin");
        let code_path = dir.join("code.bin");
        let extra_path = dir.join(EXTRA_FRAGMENT_STATES_FILE);
        let empty_extra_path = dir.join("empty_extra.txt");
        fs::write(&spjb_path, &spjb).unwrap();
        fs::write(&romfs_path, b"R").unwrap();
        fs::write(&code_path, b"C").unwrap();
        fs::write(&extra_path, b"080=1 0e0=5 explicit_depth=1\n").unwrap();
        fs::write(&empty_extra_path, b"").unwrap();

        // Modern tool mock accepting --extra-fragment-states.
        let modern_tool = dir.join("mock-modern-shader-pack.sh");
        fs::write(
            &modern_tool,
            format!(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"{}\"\ncat \"{}\"\n",
                args_log.display(),
                spjb_path.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&modern_tool, fs::Permissions::from_mode(0o755)).unwrap();

        // 1. Non-empty extra_fragment_states.txt -> passes flag and records fingerprint.
        let b_extra = extract_shader_jobs_with_extra(
            &modern_tool,
            &romfs_path,
            &code_path,
            true,
            Some(&extra_path),
        )
        .unwrap();
        assert_eq!(b_extra.extra_states_fingerprint, 0x1381_e438_5a22_822d);
        let logged = fs::read_to_string(&args_log).unwrap();
        assert!(logged.contains("--extra-fragment-states"), "{logged}");
        assert!(logged.contains(&extra_path.display().to_string()), "{logged}");

        // 2. Empty extra_fragment_states.txt -> omits flag and sets fingerprint=0.
        let b_empty = extract_shader_jobs_with_extra(
            &modern_tool,
            &romfs_path,
            &code_path,
            true,
            Some(&empty_extra_path),
        )
        .unwrap();
        assert_eq!(b_empty.extra_states_fingerprint, 0);
        let logged_empty = fs::read_to_string(&args_log).unwrap();
        assert!(!logged_empty.contains("--extra-fragment-states"), "{logged_empty}");

        // 3. Legacy tool mock rejecting --extra-fragment-states -> falls back cleanly with fp=0.
        let legacy_tool = dir.join("mock-legacy-shader-pack.sh");
        fs::write(
            &legacy_tool,
            format!(
                "#!/bin/sh\nfor a in \"$@\"; do\n  if [ \"$a\" = \"--extra-fragment-states\" ]; then\n    echo 'unknown argument: --extra-fragment-states' >&2\n    exit 2\n  fi\ndone\nprintf '%s\\n' \"$@\" > \"{}\"\ncat \"{}\"\n",
                args_log.display(),
                spjb_path.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&legacy_tool, fs::Permissions::from_mode(0o755)).unwrap();

        let b_legacy = extract_shader_jobs_with_extra(
            &legacy_tool,
            &romfs_path,
            &code_path,
            true,
            Some(&extra_path),
        )
        .unwrap();
        assert_eq!(b_legacy.extra_states_fingerprint, 0);
        let logged_legacy = fs::read_to_string(&args_log).unwrap();
        assert!(!logged_legacy.contains("--extra-fragment-states"), "{logged_legacy}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn zstd_elf_capability_and_compress_roundtrip_with_legacy_fallback() {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!(
            "starboard_zstd_elf_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let plugin = dir.join("demo_title_aot.so");
        let args_log = dir.join("compress_args.log");
        fs::write(&plugin, vec![0x7Fu8; 8192]).unwrap();

        // 1. Modern mock tool advertising zstd_elf=1.
        let modern = dir.join("mock-zstd-tool.sh");
        fs::write(
            &modern,
            format!(
                "#!/bin/sh\n\
                 case \"$1\" in\n\
                   --info)\n\
                     printf 'uam_identity=abc123\\nrecipe_version=13\\nper_warp_scratch=16384\\nzstd_elf=1\\n'\n\
                     ;;\n\
                   --compress-elf)\n\
                     printf '%s\\n' \"$@\" > \"{}\"\n\
                     printf 'status=0 orig=8192 comp=2048 frames=1\\n'\n\
                     ;;\n\
                   *) exit 2 ;;\n\
                 esac\n",
                args_log.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&modern, fs::Permissions::from_mode(0o755)).unwrap();

        let info = query_tool_info_detailed(&modern).unwrap();
        assert_eq!(info.uam_identity, "abc123");
        assert_eq!(info.recipe_version, 13);
        assert!(info.zstd_elf);
        assert_eq!(query_tool_info(&modern).unwrap(), ("abc123".to_string(), 13));
        assert!(tool_supports_zstd_elf(&modern));

        let res = compress_elf_plugin_seekable(
            &modern,
            &plugin,
            DEFAULT_ZSTD_ELF_LEVEL,
            DEFAULT_ZSTD_ELF_FRAME_BYTES,
            4,
        )
        .unwrap()
        .expect("expected compressed result");
        assert_eq!(res.original_bytes, 8192);
        assert_eq!(res.compressed_bytes, 2048);
        assert_eq!(res.frames, 1);
        assert!(!res.already_compressed);
        let logged = fs::read_to_string(&args_log).unwrap();
        assert!(
            logged.contains("--compress-elf")
                && logged.contains(&format!("--in\n{}", plugin.display()))
                && logged.contains("--level\n6"),
            "{logged}"
        );
        assert!(
            logged.contains("--frame-bytes\n2097152") && logged.contains("--jobs\n4"),
            "{logged}"
        );

        // 2. Idempotent already-compressed (status=1) and skipped (status=2/5) responses.
        let already = dir.join("mock-already-tool.sh");
        fs::write(
            &already,
            "#!/bin/sh\nprintf 'status=1 orig=8192 comp=2048 frames=1\\n'\n",
        )
        .unwrap();
        fs::set_permissions(&already, fs::Permissions::from_mode(0o755)).unwrap();
        let res_already = compress_elf_plugin_seekable(
            &already,
            &plugin,
            DEFAULT_ZSTD_ELF_LEVEL,
            DEFAULT_ZSTD_ELF_FRAME_BYTES,
            2,
        )
        .unwrap()
        .expect("expected already-compressed result");
        assert!(res_already.already_compressed);
        assert_eq!(res_already.compressed_bytes, 2048);

        for skip_code in [2u32, 5u32] {
            let skipped = dir.join(format!("mock-skip-{skip_code}.sh"));
            fs::write(
                &skipped,
                format!("#!/bin/sh\nprintf 'status={skip_code} orig=8192 comp=0 frames=0\\n'\n"),
            )
            .unwrap();
            fs::set_permissions(&skipped, fs::Permissions::from_mode(0o755)).unwrap();
            assert_eq!(
                compress_elf_plugin_seekable(
                    &skipped,
                    &plugin,
                    DEFAULT_ZSTD_ELF_LEVEL,
                    DEFAULT_ZSTD_ELF_FRAME_BYTES,
                    2,
                )
                .unwrap(),
                None
            );
        }

        // 3. Absent tool path -> graceful false / Ok(None).
        let missing = dir.join("no-such-shader-pack");
        assert!(!tool_supports_zstd_elf(&missing));
        assert_eq!(
            compress_elf_plugin_seekable(
                &missing,
                &plugin,
                DEFAULT_ZSTD_ELF_LEVEL,
                DEFAULT_ZSTD_ELF_FRAME_BYTES,
                2,
            )
            .unwrap(),
            None
        );

        // 4. Legacy tool without zstd_elf=1 rejects --compress-elf -> graceful Ok(None).
        let legacy = dir.join("mock-legacy-tool.sh");
        fs::write(
            &legacy,
            "#!/bin/sh\n\
             case \"$1\" in\n\
               --info) printf 'uam_identity=abc123\\nrecipe_version=13\\n' ;;\n\
               *) echo 'unknown argument: --in' >&2; exit 2 ;;\n\
             esac\n",
        )
        .unwrap();
        fs::set_permissions(&legacy, fs::Permissions::from_mode(0o755)).unwrap();

        assert!(!tool_supports_zstd_elf(&legacy));
        assert_eq!(
            compress_elf_plugin_seekable(&legacy, &plugin, 6, DEFAULT_ZSTD_ELF_FRAME_BYTES, 2)
                .unwrap(),
            None
        );

        // 5. Hard failure returns Err so setup logs a warning and keeps uncompressed .so.
        let failing = dir.join("mock-failing-tool.sh");
        fs::write(
            &failing,
            "#!/bin/sh\n\
             case \"$1\" in\n\
               --info) printf 'uam_identity=abc123\\nrecipe_version=13\\nzstd_elf=1\\n' ;;\n\
               *) echo 'starboard-shader-pack: compress-elf failed (status=7): verify mismatch' >&2; exit 1 ;;\n\
             esac\n",
        )
        .unwrap();
        fs::set_permissions(&failing, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(
            compress_elf_plugin_seekable(&failing, &plugin, 6, DEFAULT_ZSTD_ELF_FRAME_BYTES, 1)
                .is_err()
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
