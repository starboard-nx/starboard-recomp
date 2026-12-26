//! Validate a dump-free Switch NRO and generate or verify `sm3dl-switch-release.json` (v1).
//!
//! Zero-dependency Rust replacement for `kit/pack-switch-release-manifest.py`.
//! Consumed by the opt-in in-console Switch updater
//! (`tools/sm3dl/native_game_runtime/sm3dl_switch_updater.{h,cpp}`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use starboard_arm32::sha256::Sha256;

pub const SCHEMA_VERSION: u32 = 1;
pub const DEFAULT_TITLE_PLUGIN_ABI: u32 = 2;
pub const DEFAULT_MEMORY_WRITE_OBS_ABI: u32 = 3;
pub const MIN_NRO_SIZE: usize = 0x80;
pub const MAX_NRO_SIZE: usize = 64 * 1024 * 1024;
pub const NRO_MAGIC_OFFSET: usize = 0x10;
pub const NRO_SIZE_OFFSET: usize = 0x18;

pub const ALLOWED_URL_PREFIXES: &[&str] = &[
    "https://github.com/",
    "https://objects.githubusercontent.com/",
    "https://release-assets.githubusercontent.com/",
];

const FORBIDDEN_ELF_SYMBOL_MARKERS: &[&[u8]] = &[
    b"sm3dl_whole_aot_generated_",
    b"Sm3dlWholeAotDispatchTable",
    b"Execute_0010",
    b"Execute_0020",
    b"Execute_0030",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NroInfo {
    pub nro_size: usize,
    pub header_size: usize,
    pub has_aset: bool,
    pub nro_sha256: String,
    pub embedded_abi: Option<(u32, u32)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseManifest {
    pub schema_version: u32,
    pub version: String,
    pub tag: String,
    pub commit: String,
    pub published_at: String,
    pub title_plugin_abi: u32,
    pub memory_write_obs_abi: u32,
    pub nro_url: String,
    pub nro_sha256: String,
    pub nro_size: usize,
    pub notes: String,
}

#[derive(Debug, Clone)]
pub struct BuildManifestOptions<'a> {
    pub version: &'a str,
    pub nro_url: &'a str,
    pub tag: &'a str,
    pub commit: &'a str,
    pub published_at: &'a str,
    pub title_plugin_abi: Option<u32>,
    pub memory_write_obs_abi: Option<u32>,
    pub notes: &'a str,
    pub check_elf: Option<&'a Path>,
    pub repo_root: Option<&'a Path>,
}

fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    let d = h.finalize();
    let mut out = String::with_capacity(64);
    for b in d {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn find_bytes(haystack: &[u8], needle: &[u8], start: usize) -> Option<usize> {
    if needle.is_empty() || start + needle.len() > haystack.len() {
        return None;
    }
    haystack[start..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|rel| start + rel)
}

fn parse_ascii_u32_prefix(bytes: &[u8]) -> Option<(u32, usize)> {
    let mut n = 0usize;
    while n < bytes.len() && bytes[n].is_ascii_digit() {
        n += 1;
    }
    if n == 0 {
        return None;
    }
    let s = std::str::from_utf8(&bytes[..n]).ok()?;
    let val = s.parse::<u32>().ok()?;
    Some((val, n))
}

/// Parse `SM3DL_SWITCH_ABI=<p>/<o>` at the start of `rest`.
fn parse_pat1_abi(rest: &[u8]) -> Option<(u32, u32)> {
    const PAT1: &[u8] = b"SM3DL_SWITCH_ABI=";
    let tail = rest.strip_prefix(PAT1)?;
    let (plugin_abi, n1) = parse_ascii_u32_prefix(tail)?;
    let after_slash = tail.get(n1..)?.strip_prefix(b"/")?;
    let (obs_abi, _) = parse_ascii_u32_prefix(after_slash)?;
    Some((plugin_abi, obs_abi))
}

/// Parse `ABI v<p> / memory observation v<o> required` at the start of `rest`.
fn parse_pat2_abi(rest: &[u8]) -> Option<(u32, u32)> {
    const PAT2A: &[u8] = b"ABI v";
    const PAT2B: &[u8] = b" / memory observation v";
    const PAT2C: &[u8] = b" required";
    let tail = rest.strip_prefix(PAT2A)?;
    let (plugin_abi, n1) = parse_ascii_u32_prefix(tail)?;
    let after_b = tail.get(n1..)?.strip_prefix(PAT2B)?;
    let (obs_abi, n2) = parse_ascii_u32_prefix(after_b)?;
    after_b.get(n2..)?.strip_prefix(PAT2C)?;
    Some((plugin_abi, obs_abi))
}

type BinaryMarkerScan = (Option<&'static [u8]>, Result<Option<(u32, u32)>, String>);

/// Single linear pass scanning binary bytes for embedded ABI markers and (when `check_forbidden`
/// is true) all `FORBIDDEN_ELF_SYMBOL_MARKERS`.
fn scan_binary_markers(
    data: &[u8],
    check_forbidden: bool,
) -> BinaryMarkerScan {
    let mut forbidden_mask: u8 = 0;
    let mut found: BTreeSet<(u32, u32)> = BTreeSet::new();

    for (i, &b) in data.iter().enumerate() {
        match b {
            b'A' => {
                if let Some(pair) = parse_pat2_abi(&data[i..]) {
                    found.insert(pair);
                }
            }
            b'S' => {
                let rest = &data[i..];
                if let Some(pair) = parse_pat1_abi(rest) {
                    found.insert(pair);
                }
                if check_forbidden && rest.starts_with(FORBIDDEN_ELF_SYMBOL_MARKERS[1]) {
                    forbidden_mask |= 1 << 1;
                }
            }
            b's' if check_forbidden => {
                if data[i..].starts_with(FORBIDDEN_ELF_SYMBOL_MARKERS[0]) {
                    forbidden_mask |= 1 << 0;
                }
            }
            b'E' if check_forbidden => {
                let rest = &data[i..];
                if rest.len() >= 12 && rest.starts_with(b"Execute_00") {
                    match &rest[10..12] {
                        b"10" => forbidden_mask |= 1 << 2,
                        b"20" => forbidden_mask |= 1 << 3,
                        b"30" => forbidden_mask |= 1 << 4,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    let first_forbidden = if forbidden_mask != 0 {
        Some(FORBIDDEN_ELF_SYMBOL_MARKERS[forbidden_mask.trailing_zeros() as usize])
    } else {
        None
    };

    let abi_res = match found.len() {
        0 => Ok(None),
        1 => Ok(found.into_iter().next()),
        _ => {
            let ordered: Vec<String> = found.iter().map(|(p, o)| format!("{p}/{o}")).collect();
            Err(format!(
                "conflicting embedded ABI markers found in binary: {}",
                ordered.join(", ")
            ))
        }
    };

    (first_forbidden, abi_res)
}

/// Extract `(title_plugin_abi, memory_write_obs_abi)` from embedded markers in NRO/ELF bytes.
pub fn extract_embedded_abi_versions(data: &[u8]) -> Result<Option<(u32, u32)>, String> {
    scan_binary_markers(data, false).1
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn find_word(text: &str, word: &str, start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let wbytes = word.as_bytes();
    let mut pos = start;
    while let Some(idx) = find_bytes(bytes, wbytes, pos) {
        let before_ok = idx == 0 || !is_ident_char(bytes[idx - 1]);
        let end = idx + wbytes.len();
        let after_ok = end == bytes.len() || !is_ident_char(bytes[end]);
        if before_ok && after_ok {
            return Some(idx);
        }
        pos = idx + 1;
    }
    None
}

fn parse_header_plugin_abi(text: &str) -> Option<u32> {
    let mut pos = 0;
    while let Some(idx) = find_word(text, "kSm3dlWholeAotPluginAbiV2", pos) {
        let rest = text[idx + "kSm3dlWholeAotPluginAbiV2".len()..].trim_start();
        if let Some(after_eq) = rest.strip_prefix('=') {
            let after_eq = after_eq.trim_start();
            if let Some((v, n)) = parse_ascii_u32_prefix(after_eq.as_bytes()) {
                let tail = after_eq[n..].strip_prefix('U').unwrap_or(&after_eq[n..]).trim_start();
                if tail.starts_with(';') {
                    return Some(v);
                }
            }
        }
        pos = idx + 1;
    }
    None
}

fn parse_header_mem_obs_abi(text: &str) -> Option<u32> {
    let mut pos = 0;
    while let Some(idx) = find_word(text, "WriteObservationAbiVersion", pos) {
        let mut s = text[idx + "WriteObservationAbiVersion".len()..].trim_start();
        if let Some(r) = s.strip_prefix('(') {
            s = r.trim_start();
            if let Some(r) = s.strip_prefix(')') {
                s = r.trim_start();
                if let Some(r) = s.strip_prefix("noexcept") {
                    s = r.trim_start();
                    if let Some(r) = s.strip_prefix('{') {
                        s = r.trim_start();
                        if let Some(r) = s.strip_prefix("return") {
                            let r = r.trim_start();
                            if let Some((v, n)) = parse_ascii_u32_prefix(r.as_bytes()) {
                                let tail = r[n..].strip_prefix('U').unwrap_or(&r[n..]).trim_start();
                                if let Some(after_semi) = tail.strip_prefix(';') {
                                    if after_semi.trim_start().starts_with('}') {
                                        return Some(v);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        pos = idx + 1;
    }
    None
}

/// Read `(kSm3dlWholeAotPluginAbiV2, WriteObservationAbiVersion)` from repository C++ headers.
pub fn read_repo_abi_versions(repo_root: &Path) -> Result<Option<(u32, u32)>, String> {
    let mut base = repo_root.join("tools").join("sm3dl").join("native_game_runtime");
    if !base.join("sm3dl_title_whole_aot_abi.h").is_file() {
        let sub = repo_root
            .join("deps")
            .join("starboard-ctr")
            .join("tools")
            .join("sm3dl")
            .join("native_game_runtime");
        if sub.join("sm3dl_title_whole_aot_abi.h").is_file() {
            base = sub;
        }
    }
    let abi_hdr = base.join("sm3dl_title_whole_aot_abi.h");
    let mem_hdr = base.join("sm3dl_native_a32_memory.h");
    if !abi_hdr.is_file() || !mem_hdr.is_file() {
        return Ok(None);
    }
    let abi_text =
        fs::read_to_string(&abi_hdr).map_err(|e| format!("read {}: {e}", abi_hdr.display()))?;
    let mem_text =
        fs::read_to_string(&mem_hdr).map_err(|e| format!("read {}: {e}", mem_hdr.display()))?;
    let plugin_abi = parse_header_plugin_abi(&abi_text)
        .ok_or_else(|| format!("could not parse kSm3dlWholeAotPluginAbiV2 from {}", abi_hdr.display()))?;
    let obs_abi = parse_header_mem_obs_abi(&mem_text)
        .ok_or_else(|| format!("could not parse WriteObservationAbiVersion() from {}", mem_hdr.display()))?;
    Ok(Some((plugin_abi, obs_abi)))
}

pub fn validate_semver(version: &str) -> Result<(), String> {
    let s = version
        .strip_prefix('v')
        .or_else(|| version.strip_prefix('V'))
        .unwrap_or(version);
    let (core_pre, build) = match s.split_once('+') {
        Some((a, b)) => (a, Some(b)),
        None => (s, None),
    };
    let (core, pre) = match core_pre.split_once('-') {
        Some((a, b)) => (a, Some(b)),
        None => (core_pre, None),
    };
    let parts: Vec<&str> = core.split('.').collect();
    if parts.len() != 3 || parts.iter().any(|p| p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit())) {
        return Err(format!("invalid semantic version: '{version}'"));
    }
    for p in &parts {
        if p.parse::<u32>().is_err() {
            return Err(format!("semantic version component overflows uint32: '{version}'"));
        }
    }
    let valid_tag = |t: &str| {
        !t.is_empty()
            && t.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
    };
    if let Some(pr) = pre {
        if !valid_tag(pr) {
            return Err(format!("invalid semantic version: '{version}'"));
        }
    }
    if let Some(bd) = build {
        if !valid_tag(bd) {
            return Err(format!("invalid semantic version: '{version}'"));
        }
    }
    Ok(())
}

pub fn validate_release_url(url: &str) -> Result<(), String> {
    if url.len() < 24 || url.len() > 1024 {
        return Err(format!("release URL length out of bounds (24..1024): '{url}'"));
    }
    if !ALLOWED_URL_PREFIXES
        .iter()
        .any(|p| url.starts_with(p) && url.len() > p.len())
    {
        return Err(format!(
            "release URL must start with an allowed GitHub HTTPS prefix ({}): '{url}'",
            ALLOWED_URL_PREFIXES.join(", ")
        ));
    }
    if url.contains("..") {
        return Err(format!("release URL must not contain '..': '{url}'"));
    }
    for ch in url.chars() {
        let code = ch as u32;
        if code <= 0x20 || code >= 0x7F || ch == '\\' {
            return Err(format!("release URL contains forbidden character '{ch}': '{url}'"));
        }
    }
    Ok(())
}

pub fn inspect_nro_bytes(data: &[u8]) -> Result<NroInfo, String> {
    let size = data.len();
    if !(MIN_NRO_SIZE..=MAX_NRO_SIZE).contains(&size) {
        return Err(format!(
            "NRO size {size} is outside valid bounds [{MIN_NRO_SIZE}, {MAX_NRO_SIZE}]"
        ));
    }
    let magic = &data[NRO_MAGIC_OFFSET..NRO_MAGIC_OFFSET + 4];
    if magic != b"NRO0" {
        return Err(format!("missing Switch NRO0 magic at +0x10 (got {magic:?})"));
    }
    let header_size = u32::from_le_bytes([
        data[NRO_SIZE_OFFSET],
        data[NRO_SIZE_OFFSET + 1],
        data[NRO_SIZE_OFFSET + 2],
        data[NRO_SIZE_OFFSET + 3],
    ]) as usize;
    if header_size < MIN_NRO_SIZE || header_size > size {
        return Err(format!(
            "NRO0 header size {header_size} is invalid for file size {size}"
        ));
    }
    let mut has_aset = false;
    if header_size < size {
        if header_size + 4 > size || &data[header_size..header_size + 4] != b"ASET" {
            let got = &data[header_size..(header_size + 4).min(size)];
            return Err(format!(
                "NRO trailing asset section at +0x{header_size:x} missing ASET magic (got {got:?})"
            ));
        }
        has_aset = true;
    }
    let nro_sha256 = sha256_hex(data);
    let embedded_abi = extract_embedded_abi_versions(data)?;
    Ok(NroInfo {
        nro_size: size,
        header_size,
        has_aset,
        nro_sha256,
        embedded_abi,
    })
}

pub fn audit_dump_free_elf(elf_path: &Path, check_gcs: bool) -> Result<Option<(u32, u32)>, String> {
    if !elf_path.is_file() {
        return Err(format!("ELF file not found: {}", elf_path.display()));
    }
    let raw = fs::read(elf_path).map_err(|e| format!("read {}: {e}", elf_path.display()))?;
    if raw.len() < 4 || &raw[..4] != b"\x7fELF" {
        return Err(format!("not an ELF file: {}", elf_path.display()));
    }
    let (forbidden, abi_res) = scan_binary_markers(&raw, true);
    if let Some(marker) = forbidden {
        let m = std::str::from_utf8(marker).unwrap_or("?");
        return Err(format!(
            "ELF {} contains forbidden generated title marker '{m}'; refusing to emit a public Switch release manifest",
            elf_path.display()
        ));
    }
    if check_gcs && raw.len() >= 64 && raw[4] == 2 {
        crate::unwind::check_elf_file(elf_path)
            .map_err(|e| format!("FEAT_GCS unwind check failed for {}: {e}", elf_path.display()))?;
    }
    abi_res
}

fn utc_now_iso8601() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;
    // Howard Hinnant's civil_from_days algorithm (exact proleptic Gregorian UTC date).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

pub fn git_head_short(repo_root: &Path) -> String {
    Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

pub fn build_manifest(nro_path: &Path, opts: &BuildManifestOptions<'_>) -> Result<ReleaseManifest, String> {
    validate_semver(opts.version)?;
    validate_release_url(opts.nro_url)?;

    let elf_abi = if let Some(elf) = opts.check_elf {
        audit_dump_free_elf(elf, true)?
    } else {
        None
    };

    if !nro_path.is_file() {
        return Err(format!("NRO file not found: {}", nro_path.display()));
    }
    let nro_bytes = fs::read(nro_path).map_err(|e| format!("read {}: {e}", nro_path.display()))?;
    let info = inspect_nro_bytes(&nro_bytes)?;
    let nro_abi = info.embedded_abi;

    if let Some(elf) = opts.check_elf {
        let Some(na) = nro_abi else {
            return Err(format!(
                "NRO {} is missing embedded title-plugin / memory-observation ABI marker",
                nro_path.display()
            ));
        };
        let Some(ea) = elf_abi else {
            return Err(format!(
                "ELF {} is missing embedded title-plugin / memory-observation ABI marker",
                elf.display()
            ));
        };
        if na != ea {
            return Err(format!(
                "ABI marker mismatch between NRO ({}/{}) and ELF ({}/{})",
                na.0, na.1, ea.0, ea.1
            ));
        }
    }

    let repo_abi = match opts.repo_root {
        Some(rr) => read_repo_abi_versions(rr)?,
        None => None,
    };
    let default_plugin_abi = nro_abi
        .map(|a| a.0)
        .or_else(|| repo_abi.map(|a| a.0))
        .unwrap_or(DEFAULT_TITLE_PLUGIN_ABI);
    let default_obs_abi = nro_abi
        .map(|a| a.1)
        .or_else(|| repo_abi.map(|a| a.1))
        .unwrap_or(DEFAULT_MEMORY_WRITE_OBS_ABI);

    let resolved_plugin_abi = opts.title_plugin_abi.unwrap_or(default_plugin_abi);
    let resolved_obs_abi = opts.memory_write_obs_abi.unwrap_or(default_obs_abi);

    if resolved_plugin_abi == 0 {
        return Err(format!("invalid title_plugin_abi: {resolved_plugin_abi}"));
    }
    if resolved_obs_abi == 0 {
        return Err(format!("invalid memory_write_obs_abi: {resolved_obs_abi}"));
    }
    if let Some(na) = nro_abi {
        if (resolved_plugin_abi, resolved_obs_abi) != na {
            return Err(format!(
                "requested ABI {resolved_plugin_abi}/{resolved_obs_abi} does not match embedded NRO ABI {}/{}",
                na.0, na.1
            ));
        }
    }
    if let Some(ra) = repo_abi {
        if (resolved_plugin_abi, resolved_obs_abi) != ra {
            return Err(format!(
                "manifest/NRO ABI {resolved_plugin_abi}/{resolved_obs_abi} does not match repository C++ headers {}/{}",
                ra.0, ra.1
            ));
        }
    }

    let published_at = if opts.published_at.is_empty() {
        utc_now_iso8601()
    } else {
        opts.published_at.to_string()
    };
    let tag = if opts.tag.is_empty() {
        if opts.version.starts_with('v') {
            opts.version.to_string()
        } else {
            format!("v{}", opts.version)
        }
    } else {
        opts.tag.to_string()
    };

    Ok(ReleaseManifest {
        schema_version: SCHEMA_VERSION,
        version: opts.version.to_string(),
        tag,
        commit: opts.commit.to_string(),
        published_at,
        title_plugin_abi: resolved_plugin_abi,
        memory_write_obs_abi: resolved_obs_abi,
        nro_url: opts.nro_url.to_string(),
        nro_sha256: info.nro_sha256,
        nro_size: info.nro_size,
        notes: opts.notes.to_string(),
    })
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

impl ReleaseManifest {
    pub fn to_json_pretty(&self) -> String {
        format!(
            "{{\n\
             \x20 \"schema_version\": {},\n\
             \x20 \"version\": {},\n\
             \x20 \"tag\": {},\n\
             \x20 \"commit\": {},\n\
             \x20 \"published_at\": {},\n\
             \x20 \"title_plugin_abi\": {},\n\
             \x20 \"memory_write_obs_abi\": {},\n\
             \x20 \"nro_url\": {},\n\
             \x20 \"nro_sha256\": {},\n\
             \x20 \"nro_size\": {},\n\
             \x20 \"notes\": {}\n\
             }}\n",
            self.schema_version,
            json_escape(&self.version),
            json_escape(&self.tag),
            json_escape(&self.commit),
            json_escape(&self.published_at),
            self.title_plugin_abi,
            self.memory_write_obs_abi,
            json_escape(&self.nro_url),
            json_escape(&self.nro_sha256),
            self.nro_size,
            json_escape(&self.notes),
        )
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
enum JsonVal {
    Str(String),
    Int(i64),
    Bool(bool),
    Null,
}

fn parse_flat_json_object(src: &str) -> Result<BTreeMap<String, JsonVal>, String> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let skip_ws = |idx: &mut usize| {
        while *idx < bytes.len() && matches!(bytes[*idx], b' ' | b'\t' | b'\r' | b'\n') {
            *idx += 1;
        }
    };
    let parse_str = |idx: &mut usize| -> Result<String, String> {
        if *idx >= bytes.len() || bytes[*idx] != b'"' {
            return Err("expected JSON string".into());
        }
        *idx += 1;
        let mut out = String::new();
        while *idx < bytes.len() {
            let b = bytes[*idx];
            *idx += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                if *idx >= bytes.len() {
                    return Err("unterminated JSON escape".into());
                }
                let esc = bytes[*idx];
                *idx += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'u' => {
                        if *idx + 4 > bytes.len() {
                            return Err("truncated \\u escape".into());
                        }
                        let hex = std::str::from_utf8(&bytes[*idx..*idx + 4])
                            .map_err(|_| "invalid \\u escape".to_string())?;
                        let code = u32::from_str_radix(hex, 16)
                            .map_err(|_| "invalid \\u hex".to_string())?;
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                        *idx += 4;
                    }
                    _ => return Err(format!("invalid JSON escape \\{}", esc as char)),
                }
            } else {
                // Handle UTF-8 multi-byte sequences cleanly
                let start = *idx - 1;
                let s = std::str::from_utf8(&bytes[start..])
                    .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                let ch = s.chars().next().unwrap();
                out.push(ch);
                *idx = start + ch.len_utf8();
            }
        }
        Err("unterminated JSON string".into())
    };

    skip_ws(&mut i);
    if i >= bytes.len() || bytes[i] != b'{' {
        return Err("manifest root must be a JSON object".into());
    }
    i += 1;
    let mut map = BTreeMap::new();
    loop {
        skip_ws(&mut i);
        if i >= bytes.len() {
            return Err("unterminated JSON object".into());
        }
        if bytes[i] == b'}' {
            break;
        }
        let key = parse_str(&mut i)?;
        skip_ws(&mut i);
        if i >= bytes.len() || bytes[i] != b':' {
            return Err("expected ':' after JSON object key".into());
        }
        i += 1;
        skip_ws(&mut i);
        if i >= bytes.len() {
            return Err("unexpected end of JSON value".into());
        }
        let val = match bytes[i] {
            b'"' => JsonVal::Str(parse_str(&mut i)?),
            b't' if bytes[i..].starts_with(b"true") => {
                i += 4;
                JsonVal::Bool(true)
            }
            b'f' if bytes[i..].starts_with(b"false") => {
                i += 5;
                JsonVal::Bool(false)
            }
            b'n' if bytes[i..].starts_with(b"null") => {
                i += 4;
                JsonVal::Null
            }
            b'-' | b'0'..=b'9' => {
                let start = i;
                if bytes[i] == b'-' {
                    i += 1;
                }
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let s = std::str::from_utf8(&bytes[start..i])
                    .map_err(|_| "invalid integer".to_string())?;
                let n = s
                    .parse::<i64>()
                    .map_err(|_| format!("invalid JSON integer: {s}"))?;
                JsonVal::Int(n)
            }
            _ => return Err("unsupported JSON value in manifest".into()),
        };
        map.insert(key, val);
        skip_ws(&mut i);
        if i < bytes.len() && bytes[i] == b',' {
            i += 1;
        } else if i < bytes.len() && bytes[i] == b'}' {
            break;
        } else {
            return Err("expected ',' or '}' in JSON object".into());
        }
    }
    Ok(map)
}

pub fn verify_manifest_against_nro(
    manifest_path: &Path,
    nro_path: &Path,
) -> Result<ReleaseManifest, String> {
    let text = fs::read_to_string(manifest_path)
        .map_err(|e| format!("read {}: {e}", manifest_path.display()))?;
    let map = parse_flat_json_object(&text)?;
    let get_str = |k: &str| -> String {
        match map.get(k) {
            Some(JsonVal::Str(s)) => s.clone(),
            _ => String::new(),
        }
    };
    let get_int = |k: &str| -> Option<i64> {
        match map.get(k) {
            Some(JsonVal::Int(v)) => Some(*v),
            _ => None,
        }
    };

    match get_int("schema_version") {
        Some(v) if v == SCHEMA_VERSION as i64 => {}
        other => return Err(format!("unsupported schema_version: {other:?}")),
    }
    let version = get_str("version");
    validate_semver(&version)?;
    let nro_url = get_str("nro_url");
    validate_release_url(&nro_url)?;

    let expected_sha = get_str("nro_sha256").to_ascii_lowercase();
    if expected_sha.len() != 64 || !expected_sha.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(format!("invalid nro_sha256 in manifest: '{expected_sha}'"));
    }

    let plugin_abi = match get_int("title_plugin_abi") {
        Some(v) if v > 0 && v <= u32::MAX as i64 => v as u32,
        other => return Err(format!("invalid title_plugin_abi in manifest: {other:?}")),
    };
    let obs_abi = match get_int("memory_write_obs_abi") {
        Some(v) if v > 0 && v <= u32::MAX as i64 => v as u32,
        other => return Err(format!("invalid memory_write_obs_abi in manifest: {other:?}")),
    };

    let nro_bytes = fs::read(nro_path).map_err(|e| format!("read {}: {e}", nro_path.display()))?;
    let info = inspect_nro_bytes(&nro_bytes)?;
    let manifest_size = get_int("nro_size").unwrap_or(-1);
    if manifest_size != info.nro_size as i64 {
        return Err(format!(
            "nro_size mismatch: manifest={manifest_size} actual={}",
            info.nro_size
        ));
    }
    if expected_sha != info.nro_sha256 {
        return Err(format!(
            "nro_sha256 mismatch: manifest={expected_sha} actual={}",
            info.nro_sha256
        ));
    }
    if let Some(na) = info.embedded_abi {
        if (plugin_abi, obs_abi) != na {
            return Err(format!(
                "ABI mismatch: manifest={plugin_abi}/{obs_abi} embedded_nro={}/{}",
                na.0, na.1
            ));
        }
    }

    Ok(ReleaseManifest {
        schema_version: SCHEMA_VERSION,
        version,
        tag: get_str("tag"),
        commit: get_str("commit"),
        published_at: get_str("published_at"),
        title_plugin_abi: plugin_abi,
        memory_write_obs_abi: obs_abi,
        nro_url,
        nro_sha256: expected_sha,
        nro_size: info.nro_size,
        notes: get_str("notes"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn tmp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("starboard_relman_{tag}_{nanos}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_synthetic_nro(body_size: usize, with_aset: bool) -> Vec<u8> {
        let mut buf = vec![0u8; body_size];
        buf[0x10..0x14].copy_from_slice(b"NRO0");
        buf[0x18..0x1C].copy_from_slice(&(body_size as u32).to_le_bytes());
        if with_aset {
            let mut aset = vec![0u8; 0x80];
            aset[0..4].copy_from_slice(b"ASET");
            buf.extend_from_slice(&aset);
        }
        buf
    }

    fn make_nro_with_marker(marker: &[u8]) -> Vec<u8> {
        let mut buf = make_synthetic_nro(0x400, true);
        buf[0x100..0x100 + marker.len()].copy_from_slice(marker);
        buf
    }

    #[test]
    fn emit_and_verify_manifest_roundtrip() {
        let dir = tmp_dir("roundtrip");
        let nro_bytes = make_synthetic_nro(0x400, true);
        let nro_path = dir.join("sm3dl.nro");
        let man_path = dir.join("sm3dl-switch-release.json");
        fs::write(&nro_path, &nro_bytes).unwrap();

        let url = "https://github.com/example/sm3dl-switch/releases/download/v0.2.0/sm3dl.nro";
        let m = build_manifest(
            &nro_path,
            &BuildManifestOptions {
                version: "0.2.0",
                nro_url: url,
                tag: "",
                commit: "abcdef012345",
                published_at: "",
                title_plugin_abi: None,
                memory_write_obs_abi: None,
                notes: "Synthetic test release",
                check_elf: None,
                repo_root: None,
            },
        )
        .unwrap();
        assert_eq!(m.schema_version, 1);
        assert_eq!(m.version, "0.2.0");
        assert_eq!(m.tag, "v0.2.0");
        assert_eq!(m.title_plugin_abi, 2);
        assert_eq!(m.memory_write_obs_abi, 3);
        assert_eq!(m.nro_size, nro_bytes.len());
        assert_eq!(m.nro_sha256, sha256_hex(&nro_bytes));
        assert!(m.published_at.ends_with('Z') && m.published_at.len() == 20);

        fs::write(&man_path, m.to_json_pretty()).unwrap();
        let verified = verify_manifest_against_nro(&man_path, &nro_path).unwrap();
        assert_eq!(verified, m);

        // Mutating one byte must fail verify
        let mut tampered = nro_bytes;
        *tampered.last_mut().unwrap() ^= 0xFF;
        fs::write(&nro_path, &tampered).unwrap();
        let err = verify_manifest_against_nro(&man_path, &nro_path).unwrap_err();
        assert!(err.contains("nro_sha256 mismatch"), "{err}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_invalid_nro_urls_semver_and_contaminated_elf() {
        let dir = tmp_dir("reject");
        let valid_url = "https://github.com/example/sm3dl-switch/releases/download/v0.2.0/sm3dl.nro";
        fn base_opts<'a>(url: &'a str, ver: &'a str) -> BuildManifestOptions<'a> {
            BuildManifestOptions {
                version: ver,
                nro_url: url,
                tag: "",
                commit: "",
                published_at: "2026-12-10T00:00:00Z",
                title_plugin_abi: None,
                memory_write_obs_abi: None,
                notes: "",
                check_elf: None,
                repo_root: None,
            }
        }

        // Bad NRO magic
        let mut bad_magic = make_synthetic_nro(0x200, false);
        bad_magic[0x10..0x14].copy_from_slice(b"NOPE");
        let p_magic = dir.join("bad_magic.nro");
        fs::write(&p_magic, &bad_magic).unwrap();
        assert!(build_manifest(&p_magic, &base_opts(valid_url, "0.2.0")).is_err());

        // Bad trailing ASET
        let mut bad_aset = make_synthetic_nro(0x200, true);
        bad_aset[0x200..0x204].copy_from_slice(b"XXXX");
        let p_aset = dir.join("bad_aset.nro");
        fs::write(&p_aset, &bad_aset).unwrap();
        assert!(build_manifest(&p_aset, &base_opts(valid_url, "0.2.0")).is_err());

        // Disallowed URLs & invalid semver
        let good_nro = dir.join("good.nro");
        fs::write(&good_nro, make_synthetic_nro(0x200, false)).unwrap();
        for bad_url in [
            "http://github.com/example/repo/releases/download/v1/sm3dl.nro",
            "https://evil.example.com/sm3dl.nro",
            "https://github.com/example/repo/releases/download/../sm3dl.nro",
            "https://github.com/example/repo/releases/download/v1/sm3dl .nro",
        ] {
            assert!(
                build_manifest(&good_nro, &base_opts(bad_url, "0.2.0")).is_err(),
                "expected reject for {bad_url}"
            );
        }
        assert!(build_manifest(&good_nro, &base_opts(valid_url, "not-a-semver")).is_err());

        // Contaminated ELF rejected; clean ELF accepted
        let dirty_elf = dir.join("dirty.elf");
        let mut dbytes = b"\x7fELF".to_vec();
        dbytes.extend_from_slice(&[0u8; 64]);
        dbytes.extend_from_slice(b"sm3dl_whole_aot_generated_foo\0");
        fs::write(&dirty_elf, &dbytes).unwrap();
        assert!(audit_dump_free_elf(&dirty_elf, false).is_err());

        let clean_elf = dir.join("clean.elf");
        let mut cbytes = b"\x7fELF".to_vec();
        cbytes.extend_from_slice(&[0u8; 64]);
        cbytes.extend_from_slice(b"Sm3dlSwitchRuntimeOnly\0");
        fs::write(&clean_elf, &cbytes).unwrap();
        assert_eq!(audit_dump_free_elf(&clean_elf, false).unwrap(), None);

        // Multi-marker precedence matches FORBIDDEN_ELF_SYMBOL_MARKERS slice order.
        let multi_elf = dir.join("multi.elf");
        let mut mbytes = b"\x7fELF".to_vec();
        mbytes.extend_from_slice(&[0u8; 64]);
        mbytes.extend_from_slice(b"Execute_0030\0Sm3dlWholeAotDispatchTable\0sm3dl_whole_aot_generated_foo\0");
        fs::write(&multi_elf, &mbytes).unwrap();
        let err_multi = audit_dump_free_elf(&multi_elf, false).unwrap_err();
        assert!(err_multi.contains("sm3dl_whole_aot_generated_"), "{err_multi}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn extracts_and_cross_checks_embedded_abi_against_elf_and_headers() {
        let dir = tmp_dir("abi_xcheck");
        let url = "https://github.com/example/sm3dl-switch/releases/download/v0.2.0/sm3dl.nro";
        // Locate repo root when running inside the monorepo or alongside starboard-ctr;
        // in standalone starboard-recomp CI, synthesize matching ABI headers inside `dir`
        // so the full cross-check suite still runs without C++ sources present.
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut candidate_roots: Vec<PathBuf> = Vec::new();
        if let Some(mono) = manifest_dir.ancestors().nth(6) {
            candidate_roots.push(mono.to_path_buf());
        }
        if let Some(ws) = manifest_dir.ancestors().nth(2) {
            if let Some(parent) = ws.parent() {
                candidate_roots.push(parent.join("starboard-ctr"));
            }
        }
        let repo_root = match candidate_roots
            .into_iter()
            .find(|p| read_repo_abi_versions(p).ok().flatten().is_some())
        {
            Some(found) => found,
            None => {
                let synth_root = dir.join("synth_repo");
                let hdr_dir = synth_root
                    .join("tools")
                    .join("sm3dl")
                    .join("native_game_runtime");
                fs::create_dir_all(&hdr_dir).unwrap();
                fs::write(
                    hdr_dir.join("sm3dl_title_whole_aot_abi.h"),
                    "constexpr uint32_t kSm3dlWholeAotPluginAbiV2 = 2U;\n",
                )
                .unwrap();
                fs::write(
                    hdr_dir.join("sm3dl_native_a32_memory.h"),
                    "static constexpr uint32_t WriteObservationAbiVersion() noexcept { return 3U; }\n",
                )
                .unwrap();
                synth_root
            }
        };
        assert_eq!(read_repo_abi_versions(&repo_root).unwrap(), Some((2, 3)));

        let nro_45 = dir.join("nro45.nro");
        fs::write(&nro_45, make_nro_with_marker(b"ABI v4 / memory observation v5 required\0")).unwrap();
        let elf_45 = dir.join("elf45.elf");
        let mut e45 = b"\x7fELF".to_vec();
        e45.extend_from_slice(&[0u8; 64]);
        e45.extend_from_slice(b"ABI v4 / memory observation v5 required\0");
        fs::write(&elf_45, &e45).unwrap();

        fn mk_opts<'a>(
            url: &'a str,
            abi: Option<u32>,
            elf: Option<&'a Path>,
            rr: Option<&'a Path>,
        ) -> BuildManifestOptions<'a> {
            BuildManifestOptions {
                version: "0.3.0",
                nro_url: url,
                tag: "",
                commit: "",
                published_at: "2026-12-10T00:00:00Z",
                title_plugin_abi: abi,
                memory_write_obs_abi: None,
                notes: "",
                check_elf: elf,
                repo_root: rr,
            }
        }

        let m45 = build_manifest(&nro_45, &mk_opts(url, None, Some(&elf_45), None)).unwrap();
        assert_eq!((m45.title_plugin_abi, m45.memory_write_obs_abi), (4, 5));

        let err_hdr = build_manifest(&nro_45, &mk_opts(url, None, None, Some(&repo_root))).unwrap_err();
        assert!(err_hdr.contains("repository C++ headers"), "{err_hdr}");

        let err_cli = build_manifest(&nro_45, &mk_opts(url, Some(2), None, None)).unwrap_err();
        assert!(err_cli.contains("embedded NRO ABI"), "{err_cli}");

        let elf_23 = dir.join("elf23.elf");
        let mut e23 = b"\x7fELF".to_vec();
        e23.extend_from_slice(&[0u8; 64]);
        e23.extend_from_slice(b"ABI v2 / memory observation v3 required\0");
        fs::write(&elf_23, &e23).unwrap();
        let err_elf = build_manifest(&nro_45, &mk_opts(url, None, Some(&elf_23), None)).unwrap_err();
        assert!(err_elf.contains("ABI marker mismatch between NRO"), "{err_elf}");

        let bare_nro = dir.join("bare.nro");
        fs::write(&bare_nro, make_synthetic_nro(0x400, true)).unwrap();
        let bare_elf = dir.join("bare.elf");
        let mut be = b"\x7fELF".to_vec();
        be.extend_from_slice(&[0u8; 64]);
        be.extend_from_slice(b"NoMarker\0");
        fs::write(&bare_elf, &be).unwrap();
        assert!(build_manifest(&bare_nro, &mk_opts(url, None, Some(&elf_23), None))
            .unwrap_err()
            .contains("missing embedded"));
        assert!(build_manifest(&nro_45, &mk_opts(url, None, Some(&bare_elf), None))
            .unwrap_err()
            .contains("missing embedded"));

        let conflict_nro = dir.join("conflict.nro");
        fs::write(
            &conflict_nro,
            make_nro_with_marker(b"SM3DL_SWITCH_ABI=2/3\0ABI v2 / memory observation v4 required\0"),
        )
        .unwrap();
        assert!(build_manifest(&conflict_nro, &mk_opts(url, None, None, None))
            .unwrap_err()
            .contains("conflicting embedded ABI markers"));

        // --verify refuses mismatched ABI and accepts exact ABI
        let man_path = dir.join("release.json");
        let mut m45_bad = m45.clone();
        m45_bad.memory_write_obs_abi = 3;
        fs::write(&man_path, m45_bad.to_json_pretty()).unwrap();
        assert!(verify_manifest_against_nro(&man_path, &nro_45)
            .unwrap_err()
            .contains("ABI mismatch"));

        fs::write(&man_path, m45.to_json_pretty()).unwrap();
        let ok = verify_manifest_against_nro(&man_path, &nro_45).unwrap();
        assert_eq!((ok.title_plugin_abi, ok.memory_write_obs_abi), (4, 5));
        let _ = fs::remove_dir_all(&dir);
    }
}
