//! Pure-Rust IPS and IPS32 binary patcher for optional 3DS `code.ips` patches.
//!
//! Supports standard IPS (`PATCH` / `EOF`, 24-bit offsets) and Luma3DS IPS32
//! (`IPS32` / `EEOF`, 32-bit offsets), including RLE records and optional
//! trailing truncation lengths. Applied to decompressed `code.bin` before
//! ARM32-to-AArch64 static recompilation so Luma3DS-style executable code
//! patches work natively in Starboard ports.

use std::fs;
use std::path::{Path, PathBuf};

/// Upper bound on patched `code.bin` size to guard against corrupt IPS offsets.
const MAX_PATCHED_CODE_SIZE: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpsPatchStats {
    pub format: &'static str,
    pub records: usize,
    pub bytes_written: usize,
    pub truncated: bool,
}

#[inline]
fn u16_be(d: &[u8], o: usize) -> u16 {
    u16::from_be_bytes([d[o], d[o + 1]])
}

#[inline]
fn u24_be(d: &[u8], o: usize) -> usize {
    ((d[o] as usize) << 16) | ((d[o + 1] as usize) << 8) | (d[o + 2] as usize)
}

#[inline]
fn u32_be(d: &[u8], o: usize) -> usize {
    u32::from_be_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]) as usize
}

/// Apply an IPS (`PATCH`) or IPS32 (`IPS32`) patch in place onto `data`.
///
/// On error, `data` is left unmodified (atomic copy-on-write commit).
pub fn apply_ips_patch(data: &mut Vec<u8>, patch: &[u8]) -> Result<IpsPatchStats, String> {
    if patch.len() < 5 {
        return Err("IPS patch is too small (missing header)".into());
    }
    let (format, offset_len, eof_marker): (&'static str, usize, &[u8]) = match &patch[..5] {
        b"PATCH" => ("IPS", 3, b"EOF"),
        b"IPS32" => ("IPS32", 4, b"EEOF"),
        _ => {
            return Err(
                "invalid IPS header (expected 'PATCH' for IPS or 'IPS32' for IPS32)".into(),
            );
        }
    };

    let mut out = data.clone();
    let mut pos = 5usize;
    let mut records = 0usize;
    let mut bytes_written = 0usize;
    let mut truncated = false;

    loop {
        if pos + offset_len > patch.len() {
            return Err(format!(
                "{format} patch ended unexpectedly before {} marker",
                String::from_utf8_lossy(eof_marker)
            ));
        }

        if &patch[pos..pos + offset_len] == eof_marker {
            pos += offset_len;
            let remaining = patch.len() - pos;
            if remaining == 0 {
                break;
            }
            if remaining == offset_len {
                let target_len = if offset_len == 3 {
                    u24_be(patch, pos)
                } else {
                    u32_be(patch, pos)
                };
                if target_len > MAX_PATCHED_CODE_SIZE {
                    return Err(format!(
                        "{format} truncation size {target_len} exceeds limit ({MAX_PATCHED_CODE_SIZE} bytes)"
                    ));
                }
                if target_len < out.len() {
                    out.truncate(target_len);
                    truncated = true;
                } else if target_len > out.len() {
                    out.resize(target_len, 0);
                }
                break;
            }
            return Err(format!(
                "{format} patch has {remaining} unexpected trailing bytes after {} marker",
                String::from_utf8_lossy(eof_marker)
            ));
        }

        let offset = if offset_len == 3 {
            u24_be(patch, pos)
        } else {
            u32_be(patch, pos)
        };
        pos += offset_len;

        if pos + 2 > patch.len() {
            return Err(format!(
                "{format} record #{records} at offset 0x{offset:X} is missing its length field"
            ));
        }
        let size = u16_be(patch, pos) as usize;
        pos += 2;

        if size == 0 {
            // RLE record: 2-byte big-endian run length + 1-byte fill value.
            if pos + 3 > patch.len() {
                return Err(format!(
                    "{format} RLE record #{records} at offset 0x{offset:X} is truncated"
                ));
            }
            let rle_len = u16_be(patch, pos) as usize;
            let fill = patch[pos + 2];
            pos += 3;

            let end = offset
                .checked_add(rle_len)
                .ok_or_else(|| format!("{format} RLE record #{records} offset overflow"))?;
            if end > MAX_PATCHED_CODE_SIZE {
                return Err(format!(
                    "{format} RLE record #{records} end 0x{end:X} exceeds limit ({MAX_PATCHED_CODE_SIZE} bytes)"
                ));
            }
            if end > out.len() {
                out.resize(end, 0);
            }
            out[offset..end].fill(fill);
            bytes_written = bytes_written.saturating_add(rle_len);
        } else {
            // Normal record: `size` literal payload bytes.
            let payload_end = pos
                .checked_add(size)
                .ok_or_else(|| format!("{format} record #{records} payload overflow"))?;
            if payload_end > patch.len() {
                return Err(format!(
                    "{format} record #{records} at offset 0x{offset:X} expects {size} bytes, only {} remain",
                    patch.len() - pos
                ));
            }
            let end = offset
                .checked_add(size)
                .ok_or_else(|| format!("{format} record #{records} offset overflow"))?;
            if end > MAX_PATCHED_CODE_SIZE {
                return Err(format!(
                    "{format} record #{records} end 0x{end:X} exceeds limit ({MAX_PATCHED_CODE_SIZE} bytes)"
                ));
            }
            if end > out.len() {
                out.resize(end, 0);
            }
            out[offset..end].copy_from_slice(&patch[pos..payload_end]);
            pos = payload_end;
            bytes_written = bytes_written.saturating_add(size);
        }
        records += 1;
    }

    *data = out;
    Ok(IpsPatchStats {
        format,
        records,
        bytes_written,
        truncated,
    })
}

fn find_case_insensitive_entry(dir: &Path, target_lower: &str, want_dir: bool) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    let mut matches = Vec::new();
    for ent in entries.flatten() {
        let name = ent.file_name();
        let lossy = name.to_string_lossy();
        if lossy.starts_with("._") {
            continue;
        }
        if lossy.to_ascii_lowercase() != target_lower {
            continue;
        }
        let path = ent.path();
        if (want_dir && path.is_dir()) || (!want_dir && path.is_file()) {
            matches.push(path);
        }
    }
    matches.sort();
    matches.into_iter().next()
}

fn find_luma_title_code_ips(base_dir: &Path, tid_lower: &str) -> Option<PathBuf> {
    let luma = find_case_insensitive_entry(base_dir, "luma", true)?;
    let titles = find_case_insensitive_entry(&luma, "titles", true)?;
    let title_dir = find_case_insensitive_entry(&titles, tid_lower, true)?;
    find_case_insensitive_entry(&title_dir, "code.ips", false)
}

/// Auto-discover an optional Luma3DS-compatible IPS code patch next to `dump_path`.
///
/// Search order (case-insensitive, ignoring macOS `._*` AppleDouble files):
///   1. Inside `dump_path` when it is an extracted dump folder:
///      `<TITLE_ID>.ips`, then `code.ips`.
///   2. In the folder containing `dump_path`:
///      `<TITLE_ID>.ips`, `luma/titles/<TITLE_ID>/code.ips`, then `code.ips`.
pub fn find_code_ips_patch(dump_path: &Path, program_id: Option<u64>) -> Option<PathBuf> {
    let tid_lower = program_id.map(|id| format!("{id:016x}"));
    let tid_ips = tid_lower.as_deref().map(|t| format!("{t}.ips"));

    if dump_path.is_dir() {
        if let Some(ref name) = tid_ips {
            if let Some(found) = find_case_insensitive_entry(dump_path, name, false) {
                return Some(found);
            }
        }
        if let Some(found) = find_case_insensitive_entry(dump_path, "code.ips", false) {
            return Some(found);
        }
    }

    let dump_dir = match dump_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        Some(_) => Path::new("."),
        None => return None,
    };

    if let Some(ref name) = tid_ips {
        if let Some(found) = find_case_insensitive_entry(dump_dir, name, false) {
            return Some(found);
        }
    }
    if let Some(ref tid) = tid_lower {
        if let Some(found) = find_luma_title_code_ips(dump_dir, tid) {
            return Some(found);
        }
    }
    find_case_insensitive_entry(dump_dir, "code.ips", false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("starboard_ips_{tag}_{nanos}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn apply_standard_ips_literal_and_rle_and_extend() {
        let mut data = vec![0xAAu8; 16];
        // PATCH + [off=0x000004, len=4, 0x00,0xF0,0x20,0xE3 (ARM NOP)]
        //       + [off=0x00000E, len=0 (RLE), count=6, fill=0x55] (extends to 20 bytes)
        //       + EOF
        let mut patch = Vec::new();
        patch.extend_from_slice(b"PATCH");
        patch.extend_from_slice(&[0x00, 0x00, 0x04, 0x00, 0x04, 0x00, 0xF0, 0x20, 0xE3]);
        patch.extend_from_slice(&[0x00, 0x00, 0x0E, 0x00, 0x00, 0x00, 0x06, 0x55]);
        patch.extend_from_slice(b"EOF");

        let stats = apply_ips_patch(&mut data, &patch).expect("apply IPS");
        assert_eq!(stats.format, "IPS");
        assert_eq!(stats.records, 2);
        assert_eq!(stats.bytes_written, 10);
        assert!(!stats.truncated);
        assert_eq!(data.len(), 20);
        assert_eq!(&data[0..4], &[0xAA; 4]);
        assert_eq!(&data[4..8], &[0x00, 0xF0, 0x20, 0xE3]);
        assert_eq!(&data[8..14], &[0xAA; 6]);
        assert_eq!(&data[14..20], &[0x55; 6]);
    }

    #[test]
    fn apply_standard_ips_with_truncation_suffix() {
        let mut data = vec![0x11u8; 32];
        let mut patch = Vec::new();
        patch.extend_from_slice(b"PATCH");
        patch.extend_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x02, 0xDE, 0xAD]);
        patch.extend_from_slice(b"EOF");
        patch.extend_from_slice(&[0x00, 0x00, 0x08]); // truncate to 8 bytes

        let stats = apply_ips_patch(&mut data, &patch).expect("apply IPS truncate");
        assert_eq!(stats.records, 1);
        assert_eq!(stats.bytes_written, 2);
        assert!(stats.truncated);
        assert_eq!(data, vec![0xDE, 0xAD, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11]);
    }

    #[test]
    fn apply_ips32_high_offset_and_rle() {
        let mut data = vec![0u8; 0x100_0010]; // > 16 MiB
        let mut patch = Vec::new();
        patch.extend_from_slice(b"IPS32");
        // Offset 0x01000004 (beyond 24-bit IPS range), 4-byte ARM instruction
        patch.extend_from_slice(&0x0100_0004u32.to_be_bytes());
        patch.extend_from_slice(&4u16.to_be_bytes());
        patch.extend_from_slice(&[0x1E, 0xFF, 0x2F, 0xE1]);
        // RLE at 0x01000008, 4 bytes of 0xFF
        patch.extend_from_slice(&0x0100_0008u32.to_be_bytes());
        patch.extend_from_slice(&0u16.to_be_bytes());
        patch.extend_from_slice(&4u16.to_be_bytes());
        patch.push(0xFF);
        patch.extend_from_slice(b"EEOF");

        let stats = apply_ips_patch(&mut data, &patch).expect("apply IPS32");
        assert_eq!(stats.format, "IPS32");
        assert_eq!(stats.records, 2);
        assert_eq!(stats.bytes_written, 8);
        assert_eq!(&data[0x0100_0004..0x0100_0008], &[0x1E, 0xFF, 0x2F, 0xE1]);
        assert_eq!(&data[0x0100_0008..0x0100_000C], &[0xFF; 4]);
    }

    #[test]
    fn invalid_patches_fail_without_mutating_data() {
        let orig = vec![0x42u8; 16];

        // Bad magic
        let mut data = orig.clone();
        assert!(apply_ips_patch(&mut data, b"NOPE!EOF").is_err());
        assert_eq!(data, orig);

        // Missing EOF
        let mut data = orig.clone();
        assert!(apply_ips_patch(&mut data, b"PATCH\x00\x00\x00\x00\x01\x99").is_err());
        assert_eq!(data, orig);

        // Truncated payload
        let mut data = orig.clone();
        assert!(apply_ips_patch(&mut data, b"PATCH\x00\x00\x00\x00\x04\x11\x22").is_err());
        assert_eq!(data, orig);

        // Stray trailing bytes after EOF
        let mut data = orig.clone();
        assert!(apply_ips_patch(&mut data, b"PATCHEOF\x01\x02").is_err());
        assert_eq!(data, orig);

        // Out-of-bounds IPS32 offset
        let mut data = orig.clone();
        let mut huge = Vec::new();
        huge.extend_from_slice(b"IPS32");
        huge.extend_from_slice(&0xFFFF_FF00u32.to_be_bytes());
        huge.extend_from_slice(&4u16.to_be_bytes());
        huge.extend_from_slice(&[1, 2, 3, 4]);
        huge.extend_from_slice(b"EEOF");
        assert!(apply_ips_patch(&mut data, &huge).is_err());
        assert_eq!(data, orig);
    }

    #[test]
    fn discovery_prefers_title_id_then_luma_then_code_ips_and_ignores_appledouble() {
        let root = tmp_dir("discover");
        let dump = root.join("game.3ds");
        fs::write(&dump, b"x").unwrap();
        let tid = Some(0x0004_0000_0005_4000u64);

        // Ignored AppleDouble file does not match.
        fs::write(root.join("._code.ips"), b"appledouble").unwrap();
        assert_eq!(find_code_ips_patch(&dump, tid), None);

        // Fallback: code.ips next to dump.
        let code_ips = root.join("code.ips");
        fs::write(&code_ips, b"PATCHEOF").unwrap();
        assert_eq!(find_code_ips_patch(&dump, tid), Some(code_ips.clone()));

        // Luma3DS layout takes precedence over generic code.ips.
        let luma_dir = root.join("luma").join("titles").join("0004000000054000");
        fs::create_dir_all(&luma_dir).unwrap();
        let luma_ips = luma_dir.join("code.ips");
        fs::write(&luma_ips, b"PATCHEOF").unwrap();
        assert_eq!(find_code_ips_patch(&dump, tid), Some(luma_ips));

        // Explicit <TITLE_ID>.ips takes highest precedence next to dump.
        let tid_ips = root.join("0004000000054000.ips");
        fs::write(&tid_ips, b"PATCHEOF").unwrap();
        assert_eq!(find_code_ips_patch(&dump, tid), Some(tid_ips));

        // Extracted dump folder checks inside itself first.
        let ext_dir = root.join("extracted");
        fs::create_dir_all(&ext_dir).unwrap();
        let inner_ips = ext_dir.join("code.ips");
        fs::write(&inner_ips, b"PATCHEOF").unwrap();
        assert_eq!(find_code_ips_patch(&ext_dir, tid), Some(inner_ips));

        let _ = fs::remove_dir_all(&root);
    }
}
