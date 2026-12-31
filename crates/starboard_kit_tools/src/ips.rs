//! Pure-Rust IPS, IPS32, and BPS1 binary patcher for optional 3DS `code.ips` /
//! `code.bps` patches (including Luma3DS / Magikoopa executable patches).
//!
//! Supports standard IPS (`PATCH` / `EOF`, 24-bit offsets), Luma3DS IPS32
//! (`IPS32` / `EEOF`, 32-bit offsets), and BPS1 (`BPS1` with IEEE CRC-32 checks),
//! plus safe ExHeader segment merging (copying only `[0x10..0x40]` while preserving
//! the dump's Title ID and SaveData ID). Applied to decompressed `code.bin` before
//! ARM32-to-AArch64 static recompilation so Luma3DS-style executable code patches
//! run natively at full AOT speed in Starboard ports.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::sevenz_read::SevenZArchive;
use crate::zip_read::{sanitize_zip_rel_path, ZipArchive};
use crate::zip_store::crc32_ieee;

/// Upper bound on patched `code.bin` size to guard against corrupt IPS offsets.
const MAX_PATCHED_CODE_SIZE: usize = 256 * 1024 * 1024;
/// Upper bound on total extracted bytes for a code patch or RomFS overlay archive.
const MAX_PATCH_ARCHIVE_TOTAL_BYTES: usize = 128 * 1024 * 1024;
/// Upper bound on a single `.bps`/`.ips` file read during patch probing.
const MAX_PATCH_FILE_BYTES: usize = 64 * 1024 * 1024;
/// Companion ExHeader filenames searched next to a code patch, preferring
/// `exheader_legacy.bin` (standard 3DS memory layout) over `exheader.bin`
/// when both exist in the same directory.
const COMPANION_EXHEADER_NAMES: [&str; 2] = ["exheader_legacy.bin", "exheader.bin"];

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

/// Apply an IPS (`PATCH`), IPS32 (`IPS32`), or BPS (`BPS1`) patch in place onto `data`.
///
/// On error, `data` is left unmodified (atomic copy-on-write commit).
pub fn apply_ips_patch(data: &mut Vec<u8>, patch: &[u8]) -> Result<IpsPatchStats, String> {
    if patch.len() < 4 {
        return Err("code patch is too small (missing header)".into());
    }
    if &patch[..4] == b"BPS1" {
        return apply_bps_patch(data, patch);
    }
    if patch.len() < 5 {
        return Err("IPS patch is too small (missing header)".into());
    }
    let (format, offset_len, eof_marker): (&'static str, usize, &[u8]) = match &patch[..5] {
        b"PATCH" => ("IPS", 3, b"EOF"),
        b"IPS32" => ("IPS32", 4, b"EEOF"),
        _ => {
            return Err(
                "invalid code patch header (expected 'PATCH', 'IPS32', or 'BPS1')".into(),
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

fn read_bps_vlq(patch: &[u8], pos: &mut usize, end: usize) -> Result<usize, String> {
    let mut value: u64 = 0;
    let mut shift: u64 = 1;
    loop {
        if *pos >= end {
            return Err("BPS1 patch ended unexpectedly inside VLQ integer".into());
        }
        let byte = patch[*pos] as u64;
        *pos += 1;
        value = value
            .checked_add((byte & 0x7F).checked_mul(shift).ok_or("BPS1 VLQ overflow")?)
            .ok_or("BPS1 VLQ overflow")?;
        if (byte & 0x80) != 0 {
            return usize::try_from(value).map_err(|_| "BPS1 VLQ exceeds usize".into());
        }
        shift = shift.checked_shl(7).ok_or("BPS1 VLQ shift overflow")?;
        value = value.checked_add(shift).ok_or("BPS1 VLQ bias overflow")?;
    }
}

/// Apply a BPS (`BPS1`) binary patch in place onto `data` with full CRC-32 validation.
///
/// On error, `data` is left unmodified (atomic copy-on-write commit).
pub fn apply_bps_patch(data: &mut Vec<u8>, patch: &[u8]) -> Result<IpsPatchStats, String> {
    if patch.len() < 16 || &patch[..4] != b"BPS1" {
        return Err("invalid BPS1 header or truncated footer".into());
    }
    let footer_start = patch.len() - 12;
    let expected_source_crc = u32::from_le_bytes(patch[footer_start..footer_start + 4].try_into().unwrap());
    let expected_target_crc = u32::from_le_bytes(patch[footer_start + 4..footer_start + 8].try_into().unwrap());
    let expected_patch_crc = u32::from_le_bytes(patch[footer_start + 8..footer_start + 12].try_into().unwrap());

    let actual_patch_crc = crc32_ieee(&patch[..footer_start + 8]);
    if actual_patch_crc != expected_patch_crc {
        return Err(format!(
            "BPS1 patch CRC-32 mismatch (expected 0x{expected_patch_crc:08X}, got 0x{actual_patch_crc:08X})"
        ));
    }

    let mut pos = 4usize;
    let source_size = read_bps_vlq(patch, &mut pos, footer_start)?;
    let target_size = read_bps_vlq(patch, &mut pos, footer_start)?;
    let metadata_size = read_bps_vlq(patch, &mut pos, footer_start)?;
    if pos.checked_add(metadata_size).is_none_or(|end| end > footer_start) {
        return Err("BPS1 metadata extends past patch body".into());
    }
    pos += metadata_size;

    if data.len() != source_size {
        return Err(format!(
            "BPS1 source size mismatch (patch expects {source_size} bytes, code.bin is {} bytes; this patch targets a different game region or revision)",
            data.len()
        ));
    }
    let actual_source_crc = crc32_ieee(data);
    if actual_source_crc != expected_source_crc {
        return Err(format!(
            "BPS1 source CRC-32 mismatch (patch expects 0x{expected_source_crc:08X}, code.bin is 0x{actual_source_crc:08X}; this patch targets a different game region or revision)"
        ));
    }
    if target_size > MAX_PATCHED_CODE_SIZE {
        return Err(format!(
            "BPS1 target size {target_size} exceeds limit ({MAX_PATCHED_CODE_SIZE} bytes)"
        ));
    }

    let mut out = Vec::with_capacity(target_size);
    let mut source_rel_offset: i64 = 0;
    let mut target_rel_offset: i64 = 0;
    let mut records: usize = 0;
    let mut bytes_written: usize = 0;

    while pos < footer_start {
        let cmd = read_bps_vlq(patch, &mut pos, footer_start)?;
        let action = cmd & 3;
        let length = (cmd >> 2)
            .checked_add(1)
            .ok_or("BPS1 action length overflow")?;
        if out.len().checked_add(length).is_none_or(|n| n > target_size) {
            return Err(format!(
                "BPS1 action #{records} overflows target size {target_size}"
            ));
        }
        match action {
            0 => {
                // SourceRead: copy `length` bytes from `data[out.len()..]`
                let start = out.len();
                let end = start + length;
                if end > data.len() {
                    return Err(format!(
                        "BPS1 SourceRead #{records} at 0x{start:X}+{length} exceeds source size"
                    ));
                }
                out.extend_from_slice(&data[start..end]);
            }
            1 => {
                // TargetRead: read `length` literal bytes from patch
                if pos.checked_add(length).is_none_or(|end| end > footer_start) {
                    return Err(format!(
                        "BPS1 TargetRead #{records} ({length} bytes) truncated"
                    ));
                }
                out.extend_from_slice(&patch[pos..pos + length]);
                pos += length;
                bytes_written = bytes_written.saturating_add(length);
            }
            2 => {
                // SourceCopy: copy from `data` at signed relative offset
                let raw_delta = read_bps_vlq(patch, &mut pos, footer_start)?;
                let mag = (raw_delta >> 1) as i64;
                let delta = if (raw_delta & 1) != 0 { -mag } else { mag };
                source_rel_offset = source_rel_offset
                    .checked_add(delta)
                    .ok_or("BPS1 SourceCopy offset overflow")?;
                if source_rel_offset < 0
                    || (source_rel_offset as usize)
                        .checked_add(length)
                        .is_none_or(|end| end > data.len())
                {
                    return Err(format!(
                        "BPS1 SourceCopy #{records} offset {source_rel_offset}+{length} out of bounds"
                    ));
                }
                let src = source_rel_offset as usize;
                out.extend_from_slice(&data[src..src + length]);
                source_rel_offset += length as i64;
                bytes_written = bytes_written.saturating_add(length);
            }
            3 => {
                // TargetCopy: copy byte-by-byte from `out` (supports overlapping RLE copies)
                let raw_delta = read_bps_vlq(patch, &mut pos, footer_start)?;
                let mag = (raw_delta >> 1) as i64;
                let delta = if (raw_delta & 1) != 0 { -mag } else { mag };
                target_rel_offset = target_rel_offset
                    .checked_add(delta)
                    .ok_or("BPS1 TargetCopy offset overflow")?;
                if target_rel_offset < 0 || (target_rel_offset as usize) >= out.len() {
                    return Err(format!(
                        "BPS1 TargetCopy #{records} offset {target_rel_offset} out of bounds"
                    ));
                }
                for _ in 0..length {
                    let idx = target_rel_offset as usize;
                    if idx >= out.len() {
                        return Err(format!(
                            "BPS1 TargetCopy #{records} stepped past written output"
                        ));
                    }
                    let b = out[idx];
                    out.push(b);
                    target_rel_offset += 1;
                }
                bytes_written = bytes_written.saturating_add(length);
            }
            _ => unreachable!(),
        }
        records += 1;
    }

    if out.len() != target_size {
        return Err(format!(
            "BPS1 output length mismatch (expected {target_size} bytes, produced {})",
            out.len()
        ));
    }
    let actual_target_crc = crc32_ieee(&out);
    if actual_target_crc != expected_target_crc {
        return Err(format!(
            "BPS1 target CRC-32 mismatch (expected 0x{expected_target_crc:08X}, got 0x{actual_target_crc:08X})"
        ));
    }

    let truncated = out.len() < data.len();
    *data = out;
    Ok(IpsPatchStats {
        format: "BPS1",
        records,
        bytes_written,
        truncated,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExHeaderPatchOutcome {
    pub exheader_modified: bool,
    pub companion_used: bool,
    /// Optional `(start_va, end_va)` range past `.text` containing newly patched code
    /// bytes (e.g. Luma3DS / Magikoopa `.data` code payloads).
    pub extended_code_range: Option<(u32, u32)>,
}

/// Update `exheader`'s code-segment table (`[0x10..0x40]`) after applying a code patch.
///
/// - When `companion_exheader` is provided (e.g. alongside a Luma3DS code patch),
///   ONLY the `.text`/`.ro`/`.data`/`.bss` descriptors at `[0x10..0x40]` are copied so
///   the user's original Title ID, SaveData ID, and ExtData ID are always preserved.
/// - Even without a companion `exheader.bin` (or with a Citra-style ExHeader whose
///   `.data` size was left unexpanded), `.text.size` is grown into existing `.text` page
///   padding if patched bytes were written there, and `.data.pages`/`.data.size` are grown
///   to cover `patched_code.len()` (shrinking `.bss` by the added pages).
/// - Returns any non-zero extended code byte range written past the original `.data` end
///   so static AOT discovery translates injected C++ code natively.
pub fn patch_exheader_for_code_patch(
    exheader: &mut [u8],
    companion_exheader: Option<&[u8]>,
    orig_code: &[u8],
    patched_code: &[u8],
) -> Result<ExHeaderPatchOutcome, String> {
    if exheader.len() < 0x40 {
        return Err(format!("exheader too small ({} bytes)", exheader.len()));
    }
    let read_u32 = |buf: &[u8], off: usize| -> u32 {
        u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
    };
    let write_u32 = |buf: &mut [u8], off: usize, val: u32| {
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    };

    let orig_text_addr = read_u32(exheader, 0x10);
    let orig_text_pages = read_u32(exheader, 0x14);
    let orig_ro_addr = read_u32(exheader, 0x20);
    let orig_ro_pages = read_u32(exheader, 0x24);
    let orig_data_addr = read_u32(exheader, 0x30);
    let orig_data_pages = read_u32(exheader, 0x34);

    let mut exheader_modified = false;
    let mut companion_used = false;
    if let Some(comp) = companion_exheader {
        if comp.len() < 0x40 {
            return Err(format!("companion exheader.bin too small ({} bytes)", comp.len()));
        }
        let c_text_addr = read_u32(comp, 0x10);
        let c_text_pages = read_u32(comp, 0x14);
        let c_ro_addr = read_u32(comp, 0x20);
        let c_ro_pages = read_u32(comp, 0x24);
        let c_data_addr = read_u32(comp, 0x30);
        if c_text_addr != orig_text_addr
            || c_text_pages != orig_text_pages
            || c_ro_addr != orig_ro_addr
            || c_ro_pages != orig_ro_pages
            || c_data_addr != orig_data_addr
        {
            return Err(format!(
                "companion exheader.bin segment addresses/pages do not match this dump (expected text=0x{orig_text_addr:X}/{orig_text_pages}p ro=0x{orig_ro_addr:X}/{orig_ro_pages}p data=0x{orig_data_addr:X})"
            ));
        }
        if exheader[0x10..0x40] != comp[0x10..0x40] {
            exheader[0x10..0x40].copy_from_slice(&comp[0x10..0x40]);
            exheader_modified = true;
        }
        companion_used = true;
    }

    let text_addr = read_u32(exheader, 0x10);
    let text_pages = read_u32(exheader, 0x14) as usize;
    let mut text_size = read_u32(exheader, 0x18) as usize;
    let ro_pages = read_u32(exheader, 0x24) as usize;
    let data_addr = read_u32(exheader, 0x30);
    let mut data_pages = read_u32(exheader, 0x34) as usize;
    let mut data_size = read_u32(exheader, 0x38) as usize;
    let mut bss_size = read_u32(exheader, 0x3C) as usize;

    // If the patch wrote bytes into the tail padding of `.text`'s final page
    // (e.g. a Luma3DS / Magikoopa loader stub right after vanilla `.text`),
    // expand `text_size` up to cover those written bytes (within `text_pages * 0x1000`).
    let text_page_limit = (text_pages * 0x1000).min(patched_code.len());
    if text_size < text_page_limit {
        let mut last_changed: Option<usize> = None;
        for (off, &patched_b) in patched_code
            .iter()
            .enumerate()
            .take(text_page_limit)
            .skip(text_size)
        {
            let orig_b = orig_code.get(off).copied().unwrap_or(0);
            if patched_b != orig_b {
                last_changed = Some(off);
            }
        }
        if let Some(last) = last_changed {
            let new_text_size = ((last + 4) & !3).min(text_page_limit);
            if new_text_size > text_size {
                text_size = new_text_size;
                write_u32(exheader, 0x18, text_size as u32);
                exheader_modified = true;
            }
        }
    }

    // If patched `code.bin` extends past the current `.data` page range (e.g. a user
    // dropped `citra/exheader.bin` or standalone `code.bps` without `3ds/exheader.bin`),
    // grow `.data` pages & size to cover `patched_code.len()` and shrink `.bss` accordingly.
    let data_off = (text_pages + ro_pages) * 0x1000;
    if patched_code.len() > data_off {
        let needed_data_bytes = patched_code.len() - data_off;
        let needed_data_pages = needed_data_bytes.div_ceil(0x1000);
        if needed_data_pages > data_pages {
            let added_bytes = (needed_data_pages - data_pages) * 0x1000;
            data_pages = needed_data_pages;
            write_u32(exheader, 0x34, data_pages as u32);
            bss_size = bss_size.saturating_sub(added_bytes);
            write_u32(exheader, 0x3C, bss_size as u32);
            exheader_modified = true;
        }
        if needed_data_bytes > data_size {
            data_size = needed_data_bytes;
            write_u32(exheader, 0x38, data_size as u32);
            exheader_modified = true;
        }
    }

    // Locate any newly added non-zero payload past the vanilla `.data` image
    // (contiguous with `text_addr + file_offset`, as in Magikoopa code patches).
    let orig_data_end_off = data_off + (orig_data_pages as usize) * 0x1000;
    let ext_scan_start = orig_data_end_off.min(orig_code.len());
    let extended_code_range = if data_addr == text_addr.wrapping_add(data_off as u32)
        && patched_code.len() > ext_scan_start
    {
        let tail = &patched_code[ext_scan_start..];
        if let (Some(first_rel), Some(last_rel)) = (
            tail.iter().position(|&b| b != 0),
            tail.iter().rposition(|&b| b != 0),
        ) {
            let first_off = (ext_scan_start + first_rel) & !3;
            let last_off = ((ext_scan_start + last_rel + 4) & !3).min(patched_code.len() & !3);
            if last_off > first_off {
                Some((
                    text_addr.wrapping_add(first_off as u32),
                    text_addr.wrapping_add(last_off as u32),
                ))
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    Ok(ExHeaderPatchOutcome {
        exheader_modified,
        companion_used,
        extended_code_range,
    })
}

fn parent_dir_or_dot(path: &Path) -> Option<&Path> {
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => Some(p),
        Some(_) => Some(Path::new(".")),
        None => None,
    }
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

fn find_luma_title_entry(base_dir: &Path, tid_lower: &str, file_lower: &str) -> Option<PathBuf> {
    let luma = find_case_insensitive_entry(base_dir, "luma", true)?;
    let titles = find_case_insensitive_entry(&luma, "titles", true)?;
    let title_dir = find_case_insensitive_entry(&titles, tid_lower, true)?;
    find_case_insensitive_entry(&title_dir, file_lower, false)
}

/// Auto-discover an optional Luma3DS-compatible BPS or IPS code patch next to `dump_path`.
///
/// Search order (case-insensitive, ignoring macOS `._*` AppleDouble files):
///   1. Inside `dump_path` when it is an extracted dump folder:
///      `<TITLE_ID>.bps`, `<TITLE_ID>.ips`, `code.bps`, then `code.ips`.
///   2. In the folder containing `dump_path`:
///      `<TITLE_ID>.bps`, `<TITLE_ID>.ips`, `luma/titles/<TITLE_ID>/code.bps`,
///      `luma/titles/<TITLE_ID>/code.ips`, `code.bps`, then `code.ips`.
pub fn find_code_ips_patch(dump_path: &Path, program_id: Option<u64>) -> Option<PathBuf> {
    let tid_lower = program_id.map(|id| format!("{id:016x}"));
    let tid_bps = tid_lower.as_deref().map(|t| format!("{t}.bps"));
    let tid_ips = tid_lower.as_deref().map(|t| format!("{t}.ips"));

    if dump_path.is_dir() {
        for name in [tid_bps.as_deref(), tid_ips.as_deref(), Some("code.bps"), Some("code.ips")]
            .into_iter()
            .flatten()
        {
            if let Some(found) = find_case_insensitive_entry(dump_path, name, false) {
                return Some(found);
            }
        }
    }

    let dump_dir = parent_dir_or_dot(dump_path)?;

    for name in [tid_bps.as_deref(), tid_ips.as_deref()].into_iter().flatten() {
        if let Some(found) = find_case_insensitive_entry(dump_dir, name, false) {
            return Some(found);
        }
    }
    if let Some(ref tid) = tid_lower {
        for fname in ["code.bps", "code.ips"] {
            if let Some(found) = find_luma_title_entry(dump_dir, tid, fname) {
                return Some(found);
            }
        }
    }
    for fname in ["code.bps", "code.ips"] {
        if let Some(found) = find_case_insensitive_entry(dump_dir, fname, false) {
            return Some(found);
        }
    }
    None
}

fn find_companion_exheader_in_dir(
    dir: &Path,
    is_dump_own: &dyn Fn(&Path) -> bool,
) -> Option<PathBuf> {
    for fname in COMPANION_EXHEADER_NAMES {
        if let Some(found) = find_case_insensitive_entry(dir, fname, false) {
            if !is_dump_own(&found) {
                return Some(found);
            }
        }
    }
    None
}

fn find_luma_companion_exheader(
    base_dir: &Path,
    tid_lower: &str,
    is_dump_own: &dyn Fn(&Path) -> bool,
) -> Option<PathBuf> {
    for fname in COMPANION_EXHEADER_NAMES {
        if let Some(found) = find_luma_title_entry(base_dir, tid_lower, fname) {
            if !is_dump_own(&found) {
                return Some(found);
            }
        }
    }
    None
}

/// Auto-discover an optional companion `exheader_legacy.bin` or `exheader.bin`
/// next to a discovered/explicit `code.bps` or `code.ips` patch, never picking
/// the dump folder's own vanilla `exheader.bin`.
pub fn find_companion_exheader(
    patch_path: &Path,
    dump_path: &Path,
    program_id: Option<u64>,
) -> Option<PathBuf> {
    let dump_exheader = if dump_path.is_dir() {
        find_case_insensitive_entry(dump_path, "exheader.bin", false)
    } else {
        None
    };
    let is_dump_own_exheader = |cand: &Path| -> bool {
        if let Some(ref own) = dump_exheader {
            if cand == own {
                return true;
            }
            if let (Ok(a), Ok(b)) = (fs::canonicalize(cand), fs::canonicalize(own)) {
                return a == b;
            }
        }
        false
    };

    if let Some(patch_dir) = parent_dir_or_dot(patch_path) {
        if let Some(found) = find_companion_exheader_in_dir(patch_dir, &is_dump_own_exheader) {
            return Some(found);
        }
    }
    if let Some(tid) = program_id.map(|id| format!("{id:016x}")) {
        if let Some(dump_dir) = parent_dir_or_dot(dump_path) {
            if let Some(found) =
                find_luma_companion_exheader(dump_dir, &tid, &is_dump_own_exheader)
            {
                return Some(found);
            }
        }
    }
    None
}

/// Fast check whether a `BPS1` patch matches `code_len` and `code_crc` without
/// decoding the full patch payload (still verifies the patch footer CRC-32).
pub fn bps_matches_source(patch: &[u8], code_len: usize, code_crc: u32) -> bool {
    if patch.len() < 16 || &patch[..4] != b"BPS1" {
        return false;
    }
    let footer_start = patch.len() - 12;
    let expected_source_crc =
        u32::from_le_bytes(patch[footer_start..footer_start + 4].try_into().unwrap());
    if expected_source_crc != code_crc {
        return false;
    }
    let mut pos = 4usize;
    let Ok(source_size) = read_bps_vlq(patch, &mut pos, footer_start) else {
        return false;
    };
    if source_size != code_len {
        return false;
    }
    let expected_patch_crc =
        u32::from_le_bytes(patch[footer_start + 8..footer_start + 12].try_into().unwrap());
    crc32_ieee(&patch[..footer_start + 8]) == expected_patch_crc
}

fn collect_patch_files(dir: &Path, depth: usize, out: &mut Vec<(usize, PathBuf)>) {
    if depth > 6 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut children: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    children.sort();
    for path in children {
        let Some(name) = path.file_name().map(|n| n.to_string_lossy().into_owned()) else {
            continue;
        };
        if name.starts_with("._") || name == "__MACOSX" {
            continue;
        }
        if path.is_dir() {
            collect_patch_files(&path, depth + 1, out);
        } else if path.is_file() {
            let lower = name.to_ascii_lowercase();
            if lower.ends_with(".bps") || lower.ends_with(".ips") {
                out.push((depth, path));
            }
        }
    }
}

/// Check whether `bytes` begins with a supported binary patch header
/// (`BPS1`, `PATCH`, or `IPS32`).
pub fn is_valid_patch_magic(bytes: &[u8]) -> bool {
    bytes.starts_with(b"BPS1") || bytes.starts_with(b"PATCH") || bytes.starts_with(b"IPS32")
}

fn file_has_valid_patch_magic(path: &Path) -> bool {
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    let mut head = [0u8; 5];
    let Ok(n) = f.read(&mut head) else {
        return false;
    };
    is_valid_patch_magic(&head[..n])
}

fn find_luma_title_subdir(base_dir: &Path, tid_lower: &str, dir_lower: &str) -> Option<PathBuf> {
    let luma = find_case_insensitive_entry(base_dir, "luma", true)?;
    let titles = find_case_insensitive_entry(&luma, "titles", true)?;
    let title_dir = find_case_insensitive_entry(&titles, tid_lower, true)?;
    find_case_insensitive_entry(&title_dir, dir_lower, true)
}

fn is_ctr_title_id_hex(s: &str) -> bool {
    s.len() == 16
        && s.bytes().all(|b| b.is_ascii_hexdigit())
        && s[..4].eq_ignore_ascii_case("0004")
}

fn segment_title_id(seg_lower: &str) -> Option<&str> {
    let stem = seg_lower
        .strip_suffix(".bps")
        .or_else(|| seg_lower.strip_suffix(".ips"))
        .unwrap_or(seg_lower);
    if is_ctr_title_id_hex(stem) {
        Some(stem)
    } else {
        None
    }
}

fn path_has_tid_component(path: &Path, tid_lower: &str) -> bool {
    path.components().any(|c| {
        let s = c.as_os_str().to_string_lossy().to_ascii_lowercase();
        segment_title_id(&s) == Some(tid_lower)
    })
}

fn path_targets_other_title_id(rel_path: &Path, tid_lower: &str) -> bool {
    let mut saw_other = false;
    for c in rel_path.components() {
        let s = c.as_os_str().to_string_lossy().to_ascii_lowercase();
        if let Some(found) = segment_title_id(&s) {
            if found == tid_lower {
                return false;
            }
            saw_other = true;
        }
    }
    saw_other
}

fn rel_path_targets_other_title_id(rel_lower: &str, tid_lower: &str) -> bool {
    let mut saw_other = false;
    for seg in rel_lower.split('/') {
        if let Some(found) = segment_title_id(seg) {
            if found == tid_lower {
                return false;
            }
            saw_other = true;
        }
    }
    saw_other
}

type PatchCandidateKey = (u8, u8, u8, usize, String);

fn resolve_code_patch_in_dir_labeled(
    dir: &Path,
    source_label: &str,
    code: &[u8],
    program_id: Option<u64>,
) -> Result<PathBuf, String> {
    let mut candidates = Vec::new();
    collect_patch_files(dir, 0, &mut candidates);
    if candidates.is_empty() {
        return Err(format!(
            "no .bps or .ips code patch found inside '{source_label}'"
        ));
    }

    let code_crc = crc32_ieee(code);
    let tid_lower = program_id.map(|id| format!("{id:016x}"));
    let mut bps_checked: usize = 0;
    let mut skipped_other_tid_ips: usize = 0;
    let mut bps_matches: Vec<(PatchCandidateKey, PathBuf)> = Vec::new();
    let mut ips_fallback: Vec<(PatchCandidateKey, PathBuf)> = Vec::new();

    for (depth, path) in candidates {
        let rel_path = path.strip_prefix(dir).unwrap_or(&path);
        let fname = path
            .file_name()
            .map(|n| n.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        let parent = path
            .parent()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        let parent_rank: u8 = match parent.as_str() {
            "3ds" => 0,
            "citra" => 1,
            _ => 2,
        };
        let tid_rank: u8 = match tid_lower.as_deref() {
            Some(tid) if path_has_tid_component(rel_path, tid) => 0,
            _ => 1,
        };
        if fname.ends_with(".bps") {
            bps_checked += 1;
            if let Ok(bytes) = fs::read(&path) {
                if bps_matches_source(&bytes, code.len(), code_crc) {
                    let is_primary = fname == "code.bps"
                        || tid_lower
                            .as_deref()
                            .is_some_and(|t| fname == format!("{t}.bps"));
                    let name_rank: u8 = if is_primary { 0 } else { 1 };
                    let key = (
                        tid_rank,
                        name_rank,
                        parent_rank,
                        depth,
                        path.to_string_lossy().into_owned(),
                    );
                    bps_matches.push((key, path));
                }
            }
        } else if fname.ends_with(".ips") && file_has_valid_patch_magic(&path) {
            // IPS patches carry no source checksum: never apply an IPS whose path
            // explicitly scopes it to a different 3DS Title ID (region or title).
            if let Some(tid) = tid_lower.as_deref() {
                if path_targets_other_title_id(rel_path, tid) {
                    skipped_other_tid_ips += 1;
                    continue;
                }
            }
            let is_primary = fname == "code.ips"
                || tid_lower
                    .as_deref()
                    .is_some_and(|t| fname == format!("{t}.ips"));
            let name_rank: u8 = if is_primary { 0 } else { 1 };
            let key = (
                tid_rank,
                name_rank,
                parent_rank,
                depth,
                path.to_string_lossy().into_owned(),
            );
            ips_fallback.push((key, path));
        }
    }

    if !bps_matches.is_empty() {
        bps_matches.sort_by(|a, b| a.0.cmp(&b.0));
        return Ok(bps_matches.remove(0).1);
    }
    if bps_checked == 0
        && !ips_fallback.is_empty()
        && (ips_fallback.len() == 1
            || ips_fallback.iter().any(|((tr, _, _, _, _), _)| *tr == 0)
            || ips_fallback.iter().all(|((_, _, _, d, _), _)| *d == 0))
    {
        ips_fallback.sort_by(|a, b| a.0.cmp(&b.0));
        return Ok(ips_fallback.remove(0).1);
    }
    if bps_checked > 0 {
        let tid_note = program_id
            .map(|id| format!(", title {id:016X}"))
            .unwrap_or_default();
        let noun = if bps_checked == 1 {
            ".bps patch"
        } else {
            ".bps patches"
        };
        return Err(format!(
            "none of the {bps_checked} {noun} in '{source_label}' match this dump's code.bin ({} bytes, CRC-32 0x{code_crc:08X}{tid_note}); this patch likely targets a different game region or revision",
            code.len()
        ));
    }
    if skipped_other_tid_ips > 0 && ips_fallback.is_empty() {
        let tid_hex = program_id
            .map(|id| format!("{id:016X}"))
            .unwrap_or_default();
        return Err(format!(
            "no .ips patch in '{source_label}' matches this dump's title ID ({tid_hex}); the available .ips patches target a different game region or title"
        ));
    }
    Err(format!(
        "multiple .ips patches found in '{source_label}' and none matched this dump's title ID; pass the specific .ips file directly"
    ))
}

/// Select the matching `.bps` (or fallback `.ips`) code patch inside a mod directory.
///
/// For multi-revision mod archives (e.g. `v100/3ds/code.bps`, `v101/3ds/code.bps`,
/// `v110/3ds/code.bps`), inspects each `.bps` header's `source_size` and IEEE CRC-32
/// against `code` so the exact revision for the user's dump is selected automatically.
/// Among matching `.bps` files, prefers exact `program_id` directories (if known),
/// `code.bps` over variant names, and `3ds/` over `citra/`, then shallower depth
/// and lexicographical order.
pub fn resolve_code_patch_in_dir_for_program(
    dir: &Path,
    code: &[u8],
    program_id: Option<u64>,
) -> Result<PathBuf, String> {
    resolve_code_patch_in_dir_labeled(dir, &dir.display().to_string(), code, program_id)
}

/// Select the matching `.bps` (or fallback `.ips`) code patch inside a mod directory.
pub fn resolve_code_patch_in_dir(dir: &Path, code: &[u8]) -> Result<PathBuf, String> {
    resolve_code_patch_in_dir_for_program(dir, code, None)
}

#[derive(Debug)]
struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create(tag: &str) -> Result<Self, String> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "starboard_patch_{tag}_{}_{}_{}",
            std::process::id(),
            nanos,
            seq
        ));
        fs::create_dir_all(&path)
            .map_err(|e| format!("create temp dir {}: {e}", path.display()))?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Fully resolved code patch (from a flat file, extracted mod folder, or `.zip`/`.7z`
/// archive), together with any optional companion `exheader_legacy.bin`/`exheader.bin`
/// and companion RomFS overlay files.
#[derive(Debug)]
pub struct ResolvedCodePatch {
    /// Clean human-readable patch/mod name (archive stem, folder name, or patch filename).
    pub name: String,
    /// Forward-slash relative path of the applied `.bps`/`.ips` file.
    pub patch_file: String,
    /// Basename of the applied `.bps`/`.ips` file (e.g. `"code.bps"`).
    pub patch_filename: String,
    /// Patch variant label (`"base"` or `"hd_hud"`).
    pub variant: String,
    /// Raw `.bps` / `.ips` / `IPS32` bytes.
    pub patch_bytes: Vec<u8>,
    /// Optional companion `exheader_legacy.bin` / `exheader.bin` bytes for safe segment-table merging.
    pub companion_exheader: Option<Vec<u8>>,
    /// Companion RomFS overlay files as `(relative_unix_path, host_source_path)`.
    pub romfs_overlays: Vec<(String, PathBuf)>,
    /// Companion code-patch-scoped texture pack files as `(relative_unix_path, host_source_path)`.
    pub texture_overlays: Vec<(String, PathBuf)>,
    /// Display name of any sibling companion RomFS overlay archive/folder auto-paired with this patch.
    pub companion_romfs_source: Option<String>,
    /// Keeps any temporary archive extraction directories alive until dropped.
    _temp_dirs: Vec<TempDirGuard>,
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
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

impl ResolvedCodePatch {
    /// Format the `game/patches/code_patch/patch.json` metadata manifest.
    pub fn format_patch_json(&self, ips_sha256: &str) -> String {
        format!(
            "{{\n\
             \x20 \"name\": {},\n\
             \x20 \"patch_file\": {},\n\
             \x20 \"ips_sha256\": {},\n\
             \x20 \"variant\": {},\n\
             \x20 \"has_romfs\": {}\n\
             }}\n",
            json_escape(&self.name),
            json_escape(&self.patch_file),
            json_escape(ips_sha256),
            json_escape(&self.variant),
            if self.romfs_overlays.is_empty() {
                "false"
            } else {
                "true"
            },
        )
    }
}

/// Whether `label` names an HD HUD patch variant (e.g. `*_plus_hd_hud` or `hd-hud`).
pub fn is_hd_hud_label(label: &str) -> bool {
    let norm: String = label
        .chars()
        .map(|c| match c {
            '-' | ' ' | '.' => '_',
            other => other.to_ascii_lowercase(),
        })
        .collect();
    norm.contains("hd_hud") || norm.contains("hdhud")
}

fn looks_like_release_bundle_archive_name(fname_lower: &str) -> bool {
    (fname_lower.ends_with(".zip") || fname_lower.ends_with(".7z"))
        && fname_lower.contains("-switch-")
        && (fname_lower.contains("-windows-")
            || fname_lower.contains("-macos-")
            || fname_lower.contains("-linux-"))
}

fn is_ignored_zip_path(rel: &str) -> bool {
    rel.split('/')
        .any(|seg| seg == "__MACOSX" || seg == ".DS_Store" || seg.starts_with("._"))
}

fn has_rom_or_bundle_extension(lower_rel: &str) -> bool {
    for ext in [
        ".3ds", ".cci", ".cia", ".cxi", ".nro", ".exe", ".dmg", ".iso",
    ] {
        if lower_rel.ends_with(ext) {
            return true;
        }
    }
    lower_rel.split('/').any(|seg| seg.ends_with(".app"))
}

fn rel_path_is_layout_file(lower_rel: &str) -> bool {
    let mut parts = lower_rel.rsplit('/');
    let Some(file_name) = parts.next() else {
        return false;
    };
    if file_name.is_empty() {
        return false;
    }
    parts.any(|seg| seg == "layout")
}

/// Whether `overlays` contains at least one RomFS `layout/` overlay file
/// (required by `hd_hud` code-patch variants to avoid crashing on load).
pub fn has_layout_overlay(overlays: &[(String, PathBuf)]) -> bool {
    overlays.iter().any(|(rel, _)| {
        let lower = rel.to_ascii_lowercase();
        lower.starts_with("layout/") || lower.contains("/layout/")
    })
}

/// Actionable error message when an `hd_hud` code patch has no matching
/// companion RomFS `layout/` assets inside or alongside it.
pub fn missing_hd_hud_overlay_error(patch_name: &str) -> String {
    format!(
        "code patch '{patch_name}' is an HD HUD variant, which requires companion RomFS layout \
         assets (romfs/layout/...), but none were found inside the patch or alongside it.\n\
         Installing an HD HUD code patch without its matching layout files causes the game to \
         crash on load.\n\
         Use the standard (non-HD-HUD) code patch archive instead (recommended for Starboard's \
         native widescreen HUD), or place the companion RomFS layout archive (.7z/.zip) or \
         romfs/ folder next to this patch and run setup again."
    )
}

/// Fast Central-Directory-only check whether `zip_path` is a code patch `.zip`
/// archive (contains `.bps`/`.ips` entries and NEVER contains `.3ds`/`.cci`/`.cia`/`.cxi`
/// ROM images or Switch release executables).
pub fn looks_like_code_patch_zip(zip_path: &Path) -> bool {
    if !zip_path.is_file() {
        return false;
    }
    let Some(fname) = zip_path.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()) else {
        return false;
    };
    if fname.starts_with("._")
        || fname.starts_with('.')
        || !fname.ends_with(".zip")
        || looks_like_release_bundle_archive_name(&fname)
    {
        return false;
    }
    let Ok(archive) = ZipArchive::open(zip_path) else {
        return false;
    };
    let mut has_patch = false;
    for ent in archive.entries() {
        let Ok(Some(rel)) = sanitize_zip_rel_path(&ent.name) else {
            continue;
        };
        if is_ignored_zip_path(&rel) {
            continue;
        }
        let lower = rel.to_ascii_lowercase();
        if has_rom_or_bundle_extension(&lower) {
            return false;
        }
        if !ent.is_dir && !ent.encrypted && (lower.ends_with(".bps") || lower.ends_with(".ips")) {
            has_patch = true;
        }
    }
    has_patch
}

/// Fast header-only check whether `archive_path` is a code patch `.7z` archive
/// (contains `.bps`/`.ips` entries and NEVER contains `.3ds`/`.cci`/`.cia`/`.cxi`
/// ROM images or Switch release executables).
pub fn looks_like_code_patch_7z(archive_path: &Path) -> bool {
    if !archive_path.is_file() {
        return false;
    }
    let Some(fname) = archive_path
        .file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
    else {
        return false;
    };
    if fname.starts_with("._")
        || fname.starts_with('.')
        || !fname.ends_with(".7z")
        || looks_like_release_bundle_archive_name(&fname)
    {
        return false;
    }
    let Ok(archive) = SevenZArchive::open(archive_path) else {
        return false;
    };
    let mut has_patch = false;
    for ent in archive.entries() {
        let Ok(Some(rel)) = sanitize_zip_rel_path(&ent.name) else {
            continue;
        };
        if is_ignored_zip_path(&rel) {
            continue;
        }
        let lower = rel.to_ascii_lowercase();
        if has_rom_or_bundle_extension(&lower) {
            return false;
        }
        if !ent.is_dir && !ent.encrypted && (lower.ends_with(".bps") || lower.ends_with(".ips")) {
            has_patch = true;
        }
    }
    has_patch
}

/// Fast header-only check whether `archive_path` is a code patch `.zip` or `.7z` archive.
pub fn looks_like_code_patch_archive(archive_path: &Path) -> bool {
    let ext = archive_path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "zip" => looks_like_code_patch_zip(archive_path),
        "7z" => looks_like_code_patch_7z(archive_path),
        _ => false,
    }
}

/// Fast header-only check whether `archive_path` is a standalone companion RomFS
/// layout archive (`.zip` or `.7z` containing `romfs/layout/...` or `layout/...`
/// files, and NO `.bps`/`.ips` code patches or ROM/release files).
pub fn looks_like_companion_romfs_archive(archive_path: &Path) -> bool {
    if !archive_path.is_file() {
        return false;
    }
    let Some(fname) = archive_path
        .file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
    else {
        return false;
    };
    if fname.starts_with("._")
        || fname.starts_with('.')
        || looks_like_release_bundle_archive_name(&fname)
    {
        return false;
    }
    if fname.ends_with(".zip") {
        let Ok(archive) = ZipArchive::open(archive_path) else {
            return false;
        };
        let mut has_layout = false;
        for ent in archive.entries() {
            let Ok(Some(rel)) = sanitize_zip_rel_path(&ent.name) else {
                continue;
            };
            if is_ignored_zip_path(&rel) {
                continue;
            }
            let lower = rel.to_ascii_lowercase();
            if has_rom_or_bundle_extension(&lower)
                || lower.ends_with(".bps")
                || lower.ends_with(".ips")
            {
                return false;
            }
            if !ent.is_dir && !ent.encrypted && rel_path_is_layout_file(&lower) {
                has_layout = true;
            }
        }
        return has_layout;
    }
    if fname.ends_with(".7z") {
        let Ok(archive) = SevenZArchive::open(archive_path) else {
            return false;
        };
        let mut has_layout = false;
        for ent in archive.entries() {
            let Ok(Some(rel)) = sanitize_zip_rel_path(&ent.name) else {
                continue;
            };
            if is_ignored_zip_path(&rel) {
                continue;
            }
            let lower = rel.to_ascii_lowercase();
            if has_rom_or_bundle_extension(&lower)
                || lower.ends_with(".bps")
                || lower.ends_with(".ips")
            {
                return false;
            }
            if !ent.is_dir && !ent.encrypted && rel_path_is_layout_file(&lower) {
                has_layout = true;
            }
        }
        return has_layout;
    }
    false
}

fn is_extracted_3ds_dump(dir: &Path) -> bool {
    dir.is_dir()
        && dir.join("code.bin").is_file()
        && dir.join("exheader.bin").is_file()
        && dir.join("romfs.bin").is_file()
        && dir.join("exefs").join("icon").is_file()
}

/// Whether `path` appears to be a code patch file (`.bps`/`.ips`), a code patch
/// `.zip`/`.7z` archive, or an extracted code patch folder (not a 3DS game dump).
pub fn looks_like_code_patch_path(path: &Path) -> bool {
    if path.is_file() {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        return match ext.as_str() {
            "bps" => true,
            "ips" => file_has_valid_patch_magic(path),
            "zip" => looks_like_code_patch_zip(path),
            "7z" => looks_like_code_patch_7z(path),
            _ => false,
        };
    }
    if path.is_dir() && !is_extracted_3ds_dump(path) {
        let mut found = Vec::new();
        collect_patch_files(path, 0, &mut found);
        return found.iter().any(|(_, p)| file_has_valid_patch_magic(p));
    }
    false
}

fn looks_like_structural_patch_dir(name_lower: &str) -> bool {
    if matches!(
        name_lower,
        "luma" | "titles" | "3ds" | "citra" | "romfs" | "layout" | "exefs"
    ) {
        return true;
    }
    if let Some(rest) = name_lower.strip_prefix('v') {
        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
            return true;
        }
    }
    false
}

fn unwrap_single_wrapper_dir(root: &Path) -> PathBuf {
    let mut cur = root.to_path_buf();
    for _ in 0..2 {
        let Ok(entries) = fs::read_dir(&cur) else {
            break;
        };
        let mut visible: Vec<PathBuf> = Vec::new();
        for ent in entries.flatten() {
            let name = ent.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') || name == "__MACOSX" {
                continue;
            }
            visible.push(ent.path());
        }
        if visible.len() == 1 && visible[0].is_dir() {
            let child_lower = visible[0]
                .file_name()
                .map(|n| n.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            if !looks_like_structural_patch_dir(&child_lower) {
                cur = visible.remove(0);
                continue;
            }
        }
        break;
    }
    cur
}

fn path_to_unix_rel(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

fn collect_overlay_tree(
    dir: &Path,
    prefix: &str,
    out: &mut BTreeMap<String, PathBuf>,
) -> Result<(), String> {
    let entries = fs::read_dir(dir).map_err(|e| format!("read {}: {e}", dir.display()))?;
    let mut children: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    children.sort();
    for path in children {
        let Some(name) = path.file_name().map(|n| n.to_string_lossy().into_owned()) else {
            continue;
        };
        if name.starts_with("._") || name == ".DS_Store" || name == "__MACOSX" {
            continue;
        }
        let rel = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            collect_overlay_tree(&path, &rel, out)?;
        } else if meta.is_file() {
            out.insert(rel, path);
        }
    }
    Ok(())
}

fn ancestor_chain(root: &Path, leaf: &Path) -> Vec<PathBuf> {
    let mut chain = Vec::new();
    let mut cur = leaf;
    loop {
        chain.push(cur.to_path_buf());
        if cur == root {
            break;
        }
        match cur.parent() {
            Some(p) if !p.as_os_str().is_empty() && p.starts_with(root) => cur = p,
            _ => break,
        }
    }
    chain.reverse();
    chain
}

fn find_companion_exheader_in_mod_root(
    effective_root: &Path,
    patch_path: &Path,
    dump_path: Option<&Path>,
    program_id: Option<u64>,
) -> Option<PathBuf> {
    let dump_exheader = dump_path
        .filter(|d| d.is_dir())
        .and_then(|d| find_case_insensitive_entry(d, "exheader.bin", false));
    let is_dump_own = |cand: &Path| -> bool {
        if let Some(ref own) = dump_exheader {
            if cand == own {
                return true;
            }
            if let (Ok(a), Ok(b)) = (fs::canonicalize(cand), fs::canonicalize(own)) {
                return a == b;
            }
        }
        false
    };

    if let Some(patch_dir) = patch_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        // Walk from most specific (patch_dir) up to effective_root.
        let mut chain = ancestor_chain(effective_root, patch_dir);
        chain.reverse();
        for dir in chain {
            if let Some(found) = find_companion_exheader_in_dir(&dir, &is_dump_own) {
                return Some(found);
            }
        }
    }
    if let Some(tid) = program_id.map(|id| format!("{id:016x}")) {
        if let Some(found) = find_luma_companion_exheader(effective_root, &tid, &is_dump_own) {
            return Some(found);
        }
    }
    None
}

fn collect_romfs_overlays_in_mod_root(
    effective_root: &Path,
    patch_path: &Path,
    program_id: Option<u64>,
    hd_hud_hint: bool,
) -> Result<Vec<(String, PathBuf)>, String> {
    let mut overlays: BTreeMap<String, PathBuf> = BTreeMap::new();
    let patch_dir = patch_path.parent().unwrap_or(effective_root);
    let chain = ancestor_chain(effective_root, patch_dir);

    for dir in &chain {
        if let Some(romfs_dir) = find_case_insensitive_entry(dir, "romfs", true) {
            collect_overlay_tree(&romfs_dir, "", &mut overlays)?;
        }
        if let Some(layout_dir) = find_case_insensitive_entry(dir, "layout", true) {
            collect_overlay_tree(&layout_dir, "layout", &mut overlays)?;
        }
    }
    if let Some(tid) = program_id.map(|id| format!("{id:016x}")) {
        if let Some(luma_romfs) = find_luma_title_subdir(effective_root, &tid, "romfs") {
            collect_overlay_tree(&luma_romfs, "", &mut overlays)?;
        }
    }
    if hd_hud_hint {
        if let Ok(entries) = fs::read_dir(effective_root) {
            let mut dirs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            dirs.sort();
            for child in dirs {
                let cname = child
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                if !is_hd_hud_label(&cname) {
                    continue;
                }
                if let Some(romfs_dir) = find_case_insensitive_entry(&child, "romfs", true) {
                    collect_overlay_tree(&romfs_dir, "", &mut overlays)?;
                }
                if let Some(layout_dir) = find_case_insensitive_entry(&child, "layout", true) {
                    collect_overlay_tree(&layout_dir, "layout", &mut overlays)?;
                }
            }
        }
    }
    Ok(overlays.into_iter().collect())
}

fn collect_texture_overlays_in_mod_root(
    effective_root: &Path,
    patch_path: &Path,
    program_id: Option<u64>,
) -> Result<Vec<(String, PathBuf)>, String> {
    let mut textures: BTreeMap<String, PathBuf> = BTreeMap::new();
    let patch_dir = patch_path.parent().unwrap_or(effective_root);
    let chain = ancestor_chain(effective_root, patch_dir);

    for dir in &chain {
        if let Some(tex_dir) = find_case_insensitive_entry(dir, "textures", true) {
            collect_overlay_tree(&tex_dir, "", &mut textures)?;
        }
    }
    if let Some(tid) = program_id.map(|id| format!("{id:016x}")) {
        if let Some(luma_tex) = find_luma_title_subdir(effective_root, &tid, "textures") {
            collect_overlay_tree(&luma_tex, "", &mut textures)?;
        }
    }
    Ok(textures.into_iter().collect())
}

fn build_resolved_patch_from_dir(
    root: &Path,
    outer_name: Option<&str>,
    source_label: Option<&str>,
    dump_path: Option<&Path>,
    code: &[u8],
    program_id: Option<u64>,
    temp_guard: Option<TempDirGuard>,
) -> Result<ResolvedCodePatch, String> {
    let effective_root = unwrap_single_wrapper_dir(root);
    let label_owned = source_label
        .map(|s| s.to_string())
        .unwrap_or_else(|| effective_root.display().to_string());
    let patch_path =
        resolve_code_patch_in_dir_labeled(&effective_root, &label_owned, code, program_id)?;
    let patch_bytes = fs::read(&patch_path)
        .map_err(|e| format!("read code patch {}: {e}", patch_path.display()))?;
    let patch_filename = patch_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "code.bps".to_string());
    let patch_file = path_to_unix_rel(&effective_root, &patch_path);

    let inner_dir_name = effective_root
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let dir_name = outer_name
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            root.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| patch_filename.clone())
        });
    let is_generic_name = matches!(
        dir_name.to_ascii_lowercase().as_str(),
        "patch" | "patches" | "mod" | "mods" | "luma"
    );
    let name = if is_generic_name && effective_root != root && !inner_dir_name.is_empty() {
        inner_dir_name.clone()
    } else {
        dir_name
    };

    let hd_hud_hint = is_hd_hud_label(&name)
        || is_hd_hud_label(&inner_dir_name)
        || is_hd_hud_label(&patch_file);

    let companion_exheader = find_companion_exheader_in_mod_root(
        &effective_root,
        &patch_path,
        dump_path,
        program_id,
    )
    .map(|p| fs::read(&p).map_err(|e| format!("read companion exheader {}: {e}", p.display())))
    .transpose()?;

    let romfs_overlays = collect_romfs_overlays_in_mod_root(
        &effective_root,
        &patch_path,
        program_id,
        hd_hud_hint,
    )?;
    let texture_overlays =
        collect_texture_overlays_in_mod_root(&effective_root, &patch_path, program_id)?;

    let variant = if hd_hud_hint { "hd_hud" } else { "base" }.to_string();

    Ok(ResolvedCodePatch {
        name,
        patch_file,
        patch_filename,
        variant,
        patch_bytes,
        companion_exheader,
        romfs_overlays,
        texture_overlays,
        companion_romfs_source: None,
        _temp_dirs: temp_guard.into_iter().collect(),
    })
}

fn build_resolved_patch_from_flat_file(
    patch_path: &Path,
    dump_path: Option<&Path>,
    program_id: Option<u64>,
) -> Result<ResolvedCodePatch, String> {
    let patch_bytes = fs::read(patch_path)
        .map_err(|e| format!("read code patch {}: {e}", patch_path.display()))?;
    let patch_filename = patch_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| patch_path.display().to_string());

    let companion_exheader = match dump_path {
        Some(dp) => find_companion_exheader(patch_path, dp, program_id),
        None => parent_dir_or_dot(patch_path).and_then(|dir| {
            find_companion_exheader_in_dir(dir, &|_| false).or_else(|| {
                program_id
                    .map(|id| format!("{id:016x}"))
                    .and_then(|tid| find_luma_companion_exheader(dir, &tid, &|_| false))
            })
        }),
    }
    .map(|p| fs::read(&p).map_err(|e| format!("read companion exheader {}: {e}", p.display())))
    .transpose()?;

    // Collect companion `romfs/` only when a sibling `romfs/` directory exists
    // right alongside the patch (e.g. `luma/titles/<TITLE_ID>/romfs/`).
    let mut overlays: BTreeMap<String, PathBuf> = BTreeMap::new();
    if let Some(patch_dir) = parent_dir_or_dot(patch_path) {
        if let Some(romfs_dir) = find_case_insensitive_entry(patch_dir, "romfs", true) {
            collect_overlay_tree(&romfs_dir, "", &mut overlays)?;
        }
        if let Some(tid) = program_id.map(|id| format!("{id:016x}")) {
            if let Some(luma_romfs) = find_luma_title_subdir(patch_dir, &tid, "romfs") {
                collect_overlay_tree(&luma_romfs, "", &mut overlays)?;
            }
        }
    }

    let variant = if is_hd_hud_label(&patch_filename) {
        "hd_hud"
    } else {
        "base"
    }
    .to_string();

    let mut texture_overlays: BTreeMap<String, PathBuf> = BTreeMap::new();
    if let Some(patch_dir) = parent_dir_or_dot(patch_path) {
        if let Some(tid) = program_id.map(|id| format!("{id:016x}")) {
            if let Some(luma_tex) = find_luma_title_subdir(patch_dir, &tid, "textures") {
                collect_overlay_tree(&luma_tex, "", &mut texture_overlays)?;
            }
        }
    }

    Ok(ResolvedCodePatch {
        name: patch_filename.clone(),
        patch_file: patch_filename.clone(),
        patch_filename,
        variant,
        patch_bytes,
        companion_exheader,
        romfs_overlays: overlays.into_iter().collect(),
        texture_overlays: texture_overlays.into_iter().collect(),
        companion_romfs_source: None,
        _temp_dirs: Vec::new(),
    })
}

/// Fast pre-check for auto-discovered `.zip` archives: tests `.bps` entries in
/// memory against `code.len()` + IEEE CRC-32 before extracting anything to disk.
fn zip_patch_matches_code(zip_path: &Path, code: &[u8], program_id: Option<u64>) -> bool {
    if !looks_like_code_patch_zip(zip_path) {
        return false;
    }
    let Ok(mut archive) = ZipArchive::open(zip_path) else {
        return false;
    };
    let code_crc = crc32_ieee(code);
    let tid_lower = program_id.map(|id| format!("{id:016x}"));

    let mut bps_indices: Vec<usize> = Vec::new();
    let mut ips_entries: Vec<(usize, String)> = Vec::new();
    for (idx, ent) in archive.entries().iter().enumerate() {
        if ent.is_dir || ent.encrypted {
            continue;
        }
        let Ok(Some(rel)) = sanitize_zip_rel_path(&ent.name) else {
            continue;
        };
        if is_ignored_zip_path(&rel) {
            continue;
        }
        let lower = rel.to_ascii_lowercase();
        if lower.ends_with(".bps") {
            bps_indices.push(idx);
        } else if lower.ends_with(".ips") {
            ips_entries.push((idx, lower));
        }
    }

    if !bps_indices.is_empty() {
        for idx in bps_indices {
            if let Ok(bytes) = archive.read_entry(idx, MAX_PATCH_FILE_BYTES) {
                if bps_matches_source(&bytes, code.len(), code_crc) {
                    return true;
                }
            }
        }
        return false;
    }

    // IPS-only ZIP: accept if at least one valid IPS entry exists (excluding any
    // entry explicitly scoped to another 3DS Title ID) and either there is only
    // one IPS, one matches the dump's Title ID, or all are top-level.
    let mut valid_ips: Vec<String> = Vec::new();
    for (idx, lower) in ips_entries {
        if let Some(ref tid) = tid_lower {
            if rel_path_targets_other_title_id(&lower, tid) {
                continue;
            }
        }
        if let Ok(bytes) = archive.read_entry(idx, MAX_PATCH_FILE_BYTES) {
            if is_valid_patch_magic(&bytes) {
                valid_ips.push(lower);
            }
        }
    }
    if valid_ips.is_empty() {
        return false;
    }
    if valid_ips.len() == 1 {
        return true;
    }
    if let Some(ref tid) = tid_lower {
        if valid_ips.iter().any(|p| p.contains(tid)) {
            return true;
        }
    }
    valid_ips.iter().all(|p| !p.contains('/'))
}

fn resolve_code_patch_zip(
    zip_path: &Path,
    dump_path: Option<&Path>,
    code: &[u8],
    program_id: Option<u64>,
) -> Result<ResolvedCodePatch, String> {
    let mut archive = ZipArchive::open(zip_path)?;
    let mut has_patch = false;
    for ent in archive.entries() {
        let Ok(Some(rel)) = sanitize_zip_rel_path(&ent.name) else {
            continue;
        };
        if is_ignored_zip_path(&rel) {
            continue;
        }
        let lower = rel.to_ascii_lowercase();
        if has_rom_or_bundle_extension(&lower) {
            return Err(format!(
                "{} looks like a game ROM or release archive rather than a code patch ZIP",
                zip_path.display()
            ));
        }
        if !ent.is_dir && !ent.encrypted && (lower.ends_with(".bps") || lower.ends_with(".ips")) {
            has_patch = true;
        }
    }
    if !has_patch {
        return Err(format!(
            "no .bps or .ips code patch found inside {}",
            zip_path.display()
        ));
    }

    let guard = TempDirGuard::create("zip")?;
    archive.extract_to_dir(guard.path(), MAX_PATCH_ARCHIVE_TOTAL_BYTES)?;
    let stem = zip_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned());
    let zip_label = zip_path.display().to_string();
    let root = guard.path().to_path_buf();
    build_resolved_patch_from_dir(
        &root,
        stem.as_deref(),
        Some(&zip_label),
        dump_path,
        code,
        program_id,
        Some(guard),
    )
}

/// Fast pre-check for auto-discovered `.7z` archives: tests `.bps` entries in
/// memory against `code.len()` + IEEE CRC-32 before extracting anything to disk.
fn sevenz_patch_matches_code(archive_path: &Path, code: &[u8], program_id: Option<u64>) -> bool {
    if !looks_like_code_patch_7z(archive_path) {
        return false;
    }
    let Ok(mut archive) = SevenZArchive::open(archive_path) else {
        return false;
    };
    let code_crc = crc32_ieee(code);
    let tid_lower = program_id.map(|id| format!("{id:016x}"));

    let mut bps_indices: Vec<usize> = Vec::new();
    let mut ips_entries: Vec<(usize, String)> = Vec::new();
    for (idx, ent) in archive.entries().iter().enumerate() {
        if ent.is_dir || ent.encrypted {
            continue;
        }
        let Ok(Some(rel)) = sanitize_zip_rel_path(&ent.name) else {
            continue;
        };
        if is_ignored_zip_path(&rel) {
            continue;
        }
        let lower = rel.to_ascii_lowercase();
        if lower.ends_with(".bps") {
            bps_indices.push(idx);
        } else if lower.ends_with(".ips") {
            ips_entries.push((idx, lower));
        }
    }

    if !bps_indices.is_empty() {
        for idx in bps_indices {
            if let Ok(bytes) = archive.read_entry(idx, MAX_PATCH_FILE_BYTES) {
                if bps_matches_source(&bytes, code.len(), code_crc) {
                    return true;
                }
            }
        }
        return false;
    }

    let mut valid_ips: Vec<String> = Vec::new();
    for (idx, lower) in ips_entries {
        if let Some(ref tid) = tid_lower {
            if rel_path_targets_other_title_id(&lower, tid) {
                continue;
            }
        }
        if let Ok(bytes) = archive.read_entry(idx, MAX_PATCH_FILE_BYTES) {
            if is_valid_patch_magic(&bytes) {
                valid_ips.push(lower);
            }
        }
    }
    if valid_ips.is_empty() {
        return false;
    }
    if valid_ips.len() == 1 {
        return true;
    }
    if let Some(ref tid) = tid_lower {
        if valid_ips.iter().any(|p| p.contains(tid)) {
            return true;
        }
    }
    valid_ips.iter().all(|p| !p.contains('/'))
}

fn resolve_code_patch_7z(
    archive_path: &Path,
    dump_path: Option<&Path>,
    code: &[u8],
    program_id: Option<u64>,
) -> Result<ResolvedCodePatch, String> {
    let mut archive = SevenZArchive::open(archive_path)?;
    let mut has_patch = false;
    for ent in archive.entries() {
        let Ok(Some(rel)) = sanitize_zip_rel_path(&ent.name) else {
            continue;
        };
        if is_ignored_zip_path(&rel) {
            continue;
        }
        let lower = rel.to_ascii_lowercase();
        if has_rom_or_bundle_extension(&lower) {
            return Err(format!(
                "{} looks like a game ROM or release archive rather than a code patch 7z",
                archive_path.display()
            ));
        }
        if !ent.is_dir && !ent.encrypted && (lower.ends_with(".bps") || lower.ends_with(".ips")) {
            has_patch = true;
        }
    }
    if !has_patch {
        return Err(format!(
            "no .bps or .ips code patch found inside {}",
            archive_path.display()
        ));
    }

    let guard = TempDirGuard::create("7z")?;
    archive.extract_to_dir(guard.path(), MAX_PATCH_ARCHIVE_TOTAL_BYTES)?;
    let stem = archive_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned());
    let archive_label = archive_path.display().to_string();
    let root = guard.path().to_path_buf();
    build_resolved_patch_from_dir(
        &root,
        stem.as_deref(),
        Some(&archive_label),
        dump_path,
        code,
        program_id,
        Some(guard),
    )
}

fn collect_romfs_overlays_from_companion_dir(
    root: &Path,
    program_id: Option<u64>,
) -> Result<BTreeMap<String, PathBuf>, String> {
    let effective = unwrap_single_wrapper_dir(root);
    let mut overlays: BTreeMap<String, PathBuf> = BTreeMap::new();
    if let Some(romfs_dir) = find_case_insensitive_entry(&effective, "romfs", true) {
        collect_overlay_tree(&romfs_dir, "", &mut overlays)?;
    }
    if let Some(layout_dir) = find_case_insensitive_entry(&effective, "layout", true) {
        collect_overlay_tree(&layout_dir, "layout", &mut overlays)?;
    }
    if let Some(tid) = program_id.map(|id| format!("{id:016x}")) {
        if let Some(luma_romfs) = find_luma_title_subdir(&effective, &tid, "romfs") {
            collect_overlay_tree(&luma_romfs, "", &mut overlays)?;
        }
    }
    Ok(overlays)
}

fn map_has_layout_overlay(map: &BTreeMap<String, PathBuf>) -> bool {
    map.keys().any(|rel| {
        let lower = rel.to_ascii_lowercase();
        lower.starts_with("layout/") || lower.contains("/layout/")
    })
}

fn companion_name_rank(name_lower: &str) -> u8 {
    if name_lower.contains("switch") || name_lower.contains("nintendo") {
        0
    } else if name_lower.contains("xbox") || name_lower.contains("playstation") {
        2
    } else {
        1
    }
}

fn merge_companion_overlays(
    resolved: &mut ResolvedCodePatch,
    companion: BTreeMap<String, PathBuf>,
    source_name: String,
    temp_guard: Option<TempDirGuard>,
) {
    let mut merged: BTreeMap<String, PathBuf> = companion;
    for (k, v) in std::mem::take(&mut resolved.romfs_overlays) {
        merged.insert(k, v);
    }
    resolved.romfs_overlays = merged.into_iter().collect();
    resolved.companion_romfs_source = Some(source_name);
    if let Some(guard) = temp_guard {
        resolved._temp_dirs.push(guard);
    }
}

fn deduplicate_dirs(dirs: &[PathBuf]) -> Vec<PathBuf> {
    let mut unique: Vec<PathBuf> = Vec::new();
    for cand in dirs {
        if !cand.is_dir() {
            continue;
        }
        let canon = fs::canonicalize(cand).ok();
        let already = unique.iter().any(|existing| {
            if existing == cand {
                return true;
            }
            match (&canon, fs::canonicalize(existing).ok()) {
                (Some(a), Some(b)) => *a == b,
                _ => false,
            }
        });
        if !already {
            unique.push(cand.clone());
        }
    }
    unique
}

/// When `resolved` is an `hd_hud` code patch missing companion `romfs/layout/`
/// assets, search `search_dirs` for a sibling `romfs/`/`layout/` folder,
/// extracted layout pack folder, or companion `.7z`/`.zip` layout archive and
/// pair its RomFS overlays automatically.
fn try_pair_companion_romfs_overlays(
    resolved: &mut ResolvedCodePatch,
    search_dirs: &[PathBuf],
    program_id: Option<u64>,
) -> Result<(), String> {
    if resolved.variant != "hd_hud" || has_layout_overlay(&resolved.romfs_overlays) {
        return Ok(());
    }

    let dirs = deduplicate_dirs(search_dirs);
    for dir in dirs {
        // 1. Direct `romfs/layout/`, `layout/`, or `luma/titles/<tid>/romfs/layout/` in `dir`.
        let mut direct: BTreeMap<String, PathBuf> = BTreeMap::new();
        if let Some(romfs_dir) = find_case_insensitive_entry(&dir, "romfs", true) {
            let _ = collect_overlay_tree(&romfs_dir, "", &mut direct);
        }
        if let Some(layout_dir) = find_case_insensitive_entry(&dir, "layout", true) {
            let _ = collect_overlay_tree(&layout_dir, "layout", &mut direct);
        }
        if let Some(tid) = program_id.map(|id| format!("{id:016x}")) {
            if let Some(luma_romfs) = find_luma_title_subdir(&dir, &tid, "romfs") {
                let _ = collect_overlay_tree(&luma_romfs, "", &mut direct);
            }
        }
        if map_has_layout_overlay(&direct) {
            merge_companion_overlays(resolved, direct, "romfs/".to_string(), None);
            return Ok(());
        }

        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut subdirs: Vec<(u8, String, PathBuf)> = Vec::new();
        let mut archives: Vec<(u8, String, PathBuf)> = Vec::new();
        for ent in entries.flatten() {
            let fname = ent.file_name().to_string_lossy().into_owned();
            if fname.starts_with('.') {
                continue;
            }
            let lower = fname.to_ascii_lowercase();
            let path = ent.path();
            if path.is_dir() {
                if !is_reserved_non_patch_subdir(&lower)
                    && !is_extracted_3ds_dump(&path)
                    && !looks_like_code_patch_path(&path)
                {
                    subdirs.push((companion_name_rank(&lower), fname, path));
                }
            } else if path.is_file()
                && (lower.ends_with(".7z") || lower.ends_with(".zip"))
                && looks_like_companion_romfs_archive(&path)
            {
                archives.push((companion_name_rank(&lower), fname, path));
            }
        }
        subdirs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        archives.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        // 2. Extracted sibling layout pack directory.
        for (_, fname, subdir) in subdirs {
            if let Ok(overlays) = collect_romfs_overlays_from_companion_dir(&subdir, program_id) {
                if map_has_layout_overlay(&overlays) {
                    merge_companion_overlays(resolved, overlays, fname, None);
                    return Ok(());
                }
            }
        }

        // 3. Sibling `.7z` / `.zip` companion layout archive.
        for (_, fname, arc_path) in archives {
            let lower = fname.to_ascii_lowercase();
            let guard = TempDirGuard::create("romfs")?;
            let extracted_ok = if lower.ends_with(".7z") {
                SevenZArchive::open(&arc_path)
                    .and_then(|mut a| a.extract_to_dir(guard.path(), MAX_PATCH_ARCHIVE_TOTAL_BYTES))
                    .is_ok()
            } else {
                ZipArchive::open(&arc_path)
                    .and_then(|mut a| a.extract_to_dir(guard.path(), MAX_PATCH_ARCHIVE_TOTAL_BYTES))
                    .is_ok()
            };
            if !extracted_ok {
                continue;
            }
            let overlays = collect_romfs_overlays_from_companion_dir(guard.path(), program_id)?;
            if map_has_layout_overlay(&overlays) {
                merge_companion_overlays(resolved, overlays, fname, Some(guard));
                return Ok(());
            }
        }
    }
    Ok(())
}

fn validate_hd_hud_overlays(resolved: &ResolvedCodePatch) -> Result<(), String> {
    if resolved.variant == "hd_hud" && !has_layout_overlay(&resolved.romfs_overlays) {
        return Err(missing_hd_hud_overlay_error(&resolved.name));
    }
    Ok(())
}

/// Resolve an explicitly specified code patch path (`.bps`/`.ips` file,
/// extracted patch folder, or `.zip`/`.7z` code patch archive), pairing
/// companion RomFS layout archives from `extra_search_dirs` when needed and
/// refusing incomplete `hd_hud` variants that would crash on load.
pub fn resolve_explicit_code_patch_in_dirs(
    patch_path: &Path,
    dump_path: Option<&Path>,
    extra_search_dirs: &[PathBuf],
    code: &[u8],
    program_id: Option<u64>,
) -> Result<ResolvedCodePatch, String> {
    if !patch_path.exists() {
        return Err(format!("code patch not found: {}", patch_path.display()));
    }
    let mut resolved = if patch_path.is_dir() {
        let dir_label = patch_path.display().to_string();
        build_resolved_patch_from_dir(
            patch_path,
            None,
            Some(&dir_label),
            dump_path,
            code,
            program_id,
            None,
        )?
    } else {
        let ext = patch_path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        match ext.as_str() {
            "zip" => resolve_code_patch_zip(patch_path, dump_path, code, program_id)?,
            "7z" => resolve_code_patch_7z(patch_path, dump_path, code, program_id)?,
            _ => {
                // IPS/IPS32 patches carry no source checksum: refuse an explicit flat .ips
                // whose path explicitly scopes it to a different 3DS Title ID (region/title).
                // BPS1 files verify exact source size + CRC-32 so shared-code regions work.
                if ext == "ips" {
                    if let Some(id) = program_id {
                        let tid_lower = format!("{id:016x}");
                        if path_targets_other_title_id(patch_path, &tid_lower) {
                            return Err(format!(
                                "code patch '{}' targets a different 3DS title ID than this dump ({id:016X}); \
                                 use a patch built for this game region or title",
                                patch_path.display()
                            ));
                        }
                    }
                }
                build_resolved_patch_from_flat_file(patch_path, dump_path, program_id)?
            }
        }
    };

    let mut companion_dirs: Vec<PathBuf> = Vec::new();
    if let Some(p) = parent_dir_or_dot(patch_path) {
        companion_dirs.push(p.to_path_buf());
    }
    if let Some(dp) = dump_path {
        if let Some(p) = parent_dir_or_dot(dp) {
            companion_dirs.push(p.to_path_buf());
        }
    }
    companion_dirs.extend_from_slice(extra_search_dirs);
    try_pair_companion_romfs_overlays(&mut resolved, &companion_dirs, program_id)?;
    validate_hd_hud_overlays(&resolved)?;
    Ok(resolved)
}

/// Resolve an explicitly specified code patch path: a `.bps`/`.ips` file,
/// an extracted patch folder, or a `.zip`/`.7z` code patch archive.
pub fn resolve_explicit_code_patch(
    patch_path: &Path,
    dump_path: Option<&Path>,
    code: &[u8],
    program_id: Option<u64>,
) -> Result<ResolvedCodePatch, String> {
    resolve_explicit_code_patch_in_dirs(patch_path, dump_path, &[], code, program_id)
}

fn is_reserved_non_patch_subdir(name_lower: &str) -> bool {
    matches!(
        name_lower,
        "sd"
            | "switch"
            | "game"
            | "config"
            | "logs"
            | "savedata"
            | "shadercache"
            | "textures"
            | "tools"
            | "licenses"
            | "exefs"
            | "romfs"
            | "luma"
            | "__macosx"
    )
}

/// Fast non-fatal check for a code patch (`.bps`, valid `.ips`, code patch `.zip`/`.7z`,
/// or extracted code patch folder) sitting in `dir`, returning its filename for
/// helpful user guidance when no game dump or existing Switch install is found.
pub fn find_code_patch_hint_in_dir(dir: &Path) -> Option<String> {
    let entries = fs::read_dir(dir).ok()?;
    let mut children: Vec<(String, PathBuf)> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') {
                return None;
            }
            Some((name, e.path()))
        })
        .collect();
    children.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, path) in children {
        let lower = name.to_ascii_lowercase();
        if path.is_file() {
            if (lower.ends_with(".bps") || lower.ends_with(".ips"))
                && file_has_valid_patch_magic(&path)
            {
                return Some(name);
            }
            if (lower.ends_with(".zip") || lower.ends_with(".7z"))
                && looks_like_code_patch_archive(&path)
            {
                return Some(name);
            }
        } else if path.is_dir()
            && !is_reserved_non_patch_subdir(&lower)
            && !is_extracted_3ds_dump(&path)
            && looks_like_code_patch_path(&path)
        {
            return Some(name);
        }
    }
    None
}

fn read_patch_file_bounded(path: &Path) -> Option<Vec<u8>> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() as usize > MAX_PATCH_FILE_BYTES {
        return None;
    }
    fs::read(path).ok()
}

fn file_has_ips_magic(path: &Path) -> bool {
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    let mut head = [0u8; 5];
    let Ok(n) = f.read(&mut head) else {
        return false;
    };
    head[..n].starts_with(b"PATCH") || head[..n].starts_with(b"IPS32")
}

/// Evaluate a candidate flat `.bps` file during auto-discovery: returns `Some(path)`
/// only when its BPS1 `source_size` and IEEE CRC-32 match `code`, otherwise records
/// its display label in `skipped` so wrong-revision/wrong-region flat `.bps` files
/// never abort setup or mask another matching patch.
fn check_flat_bps_candidate(
    path: PathBuf,
    label: String,
    code_len: usize,
    code_crc: u32,
    skipped: &mut Vec<String>,
) -> Option<PathBuf> {
    let bytes = read_patch_file_bounded(&path)?;
    if !bytes.starts_with(b"BPS1") {
        return None;
    }
    if bps_matches_source(&bytes, code_len, code_crc) {
        Some(path)
    } else {
        push_unique_label(skipped, label);
        None
    }
}

fn find_flat_patch_in_dir(
    dir: &Path,
    code: &[u8],
    program_id: Option<u64>,
    skipped: &mut Vec<String>,
) -> Option<PathBuf> {
    let code_crc = crc32_ieee(code);
    let tid_lower = program_id.map(|id| format!("{id:016x}"));
    let tid_bps = tid_lower.as_deref().map(|t| format!("{t}.bps"));
    let tid_ips = tid_lower.as_deref().map(|t| format!("{t}.ips"));

    if let Some(ref name) = tid_bps {
        if let Some(found) = find_case_insensitive_entry(dir, name, false) {
            let label = found
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| name.clone());
            if let Some(ok) = check_flat_bps_candidate(found, label, code.len(), code_crc, skipped) {
                return Some(ok);
            }
        }
    }
    if let Some(ref name) = tid_ips {
        if let Some(found) = find_case_insensitive_entry(dir, name, false) {
            if file_has_ips_magic(&found) {
                return Some(found);
            }
        }
    }
    if let Some(ref tid) = tid_lower {
        if let Some(found) = find_luma_title_entry(dir, tid, "code.bps") {
            let label = format!("luma/titles/{tid}/code.bps");
            if let Some(ok) = check_flat_bps_candidate(found, label, code.len(), code_crc, skipped) {
                return Some(ok);
            }
        }
        if let Some(found) = find_luma_title_entry(dir, tid, "code.ips") {
            if file_has_ips_magic(&found) {
                return Some(found);
            }
        }
    }
    if let Some(found) = find_case_insensitive_entry(dir, "code.bps", false) {
        let label = found
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "code.bps".to_string());
        if let Some(ok) = check_flat_bps_candidate(found, label, code.len(), code_crc, skipped) {
            return Some(ok);
        }
    }
    if let Some(found) = find_case_insensitive_entry(dir, "code.ips", false) {
        if file_has_ips_magic(&found) {
            return Some(found);
        }
    }

    // Any other top-level `*.bps` file (e.g. `code_faster_aim.bps` or a renamed
    // release `.bps`): safe to auto-discover because BPS1 verifies exact size + CRC-32.
    if let Ok(entries) = fs::read_dir(dir) {
        let mut bps_files: Vec<(String, PathBuf)> = entries
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                if !p.is_file() {
                    return None;
                }
                let fname = e.file_name().to_string_lossy().into_owned();
                if fname.starts_with('.') {
                    return None;
                }
                let lower = fname.to_ascii_lowercase();
                if !lower.ends_with(".bps")
                    || lower == "code.bps"
                    || tid_bps.as_deref() == Some(lower.as_str())
                {
                    return None;
                }
                Some((fname, p))
            })
            .collect();
        bps_files.sort_by(|a, b| a.0.cmp(&b.0));
        for (fname, path) in bps_files {
            if let Some(ok) = check_flat_bps_candidate(path, fname, code.len(), code_crc, skipped) {
                return Some(ok);
            }
        }
    }
    None
}

/// Outcome of zero-terminal code patch auto-discovery, including any candidate
/// patch files, folders, or `.zip`/`.7z` archives found in the search directories
/// that were skipped because they target a different game region/revision/title ID
/// or because an `hd_hud` variant lacked required companion RomFS layout files.
#[derive(Debug)]
pub struct CodePatchDiscovery {
    pub matched: Option<ResolvedCodePatch>,
    /// Optional companion `hd_hud` variant discovered alongside a `base` code patch
    /// so setup can stage `game/patches/code_patch/` (base) and
    /// `game/patches/code_patch_hdhud/` (HD HUD) side-by-side.
    pub matched_hd_hud: Option<ResolvedCodePatch>,
    pub skipped_incompatible: Vec<String>,
    pub skipped_missing_romfs: Vec<String>,
}

fn push_unique_label(out: &mut Vec<String>, label: String) {
    if !out.iter().any(|existing| existing == &label) {
        out.push(label);
    }
}

fn collect_skipped_tid_scoped_patches(
    dir: &Path,
    program_id: Option<u64>,
    skipped: &mut Vec<String>,
) {
    let Some(tid_lower) = program_id.map(|id| format!("{id:016x}")) else {
        return;
    };
    if let Ok(entries) = fs::read_dir(dir) {
        let mut names: Vec<(String, PathBuf)> = entries
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                if !p.is_file() {
                    return None;
                }
                let fname = e.file_name().to_string_lossy().into_owned();
                if fname.starts_with('.') {
                    return None;
                }
                Some((fname, p))
            })
            .collect();
        names.sort_by(|a, b| a.0.cmp(&b.0));
        for (fname, path) in names {
            let lower = fname.to_ascii_lowercase();
            if (lower.ends_with(".bps") || lower.ends_with(".ips"))
                && segment_title_id(&lower).is_some_and(|found| found != tid_lower)
                && file_has_valid_patch_magic(&path)
            {
                push_unique_label(skipped, fname);
            }
        }
    }
    if let Some(luma) = find_case_insensitive_entry(dir, "luma", true) {
        if let Some(titles) = find_case_insensitive_entry(&luma, "titles", true) {
            if let Ok(entries) = fs::read_dir(&titles) {
                let mut tdirs: Vec<(String, PathBuf)> = entries
                    .flatten()
                    .filter_map(|e| {
                        let p = e.path();
                        if !p.is_dir() {
                            return None;
                        }
                        let name = e.file_name().to_string_lossy().into_owned();
                        if name.starts_with('.') {
                            return None;
                        }
                        Some((name, p))
                    })
                    .collect();
                tdirs.sort_by(|a, b| a.0.cmp(&b.0));
                for (tname, tpath) in tdirs {
                    let lower = tname.to_ascii_lowercase();
                    if is_ctr_title_id_hex(&lower) && lower != tid_lower {
                        for pname in ["code.bps", "code.ips"] {
                            if let Some(found) = find_case_insensitive_entry(&tpath, pname, false) {
                                if file_has_valid_patch_magic(&found) {
                                    push_unique_label(
                                        skipped,
                                        format!("luma/titles/{tname}/{pname}"),
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn record_discovered_patch(
    resolved: ResolvedCodePatch,
    base_match: &mut Option<ResolvedCodePatch>,
    hd_hud_match: &mut Option<ResolvedCodePatch>,
) {
    if resolved.variant == "hd_hud" {
        if hd_hud_match.is_none() {
            *hd_hud_match = Some(resolved);
        }
    } else if base_match.is_none() {
        *base_match = Some(resolved);
    }
}

#[allow(clippy::too_many_arguments)]
fn discover_patches_in_single_dir(
    dir: &Path,
    all_search_dirs: &[PathBuf],
    dump_path: Option<&Path>,
    code: &[u8],
    program_id: Option<u64>,
    base_match: &mut Option<ResolvedCodePatch>,
    hd_hud_match: &mut Option<ResolvedCodePatch>,
    skipped: &mut Vec<String>,
    skipped_missing_romfs: &mut Vec<String>,
) -> Result<(), String> {
    if !dir.is_dir() || (base_match.is_some() && hd_hud_match.is_some()) {
        return Ok(());
    }

    let mut companion_dirs = Vec::with_capacity(all_search_dirs.len() + 1);
    companion_dirs.push(dir.to_path_buf());
    companion_dirs.extend_from_slice(all_search_dirs);

    // 1. Flat files and Luma3DS `luma/titles/<TITLE_ID>/code.{bps,ips}`.
    if let Some(flat) = find_flat_patch_in_dir(dir, code, program_id, skipped) {
        let mut resolved = build_resolved_patch_from_flat_file(&flat, dump_path, program_id)?;
        try_pair_companion_romfs_overlays(&mut resolved, &companion_dirs, program_id)?;
        if validate_hd_hud_overlays(&resolved).is_ok() {
            record_discovered_patch(resolved, base_match, hd_hud_match);
            if base_match.is_some() && hd_hud_match.is_some() {
                return Ok(());
            }
        } else {
            let label = flat
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| resolved.name.clone());
            push_unique_label(skipped_missing_romfs, label);
        }
    }

    let Ok(entries) = fs::read_dir(dir) else {
        return Ok(());
    };
    let mut subdirs: Vec<PathBuf> = Vec::new();
    let mut archives: Vec<PathBuf> = Vec::new();
    for ent in entries.flatten() {
        let fname = ent.file_name().to_string_lossy().into_owned();
        if fname.starts_with('.') {
            continue;
        }
        let lower = fname.to_ascii_lowercase();
        let path = ent.path();
        if path.is_dir() {
            if !is_reserved_non_patch_subdir(&lower) && !is_extracted_3ds_dump(&path) {
                subdirs.push(path);
            }
        } else if path.is_file() && (lower.ends_with(".zip") || lower.ends_with(".7z")) {
            archives.push(path);
        }
    }
    subdirs.sort();
    archives.sort();

    // 2. Extracted patch subfolders (e.g. `mod_v1.5/`, `patch/`, multi-revision `v100/`/`v110/`).
    for subdir in subdirs {
        if base_match.is_some() && hd_hud_match.is_some() {
            return Ok(());
        }
        match build_resolved_patch_from_dir(&subdir, None, None, dump_path, code, program_id, None)
        {
            Ok(mut resolved) => {
                // If the user extracted a multi-revision archive directly into `dir`
                // ("Extract Here", leaving `v100/`, `v110/`, and `romfs/` as siblings),
                // also pick up sibling `romfs/` (and `layout/` for revision folders).
                let sub_lower = subdir
                    .file_name()
                    .map(|n| n.to_string_lossy().to_ascii_lowercase())
                    .unwrap_or_default();
                if looks_like_structural_patch_dir(&sub_lower) {
                    let mut merged: BTreeMap<String, PathBuf> = BTreeMap::new();
                    if let Some(romfs_dir) = find_case_insensitive_entry(dir, "romfs", true) {
                        let _ = collect_overlay_tree(&romfs_dir, "", &mut merged);
                    }
                    if sub_lower.starts_with('v') {
                        if let Some(layout_dir) = find_case_insensitive_entry(dir, "layout", true) {
                            let _ = collect_overlay_tree(&layout_dir, "layout", &mut merged);
                        }
                    }
                    if !merged.is_empty() {
                        for (k, v) in resolved.romfs_overlays {
                            merged.insert(k, v);
                        }
                        resolved.romfs_overlays = merged.into_iter().collect();
                    }
                }
                try_pair_companion_romfs_overlays(&mut resolved, &companion_dirs, program_id)?;
                if validate_hd_hud_overlays(&resolved).is_ok() {
                    record_discovered_patch(resolved, base_match, hd_hud_match);
                } else {
                    let label = subdir
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| resolved.name.clone());
                    push_unique_label(skipped_missing_romfs, label);
                }
            }
            Err(_) => {
                if looks_like_code_patch_path(&subdir) {
                    if let Some(name) = subdir.file_name().map(|n| n.to_string_lossy().into_owned())
                    {
                        push_unique_label(skipped, name);
                    }
                }
            }
        }
    }

    // 3. Unextracted `.zip` and `.7z` code patch archives (ignoring ROM/release archives via header).
    for arc_path in archives {
        if base_match.is_some() && hd_hud_match.is_some() {
            return Ok(());
        }
        let is_7z = arc_path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("7z"));
        let matches = if is_7z {
            sevenz_patch_matches_code(&arc_path, code, program_id)
        } else {
            zip_patch_matches_code(&arc_path, code, program_id)
        };
        if matches {
            let resolved_res = if is_7z {
                resolve_code_patch_7z(&arc_path, dump_path, code, program_id)
            } else {
                resolve_code_patch_zip(&arc_path, dump_path, code, program_id)
            };
            if let Ok(mut resolved) = resolved_res {
                try_pair_companion_romfs_overlays(&mut resolved, &companion_dirs, program_id)?;
                if validate_hd_hud_overlays(&resolved).is_ok() {
                    record_discovered_patch(resolved, base_match, hd_hud_match);
                } else {
                    let label = arc_path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| resolved.name.clone());
                    push_unique_label(skipped_missing_romfs, label);
                }
            }
        } else if looks_like_code_patch_archive(&arc_path) {
            if let Some(name) = arc_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
            {
                push_unique_label(skipped, name);
            }
        }
    }

    collect_skipped_tid_scoped_patches(dir, program_id, skipped);

    Ok(())
}

/// Zero-terminal auto-discovery for optional Luma3DS `.bps` / `.ips` code patches,
/// also returning the names of any incompatible patch files/folders/`.zip`/`.7z` skipped
/// and any `hd_hud` patches skipped because companion RomFS layouts were missing.
pub fn discover_code_patch_detailed(
    dump_path: Option<&Path>,
    extra_search_dirs: &[PathBuf],
    code: &[u8],
    program_id: Option<u64>,
) -> Result<CodePatchDiscovery, String> {
    let mut skipped_incompatible = Vec::new();
    let mut skipped_missing_romfs = Vec::new();
    let mut base_match: Option<ResolvedCodePatch> = None;
    let mut hd_hud_match: Option<ResolvedCodePatch> = None;

    let mut raw_search_dirs: Vec<PathBuf> = Vec::new();
    if let Some(dp) = dump_path {
        if let Some(parent_dir) = parent_dir_or_dot(dp) {
            raw_search_dirs.push(parent_dir.to_path_buf());
        }
    }
    raw_search_dirs.extend_from_slice(extra_search_dirs);
    let search_dirs = deduplicate_dirs(&raw_search_dirs);

    if let Some(dp) = dump_path.filter(|p| p.is_dir()) {
        let code_crc = crc32_ieee(code);
        let tid_lower = program_id.map(|id| format!("{id:016x}"));
        let tid_bps = tid_lower.as_deref().map(|t| format!("{t}.bps"));
        let tid_ips = tid_lower.as_deref().map(|t| format!("{t}.ips"));
        let mut dump_companion_dirs = vec![dp.to_path_buf()];
        dump_companion_dirs.extend_from_slice(&search_dirs);
        for name in [tid_bps.as_deref(), Some("code.bps")].into_iter().flatten() {
            if let Some(found) = find_case_insensitive_entry(dp, name, false) {
                let label = found
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| name.to_string());
                if let Some(ok) = check_flat_bps_candidate(
                    found,
                    label.clone(),
                    code.len(),
                    code_crc,
                    &mut skipped_incompatible,
                ) {
                    let mut resolved =
                        build_resolved_patch_from_flat_file(&ok, Some(dp), program_id)?;
                    try_pair_companion_romfs_overlays(
                        &mut resolved,
                        &dump_companion_dirs,
                        program_id,
                    )?;
                    if validate_hd_hud_overlays(&resolved).is_ok() {
                        record_discovered_patch(resolved, &mut base_match, &mut hd_hud_match);
                        break;
                    }
                    push_unique_label(&mut skipped_missing_romfs, label);
                }
            }
        }
        if base_match.is_none() && hd_hud_match.is_none() {
            for name in [tid_ips.as_deref(), Some("code.ips")].into_iter().flatten() {
                if let Some(found) = find_case_insensitive_entry(dp, name, false) {
                    if file_has_ips_magic(&found) {
                        let label = found
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| name.to_string());
                        let mut resolved =
                            build_resolved_patch_from_flat_file(&found, Some(dp), program_id)?;
                        try_pair_companion_romfs_overlays(
                            &mut resolved,
                            &dump_companion_dirs,
                            program_id,
                        )?;
                        if validate_hd_hud_overlays(&resolved).is_ok() {
                            record_discovered_patch(resolved, &mut base_match, &mut hd_hud_match);
                            break;
                        }
                        push_unique_label(&mut skipped_missing_romfs, label);
                    }
                }
            }
        }
    }

    for dir in &search_dirs {
        discover_patches_in_single_dir(
            dir,
            &search_dirs,
            dump_path,
            code,
            program_id,
            &mut base_match,
            &mut hd_hud_match,
            &mut skipped_incompatible,
            &mut skipped_missing_romfs,
        )?;
        if base_match.is_some() && hd_hud_match.is_some() {
            break;
        }
    }

    let (matched, matched_hd_hud) = match (base_match, hd_hud_match) {
        (Some(base), Some(hd)) => (Some(base), Some(hd)),
        (Some(base), None) => (Some(base), None),
        (None, Some(hd)) => (Some(hd), None),
        (None, None) => (None, None),
    };
    if matched.is_some() {
        return Ok(CodePatchDiscovery {
            matched,
            matched_hd_hud,
            skipped_incompatible: Vec::new(),
            skipped_missing_romfs: Vec::new(),
        });
    }

    Ok(CodePatchDiscovery {
        matched: None,
        matched_hd_hud: None,
        skipped_incompatible,
        skipped_missing_romfs,
    })
}

/// Zero-terminal auto-discovery for optional Luma3DS `.bps` / `.ips` code patches.
///
/// Searches (deduplicated, in priority order):
///   1. Inside `dump_path` if it is an extracted dump directory (flat files only).
///   2. `dump_path.parent()` (next to the dump).
///   3. Each directory in `extra_search_dirs` (e.g. `cwd`, setup executable directory,
///      and `<out_sd_root>/<sd_dir>/`).
///
/// In each directory, searches:
///   - Flat `<TITLE_ID>.bps`/`.ips`, `luma/titles/<TITLE_ID>/code.bps`/`.ips`, `code.bps`/`.ips`.
///   - Direct child extracted patch folders (matching exact revision via BPS1 size + CRC-32).
///   - Direct child `.zip` and `.7z` code patch archives (safely skipping ROM and release archives).
pub fn discover_code_patch(
    dump_path: Option<&Path>,
    extra_search_dirs: &[PathBuf],
    code: &[u8],
    program_id: Option<u64>,
) -> Result<Option<ResolvedCodePatch>, String> {
    Ok(discover_code_patch_detailed(dump_path, extra_search_dirs, code, program_id)?.matched)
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

    fn encode_bps_vlq(mut val: usize, out: &mut Vec<u8>) {
        loop {
            let x = (val & 0x7F) as u8;
            val >>= 7;
            if val == 0 {
                out.push(x | 0x80);
                break;
            }
            out.push(x);
            val -= 1;
        }
    }

    #[test]
    fn apply_bps1_all_actions_and_crc_validation() {
        let source = b"ABCD1234EFGH".to_vec();
        // Target: "ABCD" (SourceRead 4) + "!!" (TargetRead 2)
        //       + "!!!!" (TargetCopy +4, len 4 overlapping RLE)
        //       + "EFGH" (SourceCopy +8, len 4) => 14 bytes
        let expected_target = b"ABCD!!!!!!EFGH".to_vec();
        let mut patch = b"BPS1".to_vec();
        encode_bps_vlq(source.len(), &mut patch);
        encode_bps_vlq(expected_target.len(), &mut patch);
        encode_bps_vlq(0, &mut patch); // empty metadata
        // SourceRead 4: cmd = ((4-1) << 2) | 0
        encode_bps_vlq(3 << 2, &mut patch);
        // TargetRead 2: "!!"
        encode_bps_vlq((1 << 2) | 1, &mut patch);
        patch.extend_from_slice(b"!!");
        // TargetCopy 4 at +4 (delta = +4 => (4 << 1) | 0, overlaps "!!" -> "!!!!")
        encode_bps_vlq((3 << 2) | 3, &mut patch);
        encode_bps_vlq(4 << 1, &mut patch);
        // SourceCopy 4 at +8 (delta = +8 => (8 << 1) | 0)
        encode_bps_vlq((3 << 2) | 2, &mut patch);
        encode_bps_vlq(8 << 1, &mut patch);

        patch.extend_from_slice(&crc32_ieee(&source).to_le_bytes());
        patch.extend_from_slice(&crc32_ieee(&expected_target).to_le_bytes());
        let patch_crc = crc32_ieee(&patch);
        patch.extend_from_slice(&patch_crc.to_le_bytes());

        let mut data = source.clone();
        let stats = apply_ips_patch(&mut data, &patch).expect("apply BPS1");
        assert_eq!(stats.format, "BPS1");
        assert_eq!(stats.records, 4);
        assert_eq!(data, expected_target);

        // Corrupted patch CRC fails cleanly without mutating data.
        let mut bad_patch = patch.clone();
        bad_patch[8] ^= 0xFF;
        let mut untouched = source.clone();
        assert!(apply_ips_patch(&mut untouched, &bad_patch).is_err());
        assert_eq!(untouched, source);

        // Wrong source bytes fail CRC check without mutating data.
        let mut wrong_src = source.clone();
        wrong_src[0] = b'Z';
        let snap = wrong_src.clone();
        assert!(apply_ips_patch(&mut wrong_src, &patch).is_err());
        assert_eq!(wrong_src, snap);
    }

    #[test]
    fn exheader_patch_preserves_title_id_and_detects_extended_code_range() {
        let mut ex = vec![0u8; 0x800];
        // text: 0x100000, 1 page (0x1000), size 0xF00
        ex[0x10..0x14].copy_from_slice(&0x0010_0000u32.to_le_bytes());
        ex[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
        ex[0x18..0x1C].copy_from_slice(&0xF00u32.to_le_bytes());
        // ro: 0x101000, 1 page, size 0x400
        ex[0x20..0x24].copy_from_slice(&0x0010_1000u32.to_le_bytes());
        ex[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        ex[0x28..0x2C].copy_from_slice(&0x400u32.to_le_bytes());
        // data: 0x102000, 1 page, size 0x800; bss = 0x5000
        ex[0x30..0x34].copy_from_slice(&0x0010_2000u32.to_le_bytes());
        ex[0x34..0x38].copy_from_slice(&1u32.to_le_bytes());
        ex[0x38..0x3C].copy_from_slice(&0x800u32.to_le_bytes());
        ex[0x3C..0x40].copy_from_slice(&0x5000u32.to_le_bytes());
        // USA Title ID at 0x200
        ex[0x200..0x208].copy_from_slice(&0x0004_0000_0012_5500u64.to_le_bytes());

        // Companion ExHeader carries another region's Title ID and expanded data.
        let mut comp = ex.clone();
        comp[0x18..0x1C].copy_from_slice(&0x1000u32.to_le_bytes());
        comp[0x34..0x38].copy_from_slice(&4u32.to_le_bytes());
        comp[0x38..0x3C].copy_from_slice(&0x4000u32.to_le_bytes());
        comp[0x3C..0x40].copy_from_slice(&0x2000u32.to_le_bytes());
        comp[0x200..0x208].copy_from_slice(&0x0004_0000_0012_5600u64.to_le_bytes());

        let orig_code = vec![0u8; 0x3000];
        let mut patched_code = vec![0u8; 0x6000];
        // Stub written into `.text` tail padding at 0xF80..0xFA0
        patched_code[0xF80..0xFA0].fill(0xAA);
        // Payload written at 0x4000..0x4080 (VA 0x104000..0x104080)
        patched_code[0x4000..0x4080].fill(0x55);

        // Case 1: with companion ExHeader -> preserves USA Title ID while merging segments.
        let mut ex_with_comp = ex.clone();
        let out = patch_exheader_for_code_patch(
            &mut ex_with_comp,
            Some(&comp),
            &orig_code,
            &patched_code,
        )
        .expect("merge companion exheader");
        assert!(out.exheader_modified && out.companion_used);
        assert_eq!(out.extended_code_range, Some((0x0010_4000, 0x0010_4080)));
        assert_eq!(
            u64::from_le_bytes(ex_with_comp[0x200..0x208].try_into().unwrap()),
            0x0004_0000_0012_5500u64
        );
        assert_eq!(u32::from_le_bytes(ex_with_comp[0x34..0x38].try_into().unwrap()), 4);

        // Case 2: without companion ExHeader -> auto-expands text_size and data_pages/bss.
        let mut ex_auto = ex.clone();
        let out2 = patch_exheader_for_code_patch(&mut ex_auto, None, &orig_code, &patched_code)
            .expect("auto-expand exheader");
        assert!(out2.exheader_modified && !out2.companion_used);
        assert_eq!(out2.extended_code_range, Some((0x0010_4000, 0x0010_4080)));
        assert_eq!(u32::from_le_bytes(ex_auto[0x18..0x1C].try_into().unwrap()), 0xFA0);
        assert_eq!(u32::from_le_bytes(ex_auto[0x34..0x38].try_into().unwrap()), 4);
        assert_eq!(u32::from_le_bytes(ex_auto[0x3C..0x40].try_into().unwrap()), 0x2000);
    }

    #[test]
    fn resolves_matching_bps_inside_multi_revision_mod_directory() {
        let root = tmp_dir("bps_dir_select");
        let v100_3ds = root.join("v100").join("3ds");
        let v110_citra = root.join("v110").join("citra");
        let v110_3ds = root.join("v110").join("3ds");
        fs::create_dir_all(&v100_3ds).unwrap();
        fs::create_dir_all(&v110_citra).unwrap();
        fs::create_dir_all(&v110_3ds).unwrap();

        let code_v100 = b"ORIGINAL_V100_CODE_IMAGE".to_vec();
        let code_v110 = b"ORIGINAL_V110_REV1_IMAGE".to_vec();
        let target = b"PATCHED__TARGET_CODE_IMG".to_vec();

        let build_simple_bps = |src: &[u8], dst: &[u8]| -> Vec<u8> {
            let mut patch = b"BPS1".to_vec();
            fn push_vlq(out: &mut Vec<u8>, mut v: usize) {
                loop {
                    let x = (v & 0x7F) as u8;
                    v >>= 7;
                    if v == 0 {
                        out.push(x | 0x80);
                        break;
                    }
                    out.push(x);
                    v -= 1;
                }
            }
            push_vlq(&mut patch, src.len());
            push_vlq(&mut patch, dst.len());
            push_vlq(&mut patch, 0);
            push_vlq(&mut patch, ((dst.len() - 1) << 2) | 1);
            patch.extend_from_slice(dst);
            patch.extend_from_slice(&crc32_ieee(src).to_le_bytes());
            patch.extend_from_slice(&crc32_ieee(dst).to_le_bytes());
            let pcrc = crc32_ieee(&patch);
            patch.extend_from_slice(&pcrc.to_le_bytes());
            patch
        };

        let p100 = build_simple_bps(&code_v100, &target);
        let p110 = build_simple_bps(&code_v110, &target);
        fs::write(v100_3ds.join("code.bps"), &p100).unwrap();
        fs::write(v110_citra.join("code.bps"), &p110).unwrap();
        fs::write(v110_3ds.join("code_faster_aim.bps"), &p110).unwrap();
        fs::write(v110_3ds.join("code.bps"), &p110).unwrap();

        let picked_v100 = resolve_code_patch_in_dir(&root, &code_v100).expect("pick v100");
        assert_eq!(picked_v100, v100_3ds.join("code.bps"));

        let picked_v110 = resolve_code_patch_in_dir(&root, &code_v110).expect("pick v110");
        assert_eq!(picked_v110, v110_3ds.join("code.bps"));

        assert!(resolve_code_patch_in_dir(&root, b"UNRELATED_ROM_BYTES").is_err());

        let _ = fs::remove_dir_all(&root);
    }

    fn build_test_bps(src: &[u8], dst: &[u8]) -> Vec<u8> {
        let mut patch = b"BPS1".to_vec();
        encode_bps_vlq(src.len(), &mut patch);
        encode_bps_vlq(dst.len(), &mut patch);
        encode_bps_vlq(0, &mut patch);
        encode_bps_vlq(((dst.len() - 1) << 2) | 1, &mut patch);
        patch.extend_from_slice(dst);
        patch.extend_from_slice(&crc32_ieee(src).to_le_bytes());
        patch.extend_from_slice(&crc32_ieee(dst).to_le_bytes());
        let pcrc = crc32_ieee(&patch);
        patch.extend_from_slice(&pcrc.to_le_bytes());
        patch
    }

    #[test]
    fn auto_discovers_flat_folder_and_zip_patches_and_ignores_rom_zips() {
        use crate::zip_store::build_store_zip;

        let root = tmp_dir("discover_all");
        let dump_dir = root.join("dump_area");
        let tool_dir = root.join("tool_area");
        fs::create_dir_all(&dump_dir).unwrap();
        fs::create_dir_all(&tool_dir).unwrap();
        let dump_file = dump_dir.join("game.3ds");
        fs::write(&dump_file, b"stub").unwrap();

        let code_v100 = b"ORIGINAL_V100_CODE_BYTES".to_vec();
        let code_v110 = b"ORIGINAL_V110_CODE_BYTES".to_vec();
        let target = b"PATCHED__V110_CODE_BYTES".to_vec();
        let p100 = build_test_bps(&code_v100, &target);
        let p110 = build_test_bps(&code_v110, &target);
        let tid = Some(0x0004_0000_0005_4000u64);

        // Decoy ROM .zip containing a .3ds file must NEVER be treated as a patch zip.
        let rom_zip = build_store_zip(&[
            ("game.3ds", b"ROMBYTES"),
            ("readme.txt", b"not a patch"),
        ]);
        let rom_zip_path = tool_dir.join("MyGame.3ds.zip");
        fs::write(&rom_zip_path, &rom_zip).unwrap();
        assert!(!looks_like_code_patch_zip(&rom_zip_path));
        assert!(!looks_like_code_patch_path(&rom_zip_path));

        // Bogus JSON file with .ips extension (like macOS crash logs) must be ignored.
        fs::write(tool_dir.join("crash.ips"), b"{\"app_name\":\"not_ips\"}").unwrap();
        assert!(!looks_like_code_patch_path(&tool_dir.join("crash.ips")));

        // Nothing matching yet.
        assert!(
            discover_code_patch(Some(&dump_file), std::slice::from_ref(&tool_dir), &code_v110, tid)
                .unwrap()
                .is_none()
        );

        // 1. Drop an unextracted multi-revision HD HUD patch .zip in tool_dir.
        let patch_zip_bytes = build_store_zip(&[
            ("v100/3ds/code.bps", &p100),
            ("v110/3ds/code.bps", &p110),
            ("v110/3ds/exheader.bin", &[0xEEu8; 0x400]),
            ("layout/hud_overlay.bin", b"HD_HUD_PAYLOAD"),
            ("__MACOSX/v110/._code.bps", b"junk"),
        ]);
        let patch_zip_path = tool_dir.join("example_mod_v1.5_plus_hd_hud.zip");
        fs::write(&patch_zip_path, &patch_zip_bytes).unwrap();
        assert!(looks_like_code_patch_zip(&patch_zip_path));
        assert!(looks_like_code_patch_path(&patch_zip_path));

        let found_zip = discover_code_patch(Some(&dump_file), std::slice::from_ref(&tool_dir), &code_v110, tid)
            .expect("discover zip")
            .expect("must find zip patch");
        assert_eq!(found_zip.name, "example_mod_v1.5_plus_hd_hud");
        assert_eq!(found_zip.patch_file, "v110/3ds/code.bps");
        assert_eq!(found_zip.variant, "hd_hud");
        assert_eq!(found_zip.patch_bytes, p110);
        assert!(found_zip.companion_exheader.is_some());
        assert_eq!(found_zip.romfs_overlays.len(), 1);
        assert_eq!(found_zip.romfs_overlays[0].0, "layout/hud_overlay.bin");
        assert_eq!(fs::read(&found_zip.romfs_overlays[0].1).unwrap(), b"HD_HUD_PAYLOAD");
        let pjson = found_zip.format_patch_json("deadbeef");
        assert!(pjson.contains("\"name\": \"example_mod_v1.5_plus_hd_hud\""), "{pjson}");
        assert!(pjson.contains("\"patch_file\": \"v110/3ds/code.bps\""), "{pjson}");
        assert!(pjson.contains("\"ips_sha256\": \"deadbeef\""), "{pjson}");
        assert!(pjson.contains("\"variant\": \"hd_hud\""), "{pjson}");
        assert!(pjson.contains("\"has_romfs\": true"), "{pjson}");
        drop(found_zip);

        // Unrelated code image does NOT match the .zip's .bps entries.
        assert!(
            discover_code_patch(Some(&dump_file), std::slice::from_ref(&tool_dir), b"OTHER_GAME_CODE", tid)
                .unwrap()
                .is_none()
        );

        // 2. Extracted patch subfolder next to tool takes precedence over .zip.
        let extracted = tool_dir.join("example_mod_v1.6");
        fs::create_dir_all(extracted.join("v110/3ds")).unwrap();
        fs::create_dir_all(extracted.join("romfs/message")).unwrap();
        fs::write(extracted.join("v110/3ds/code.bps"), &p110).unwrap();
        fs::write(extracted.join("romfs/message/text.bin"), b"MSG").unwrap();
        let found_dir = discover_code_patch(Some(&dump_file), std::slice::from_ref(&tool_dir), &code_v110, tid)
            .expect("discover extracted folder")
            .expect("must find extracted folder");
        assert_eq!(found_dir.name, "example_mod_v1.6");
        assert_eq!(found_dir.variant, "base");
        assert_eq!(found_dir.romfs_overlays.len(), 1);
        assert_eq!(found_dir.romfs_overlays[0].0, "message/text.bin");

        // 3. Flat code.bps next to dump takes highest precedence over tool_dir.
        fs::write(dump_dir.join("code.bps"), &p110).unwrap();
        let found_flat = discover_code_patch(Some(&dump_file), std::slice::from_ref(&tool_dir), &code_v110, tid)
            .expect("discover flat")
            .expect("must find flat code.bps");
        assert_eq!(found_flat.name, "code.bps");
        assert_eq!(found_flat.patch_file, "code.bps");
        assert!(found_flat.romfs_overlays.is_empty());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn explicit_zip_mismatch_names_zip_and_wrong_tid_ips_never_applies() {
        use crate::zip_store::build_store_zip;

        let root = tmp_dir("region_mismatch_and_tid_guard");
        let code_region_a = b"REGION_A_V100_CODE_IMAGE".to_vec();
        let code_region_b = b"REGION_B_DIFFERENT_CODE_IMAGE_BYTES".to_vec();
        let target = b"PATCHED__TARGET_CODE_IMG".to_vec();
        let bps_a = build_test_bps(&code_region_a, &target);

        let tid_a = Some(0x0004_0000_00F0_0001u64);
        let tid_b = Some(0x0004_0000_00F0_0002u64);

        // 1. Multi-revision BPS1 zip built for region A: explicit resolve against region B
        //    must name the original zip (never a temp folder) and explain region/revision mismatch.
        let zip_bps = build_store_zip(&[
            ("v100/3ds/code.bps", &bps_a),
            ("v110/3ds/code.bps", &bps_a),
        ]);
        let zip_bps_path = root.join("sample_mod_v1.zip");
        fs::write(&zip_bps_path, &zip_bps).unwrap();

        let err = resolve_explicit_code_patch(&zip_bps_path, None, &code_region_b, tid_b)
            .unwrap_err();
        assert!(err.contains("sample_mod_v1.zip"), "{err}");
        assert!(!err.contains("starboard_patch_zip_"), "must not leak temp dir: {err}");
        assert!(err.contains("2 .bps patches"), "{err}");
        assert!(err.contains("0004000000F00002"), "{err}");
        assert!(err.contains("different game region or revision"), "{err}");
        assert!(!err.contains("pass the specific"), "{err}");

        // Detailed auto-discovery skips the incompatible zip and records its filename.
        let disc = discover_code_patch_detailed(None, std::slice::from_ref(&root), &code_region_b, tid_b)
            .expect("discover detailed");
        assert!(disc.matched.is_none());
        assert_eq!(disc.skipped_incompatible, vec!["sample_mod_v1.zip".to_string()]);
        fs::remove_file(&zip_bps_path).unwrap();

        // 2. Luma3DS folder scoped to tid_a (`luma/titles/0004000000f00001/code.ips`) MUST NOT
        //    be applied during auto-discovery or explicit folder/zip resolution for tid_b!
        let luma_a = root.join("luma").join("titles").join("0004000000f00001");
        fs::create_dir_all(&luma_a).unwrap();
        let ips_bytes = b"PATCH\x00\x00\x00\x00\x04\x11\x22\x33\x44EOF";
        fs::write(luma_a.join("code.ips"), ips_bytes).unwrap();

        let disc_b = discover_code_patch_detailed(None, std::slice::from_ref(&root), &code_region_b, tid_b)
            .expect("discover tid_b with tid_a luma");
        assert!(
            disc_b.matched.is_none(),
            "wrong-TID luma/titles/<OTHER_TID>/code.ips must never match tid_b"
        );
        assert_eq!(
            disc_b.skipped_incompatible,
            vec!["luma/titles/0004000000f00001/code.ips".to_string()]
        );

        // Same luma/ tree MUST still match tid_a cleanly.
        let disc_a = discover_code_patch_detailed(None, std::slice::from_ref(&root), &code_region_a, tid_a)
            .expect("discover tid_a with tid_a luma");
        assert!(disc_a.matched.is_some());

        // Explicit --patch on the luma folder for tid_b must reject with clear TID mismatch.
        let luma_err =
            resolve_explicit_code_patch(&root.join("luma"), None, &code_region_b, tid_b)
                .unwrap_err();
        assert!(luma_err.contains("0004000000F00002"), "{luma_err}");
        assert!(luma_err.contains("different game region or title"), "{luma_err}");

        // IPS-only ZIP scoped to tid_a must NOT match tid_b either.
        let zip_ips = build_store_zip(&[("luma/titles/0004000000f00001/code.ips", ips_bytes)]);
        let zip_ips_path = root.join("tid_a_only_ips.zip");
        fs::write(&zip_ips_path, &zip_ips).unwrap();
        assert!(!zip_patch_matches_code(&zip_ips_path, &code_region_b, tid_b));
        assert!(zip_patch_matches_code(&zip_ips_path, &code_region_a, tid_a));
        let zip_ips_err =
            resolve_explicit_code_patch(&zip_ips_path, None, &code_region_b, tid_b).unwrap_err();
        assert!(zip_ips_err.contains("tid_a_only_ips.zip"), "{zip_ips_err}");
        assert!(zip_ips_err.contains("0004000000F00002"), "{zip_ips_err}");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn flat_bps_auto_discovery_skips_wrong_revision_and_finds_renamed_matching_bps() {
        let root = tmp_dir("flat_bps_rev");
        let code_v100 = b"ORIGINAL_V100_CODE_IMAGE_BYTES".to_vec();
        let code_v110 = b"ORIGINAL_V110_REV1_IMAGE_BYTES".to_vec();
        let target = b"PATCHED__TARGET_CODE_IMG_BYTES".to_vec();
        let bps_v100 = build_test_bps(&code_v100, &target);
        let bps_v110 = build_test_bps(&code_v110, &target);
        let tid = Some(0x0004_0000_00F0_0010u64);

        // Wrong-revision flat code.bps and same-TID luma/titles/<TID>/code.bps must be
        // skipped cleanly (not crash) and reported in skipped_incompatible.
        fs::write(root.join("code.bps"), &bps_v100).unwrap();
        let luma_dir = root.join("luma/titles/0004000000f00010");
        fs::create_dir_all(&luma_dir).unwrap();
        fs::write(luma_dir.join("code.bps"), &bps_v100).unwrap();

        let disc_none =
            discover_code_patch_detailed(None, std::slice::from_ref(&root), &code_v110, tid)
                .expect("discover with only wrong-rev flat bps");
        assert!(disc_none.matched.is_none());
        assert!(
            disc_none.skipped_incompatible.iter().any(|s| s == "code.bps"),
            "{:?}",
            disc_none.skipped_incompatible
        );
        assert!(
            disc_none
                .skipped_incompatible
                .iter()
                .any(|s| s == "luma/titles/0004000000f00010/code.bps"),
            "{:?}",
            disc_none.skipped_incompatible
        );

        // Dropping a renamed variant .bps for v1.1 (e.g. code_faster_aim.bps) matches via CRC-32.
        fs::write(root.join("code_faster_aim.bps"), &bps_v110).unwrap();
        let disc_ok =
            discover_code_patch_detailed(None, std::slice::from_ref(&root), &code_v110, tid)
                .expect("discover renamed matching bps");
        let matched = disc_ok.matched.expect("must match code_faster_aim.bps");
        assert_eq!(matched.patch_filename, "code_faster_aim.bps");
        assert_eq!(matched.patch_bytes, bps_v110);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn explicit_flat_ips_rejects_mismatched_title_id_while_bps_matches_by_crc() {
        let root = tmp_dir("explicit_tid_guard");
        let code = b"SHARED_CODE_IMAGE_ACROSS_REGIONS".to_vec();
        let target = b"PATCHED_SHARED_CODE_IMAGE_REGION".to_vec();
        let bps = build_test_bps(&code, &target);
        let ips = b"PATCH\x00\x00\x00\x00\x04\x11\x22\x33\x44EOF";

        let tid_a_ips = root.join("0004000000f00001.ips");
        fs::write(&tid_a_ips, ips).unwrap();
        let tid_b = Some(0x0004_0000_00F0_0002u64);

        let err = resolve_explicit_code_patch(&tid_a_ips, None, &code, tid_b).unwrap_err();
        assert!(err.contains("0004000000F00002"), "{err}");
        assert!(err.contains("different 3DS title ID"), "{err}");

        let luma_ips = root.join("luma/titles/0004000000f00001/code.ips");
        fs::create_dir_all(luma_ips.parent().unwrap()).unwrap();
        fs::write(&luma_ips, ips).unwrap();
        let err2 = resolve_explicit_code_patch(&luma_ips, None, &code, tid_b).unwrap_err();
        assert!(err2.contains("0004000000F00002"), "{err2}");

        // A .bps file carrying another region's TID is allowed because BPS1 checks exact CRC-32.
        let tid_a_bps = root.join("0004000000f00001.bps");
        fs::write(&tid_a_bps, &bps).unwrap();
        let ok = resolve_explicit_code_patch(&tid_a_bps, None, &code, tid_b)
            .expect("bps matches shared code by crc");
        assert_eq!(ok.patch_bytes, bps);

        assert_eq!(parent_dir_or_dot(Path::new("code.bps")), Some(Path::new(".")));
        assert_eq!(parent_dir_or_dot(Path::new("sub/code.bps")), Some(Path::new("sub")));
        assert_eq!(parent_dir_or_dot(Path::new("/")), None);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn auto_discovers_7z_patches_prefers_exheader_legacy_and_ignores_rom_7z() {
        use crate::sevenz_read::build_store_7z;

        let root = tmp_dir("discover_7z_and_legacy_exh");
        let dump_dir = root.join("dump_area");
        let tool_dir = root.join("tool_area");
        fs::create_dir_all(&dump_dir).unwrap();
        fs::create_dir_all(&tool_dir).unwrap();
        let dump_file = dump_dir.join("game.3ds");
        fs::write(&dump_file, b"stub").unwrap();

        let code_v100 = b"ORIGINAL_V100_CODE_BYTES_7Z".to_vec();
        let code_v110 = b"ORIGINAL_V110_CODE_BYTES_7Z".to_vec();
        let target = b"PATCHED__V110_CODE_BYTES_7Z".to_vec();
        let p100 = build_test_bps(&code_v100, &target);
        let p110 = build_test_bps(&code_v110, &target);
        let tid = Some(0x0004_0000_00F0_0055u64);

        // Decoy ROM .7z must never be treated as a code patch archive.
        let rom_7z = build_store_7z(&[("game.3ds", b"ROMBYTES"), ("readme.txt", b"info")]);
        let rom_7z_path = tool_dir.join("SampleGame.7z");
        fs::write(&rom_7z_path, &rom_7z).unwrap();
        assert!(!looks_like_code_patch_7z(&rom_7z_path));
        assert!(!looks_like_code_patch_archive(&rom_7z_path));
        assert!(!looks_like_code_patch_path(&rom_7z_path));

        // Multi-revision .7z with both `exheader_legacy.bin` and `exheader.bin` in v110/3ds/.
        let mut legacy_exh = vec![0x11u8; 0x400];
        legacy_exh[0x00..0x06].copy_from_slice(b"LEGACY");
        let mut modern_exh = vec![0x22u8; 0x400];
        modern_exh[0x00..0x06].copy_from_slice(b"MODERN");
        let patch_7z = build_store_7z(&[
            ("v100/3ds/code.bps", &p100),
            ("v110/citra/code.bps", &p110),
            ("v110/3ds/code_faster_aim.bps", &p110),
            ("v110/3ds/code.bps", &p110),
            ("v110/3ds/exheader.bin", &modern_exh),
            ("v110/3ds/exheader_legacy.bin", &legacy_exh),
        ]);
        let patch_7z_path = tool_dir.join("sample_mod_v1.5.7z");
        fs::write(&patch_7z_path, &patch_7z).unwrap();
        assert!(looks_like_code_patch_7z(&patch_7z_path));
        assert!(looks_like_code_patch_archive(&patch_7z_path));
        assert!(looks_like_code_patch_path(&patch_7z_path));
        assert_eq!(
            find_code_patch_hint_in_dir(&tool_dir).as_deref(),
            Some("sample_mod_v1.5.7z")
        );

        let found = discover_code_patch(
            Some(&dump_file),
            std::slice::from_ref(&tool_dir),
            &code_v110,
            tid,
        )
        .expect("discover 7z")
        .expect("must match v110 in 7z");
        assert_eq!(found.name, "sample_mod_v1.5");
        assert_eq!(found.patch_file, "v110/3ds/code.bps");
        assert_eq!(found.variant, "base");
        assert_eq!(found.patch_bytes, p110);
        assert_eq!(
            found.companion_exheader.as_deref(),
            Some(legacy_exh.as_slice()),
            "must prefer exheader_legacy.bin over exheader.bin"
        );
        drop(found);

        // Explicit .7z mismatch names original .7z file and never leaks temp dir.
        let err = resolve_explicit_code_patch(&patch_7z_path, None, b"WRONG_REGION_CODE", tid)
            .unwrap_err();
        assert!(err.contains("sample_mod_v1.5.7z"), "{err}");
        assert!(
            !err.contains("starboard_patch_7z_"),
            "must not leak temp dir: {err}"
        );

        // Flat code.bps + exheader_legacy.bin directly inside an extracted dump folder
        // (alongside the dump's own vanilla exheader.bin) must pick exheader_legacy.bin!
        let ext_dump = root.join("extracted_dump");
        fs::create_dir_all(ext_dump.join("exefs")).unwrap();
        fs::write(ext_dump.join("code.bin"), &code_v110).unwrap();
        fs::write(ext_dump.join("exheader.bin"), &modern_exh).unwrap();
        fs::write(ext_dump.join("romfs.bin"), b"romfs").unwrap();
        fs::write(ext_dump.join("exefs/icon"), b"icon").unwrap();
        fs::write(ext_dump.join("code.bps"), &p110).unwrap();
        fs::write(ext_dump.join("exheader_legacy.bin"), &legacy_exh).unwrap();

        let flat_found = discover_code_patch(Some(&ext_dump), &[], &code_v110, tid)
            .expect("discover flat in extracted dump")
            .expect("must match flat code.bps");
        assert_eq!(
            flat_found.companion_exheader.as_deref(),
            Some(legacy_exh.as_slice())
        );

        // Luma3DS Title-ID-scoped .ips + exheader_legacy.bin inside .7z matches right TID only.
        let luma_7z_dir = root.join("luma_7z");
        fs::create_dir_all(&luma_7z_dir).unwrap();
        let ips_bytes = b"PATCH\x00\x00\x00\x00\x04\x11\x22\x33\x44EOF";
        let luma_7z = build_store_7z(&[
            ("luma/titles/0004000000f00055/code.ips", ips_bytes),
            ("luma/titles/0004000000f00055/exheader_legacy.bin", &legacy_exh),
        ]);
        let luma_7z_path = luma_7z_dir.join("tid_scoped.7z");
        fs::write(&luma_7z_path, &luma_7z).unwrap();

        let other_tid = Some(0x0004_0000_00F0_0099u64);
        assert!(!sevenz_patch_matches_code(&luma_7z_path, &code_v110, other_tid));
        assert!(sevenz_patch_matches_code(&luma_7z_path, &code_v110, tid));
        let luma_res = resolve_explicit_code_patch(&luma_7z_path, None, &code_v110, tid)
            .expect("resolve tid-matched luma 7z");
        assert_eq!(
            luma_res.companion_exheader.as_deref(),
            Some(legacy_exh.as_slice())
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn hd_hud_auto_pairs_companion_romfs_archive_and_guards_missing_layout() {
        use crate::sevenz_read::build_store_7z;

        let root = tmp_dir("hd_hud_companion_guard");
        let code = b"ORIGINAL_GAME_CODE_FOR_HD_HUD".to_vec();
        let target = b"PATCHED__GAME_CODE_FOR_HD_HUD".to_vec();
        let bps = build_test_bps(&code, &target);
        let tid = Some(0x0004_0000_00F0_0077u64);

        // 1. Standalone HD HUD .7z WITHOUT any romfs/layout/ entries inside.
        let hd_7z = build_store_7z(&[("v100/3ds/code.bps", &bps)]);
        let hd_7z_path = root.join("sample_mod_v1.5_plus_hd_hud.7z");
        fs::write(&hd_7z_path, &hd_7z).unwrap();

        // Explicit resolve MUST refuse to proceed without companion layout files.
        let err = resolve_explicit_code_patch(&hd_7z_path, None, &code, tid).unwrap_err();
        assert!(err.contains("HD HUD"), "{err}");
        assert!(err.contains("romfs/layout"), "{err}");
        assert!(err.contains("crash"), "{err}");

        // Auto-discovery MUST skip it and report it in `skipped_missing_romfs`.
        let disc_missing =
            discover_code_patch_detailed(None, std::slice::from_ref(&root), &code, tid)
                .expect("discover missing romfs");
        assert!(disc_missing.matched.is_none());
        assert_eq!(
            disc_missing.skipped_missing_romfs,
            vec!["sample_mod_v1.5_plus_hd_hud.7z".to_string()]
        );

        // 2. If a standard (non-HD-HUD) patch sits next to the incomplete HD HUD archive,
        //    auto-discovery skips the incomplete HD HUD archive and picks the working standard one!
        let std_7z = build_store_7z(&[("v100/3ds/code.bps", &bps)]);
        let std_7z_path = root.join("z_sample_mod_v1.5.7z");
        fs::write(&std_7z_path, &std_7z).unwrap();
        let disc_fallback =
            discover_code_patch_detailed(None, std::slice::from_ref(&root), &code, tid)
                .expect("discover fallback standard");
        let matched_std = disc_fallback
            .matched
            .expect("must fall through to standard patch");
        assert_eq!(matched_std.name, "z_sample_mod_v1.5");
        assert_eq!(matched_std.variant, "base");
        assert!(matched_std.romfs_overlays.is_empty());

        // 3. Place a sibling companion layout .7z (`romfs/layout/hud_main.gar` + `readme.txt`).
        let layout_7z = build_store_7z(&[
            ("romfs/layout/hud_main.gar", b"BIG_SCREEN_LAYOUT_BYTES"),
            ("readme.txt", b"ignored non-romfs doc"),
        ]);
        let layout_7z_path = root.join("sample_big_screen_layout_nintendo.7z");
        fs::write(&layout_7z_path, &layout_7z).unwrap();
        assert!(looks_like_companion_romfs_archive(&layout_7z_path));
        assert!(!looks_like_code_patch_7z(&layout_7z_path));

        // Base patch MUST NOT erroneously pair the HD HUD layout archive!
        let explicit_std = resolve_explicit_code_patch(&std_7z_path, None, &code, tid)
            .expect("resolve explicit base with sibling layout");
        assert_eq!(explicit_std.variant, "base");
        assert!(explicit_std.romfs_overlays.is_empty());
        assert_eq!(explicit_std.companion_romfs_source, None);

        // Remove standard patch -> HD HUD patch auto-pairs the sibling layout .7z!
        fs::remove_file(&std_7z_path).unwrap();
        let paired_auto = discover_code_patch_detailed(
            None,
            std::slice::from_ref(&root),
            &code,
            tid,
        )
        .expect("discover auto-paired hd_hud")
        .matched
        .expect("must pair sibling layout archive");
        assert_eq!(paired_auto.variant, "hd_hud");
        assert_eq!(
            paired_auto.companion_romfs_source.as_deref(),
            Some("sample_big_screen_layout_nintendo.7z")
        );
        assert_eq!(paired_auto.romfs_overlays.len(), 1);
        assert_eq!(paired_auto.romfs_overlays[0].0, "layout/hud_main.gar");
        assert_eq!(
            fs::read(&paired_auto.romfs_overlays[0].1).unwrap(),
            b"BIG_SCREEN_LAYOUT_BYTES"
        );
        drop(paired_auto);

        // Explicit resolve on the HD HUD .7z ALSO auto-pairs from its parent dir.
        let paired_explicit = resolve_explicit_code_patch(&hd_7z_path, None, &code, tid)
            .expect("explicit hd_hud pairs sibling layout");
        assert_eq!(
            paired_explicit.companion_romfs_source.as_deref(),
            Some("sample_big_screen_layout_nintendo.7z")
        );
        assert_eq!(paired_explicit.romfs_overlays.len(), 1);

        let _ = fs::remove_dir_all(&root);
    }
}
