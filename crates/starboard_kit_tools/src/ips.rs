//! Pure-Rust IPS, IPS32, and BPS1 binary patcher for optional 3DS `code.ips` /
//! `code.bps` patches (including Luma3DS / Magikoopa executable patches).
//!
//! Supports standard IPS (`PATCH` / `EOF`, 24-bit offsets), Luma3DS IPS32
//! (`IPS32` / `EEOF`, 32-bit offsets), and BPS1 (`BPS1` with IEEE CRC-32 checks),
//! plus safe ExHeader segment merging (copying only `[0x10..0x40]` while preserving
//! the dump's Title ID and SaveData ID). Applied to decompressed `code.bin` before
//! ARM32-to-AArch64 static recompilation so Luma3DS-style executable code patches
//! run natively at full AOT speed in Starboard ports.

use std::fs;
use std::path::{Path, PathBuf};

use crate::zip_store::crc32_ieee;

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
    if pos.checked_add(metadata_size).map_or(true, |end| end > footer_start) {
        return Err("BPS1 metadata extends past patch body".into());
    }
    pos += metadata_size;

    if data.len() != source_size {
        return Err(format!(
            "BPS1 source size mismatch (patch expects {source_size} bytes, code.bin is {} bytes; check game version/revision)",
            data.len()
        ));
    }
    let actual_source_crc = crc32_ieee(data);
    if actual_source_crc != expected_source_crc {
        return Err(format!(
            "BPS1 source CRC-32 mismatch (patch expects 0x{expected_source_crc:08X}, code.bin is 0x{actual_source_crc:08X}; check game version/revision)"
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
        if out.len().checked_add(length).map_or(true, |n| n > target_size) {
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
                if pos.checked_add(length).map_or(true, |end| end > footer_start) {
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
                        .map_or(true, |end| end > data.len())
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
    exheader: &mut Vec<u8>,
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
        for off in text_size..text_page_limit {
            let orig_b = orig_code.get(off).copied().unwrap_or(0);
            if patched_code[off] != orig_b {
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
        let needed_data_pages = (needed_data_bytes + 0xFFF) / 0x1000;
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

    let dump_dir = match dump_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        Some(_) => Path::new("."),
        None => return None,
    };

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

/// Auto-discover an optional companion `exheader.bin` next to a discovered/explicit
/// `code.bps` or `code.ips` patch, never picking the dump folder's own vanilla `exheader.bin`.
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

    if let Some(patch_dir) = patch_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        if let Some(found) = find_case_insensitive_entry(patch_dir, "exheader.bin", false) {
            if !is_dump_own_exheader(&found) {
                return Some(found);
            }
        }
    }
    if let Some(tid) = program_id.map(|id| format!("{id:016x}")) {
        if let Some(dump_dir) = dump_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            if let Some(found) = find_luma_title_entry(dump_dir, &tid, "exheader.bin") {
                if !is_dump_own_exheader(&found) {
                    return Some(found);
                }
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
    if depth > 4 {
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

/// Select the matching `.bps` (or fallback `.ips`) code patch inside a mod directory.
///
/// For multi-revision mod archives (e.g. `v100/3ds/code.bps`, `v101/3ds/code.bps`,
/// `v110/3ds/code.bps`), inspects each `.bps` header's `source_size` and IEEE CRC-32
/// against `code` so the exact revision for the user's dump is selected automatically.
/// Among matching `.bps` files, prefers `code.bps` over variant names and `3ds/` over
/// `citra/`, then shallower depth and lexicographical order.
pub fn resolve_code_patch_in_dir(dir: &Path, code: &[u8]) -> Result<PathBuf, String> {
    let mut candidates = Vec::new();
    collect_patch_files(dir, 0, &mut candidates);
    if candidates.is_empty() {
        return Err(format!("no .bps or .ips code patch found inside {}", dir.display()));
    }

    let code_crc = crc32_ieee(code);
    let mut bps_matches: Vec<((u8, u8, usize, String), PathBuf)> = Vec::new();
    let mut ips_fallback: Vec<((u8, u8, usize, String), PathBuf)> = Vec::new();

    for (depth, path) in candidates {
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
        if fname.ends_with(".bps") {
            if let Ok(bytes) = fs::read(&path) {
                if bps_matches_source(&bytes, code.len(), code_crc) {
                    let name_rank: u8 = if fname == "code.bps" { 0 } else { 1 };
                    let key = (name_rank, parent_rank, depth, path.to_string_lossy().into_owned());
                    bps_matches.push((key, path));
                }
            }
        } else if fname.ends_with(".ips") {
            let name_rank: u8 = if fname == "code.ips" { 0 } else { 1 };
            let key = (name_rank, parent_rank, depth, path.to_string_lossy().into_owned());
            ips_fallback.push((key, path));
        }
    }

    if !bps_matches.is_empty() {
        bps_matches.sort_by(|a, b| a.0.cmp(&b.0));
        return Ok(bps_matches.remove(0).1);
    }
    if ips_fallback.len() == 1 || (ips_fallback.iter().all(|((_, _, d, _), _)| *d == 0) && !ips_fallback.is_empty()) {
        ips_fallback.sort_by(|a, b| a.0.cmp(&b.0));
        return Ok(ips_fallback.remove(0).1);
    }
    Err(format!(
        "no .bps patch inside {} matches this dump's code.bin ({} bytes, CRC-32 0x{code_crc:08X}); pass the specific .bps/.ips file directly",
        dir.display(),
        code.len()
    ))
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
        encode_bps_vlq((3 << 2) | 0, &mut patch);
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
}
