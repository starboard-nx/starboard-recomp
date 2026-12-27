//! Zero-dependency decrypted 3DS ROM/dump extractor (`extract-dump`).
//!
//! Pure-Rust drop-in replacement for `kit/extract_dump.py`, `tools/sm3dl_release/ctr_rom.py`,
//! and Pillow. Handles decrypted `.3ds`/`.cci` (NCSD), `.cxi` (NCCH), `.cia` (first content),
//! and extracted folders. Contains NO keys or decryption code: encrypted images are refused.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::UNIX_EPOCH;

use starboard_arm32::sha256::{sha256_hex, Sha256};
use starboard_arm32_to_a64::game_config::supported_version_problems;

use crate::jpeg::{encode_rgb_jpeg, resize_rgb_lanczos3};

const MEDIA_UNIT: u64 = 0x200;
const NCSD_HEADER_SIZE: usize = 0x200;
const NCCH_HEADER_SIZE: usize = 0x200;
const EXHEADER_SIZE: usize = 0x800;
/// What a player is told when the dump is still encrypted.
const ENCRYPTED_DUMP: &str = "this dump is still encrypted; decrypt it first (see https://3ds.hacks.guide/dumping-titles-and-game-cartridges.html)";
/// What a player is told when NCCH NoCrypto is set yet RomFS is still ciphertext
/// (typically a 9.6+ seed-encrypted title decrypted without its console title seed).
const SEED_ENCRYPTED_ROMFS: &str = "the selected title RomFS is still encrypted or has an invalid IVFC header \
     (if this title uses seed encryption, decrypt it again on your own 3DS console with GodMode9 so your console supplies the title seed)";
const EXEFS_HEADER_SIZE: usize = 0x200;
const EXEFS_SECTION_COUNT: usize = 10;
const COPY_CHUNK_SIZE: usize = 4 * 1024 * 1024;
const MAX_DECOMPRESSED_CODE_SIZE: usize = 512 * 1024 * 1024;

#[inline]
fn u16_le(d: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([d[o], d[o + 1]])
}
#[inline]
fn u32_le(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}
#[inline]
fn u32_be(d: &[u8], o: usize) -> u32 {
    u32::from_be_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}
#[inline]
fn u16_be(d: &[u8], o: usize) -> u16 {
    u16::from_be_bytes([d[o], d[o + 1]])
}
#[inline]
fn u64_be(d: &[u8], o: usize) -> u64 {
    u64::from_be_bytes([
        d[o], d[o + 1], d[o + 2], d[o + 3], d[o + 4], d[o + 5], d[o + 6], d[o + 7],
    ])
}
#[inline]
fn u64_le(d: &[u8], o: usize) -> u64 {
    u64::from_le_bytes([
        d[o], d[o + 1], d[o + 2], d[o + 3], d[o + 4], d[o + 5], d[o + 6], d[o + 7],
    ])
}

fn to_hex(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xF) as usize] as char);
    }
    s
}

pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(to_hex(&hasher.finalize()))
}

struct WindowReader<'a> {
    file: &'a mut File,
    base: u64,
    size: u64,
}

impl<'a> WindowReader<'a> {
    fn read_exact_at(&mut self, offset: u64, len: usize, label: &str) -> Result<Vec<u8>, String> {
        let end = offset
            .checked_add(len as u64)
            .ok_or_else(|| format!("overflow reading {label}"))?;
        if end > self.size {
            return Err(format!("the ROM is truncated while reading {label}"));
        }
        self.file
            .seek(SeekFrom::Start(self.base + offset))
            .map_err(|e| format!("seek {label}: {e}"))?;
        let mut buf = vec![0u8; len];
        self.file
            .read_exact(&mut buf)
            .map_err(|_| format!("the ROM is truncated while reading {label}"))?;
        Ok(buf)
    }

    fn copy_region(&mut self, offset: u64, size: u64, dest: &Path) -> Result<(), String> {
        self.file
            .seek(SeekFrom::Start(self.base + offset))
            .map_err(|e| format!("seek RomFS: {e}"))?;
        let mut out = File::create(dest).map_err(|e| format!("create {}: {e}", dest.display()))?;
        let mut buf = vec![0u8; COPY_CHUNK_SIZE];
        let mut rem = size;
        while rem > 0 {
            let chunk = (rem as usize).min(buf.len());
            let n = self
                .file
                .read(&mut buf[..chunk])
                .map_err(|e| format!("read RomFS: {e}"))?;
            if n == 0 {
                return Err("the ROM ended while extracting RomFS".into());
            }
            out.write_all(&buf[..n])
                .map_err(|e| format!("write {}: {e}", dest.display()))?;
            rem -= n as u64;
        }
        Ok(())
    }
}

struct NcchLayout {
    partition_base: u64,
    compressed_code: bool,
    code_offset: u64,
    code_size: u64,
    exheader_offset: u64,
    romfs_offset: u64,
    romfs_size: u64,
}

fn checked_region(offset: u64, size: u64, lower: u64, upper: u64, label: &str) -> Result<(u64, u64), String> {
    if offset < lower || size == 0 || offset > upper || size > upper - offset {
        return Err(format!("{label} lies outside the selected title partition"));
    }
    Ok((offset, offset + size))
}

fn parse_ncch(
    r: &mut WindowReader<'_>,
    partition_base: u64,
    partition_size: u64,
    partition_index: usize,
) -> Result<NcchLayout, String> {
    let file_size = r.size;
    let partition_end = partition_base
        .checked_add(partition_size)
        .ok_or_else(|| format!("partition {partition_index} overflow"))?;
    checked_region(
        partition_base,
        NCCH_HEADER_SIZE as u64,
        0,
        file_size,
        &format!("partition {partition_index} NCCH header"),
    )?;
    if partition_end > file_size {
        return Err(format!("partition {partition_index} exceeds the ROM size"));
    }
    let header = r.read_exact_at(
        partition_base,
        NCCH_HEADER_SIZE,
        &format!("partition {partition_index} NCCH header"),
    )?;
    if &header[0x100..0x104] != b"NCCH" {
        return Err(format!("partition {partition_index} is not an NCCH title"));
    }
    if (header[0x18D] & 0x02) == 0 {
        return Err(format!("partition {partition_index} is not executable"));
    }
    if u32_le(&header, 0x180) == 0 {
        return Err(format!("partition {partition_index} has no ExHeader"));
    }

    let exheader_offset = partition_base + NCCH_HEADER_SIZE as u64;
    checked_region(
        exheader_offset,
        EXHEADER_SIZE as u64,
        partition_base,
        partition_end,
        "ExHeader",
    )?;
    let exheader = r.read_exact_at(exheader_offset, EXHEADER_SIZE, "ExHeader")?;

    let exefs_units = u32_le(&header, 0x1A0) as u64;
    let exefs_size_units = u32_le(&header, 0x1A4) as u64;
    if exefs_units == 0 || exefs_size_units == 0 {
        return Err(format!("partition {partition_index} has no ExeFS"));
    }
    let exefs_offset = partition_base + exefs_units * MEDIA_UNIT;
    let exefs_size = exefs_size_units * MEDIA_UNIT;
    let (_, exefs_end) = checked_region(exefs_offset, exefs_size, partition_base, partition_end, "ExeFS")?;
    let exefs_header = r.read_exact_at(exefs_offset, EXEFS_HEADER_SIZE, "ExeFS")?;

    let mut code_offset: Option<u64> = None;
    let mut code_size = 0u64;
    for sidx in 0..EXEFS_SECTION_COUNT {
        let entry = sidx * 0x10;
        let raw_name = &exefs_header[entry..entry + 8];
        let nul = raw_name.iter().position(|&b| b == 0).unwrap_or(8);
        if &raw_name[..nul] != b".code" {
            continue;
        }
        let rel_off = u32_le(&exefs_header, entry + 8) as u64;
        let sz = u32_le(&exefs_header, entry + 12) as u64;
        let off = exefs_offset + EXEFS_HEADER_SIZE as u64 + rel_off;
        checked_region(off, sz, exefs_offset + EXEFS_HEADER_SIZE as u64, exefs_end, "ExeFS .code")?;
        code_offset = Some(off);
        code_size = sz;
        break;
    }
    let Some(code_offset) = code_offset else {
        // NCCH flags[7] bit 2 (NoCrypto) is set by every decryption tool: without it the
        // ExeFS read above was ciphertext.
        if (header[0x18F] & 0x04) == 0 {
            return Err(ENCRYPTED_DUMP.into());
        }
        return Err(format!(
            "partition {partition_index} has no readable ExeFS .code section; the ROM may still be encrypted"
        ));
    };

    let romfs_units = u32_le(&header, 0x1B0) as u64;
    let romfs_size_units = u32_le(&header, 0x1B4) as u64;
    if romfs_units == 0 || romfs_size_units == 0 {
        return Err(format!("partition {partition_index} has no RomFS"));
    }
    let romfs_offset = partition_base + romfs_units * MEDIA_UNIT;
    let romfs_size = romfs_size_units * MEDIA_UNIT;
    checked_region(romfs_offset, romfs_size, partition_base, partition_end, "RomFS")?;
    let ivfc = r.read_exact_at(romfs_offset, 4, "RomFS header")?;
    if &ivfc != b"IVFC" {
        if (header[0x18F] & 0x04) == 0 {
            return Err(ENCRYPTED_DUMP.into());
        }
        return Err(SEED_ENCRYPTED_ROMFS.into());
    }

    Ok(NcchLayout {
        partition_base,
        compressed_code: (exheader[0x0D] & 1) != 0,
        code_offset,
        code_size,
        exheader_offset,
        romfs_offset,
        romfs_size,
    })
}

fn find_title_layout(r: &mut WindowReader<'_>) -> Result<NcchLayout, String> {
    let header = r.read_exact_at(0, NCSD_HEADER_SIZE, "container header")?;
    let magic = &header[0x100..0x104];
    if magic == b"NCCH" {
        return parse_ncch(r, 0, r.size, 0);
    }
    if magic != b"NCSD" {
        if &header[0..4] == b"Z3DS" {
            return Err("this file is a compressed Z3DS image (Azahar format); decompress it to a standard decrypted .3ds / .cci / .cxi / .cia first".into());
        }
        if &header[0..4] == b"3DSX" {
            return Err("this file is a 3DS homebrew executable (.3dsx), not a 3DS game dump".into());
        }
        if &header[0..4] == b"PFS0" || magic == b"HEAD" {
            return Err("this file is a Nintendo Switch image, not a Nintendo 3DS game dump".into());
        }
        if &header[0..4] == b"PK\x03\x04"
            || &header[0..6] == b"7z\xBC\xAF\x27\x1C"
            || &header[0..4] == b"Rar!"
        {
            return Err("this file is a compressed archive; extract your decrypted .3ds / .cci / .cia / .cxi dump from it first".into());
        }
        if &header[0..4] == b"BPS1" || &header[0..5] == b"PATCH" || &header[0..5] == b"IPS32" {
            return Err("this file is a code patch, not a 3DS game dump; pass it with --patch alongside your game dump or existing Switch install".into());
        }
        return Err("the selected file is not a Nintendo 3DS NCSD/NCCH image".into());
    }
    let mut failures = Vec::new();
    for pidx in 0..8usize {
        let entry = 0x120 + pidx * 8;
        let base = u32_le(&header, entry) as u64 * MEDIA_UNIT;
        let sz = u32_le(&header, entry + 4) as u64 * MEDIA_UNIT;
        if base == 0 || sz == 0 {
            continue;
        }
        match parse_ncch(r, base, sz, pidx) {
            Ok(layout) => return Ok(layout),
            Err(e) => failures.push(e),
        }
    }
    if failures.iter().any(|e| e == ENCRYPTED_DUMP) {
        return Err(ENCRYPTED_DUMP.into());
    }
    if failures.iter().any(|e| e == SEED_ENCRYPTED_ROMFS) {
        return Err(SEED_ENCRYPTED_ROMFS.into());
    }
    let detail = if failures.is_empty() {
        "the partition table is empty".to_string()
    } else {
        failures.join("; ")
    };
    Err(format!("no usable decrypted application partition was found: {detail}"))
}

fn cia_non_base_kind(program_id: u64) -> Option<&'static str> {
    match (program_id >> 32) as u32 {
        0x0004_000E => Some("an update package"),
        0x0004_008C => Some("downloadable content (DLC)"),
        _ => None,
    }
}

fn cia_first_content(file: &mut File, file_size: u64) -> Result<(u64, u64, Option<u64>), String> {
    if file_size < 0x20 {
        return Err("the .cia file is truncated (smaller than a CIA header)".into());
    }
    file.seek(SeekFrom::Start(0)).map_err(|e| format!("seek cia: {e}"))?;
    let mut header = [0u8; 0x20];
    file.read_exact(&mut header)
        .map_err(|_| "the .cia file is truncated (smaller than a CIA header)".to_string())?;
    let header_size = u32_le(&header, 0) as u64;
    let cert_size = u32_le(&header, 8) as u64;
    let ticket_size = u32_le(&header, 12) as u64;
    let tmd_size = u32_le(&header, 16) as u64;
    let content_size = u64_le(&header, 24);
    if header_size < 0x20 {
        return Err("the .cia has an invalid header size".into());
    }
    let align64 = |v: u64| (v + 63) & !63;
    let tmd_offset = align64(align64(align64(header_size) + cert_size) + ticket_size);
    let content_offset = align64(tmd_offset + tmd_size);
    if tmd_offset + 4 > file_size {
        return Err("the .cia is shorter than its title metadata".into());
    }
    file.seek(SeekFrom::Start(tmd_offset))
        .map_err(|e| format!("seek cia tmd: {e}"))?;
    let mut sig_buf = [0u8; 4];
    file.read_exact(&mut sig_buf)
        .map_err(|_| "the .cia is shorter than its title metadata".to_string())?;
    let sig_type = u32_be(&sig_buf, 0);
    let sig_size: u64 = match sig_type {
        0x10000 | 0x10003 => 0x200 + 0x3C,
        0x10001 | 0x10004 => 0x100 + 0x3C,
        0x10002 | 0x10005 => 0x3C + 0x40,
        _ => return Err("the .cia has no readable title metadata".into()),
    };
    let header_offset = tmd_offset + 4 + sig_size;
    let tmd_title_id = if header_offset
        .checked_add(0x54)
        .is_some_and(|end| end <= file_size)
    {
        file.seek(SeekFrom::Start(header_offset + 0x4C))
            .map_err(|e| format!("seek cia title id: {e}"))?;
        let mut tid_buf = [0u8; 8];
        file.read_exact(&mut tid_buf)
            .map_err(|_| "the .cia is shorter than its title metadata".to_string())?;
        Some(u64_be(&tid_buf, 0)).filter(|&id| id != 0)
    } else {
        None
    };
    let chunks = header_offset + 0xC4 + 64 * 0x24;
    if chunks + 16 > file_size {
        return Err("the .cia is shorter than its content table".into());
    }
    file.seek(SeekFrom::Start(chunks))
        .map_err(|e| format!("seek cia chunks: {e}"))?;
    let mut chunk_buf = [0u8; 16];
    file.read_exact(&mut chunk_buf)
        .map_err(|_| "the .cia is shorter than its content table".to_string())?;
    let content_type = u16_be(&chunk_buf, 6);
    let size = u64_be(&chunk_buf, 8);
    if (content_type & 1) != 0 {
        if let Some(id) = tmd_title_id {
            if let Some(kind) = cia_non_base_kind(id) {
                return Err(format!(
                    "this .cia is {kind} (title {id:016X}), not the game itself (and is also encrypted): \
                     use a decrypted dump of the game cartridge or of the installed game"
                ));
            }
        }
        return Err("this .cia is encrypted; a decrypted dump is needed (see https://3ds.hacks.guide/dumping-titles-and-game-cartridges.html)".into());
    }
    if size == 0 || content_offset.checked_add(size).is_none_or(|end| end > file_size) || size > content_size {
        return Err("the .cia is shorter than its first content".into());
    }
    Ok((content_offset, size, tmd_title_id))
}

fn open_dump_window(
    dump: &Path,
    file: &mut File,
    file_size: u64,
) -> Result<(u64, u64, Option<u64>), String> {
    let is_cia_ext = dump
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("cia"));
    if is_cia_ext {
        // If a .3ds/.cci/.cxi image was accidentally given a .cia extension,
        // recognize NCSD/NCCH magic directly instead of failing CIA parsing.
        if file_size >= 0x104 {
            file.seek(SeekFrom::Start(0x100))
                .map_err(|e| format!("seek header: {e}"))?;
            let mut magic = [0u8; 4];
            if file.read_exact(&mut magic).is_ok()
                && (&magic == b"NCSD" || &magic == b"NCCH")
            {
                return Ok((0, file_size, None));
            }
        }
        return cia_first_content(file, file_size);
    }
    Ok((0, file_size, None))
}

fn format_layout_error(dump: &Path, tmd_title_id: Option<u64>, err: String) -> String {
    if let Some(id) = tmd_title_id {
        if let Some(kind) = cia_non_base_kind(id) {
            return format!(
                "this .cia is {kind} (title {id:016X}), not the game itself: \
                 use a dump of the game cartridge or of the installed game"
            );
        }
    }
    if err.contains("3ds.hacks.guide") {
        format!("cannot read {}: {err}", dump.display())
    } else {
        format!(
            "cannot read {}: {err}\n(a decrypted .3ds, .cci, .cia or .cxi is needed; see https://3ds.hacks.guide/dumping-titles-and-game-cartridges.html)",
            dump.display()
        )
    }
}

/// A compressed `.code` whose footer holds no valid sizes. Seen on a dump of a
/// title with seed encryption that was decrypted without the title's seed: the
/// ExeFS header and icon (primary key) decrypt, the code (seeded key) does not.
const CODE_FOOTER_NOT_VALID: &str = "the dump's game code (ExeFS .code) is still encrypted or damaged: \
     its compression footer does not hold valid sizes. A title with seed encryption needs its console \
     title seed when it is decrypted: decrypt the dump again on your own 3DS console with GodMode9";

/// Decode CTR backwards-LZSS compressed ExeFS `.code` (exact port of `ctr_rom.decompress_exefs_code`).
pub fn decompress_exefs_code(compressed: &[u8]) -> Result<Vec<u8>, String> {
    if compressed.len() < 8 {
        return Err("compressed ExeFS .code is too small".into());
    }
    let buffer_top_and_bottom = u32_le(compressed, compressed.len() - 8);
    let additional_size = u32_le(compressed, compressed.len() - 4) as usize;
    let decompressed_size = compressed
        .len()
        .checked_add(additional_size)
        .ok_or(CODE_FOOTER_NOT_VALID)?;
    if decompressed_size < compressed.len() || decompressed_size > MAX_DECOMPRESSED_CODE_SIZE {
        return Err(CODE_FOOTER_NOT_VALID.into());
    }
    let footer_size = ((buffer_top_and_bottom >> 24) & 0xFF) as usize;
    let encoded_size = (buffer_top_and_bottom & 0x00FF_FFFF) as usize;
    if footer_size < 8
        || footer_size > compressed.len()
        || encoded_size < footer_size
        || encoded_size > compressed.len()
    {
        return Err(CODE_FOOTER_NOT_VALID.into());
    }

    let mut index = compressed.len() - footer_size;
    let stop_index = compressed.len() - encoded_size;
    let mut output_index = decompressed_size;
    let mut output = vec![0u8; decompressed_size];
    output[..compressed.len()].copy_from_slice(compressed);

    while index > stop_index {
        index -= 1;
        let mut control = compressed[index];
        if control == 0 && index >= stop_index + 8 && output_index >= 8 {
            let next_index = index - 8;
            let next_out = output_index - 8;
            output[next_out..output_index].copy_from_slice(&compressed[next_index..index]);
            index = next_index;
            output_index = next_out;
            continue;
        }
        for _ in 0..8 {
            if index <= stop_index || output_index == 0 {
                break;
            }
            if (control & 0x80) != 0 {
                if index < 2 {
                    return Err("compressed ExeFS .code back-reference is truncated".into());
                }
                index -= 2;
                let segment = (compressed[index] as usize) | ((compressed[index + 1] as usize) << 8);
                let segment_size = ((segment >> 12) & 0xF) + 3;
                let segment_offset = (segment & 0xFFF) + 2;
                if output_index < segment_size {
                    return Err("compressed ExeFS .code output underflow".into());
                }
                if output_index + segment_offset >= decompressed_size {
                    return Err("compressed ExeFS .code back-reference is out of range".into());
                }
                let delta = segment_offset + 1;
                let next_out = output_index - segment_size;
                if delta >= segment_size {
                    output.copy_within(next_out + delta..output_index + delta, next_out);
                    output_index = next_out;
                } else {
                    for _ in 0..segment_size {
                        let source = output_index + segment_offset;
                        output_index -= 1;
                        output[output_index] = output[source];
                    }
                }
            } else {
                if index <= stop_index || output_index == 0 {
                    return Err("compressed ExeFS .code literal is truncated".into());
                }
                index -= 1;
                output_index -= 1;
                output[output_index] = compressed[index];
            }
            control <<= 1;
        }
    }
    Ok(output)
}

fn check_icon_smdh(smdh: &[u8]) -> Result<(), String> {
    if smdh.len() < 0x24C0 + 48 * 48 * 2 || &smdh[0..4] != b"SMDH" {
        return Err("the dump's icon has no valid SMDH header".into());
    }
    Ok(())
}

fn release_regions_from_smdh(smdh: &[u8]) -> String {
    if smdh.len() < 0x201C || &smdh[0..4] != b"SMDH" {
        return String::new();
    }
    let flags = u32_le(smdh, 0x2018);
    if flags == 0x7FFF_FFFF {
        return "region free".into();
    }
    const REGIONS: &[(u32, &str)] = &[
        (0, "Japan"),
        (1, "North America"),
        (2, "Europe"),
        (3, "Australia"),
        (4, "China"),
        (5, "Korea"),
        (6, "Taiwan"),
    ];
    let names: Vec<&str> = REGIONS
        .iter()
        .filter(|&&(bit, _)| (flags & (1u32 << bit)) != 0)
        .map(|&(_, name)| name)
        .collect();
    names.join(", ")
}

fn python_title_case(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_cased = false;
    for ch in s.chars() {
        if ch.is_alphabetic() {
            if prev_cased {
                for lc in ch.to_lowercase() {
                    out.push(lc);
                }
            } else {
                for uc in ch.to_uppercase() {
                    out.push(uc);
                }
            }
            prev_cased = true;
        } else {
            out.push(ch);
            prev_cased = false;
        }
    }
    out
}

/// One UTF-16 SMDH text field up to its first NUL, trimmed; an all-capitals
/// field ("GENERIC RACER 7") in title case.
fn smdh_text(field: &[u8]) -> String {
    let mut units = Vec::with_capacity(field.len() / 2);
    for pair in field.as_chunks::<2>().0 {
        let u = u16::from_le_bytes(*pair);
        if u == 0 {
            break;
        }
        units.push(u);
    }
    let title = String::from_utf16_lossy(&units).trim().to_string();
    let has_upper = title.chars().any(char::is_uppercase);
    let is_upper = has_upper && title.chars().all(|c| !c.is_lowercase());
    if is_upper {
        python_title_case(&title)
    } else {
        title
    }
}

/// SMDH application titles: 16 entries of 0x200 bytes from offset 8 (a 0x80
/// short title, a 0x100 long title, a 0x80 publisher), in the order Japanese,
/// English, French, German, Italian, Spanish, Simplified Chinese, Korean,
/// Dutch, Portuguese, Russian, Traditional Chinese.
const SMDH_TITLES_OFFSET: usize = 8;
const SMDH_TITLE_ENTRY_SIZE: usize = 0x200;
const SMDH_TITLE_ENTRIES: usize = 16;
const SMDH_ENGLISH_TITLE: usize = 1;

/// The title entry to name the dump by: English when it has a short title,
/// otherwise the first entry that has one, so a release that fills only its
/// own language (or leaves English blank) still gets a name. English when no
/// entry has a short title.
fn smdh_title_entry(smdh: &[u8]) -> usize {
    let has_short = |entry: usize| {
        let start = SMDH_TITLES_OFFSET + entry * SMDH_TITLE_ENTRY_SIZE;
        smdh.get(start..start + 0x80).is_some_and(|field| !smdh_text(field).is_empty())
    };
    if has_short(SMDH_ENGLISH_TITLE) {
        return SMDH_ENGLISH_TITLE;
    }
    (0..SMDH_TITLE_ENTRIES).find(|&entry| has_short(entry)).unwrap_or(SMDH_ENGLISH_TITLE)
}

/// The short title (English, or the entry `smdh_title_entry` picks), as
/// title.txt holds it.
fn extract_smdh_title(smdh: &[u8]) -> String {
    let start = SMDH_TITLES_OFFSET + smdh_title_entry(smdh) * SMDH_TITLE_ENTRY_SIZE;
    smdh_text(&smdh[start..start + 0x80])
}

/// The long title of the same entry on one line, when it says more than the short one:
/// some games keep the subtitle only there ("The Chronicles of Alpha" /
/// "The Chronicles of Alpha\nEchoes of Beta"). A line that starts in lower
/// case continues the one before ("Super Sample Title for Handheld"); any
/// other line is a subtitle after a colon.
fn smdh_long_title(smdh: &[u8]) -> String {
    let start = SMDH_TITLES_OFFSET + smdh_title_entry(smdh) * SMDH_TITLE_ENTRY_SIZE + 0x80;
    let long = smdh.get(start..start + 0x100).map(smdh_text).unwrap_or_default();
    let mut out = String::with_capacity(long.len() + 4);
    for line in long.lines().map(str::trim).filter(|l| !l.is_empty()) {
        if !out.is_empty() {
            let continues = line.chars().next().is_some_and(char::is_lowercase);
            out.push_str(if continues || out.ends_with(':') { " " } else { ": " });
        }
        out.push_str(line);
    }
    out
}

/// The dump's title from its SMDH for messages (the long title when it adds to
/// the short one), or empty when the SMDH is too short to hold one.
fn dump_title_from_smdh(smdh: &[u8]) -> String {
    if smdh.len() < 8 + 0x200 + 0x80 || &smdh[0..4] != b"SMDH" {
        return String::new();
    }
    let short = extract_smdh_title(smdh);
    if smdh.len() < 8 + 0x200 + 0x180 {
        return short;
    }
    let long = smdh_long_title(smdh);
    if short.is_empty() || (long.len() > short.len() && long.contains(short.as_str())) {
        long
    } else {
        short
    }
}

fn write_icon_and_title(out: &Path) -> Result<String, String> {
    let icon_path = out.join("exefs").join("icon");
    if !icon_path.is_file() {
        return Err("the dump has no ExeFS icon file (exefs/icon)".into());
    }
    let smdh = fs::read(&icon_path).map_err(|e| format!("read {}: {e}", icon_path.display()))?;
    check_icon_smdh(&smdh)?;
    let title = extract_smdh_title(&smdh);
    fs::write(out.join("title.txt"), title.as_bytes())
        .map_err(|e| format!("write title.txt: {e}"))?;

    // Decode 48x48 RGB565 in 8x8 Morton tiles.
    let data = &smdh[0x24C0..0x24C0 + 48 * 48 * 2];
    let mut rgb48 = vec![0u8; 48 * 48 * 3];
    let mut idx = 0usize;
    for tile_y in (0..48usize).step_by(8) {
        for tile_x in (0..48usize).step_by(8) {
            for morton in 0..64usize {
                let x = (morton & 1) | ((morton >> 1) & 2) | ((morton >> 2) & 4);
                let y = ((morton >> 1) & 1) | ((morton >> 2) & 2) | ((morton >> 3) & 4);
                let val = u16_le(data, idx * 2);
                idx += 1;
                let r = ((val >> 11) & 31) as u32;
                let g = ((val >> 5) & 63) as u32;
                let b = (val & 31) as u32;
                let p = ((tile_y + y) * 48 + (tile_x + x)) * 3;
                rgb48[p] = ((r * 255) / 31) as u8;
                rgb48[p + 1] = ((g * 255) / 63) as u8;
                rgb48[p + 2] = ((b * 255) / 31) as u8;
            }
        }
    }
    let rgb256 = resize_rgb_lanczos3(&rgb48, 48, 48, 256, 256);
    let jpg = encode_rgb_jpeg(&rgb256, 256, 256, 92);
    fs::write(out.join("icon.jpg"), &jpg).map_err(|e| format!("write icon.jpg: {e}"))?;
    Ok(title)
}

#[derive(Debug, Clone)]
pub struct SupportedVersion {
    pub name: String,
    pub code_sha256: String,
    pub exheader_sha256: String,
}

/// Minimal zero-dep parser for `kit/supported.json` (or `starboard-game.json`) text.
pub fn parse_supported_versions_str(
    text: &str,
    label: &str,
) -> Result<Vec<SupportedVersion>, String> {
    use crate::dev_checks::{parse_json_str, JVal};

    let doc = parse_json_str(text).map_err(|e| format!("parse {label}: {e}"))?;
    let JVal::Obj(root) = doc else {
        return Err(format!("root is not a JSON object in {label}"));
    };
    let Some(JVal::Arr(items)) = root.get("versions").or_else(|| root.get("supported_versions"))
    else {
        return Err(format!("missing 'versions' array in {label}"));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let JVal::Obj(map) = item else {
            continue;
        };
        let get_str = |k: &str| match map.get(k) {
            Some(JVal::Str(s)) => Some(s.clone()),
            _ => None,
        };
        if let (Some(name), Some(code_sha256), Some(exheader_sha256)) = (
            get_str("name"),
            get_str("code_sha256"),
            get_str("exheader_sha256"),
        ) {
            out.push(SupportedVersion {
                name,
                code_sha256,
                exheader_sha256,
            });
        }
    }
    Ok(out)
}

/// Minimal zero-dep parser for `kit/supported.json`.
pub fn load_supported_versions(path: &Path) -> Result<Vec<SupportedVersion>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let versions = parse_supported_versions_str(&text, &path.display().to_string())?;
    for v in &versions {
        for problem in supported_version_problems(&v.name, &v.code_sha256, &v.exheader_sha256) {
            eprintln!("warning: {}: {problem}", path.display());
        }
    }
    Ok(versions)
}

/// The program ID in an ExHeader (start of its access control info, 0x200);
/// `None` when it is missing or unset (zero).
pub fn program_id_from_exheader(exheader: &[u8]) -> Option<u64> {
    let bytes: [u8; 8] = exheader.get(0x200..0x208)?.try_into().ok()?;
    Some(u64::from_le_bytes(bytes)).filter(|&id| id != 0)
}

/// What a non-game program ID names (its high 32 bits), or `None` for a game
/// application (`0004_0000`). Updates and DLC are the usual wrong file.
pub fn non_game_title_kind(program_id: u64) -> Option<&'static str> {
    match (program_id >> 32) as u32 {
        0x0004_0000 => None,
        0x0004_000E => Some("an update package"),
        0x0004_008C => Some("downloadable content (DLC)"),
        0x0004_0002 => Some("a demo"),
        0x0004_0001 => Some("a Download Play child"),
        _ => Some("not a game application"),
    }
}

/// Whether a supported release's name carries this title ID (16 upper-case hex
/// digits), however the manifest cased it.
fn name_has_title_id(name: &str, title_id_hex: &str) -> bool {
    name.to_ascii_uppercase().contains(title_id_hex)
}

fn verify_supported(
    supported: &[SupportedVersion],
    code_hash: &str,
    exheader_hash: &str,
    regions: &str,
    program_id: Option<u64>,
    title: &str,
) -> Result<String, String> {
    if let Some(v) = supported
        .iter()
        .find(|v| v.code_sha256.eq_ignore_ascii_case(code_hash) && v.exheader_sha256.eq_ignore_ascii_case(exheader_hash))
    {
        return Ok(v.name.clone());
    }
    // Cartridge (.3ds) vs eShop / converted (.cia) dumps of the exact same
    // build can differ in ExHeader metadata (e.g. SDApplication flag or
    // AccessDesc signature) while sharing a bit-identical decompressed code.bin
    // and game title ID. Accept when both code_sha256 and the declared game
    // program ID match; the player's own exheader.bin hash is still recorded in
    // their local process manifest.
    if let Some(id) = program_id {
        if non_game_title_kind(id).is_none() {
            let hex = format!("{id:016X}");
            if let Some(v) = supported.iter().find(|v| {
                v.code_sha256.eq_ignore_ascii_case(code_hash) && name_has_title_id(&v.name, &hex)
            }) {
                return Ok(v.name.clone());
            }
            // Cross-region shared-binary revisions (e.g. a regional Rev 1 reprint
            // whose decompressed code.bin is bit-identical to another supported
            // region's Rev 1 while carrying this region's verified title ID):
            // accept when BOTH the game title ID and the code_sha256 independently
            // match verified entries in supported.json for this title.
            if supported.iter().any(|v| name_has_title_id(&v.name, &hex)) {
                if let Some(code_match) = supported
                    .iter()
                    .find(|v| v.code_sha256.eq_ignore_ascii_case(code_hash))
                {
                    let label = if regions.is_empty() {
                        format!("title {hex} (compatible with {})", code_match.name)
                    } else {
                        format!("{regions}, title {hex} (compatible with {})", code_match.name)
                    };
                    return Ok(label);
                }
            }
        }
    }
    let sup_names: Vec<&str> = supported.iter().map(|v| v.name.as_str()).collect();
    if let Some(id) = program_id {
        if let Some(kind) = non_game_title_kind(id) {
            return Err(format!(
                "this file is {kind} (title {id:016X}), not the game itself: use a dump of the game \
                 cartridge or of the installed game;\nsupported: {}",
                sup_names.join("; ")
            ));
        }
    }
    let which = if regions.is_empty() {
        "this release".to_string()
    } else {
        format!("the release for {regions}")
    };
    if let Some(id) = program_id {
        // A title ID that no supported release has: another game, not another version of this one.
        let hex = format!("{id:016X}");
        if !supported.iter().any(|v| name_has_title_id(&v.name, &hex)) {
            let named = if title.is_empty() { String::new() } else { format!("'{title}' ") };
            return Err(format!(
                "this dump is {named}({which}, title {hex}), a different game from the one this port runs;\nsupported: {}",
                sup_names.join("; ")
            ));
        }
    }
    let title_id = program_id.map(|id| format!(", title {id:016X}")).unwrap_or_default();
    Err(format!(
        "this copy of the game is {which}{title_id}, which is not supported yet (code.bin sha256 {code_hash}, exheader.bin sha256 {exheader_hash});\nsupported: {}",
        sup_names.join("; ")
    ))
}

fn is_archive_suffix(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "zip" | "7z" | "rar" | "gz" | "tar" | "xz"
    )
}

pub fn check_only_dump(dump: &Path, supported_path: &Path) -> Result<String, String> {
    if !dump.exists() {
        return Err(format!("no such file or folder: {}", dump.display()));
    }
    if dump.is_file() && is_archive_suffix(dump) {
        let fname = dump.file_name().unwrap_or_default().to_string_lossy();
        return Err(format!(
            "{fname} is a compressed archive; extract it first (the kit needs a decrypted .3ds, .cci, .cia, .cxi, or folder)"
        ));
    }
    let supported = load_supported_versions(supported_path)?;
    let (code_hash, exheader_hash, regions, program_id, title) = if dump.is_dir() {
        for req in ["code.bin", "exheader.bin", "romfs.bin"] {
            if !dump.join(req).is_file() {
                return Err(format!("{} has no {req}", dump.display()));
            }
        }
        if !dump.join("exefs").is_dir() {
            return Err(format!("{} has no exefs/ folder", dump.display()));
        }
        let icon_path = dump.join("exefs").join("icon");
        if !icon_path.is_file() {
            return Err("the dump has no ExeFS icon file (exefs/icon)".into());
        }
        let icon_bytes = fs::read(&icon_path).map_err(|e| format!("read icon: {e}"))?;
        check_icon_smdh(&icon_bytes)?;
        let regions = release_regions_from_smdh(&icon_bytes);
        (
            sha256_file(&dump.join("code.bin"))?,
            sha256_file(&dump.join("exheader.bin"))?,
            regions,
            fs::read(dump.join("exheader.bin")).ok().as_deref().and_then(program_id_from_exheader),
            dump_title_from_smdh(&icon_bytes),
        )
    } else {
        let mut f = File::open(dump).map_err(|e| format!("open {}: {e}", dump.display()))?;
        let file_size = f.metadata().map_err(|e| format!("stat: {e}"))?.len();
        let (base, size, tmd_title_id) = open_dump_window(dump, &mut f, file_size)?;
        let mut r = WindowReader {
            file: &mut f,
            base,
            size,
        };
        let layout = find_title_layout(&mut r)
            .map_err(|e| format_layout_error(dump, tmd_title_id, e))?;
        let exheader = r.read_exact_at(layout.exheader_offset, EXHEADER_SIZE, "ExHeader")?;
        let raw_code = r.read_exact_at(layout.code_offset, layout.code_size as usize, "ExeFS .code")?;
        let code = if layout.compressed_code {
            decompress_exefs_code(&raw_code)?
        } else {
            raw_code
        };
        let ncch = r.read_exact_at(layout.partition_base, NCCH_HEADER_SIZE, "NCCH header")?;
        let exefs_offset = layout.partition_base + u32_le(&ncch, 0x1A0) as u64 * MEDIA_UNIT;
        let exefs_header = r.read_exact_at(exefs_offset, EXEFS_HEADER_SIZE, "ExeFS header")?;
        let mut icon_bytes: Option<Vec<u8>> = None;
        for idx in 0..10usize {
            let entry = idx * 16;
            let raw_name = &exefs_header[entry..entry + 8];
            let nul = raw_name.iter().position(|&b| b == 0).unwrap_or(8);
            let off = u32_le(&exefs_header, entry + 8) as u64;
            let len = u32_le(&exefs_header, entry + 12) as u64;
            if &raw_name[..nul] == b"icon" && len > 0 {
                let abs = exefs_offset + 0x200 + off;
                if abs + len > r.size {
                    return Err("ExeFS icon extends past the end of the image".into());
                }
                icon_bytes = Some(r.read_exact_at(abs, len as usize, "ExeFS icon")?);
                break;
            }
        }
        let icon_bytes = icon_bytes.ok_or("the dump has no ExeFS icon file (exefs/icon)")?;
        check_icon_smdh(&icon_bytes)?;
        let regions = release_regions_from_smdh(&icon_bytes);
        let title = dump_title_from_smdh(&icon_bytes);
        (sha256_hex(&code), sha256_hex(&exheader), regions, program_id_from_exheader(&exheader), title)
    };
    let name = verify_supported(&supported, &code_hash, &exheader_hash, &regions, program_id, &title)?;
    println!("dump check ok: {name}");
    Ok(name)
}

fn mtime_ns(path: &Path) -> Result<(u64, u128), String> {
    let meta = fs::metadata(path).map_err(|e| format!("stat {}: {e}", path.display()))?;
    let ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    Ok((meta.len(), ns))
}

fn dump_fingerprint_token(dump: &Path) -> Result<String, String> {
    if dump.is_dir() {
        let mut entries: BTreeMap<String, (u64, u128)> = BTreeMap::new();
        for rel in ["code.bin", "exheader.bin", "romfs.bin"] {
            let p = dump.join(rel);
            if !p.is_file() {
                return Ok("invalid".into());
            }
            entries.insert(rel.to_string(), mtime_ns(&p)?);
        }
        let exefs_dir = dump.join("exefs");
        if !exefs_dir.is_dir() {
            return Ok("invalid".into());
        }
        for ent in fs::read_dir(&exefs_dir).map_err(|e| format!("read_dir exefs: {e}"))? {
            let ent = ent.map_err(|e| format!("exefs entry: {e}"))?;
            let p = ent.path();
            if p.is_file() {
                let name = ent.file_name().to_string_lossy().into_owned();
                entries.insert(format!("exefs/{name}"), mtime_ns(&p)?);
            }
        }
        if !entries.contains_key("exefs/icon") {
            return Ok("invalid".into());
        }
        let mut s = String::from("dir:");
        for (k, (sz, mt)) in entries {
            s.push_str(&format!("{k}={sz}:{mt};"));
        }
        Ok(s)
    } else {
        let (size, mt) = mtime_ns(dump)?;
        let mut f = File::open(dump).map_err(|e| format!("open {}: {e}", dump.display()))?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 65536];
        let n1 = f.read(&mut buf).map_err(|e| format!("read sample: {e}"))?;
        hasher.update(&buf[..n1]);
        if size > 65536 {
            f.seek(SeekFrom::Start(size.saturating_sub(65536)))
                .map_err(|e| format!("seek sample tail: {e}"))?;
            let n2 = f.read(&mut buf).map_err(|e| format!("read sample tail: {e}"))?;
            hasher.update(&buf[..n2]);
        }
        let suffix = dump
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| format!(".{}", s.to_ascii_lowercase()))
            .unwrap_or_default();
        Ok(format!("file:{suffix}:{size}:{mt}:{}", to_hex(&hasher.finalize())))
    }
}

type ReusedExtraction = (String, String, Vec<u8>, Vec<u8>, String);
type PreparedDumpInputs = (Vec<u8>, Vec<u8>, Vec<u8>, RomfsCopySource);

fn try_reuse_extraction(
    out: &Path,
    fp: &str,
    supported: Option<&[SupportedVersion]>,
) -> Option<ReusedExtraction> {
    let stamp_path = out.join(".extract-stamp.rust");
    let stamp = fs::read_to_string(&stamp_path).ok()?;
    for req in ["code.bin", "exheader.bin", "romfs.bin", "exefs/icon", "icon.jpg", "title.txt"] {
        if !out.join(req).is_file() {
            return None;
        }
    }
    let mut lines = stamp.lines();
    let s_fp = lines.next()?;
    let s_code = lines.next()?;
    let s_exh = lines.next()?;
    if s_fp != fp {
        return None;
    }
    let exheader_bytes = fs::read(out.join("exheader.bin")).ok()?;
    if sha256_hex(&exheader_bytes) != s_exh {
        return None;
    }
    let program_id = program_id_from_exheader(&exheader_bytes);
    let name = match supported {
        Some(list) => verify_supported(list, s_code, s_exh, "", program_id, "").ok()?,
        None => "any-title".to_string(),
    };
    let code_bytes = fs::read(out.join("code.bin")).ok()?;
    let code_hash = sha256_hex(&code_bytes);
    if code_hash != s_code {
        return None;
    }
    let title = fs::read_to_string(out.join("title.txt")).ok()?;
    Some((name, title, code_bytes, exheader_bytes, code_hash))
}

pub fn extract_dump(dump: &Path, out: &Path, supported_path: &Path) -> Result<(), String> {
    extract_dump_opt(dump, out, Some(supported_path))
}

pub fn extract_dump_opt(
    dump: &Path,
    out: &Path,
    supported_path: Option<&Path>,
) -> Result<(), String> {
    let supported = match supported_path {
        Some(p) => Some(load_supported_versions(p)?),
        None => None,
    };
    extract_dump_with_versions(dump, out, supported.as_deref())
}

#[derive(Debug, Clone)]
pub struct ExtractedDumpInfo {
    pub version_name: String,
    pub title: String,
    pub reused: bool,
}

pub fn extract_dump_with_versions(
    dump: &Path,
    out: &Path,
    supported: Option<&[SupportedVersion]>,
) -> Result<(), String> {
    let info = extract_dump_with_versions_info(dump, out, supported)?;
    if info.reused {
        println!("dump: {}, title '{}' (reused)", info.version_name, info.title);
    } else {
        println!("dump: {}, title '{}'", info.version_name, info.title);
    }
    Ok(())
}

/// Staged dump preparation result so callers (like `switch_setup`) can overlap
/// copying `romfs.bin` and encoding `icon.jpg` concurrently with AOT compilation.
pub struct PreparedDump {
    pub info: ExtractedDumpInfo,
    pub code_bytes: Vec<u8>,
    pub exheader_bytes: Vec<u8>,
    pub code_hash: String,
    pub pending: Option<PendingDumpFinish>,
}

pub struct PendingDumpFinish {
    dump: std::path::PathBuf,
    out: std::path::PathBuf,
    romfs_source: RomfsCopySource,
    fp: String,
    code_hash: String,
    exheader_hash: String,
}

enum RomfsCopySource {
    DirCopy,
    ImageWindow { abs_offset: u64, size: u64 },
}

impl PendingDumpFinish {
    pub fn finish(self) -> Result<String, String> {
        let copy_res: Result<(), String> = match self.romfs_source {
            RomfsCopySource::DirCopy => fs::copy(self.dump.join("romfs.bin"), self.out.join("romfs.bin"))
                .map(|_| ())
                .map_err(|e| format!("copy romfs.bin: {e}")),
            RomfsCopySource::ImageWindow { abs_offset, size } => (|| {
                let mut f = File::open(&self.dump)
                    .map_err(|e| format!("open {}: {e}", self.dump.display()))?;
                let file_size = f.metadata().map_err(|e| format!("stat: {e}"))?.len();
                let mut r = WindowReader {
                    file: &mut f,
                    base: 0,
                    size: file_size,
                };
                r.copy_region(abs_offset, size, &self.out.join("romfs.bin"))
            })(),
        };
        if let Err(e) = copy_res {
            let _ = fs::remove_dir_all(&self.out);
            return Err(e);
        }
        let title = match write_icon_and_title(&self.out) {
            Ok(t) => t,
            Err(e) => {
                let _ = fs::remove_dir_all(&self.out);
                return Err(e);
            }
        };
        let stamp = format!("{}\n{}\n{}\n", self.fp, self.code_hash, self.exheader_hash);
        let _ = fs::write(self.out.join(".extract-stamp.rust"), stamp.as_bytes());
        Ok(title)
    }
}

/// Phase 1 of dump extraction: extracts & verifies `exheader.bin`, `code.bin`,
/// and `exefs/*` in memory before copying the large `romfs.bin`, returning both
/// the verified buffers and a `PendingDumpFinish` handle to copy `romfs.bin` +
/// encode `icon.jpg` (potentially concurrently with AOT compilation).
pub fn prepare_dump_for_setup(
    dump: &Path,
    out: &Path,
    supported: Option<&[SupportedVersion]>,
) -> Result<PreparedDump, String> {
    if !dump.exists() {
        return Err(format!("no such file or folder: {}", dump.display()));
    }
    if let (Ok(cd), Ok(co)) = (fs::canonicalize(dump), fs::canonicalize(out)) {
        if cd == co {
            return Err(format!(
                "output directory cannot be the same as the input dump: {}",
                dump.display()
            ));
        }
    }
    if dump.is_file() && is_archive_suffix(dump) {
        let fname = dump.file_name().unwrap_or_default().to_string_lossy();
        return Err(format!(
            "{fname} is a compressed archive; extract it first (the kit needs a decrypted .3ds, .cci, .cia, .cxi, or folder)"
        ));
    }

    let fp = dump_fingerprint_token(dump)?;
    if let Some((name, title, code_bytes, exheader_bytes, code_hash)) =
        try_reuse_extraction(out, &fp, supported)
    {
        return Ok(PreparedDump {
            info: ExtractedDumpInfo {
                version_name: name,
                title,
                reused: true,
            },
            code_bytes,
            exheader_bytes,
            code_hash,
            pending: None,
        });
    }

    if out.exists() {
        fs::remove_dir_all(out).map_err(|e| format!("remove {}: {e}", out.display()))?;
    }

    let prep_res: Result<PreparedDumpInputs, String> = if dump.is_dir() {
        (|| {
            for req in ["code.bin", "exheader.bin", "romfs.bin"] {
                if !dump.join(req).is_file() {
                    return Err(format!("{} has no {req}", dump.display()));
                }
            }
            if !dump.join("exefs").is_dir() {
                return Err(format!("{} has no exefs/ folder", dump.display()));
            }
            let code_bytes = fs::read(dump.join("code.bin"))
                .map_err(|e| format!("read code.bin: {e}"))?;
            let exheader_bytes = fs::read(dump.join("exheader.bin"))
                .map_err(|e| format!("read exheader.bin: {e}"))?;
            fs::create_dir_all(out.join("exefs")).map_err(|e| format!("mkdir out: {e}"))?;
            fs::write(out.join("code.bin"), &code_bytes)
                .map_err(|e| format!("write code.bin: {e}"))?;
            fs::write(out.join("exheader.bin"), &exheader_bytes)
                .map_err(|e| format!("write exheader.bin: {e}"))?;
            let mut icon_bytes = Vec::new();
            for ent in fs::read_dir(dump.join("exefs")).map_err(|e| format!("read exefs: {e}"))? {
                let ent = ent.map_err(|e| format!("exefs ent: {e}"))?;
                let p = ent.path();
                if p.is_file() {
                    let data = fs::read(&p).map_err(|e| format!("read exefs file: {e}"))?;
                    if ent.file_name() == "icon" {
                        icon_bytes = data.clone();
                    }
                    fs::write(out.join("exefs").join(ent.file_name()), &data)
                        .map_err(|e| format!("copy exefs file: {e}"))?;
                }
            }
            Ok((code_bytes, exheader_bytes, icon_bytes, RomfsCopySource::DirCopy))
        })()
    } else {
        (|| {
            let mut f = File::open(dump).map_err(|e| format!("open {}: {e}", dump.display()))?;
            let file_size = f.metadata().map_err(|e| format!("stat: {e}"))?.len();
            let (base, size, tmd_title_id) = open_dump_window(dump, &mut f, file_size)?;
            let mut r = WindowReader {
                file: &mut f,
                base,
                size,
            };
            let layout = find_title_layout(&mut r)
                .map_err(|e| format_layout_error(dump, tmd_title_id, e))?;
            let exheader_bytes = r.read_exact_at(layout.exheader_offset, EXHEADER_SIZE, "ExHeader")?;
            let raw_code = r.read_exact_at(layout.code_offset, layout.code_size as usize, "ExeFS .code")?;
            let code_bytes = if layout.compressed_code {
                decompress_exefs_code(&raw_code)?
            } else {
                raw_code
            };
            fs::create_dir_all(out.join("exefs")).map_err(|e| format!("mkdir exefs: {e}"))?;
            fs::write(out.join("exheader.bin"), &exheader_bytes)
                .map_err(|e| format!("write exheader.bin: {e}"))?;
            fs::write(out.join("code.bin"), &code_bytes)
                .map_err(|e| format!("write code.bin: {e}"))?;

            let ncch = r.read_exact_at(layout.partition_base, NCCH_HEADER_SIZE, "NCCH header")?;
            let exefs_offset = layout.partition_base + u32_le(&ncch, 0x1A0) as u64 * MEDIA_UNIT;
            let exefs_header = r.read_exact_at(exefs_offset, EXEFS_HEADER_SIZE, "ExeFS header")?;
            let exefs_out = out.join("exefs");
            let mut icon_bytes = Vec::new();
            for idx in 0..10usize {
                let entry = idx * 16;
                let raw_name = &exefs_header[entry..entry + 8];
                let nul = raw_name.iter().position(|&b| b == 0).unwrap_or(8);
                let name = String::from_utf8_lossy(&raw_name[..nul]).into_owned();
                let off = u32_le(&exefs_header, entry + 8) as u64;
                let len = u32_le(&exefs_header, entry + 12) as u64;
                if name.is_empty()
                    || len == 0
                    || name == ".code"
                    || name.contains('/')
                    || name.contains('\\')
                    || name == "."
                    || name == ".."
                {
                    continue;
                }
                let abs = exefs_offset + 0x200 + off;
                if abs + len > r.size {
                    return Err(format!("ExeFS section '{name}' extends past the end of the image"));
                }
                let sec = r.read_exact_at(abs, len as usize, &format!("ExeFS '{name}'"))?;
                if name == "icon" {
                    icon_bytes = sec.clone();
                }
                fs::write(exefs_out.join(&name), &sec)
                    .map_err(|e| format!("write exefs/{name}: {e}"))?;
            }
            Ok((
                code_bytes,
                exheader_bytes,
                icon_bytes,
                RomfsCopySource::ImageWindow {
                    abs_offset: base + layout.romfs_offset,
                    size: layout.romfs_size,
                },
            ))
        })()
    };

    let (code_bytes, exheader_bytes, icon_bytes, romfs_source) = match prep_res {
        Ok(v) => v,
        Err(e) => {
            let _ = fs::remove_dir_all(out);
            return Err(e);
        }
    };

    let code_hash = sha256_hex(&code_bytes);
    let exheader_hash = sha256_hex(&exheader_bytes);
    let regions = release_regions_from_smdh(&icon_bytes);
    let title = dump_title_from_smdh(&icon_bytes);
    let name = match supported {
        Some(list) => match verify_supported(
            list,
            &code_hash,
            &exheader_hash,
            &regions,
            program_id_from_exheader(&exheader_bytes),
            &title,
        ) {
            Ok(n) => n,
            Err(e) => {
                let _ = fs::remove_dir_all(out);
                return Err(e);
            }
        },
        None => {
            if regions.is_empty() {
                "any-title".to_string()
            } else {
                format!("any-title ({regions})")
            }
        }
    };

    Ok(PreparedDump {
        info: ExtractedDumpInfo {
            version_name: name,
            title,
            reused: false,
        },
        code_bytes,
        exheader_bytes,
        code_hash: code_hash.clone(),
        pending: Some(PendingDumpFinish {
            dump: dump.to_path_buf(),
            out: out.to_path_buf(),
            romfs_source,
            fp,
            code_hash,
            exheader_hash,
        }),
    })
}

pub fn extract_dump_with_versions_info(
    dump: &Path,
    out: &Path,
    supported: Option<&[SupportedVersion]>,
) -> Result<ExtractedDumpInfo, String> {
    let mut prepared = prepare_dump_for_setup(dump, out, supported)?;
    if let Some(pending) = prepared.pending.take() {
        prepared.info.title = pending.finish()?;
    }
    Ok(prepared.info)
}

#[cfg(test)]
mod encrypted_dump_tests {
    use super::*;

    /// An NCSD whose one executable partition has an ExeFS without a `.code` name (what an
    /// encrypted ExeFS reads as), with NCCH flags[7] (NoCrypto) as given.
    fn ncsd(no_crypto: bool) -> Vec<u8> {
        let mut rom = vec![0u8; 0x8000];
        rom[0x100..0x104].copy_from_slice(b"NCSD");
        rom[0x120..0x124].copy_from_slice(&0x20u32.to_le_bytes()); // partition 0 at 0x4000
        rom[0x124..0x128].copy_from_slice(&0x20u32.to_le_bytes()); // 0x4000 bytes
        let n = 0x4000;
        rom[n + 0x100..n + 0x104].copy_from_slice(b"NCCH");
        rom[n + 0x180..n + 0x184].copy_from_slice(&0x400u32.to_le_bytes()); // ExHeader size
        rom[n + 0x18D] = 0x02; // executable
        rom[n + 0x18F] = if no_crypto { 0x04 } else { 0x00 };
        rom[n + 0x1A0..n + 0x1A4].copy_from_slice(&0x10u32.to_le_bytes()); // ExeFS at +0x2000
        rom[n + 0x1A4..n + 0x1A8].copy_from_slice(&0x01u32.to_le_bytes());
        for (i, b) in rom[n + 0x2000..n + 0x2200].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(97).wrapping_add(13); // no ".code" name
        }
        rom
    }

    fn layout_error(rom: &[u8]) -> String {
        let dir = std::env::temp_dir().join(format!("starboard_encrypted_dump_{}_{}", std::process::id(), rom[0x418F]));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("dump.3ds");
        fs::write(&path, rom).unwrap();
        let mut file = File::open(&path).unwrap();
        let size = rom.len() as u64;
        let mut r = WindowReader { file: &mut file, base: 0, size };
        let err = match find_title_layout(&mut r) {
            Ok(_) => String::new(),
            Err(e) => e,
        };
        let _ = fs::remove_dir_all(&dir);
        err
    }

    #[test]
    fn an_encrypted_partition_is_named_as_such() {
        assert_eq!(layout_error(&ncsd(false)), ENCRYPTED_DUMP);
        let decrypted = layout_error(&ncsd(true));
        assert!(decrypted.contains("has no readable ExeFS .code section"), "{decrypted}");
    }
}

#[cfg(test)]
mod dump_message_tests {
    use super::*;

    /// An SMDH with the given English short and long titles (title 1).
    fn smdh(short: &str, long: &str) -> Vec<u8> {
        let mut icon = vec![0u8; 0x36C0];
        icon[0..4].copy_from_slice(b"SMDH");
        for (base, text) in [(8 + 0x200, short), (8 + 0x280, long)] {
            for (i, u) in text.encode_utf16().enumerate() {
                icon[base + i * 2..base + i * 2 + 2].copy_from_slice(&u.to_le_bytes());
            }
        }
        icon
    }

    #[test]
    fn messages_name_the_game_by_its_long_title_when_it_adds_a_subtitle() {
        let cases = [
            ("The Chronicles of Alpha", "The Chronicles of Alpha\nEchoes of Beta", "The Chronicles of Alpha: Echoes of Beta"),
            ("Super Sample Title", "Super Sample Title\nfor Handheld", "Super Sample Title for Handheld"),
            ("Shadow Edition", "The Chronicles of Alpha\nShadow Edition", "The Chronicles of Alpha: Shadow Edition"),
            ("Skyward Quest: Prelude", "Skyward Quest:\nPrelude", "Skyward Quest: Prelude"),
            ("SUPER MARIO 3D LAND", "SUPER MARIO 3D LAND", "Super Mario 3D Land"),
            ("GENERIC RACER 7", "", "Generic Racer 7"),
            ("", "Island Simulator", "Island Simulator"),
            ("Haunted Estate", "Another Game", "Haunted Estate"),
        ];
        for (short, long, want) in cases {
            let icon = smdh(short, long);
            assert_eq!(dump_title_from_smdh(&icon), want, "{short:?} / {long:?}");
            // title.txt keeps the short title.
            assert_eq!(extract_smdh_title(&icon), smdh_text(short.encode_utf16().flat_map(u16::to_le_bytes).collect::<Vec<u8>>().as_slice()));
        }
        assert_eq!(dump_title_from_smdh(&smdh("Short", "Short")[..8 + 0x280]), "Short");
        assert_eq!(dump_title_from_smdh(b"SMDH"), "");
    }

    #[test]
    fn a_code_still_encrypted_is_named_with_the_seed_hint() {
        // Footer words of a seed-encrypted dump decrypted without its seed.
        let mut code = vec![0x29u8; 0x100];
        let n = code.len();
        code[n - 8..n - 4].copy_from_slice(&0x31A6_014Fu32.to_le_bytes());
        code[n - 4..].copy_from_slice(&0x84E0_8987u32.to_le_bytes());
        assert_eq!(decompress_exefs_code(&code).unwrap_err(), CODE_FOOTER_NOT_VALID);
        // Sizes that fit but a footer longer than the code.
        code[n - 4..].copy_from_slice(&0x10u32.to_le_bytes());
        assert_eq!(decompress_exefs_code(&code).unwrap_err(), CODE_FOOTER_NOT_VALID);
        assert!(CODE_FOOTER_NOT_VALID.contains("GodMode9"));
    }

    /// An SMDH whose only short titles are in the given entries.
    fn smdh_with_entries(entries: &[(usize, &str)]) -> Vec<u8> {
        let mut icon = vec![0u8; 0x36C0];
        icon[0..4].copy_from_slice(b"SMDH");
        for &(entry, text) in entries {
            let base = 8 + entry * 0x200;
            for (i, u) in text.encode_utf16().enumerate() {
                icon[base + i * 2..base + i * 2 + 2].copy_from_slice(&u.to_le_bytes());
            }
        }
        icon
    }

    #[test]
    fn a_dump_with_no_english_title_is_named_by_another_entry() {
        // Simplified Chinese (6), Korean (7) or Traditional Chinese (11) only.
        for (entry, text) in [
            (6usize, "\u{8D85}\u{7EA7}\u{9A6C}\u{529B}\u{6B27} 3D\u{4E50}\u{56ED}"),
            (7, "\u{C288}\u{D37C} \u{B9C8}\u{B9AC}\u{C624} 3D\u{B79C}\u{B4DC}"),
            (11, "\u{8D85}\u{7D1A}\u{746A}\u{5229}\u{6B50} 3D\u{6A02}\u{5712}"),
        ] {
            let icon = smdh_with_entries(&[(entry, text)]);
            assert_eq!(smdh_title_entry(&icon), entry);
            assert_eq!(extract_smdh_title(&icon), text);
            assert_eq!(dump_title_from_smdh(&icon), text);
        }
        // English wins whenever it is there; otherwise the first filled entry.
        let both = smdh_with_entries(&[(0, "Nihongo"), (1, "English"), (7, "Hangul")]);
        assert_eq!(extract_smdh_title(&both), "English");
        let no_english = smdh_with_entries(&[(0, "Nihongo"), (7, "Hangul")]);
        assert_eq!(extract_smdh_title(&no_english), "Nihongo");
        // No title anywhere: empty, as before.
        assert_eq!(extract_smdh_title(&smdh_with_entries(&[])), "");
        // An SMDH cut off before the entry that has the title reads as untitled.
        let cut = &smdh_with_entries(&[(7, "Hangul")])[..8 + 0x200 + 0x180];
        assert_eq!(dump_title_from_smdh(cut), "");
    }

    #[test]
    fn region_names_follow_the_smdh_region_lockout_bits() {
        let with_flags = |flags: u32| {
            let mut icon = smdh_with_entries(&[]);
            icon[0x2018..0x201C].copy_from_slice(&flags.to_le_bytes());
            release_regions_from_smdh(&icon)
        };
        assert_eq!(with_flags(0x01), "Japan");
        assert_eq!(with_flags(0x02), "North America");
        assert_eq!(with_flags(0x0C), "Europe, Australia");
        assert_eq!(with_flags(0x10), "China");
        assert_eq!(with_flags(0x20), "Korea");
        assert_eq!(with_flags(0x40), "Taiwan");
        assert_eq!(with_flags(0x7FFF_FFFF), "region free");
        assert_eq!(with_flags(0), "");
    }

    #[test]
    fn a_title_id_matches_however_the_manifest_cases_it() {
        let list = vec![SupportedVersion {
            name: "China (CTR-N-JREC, title 0004000000089f00)".into(),
            code_sha256: "aa".repeat(32),
            // One digit short, as a manifest typo leaves it: never a strict match.
            exheader_sha256: "bb".repeat(32)[1..].to_string(),
        }];
        let id = Some(0x0004_0000_0008_9F00);
        // The same code and title ID still pass (the container-agnostic match).
        assert_eq!(
            verify_supported(&list, &"aa".repeat(32), &"bb".repeat(32), "China", id, "").unwrap(),
            list[0].name
        );
        // Another build of that title is "not supported yet", not "a different game".
        let other = verify_supported(&list, &"cc".repeat(32), &"bb".repeat(32), "China", id, "").unwrap_err();
        assert!(other.contains("the release for China, title 0004000000089F00, which is not supported yet"), "{other}");
    }

    fn supported() -> Vec<SupportedVersion> {
        vec![SupportedVersion {
            name: "Europe, v0 (CTR-P-AREP, title 0004000000053F00)".into(),
            code_sha256: "aa".repeat(32),
            exheader_sha256: "bb".repeat(32),
        }]
    }

    #[test]
    fn program_id_is_read_from_the_exheader() {
        let mut exheader = vec![0u8; 0x400];
        exheader[0x200..0x208].copy_from_slice(&0x0004_0000_0005_3F00u64.to_le_bytes());
        assert_eq!(program_id_from_exheader(&exheader), Some(0x0004_0000_0005_3F00));
        assert_eq!(program_id_from_exheader(&exheader[..0x204]), None);
        assert_eq!(program_id_from_exheader(&[0u8; 0x400]), None);
    }

    #[test]
    fn non_game_titles_are_named() {
        assert_eq!(non_game_title_kind(0x0004_0000_0005_3F00), None);
        assert_eq!(non_game_title_kind(0x0004_000E_0005_3F00), Some("an update package"));
        assert_eq!(non_game_title_kind(0x0004_008C_0005_3F00), Some("downloadable content (DLC)"));
        assert_eq!(non_game_title_kind(0x0004_0002_0005_3F00), Some("a demo"));
        assert_eq!(non_game_title_kind(0x0004_0130_0000_1002), Some("not a game application"));
    }

    #[test]
    fn unsupported_messages_say_what_the_file_is() {
        let list = supported();
        let ok = verify_supported(&list, &"aa".repeat(32), &"bb".repeat(32), "Europe", None, "");
        assert_eq!(ok.unwrap(), list[0].name);

        // Container-agnostic match: .3ds vs .cia ExHeader differences (SDApplication /
        // AccessDesc) still pass when code.bin SHA-256 and game title ID match.
        let cia_variant = verify_supported(
            &list,
            &"aa".repeat(32),
            &"ee".repeat(32),
            "Europe",
            Some(0x0004_0000_0005_3F00),
            "",
        );
        assert_eq!(cia_variant.unwrap(), list[0].name);

        // Same code_sha256 with a mismatched or non-game title ID must still fail.
        assert!(verify_supported(
            &list,
            &"aa".repeat(32),
            &"ee".repeat(32),
            "Europe",
            Some(0x0004_000E_0005_3F00),
            "",
        )
        .is_err());
        assert!(verify_supported(
            &list,
            &"aa".repeat(32),
            &"ee".repeat(32),
            "Europe",
            Some(0x0004_0000_00F0_0001),
            "",
        )
        .is_err());

        let update = verify_supported(&list, &"cc".repeat(32), &"dd".repeat(32), "Europe", Some(0x0004_000E_0005_3F00), "")
            .unwrap_err();
        assert!(update.contains("an update package (title 0004000E00053F00)"), "{update}");
        assert!(update.contains("not the game itself"), "{update}");

        let other_game =
            verify_supported(&list, &"cc".repeat(32), &"dd".repeat(32), "USA", Some(0x0004_0000_00F0_0001), "Other Game")
                .unwrap_err();
        assert!(other_game.starts_with("this dump is 'Other Game' (the release for USA, title 0004000000F00001)"), "{other_game}");
        assert!(other_game.contains("a different game"), "{other_game}");
        assert!(other_game.contains("supported: Europe, v0"), "{other_game}");

        // The same title in a version or region not in the list: not yet supported.
        let other_version =
            verify_supported(&list, &"cc".repeat(32), &"dd".repeat(32), "Europe", Some(0x0004_0000_0005_3F00), "Super Mario 3D Land")
                .unwrap_err();
        assert!(other_version.starts_with("this copy of the game is the release for Europe, title 0004000000053F00, which is not supported yet"), "{other_version}");

        let unknown = verify_supported(&list, &"cc".repeat(32), &"dd".repeat(32), "", None, "").unwrap_err();
        assert!(unknown.starts_with("this copy of the game is this release, which is not supported yet"), "{unknown}");
    }

    #[test]
    fn cross_row_shared_code_sha256_accepts_verified_regional_reprint() {
        let list = vec![
            SupportedVersion {
                name: "USA, v1.1 (0004000000125500)".into(),
                code_sha256: "11".repeat(32),
                exheader_sha256: "22".repeat(32),
            },
            SupportedVersion {
                name: "Japan, v1.0 (00040000000D6E00)".into(),
                code_sha256: "33".repeat(32),
                exheader_sha256: "44".repeat(32),
            },
        ];

        // Japan v1.1 reprint: carries Japan's verified title ID + USA v1.1's bit-identical code.bin.
        let jp_rev1 = verify_supported(
            &list,
            &"11".repeat(32),
            &"99".repeat(32),
            "Japan",
            Some(0x0004_0000_000D_6E00),
            "",
        )
        .unwrap();
        assert!(jp_rev1.contains("00040000000D6E00"), "{jp_rev1}");
        assert!(jp_rev1.contains("USA, v1.1"), "{jp_rev1}");

        // Unlisted title ID with a known code_sha256 must still be rejected.
        assert!(verify_supported(
            &list,
            &"11".repeat(32),
            &"99".repeat(32),
            "Korea",
            Some(0x0004_0000_00FF_FFFF),
            "",
        )
        .is_err());

        // Known title ID with an unverified code_sha256 must still be rejected.
        assert!(verify_supported(
            &list,
            &"77".repeat(32),
            &"99".repeat(32),
            "Japan",
            Some(0x0004_0000_000D_6E00),
            "",
        )
        .is_err());

        // Update package (0004000E) must still be rejected even with a matching code_sha256.
        assert!(verify_supported(
            &list,
            &"11".repeat(32),
            &"99".repeat(32),
            "Japan",
            Some(0x0004_000E_000D_6E00),
            "",
        )
        .is_err());
    }
}

/// Corrupt and truncated dumps (a bad copy, a wrong file) must give an error, never a panic.
#[cfg(test)]
mod corrupt_input_tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn temp_file(name: &str, bytes: &[u8]) -> (std::path::PathBuf, File) {
        let path = std::env::temp_dir().join(format!("starboard-corrupt-{}-{name}", std::process::id()));
        fs::write(&path, bytes).unwrap();
        let file = File::open(&path).unwrap();
        (path, file)
    }

    /// Random words, and some that look like sizes and offsets.
    fn noise(rng: &mut Rng, out: &mut [u8]) {
        for chunk in out.chunks_mut(4) {
            let v = match rng.below(4) {
                0 => rng.next() as u32,
                1 => rng.below(0x40) as u32,
                2 => [0u32, 1, 0xFFFF_FFFF, 0x8000_0000, 0x200][rng.below(5) as usize],
                _ => 0,
            };
            for (i, b) in chunk.iter_mut().enumerate() {
                *b = (v >> (8 * i)) as u8;
            }
        }
    }

    #[test]
    fn decompression_of_corrupt_code_never_panics() {
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        for _ in 0..20_000 {
            let len = rng.below(300) as usize;
            let mut buf = vec![0u8; len];
            noise(&mut rng, &mut buf);
            if len >= 8 && rng.below(2) == 0 {
                // A plausible footer: header size 8-16, encoded size up to the buffer.
                let footer = 8 + rng.below(9) as u32;
                let encoded = (footer as u64 + rng.below(len as u64 - footer.min(len as u32) as u64 + 1)) as u32;
                let top = (footer << 24) | encoded.min(len as u32);
                buf[len - 8..len - 4].copy_from_slice(&top.to_le_bytes());
                buf[len - 4..].copy_from_slice(&(rng.below(0x400) as u32).to_le_bytes());
            }
            let _ = decompress_exefs_code(&buf);
        }
    }

    #[test]
    fn corrupt_ncsd_ncch_and_cia_headers_never_panic() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for case in 0..3_000 {
            let len = 0x200 + rng.below(0x3000) as usize;
            let mut img = vec![0u8; len];
            noise(&mut rng, &mut img);
            if rng.below(2) == 0 {
                // An NCSD whose first partition starts at 0x200 or 0x400 and holds an NCCH.
                img[0x100..0x104].copy_from_slice(b"NCSD");
                let base = 1 + rng.below(2) as usize;
                img[0x120..0x124].copy_from_slice(&(base as u32).to_le_bytes());
                if base * 0x200 + 0x200 <= len {
                    let h = base * 0x200;
                    img[h + 0x100..h + 0x104].copy_from_slice(b"NCCH");
                    img[h + 0x18D] |= 2;
                }
            } else if rng.below(2) == 0 {
                img[0x100..0x104].copy_from_slice(b"NCCH");
                img[0x18D] |= 2;
            }
            let (path, mut file) = temp_file("rom", &img);
            let mut reader = WindowReader { file: &mut file, base: 0, size: len as u64 };
            let _ = find_title_layout(&mut reader);
            drop(file);
            let _ = fs::remove_file(&path);

            // A CIA: header size 0x2020 and random section sizes, content table and sizes.
            let mut cia = vec![0u8; 0x20 + rng.below(0x4000) as usize];
            noise(&mut rng, &mut cia);
            if case % 2 == 0 {
                cia[0..4].copy_from_slice(&0x2020u32.to_le_bytes());
            }
            let (path, mut file) = temp_file("cia", &cia);
            let _ = cia_first_content(&mut file, cia.len() as u64);
            drop(file);
            let _ = fs::remove_file(&path);
        }
    }

    #[test]
    fn a_cia_content_size_near_the_u64_limit_is_refused() {
        // Header 0x2020, no certificates or ticket: the title metadata starts at 0x2040 with an
        // RSA-2048 signature, the content table at 0x2B44. Its first content declares a size that
        // wraps around when added to the content offset.
        let mut cia = vec![0u8; 0x3000];
        cia[0..4].copy_from_slice(&0x2020u32.to_le_bytes());
        cia[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
        cia[0x2040..0x2044].copy_from_slice(&0x0001_0004u32.to_be_bytes());
        cia[0x2B44 + 8..0x2B44 + 16].copy_from_slice(&(u64::MAX - 0x1F).to_be_bytes());
        let (path, mut file) = temp_file("cia-wrap", &cia);
        let result = cia_first_content(&mut file, cia.len() as u64);
        drop(file);
        let _ = fs::remove_file(&path);
        assert_eq!(result, Err("the .cia is shorter than its first content".to_string()));
    }

    #[test]
    fn wrong_file_formats_and_seed_encrypted_romfs_produce_actionable_errors() {
        let check_magic = |tag: &str, mut bytes: Vec<u8>, needle: &str| {
            if bytes.len() < 0x200 {
                bytes.resize(0x200, 0);
            }
            let (path, mut file) = temp_file(tag, &bytes);
            let mut r = WindowReader {
                file: &mut file,
                base: 0,
                size: bytes.len() as u64,
            };
            let err = find_title_layout(&mut r).err().expect("must reject");
            drop(file);
            let _ = fs::remove_file(&path);
            assert!(err.contains(needle), "{tag}: {err}");
        };

        check_magic("z3ds", b"Z3DS\x01\x00".to_vec(), "compressed Z3DS image");
        check_magic("3dsx", b"3DSX\x00\x00".to_vec(), ".3dsx");
        check_magic("nsp", b"PFS0\x00\x00".to_vec(), "Nintendo Switch image");
        let mut xci = vec![0u8; 0x200];
        xci[0x100..0x104].copy_from_slice(b"HEAD");
        check_magic("xci", xci, "Nintendo Switch image");
        check_magic("zip", b"PK\x03\x04".to_vec(), "compressed archive");
        check_magic("bps", b"BPS1".to_vec(), "code patch");

        // Multi-partition NCSD whose partition 0 has NoCrypto=1, valid ExeFS ".code",
        // but ciphertext RomFS (missing IVFC magic -> console title seed hint) and partition 1 manual.
        let mut rom = vec![0u8; 0xA000];
        rom[0x100..0x104].copy_from_slice(b"NCSD");
        rom[0x120..0x124].copy_from_slice(&0x20u32.to_le_bytes()); // part 0 at 0x4000
        rom[0x124..0x128].copy_from_slice(&0x20u32.to_le_bytes()); // size 0x4000
        rom[0x128..0x12C].copy_from_slice(&0x40u32.to_le_bytes()); // part 1 at 0x8000
        rom[0x12C..0x130].copy_from_slice(&0x10u32.to_le_bytes()); // size 0x2000
        let n = 0x4000;
        rom[n + 0x100..n + 0x104].copy_from_slice(b"NCCH");
        rom[n + 0x180..n + 0x184].copy_from_slice(&0x400u32.to_le_bytes());
        rom[n + 0x18D] = 0x02; // executable
        rom[n + 0x18F] = 0x04; // NoCrypto
        rom[n + 0x1A0..n + 0x1A4].copy_from_slice(&0x08u32.to_le_bytes()); // ExeFS at +0x1000
        rom[n + 0x1A4..n + 0x1A8].copy_from_slice(&0x02u32.to_le_bytes()); // 0x400 bytes
        rom[n + 0x1000..n + 0x1005].copy_from_slice(b".code");
        rom[n + 0x1008..n + 0x100C].copy_from_slice(&0u32.to_le_bytes());
        rom[n + 0x100C..n + 0x1010].copy_from_slice(&0x100u32.to_le_bytes());
        rom[n + 0x1B0..n + 0x1B4].copy_from_slice(&0x10u32.to_le_bytes()); // RomFS at +0x2000
        rom[n + 0x1B4..n + 0x1B8].copy_from_slice(&0x04u32.to_le_bytes());
        rom[n + 0x2000..n + 0x2004].copy_from_slice(b"JUNK"); // not IVFC
        rom[0x8100..0x8104].copy_from_slice(b"NCCH"); // partition 1 non-executable manual

        let (path, mut file) = temp_file("seed-romfs", &rom);
        let mut r = WindowReader { file: &mut file, base: 0, size: rom.len() as u64 };
        let err = find_title_layout(&mut r).err().expect("must fail on bad IVFC");
        drop(file);
        let _ = fs::remove_file(&path);
        assert_eq!(err, SEED_ENCRYPTED_ROMFS);
        assert!(err.contains("GodMode9"), "{err}");

        // Without NoCrypto flag, bad IVFC reports ENCRYPTED_DUMP and format_layout_error
        // must not repeat the 3ds.hacks.guide URL twice.
        rom[n + 0x18F] = 0x00;
        let (path2, mut file2) = temp_file("enc-romfs", &rom);
        let mut r2 = WindowReader { file: &mut file2, base: 0, size: rom.len() as u64 };
        let err2 = find_title_layout(&mut r2).err().expect("must fail encrypted");
        drop(file2);
        let _ = fs::remove_file(&path2);
        assert_eq!(err2, ENCRYPTED_DUMP);
        let formatted = format_layout_error(Path::new("game.3ds"), None, err2);
        assert_eq!(formatted.matches("3ds.hacks.guide").count(), 1, "{formatted}");
    }

    #[test]
    fn cia_tmd_title_id_flags_encrypted_and_decrypted_updates_and_dlc() {
        let build_cia = |title_id: u64, encrypted: bool| -> Vec<u8> {
            let mut cia = vec![0u8; 0x3400];
            cia[0..4].copy_from_slice(&0x2020u32.to_le_bytes()); // header size
            cia[16..20].copy_from_slice(&0x0C00u32.to_le_bytes()); // tmd size
            cia[24..32].copy_from_slice(&0x0400u64.to_le_bytes()); // content size
            // TMD starts at 0x2040 with RSA-2048 sig (0x10004, sig_size=0x13C -> header_offset=0x2180)
            cia[0x2040..0x2044].copy_from_slice(&0x0001_0004u32.to_be_bytes());
            cia[0x2180 + 0x4C..0x2180 + 0x54].copy_from_slice(&title_id.to_be_bytes());
            let chunks = 0x2180 + 0xC4 + 64 * 0x24;
            let content_type: u16 = if encrypted { 1 } else { 0 };
            cia[chunks + 6..chunks + 8].copy_from_slice(&content_type.to_be_bytes());
            cia[chunks + 8..chunks + 16].copy_from_slice(&0x0400u64.to_be_bytes());
            cia
        };

        // Encrypted update CIA tells the user it is an update package before asking to decrypt.
        let enc_upd = build_cia(0x0004_000E_0005_3F00, true);
        let (p1, mut f1) = temp_file("cia-enc-upd", &enc_upd);
        let err1 = cia_first_content(&mut f1, enc_upd.len() as u64).unwrap_err();
        drop(f1);
        let _ = fs::remove_file(&p1);
        assert!(err1.contains("an update package (title 0004000E00053F00)"), "{err1}");
        assert!(err1.contains("encrypted"), "{err1}");

        // Encrypted DLC CIA tells the user it is DLC.
        let enc_dlc = build_cia(0x0004_008C_0007_AE00, true);
        let (p2, mut f2) = temp_file("cia-enc-dlc", &enc_dlc);
        let err2 = cia_first_content(&mut f2, enc_dlc.len() as u64).unwrap_err();
        drop(f2);
        let _ = fs::remove_file(&p2);
        assert!(err2.contains("downloadable content (DLC) (title 0004008C0007AE00)"), "{err2}");

        // Decrypted DLC CIA returns TMD title ID and format_layout_error reports DLC cleanly.
        let dec_dlc = build_cia(0x0004_008C_0007_AE00, false);
        let (p3, mut f3) = temp_file("cia-dec-dlc", &dec_dlc);
        let (_, _, tid) = cia_first_content(&mut f3, dec_dlc.len() as u64).unwrap();
        drop(f3);
        let _ = fs::remove_file(&p3);
        assert_eq!(tid, Some(0x0004_008C_0007_AE00));
        let msg = format_layout_error(Path::new("dlc.cia"), tid, "partition 0 is not executable".into());
        assert!(msg.contains("downloadable content (DLC) (title 0004008C0007AE00)"), "{msg}");
    }

    #[test]
    fn parse_supported_versions_accepts_versions_and_supported_versions_with_nested_objects() {
        let good = "ab".repeat(32);
        let game_cfg_json = format!(
            r#"{{
                "slug": "demo",
                "supported_versions": [
                    {{
                        "name": "Korea Gold Edition, v0 (CTR-P-DEMO, title 0004000000143300)",
                        "code_sha256": "{good}",
                        "exheader_sha256": "{good}",
                        "external_access": [{{"address": "0x00100000"}}]
                    }}
                ]
            }}"#
        );
        let parsed = parse_supported_versions_str(&game_cfg_json, "game-config").unwrap();
        assert_eq!(parsed.len(), 1);
        assert!(parsed[0].name.contains("0004000000143300"));
        assert_eq!(parsed[0].code_sha256, good);

        // Pure Hangul / CJK SMDH titles without Latin uppercase stay untouched.
        let ko = "\u{C288}\u{D37C} \u{B9C8}\u{B9AC}\u{C624}";
        let ko_utf16: Vec<u8> = ko.encode_utf16().flat_map(u16::to_le_bytes).collect();
        assert_eq!(smdh_text(&ko_utf16), ko);
    }
}
