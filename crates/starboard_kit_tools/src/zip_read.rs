//! Pure-Rust, zero-dependency PKZIP archive reader (STORE + RFC 1951 DEFLATE).
//!
//! Designed for fast Central Directory inspection (without reading large ROM
//! archives into memory) and safe extraction of Luma3DS code patch `.zip`
//! archives into temporary directories.

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::zip_store::crc32_ieee;

const EOCD_SIG: u32 = 0x0605_4B50;
const ZIP64_EOCD_LOCATOR_SIG: u32 = 0x0706_4B50;
const ZIP64_EOCD_SIG: u32 = 0x0606_4B50;
const CD_FILE_SIG: u32 = 0x0201_4B50;
const LOCAL_FILE_SIG: u32 = 0x0403_4B50;

const MAX_ZIP_ENTRIES: usize = 4096;
const MAX_CD_BYTES: u64 = 16 * 1024 * 1024;
const MAX_SINGLE_ENTRY_BYTES: usize = 128 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct ZipEntryInfo {
    pub name: String,
    pub method: u16,
    pub crc32: u32,
    pub compressed_size: u64,
    pub uncompressed_size: u64,
    pub local_header_offset: u64,
    pub is_dir: bool,
    pub encrypted: bool,
}

pub struct ZipArchive {
    file: File,
    file_len: u64,
    entries: Vec<ZipEntryInfo>,
}

#[inline]
fn u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

/// Normalize a ZIP entry path to forward slashes and reject traversal / absolute paths.
pub fn sanitize_zip_rel_path(raw: &str) -> Result<Option<String>, String> {
    if raw.contains('\0') {
        return Err("ZIP entry name contains NUL byte".into());
    }
    let replaced = raw.replace('\\', "/");
    let trimmed = replaced.trim_end_matches('/');
    if trimmed.is_empty() {
        return Ok(None);
    }
    if replaced.starts_with('/') {
        return Err(format!("ZIP entry has absolute path: {raw}"));
    }
    let mut parts: Vec<&str> = Vec::new();
    for seg in trimmed.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return Err(format!("ZIP entry contains path traversal: {raw}"));
        }
        if parts.is_empty() && seg.len() >= 2 && seg.as_bytes()[1] == b':' {
            return Err(format!("ZIP entry contains Windows drive prefix: {raw}"));
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        return Ok(None);
    }
    Ok(Some(parts.join("/")))
}

impl ZipArchive {
    /// Open a ZIP archive and parse ONLY its End of Central Directory and
    /// Central Directory table (never reads compressed file payloads).
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| format!("open zip {}: {e}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("stat zip {}: {e}", path.display()))?
            .len();
        if file_len < 22 {
            return Err("file is too small to be a ZIP archive".into());
        }

        // Read trailing window (up to 64 KiB + 22 bytes) to locate EOCD.
        let tail_len = file_len.min(65557) as usize;
        let tail_start = file_len - tail_len as u64;
        file.seek(SeekFrom::Start(tail_start))
            .map_err(|e| format!("seek zip tail: {e}"))?;
        let mut tail = vec![0u8; tail_len];
        file.read_exact(&mut tail)
            .map_err(|e| format!("read zip tail: {e}"))?;

        let mut eocd_rel: Option<usize> = None;
        let mut i = tail_len - 22;
        loop {
            if u32_le(&tail, i) == EOCD_SIG {
                let comment_len = u16_le(&tail, i + 20) as usize;
                if i + 22 + comment_len == tail_len {
                    eocd_rel = Some(i);
                    break;
                }
            }
            if i == 0 {
                break;
            }
            i -= 1;
        }
        let eocd_rel = eocd_rel.ok_or_else(|| "missing ZIP End of Central Directory".to_string())?;
        let eocd = &tail[eocd_rel..];
        let eocd_abs = tail_start + eocd_rel as u64;

        let disk_num = u16_le(eocd, 4);
        let cd_disk = u16_le(eocd, 6);
        let mut total_entries = u16_le(eocd, 10) as u64;
        let mut cd_size = u32_le(eocd, 12) as u64;
        let mut cd_offset = u32_le(eocd, 16) as u64;

        if disk_num != 0xFFFF && cd_disk != 0xFFFF && (disk_num != 0 || cd_disk != 0) {
            return Err("multi-disk ZIP archives are not supported".into());
        }

        // Optional ZIP64 EOCD locator right before EOCD.
        if (total_entries == 0xFFFF || cd_size == 0xFFFF_FFFF || cd_offset == 0xFFFF_FFFF)
            && eocd_abs >= 20
        {
            let loc_pos = eocd_abs - 20;
            let mut loc = [0u8; 20];
            file.seek(SeekFrom::Start(loc_pos))
                .map_err(|e| format!("seek ZIP64 locator: {e}"))?;
            file.read_exact(&mut loc)
                .map_err(|e| format!("read ZIP64 locator: {e}"))?;
            if u32_le(&loc, 0) == ZIP64_EOCD_LOCATOR_SIG {
                let z64_off = u64_le(&loc, 8);
                if z64_off.checked_add(56).is_some_and(|end| end <= file_len) {
                    let mut z64 = [0u8; 56];
                    file.seek(SeekFrom::Start(z64_off))
                        .map_err(|e| format!("seek ZIP64 EOCD: {e}"))?;
                    file.read_exact(&mut z64)
                        .map_err(|e| format!("read ZIP64 EOCD: {e}"))?;
                    if u32_le(&z64, 0) == ZIP64_EOCD_SIG {
                        total_entries = u64_le(&z64, 32);
                        cd_size = u64_le(&z64, 40);
                        cd_offset = u64_le(&z64, 48);
                    }
                }
            }
        }

        if total_entries as usize > MAX_ZIP_ENTRIES {
            return Err(format!(
                "ZIP archive has too many entries ({total_entries} > {MAX_ZIP_ENTRIES})"
            ));
        }
        if cd_size > MAX_CD_BYTES {
            return Err(format!("ZIP central directory too large ({cd_size} bytes)"));
        }
        if cd_offset.checked_add(cd_size).map_or(true, |end| end > file_len) {
            return Err("ZIP central directory extends past end of file".into());
        }

        file.seek(SeekFrom::Start(cd_offset))
            .map_err(|e| format!("seek ZIP central directory: {e}"))?;
        let mut cd = vec![0u8; cd_size as usize];
        file.read_exact(&mut cd)
            .map_err(|e| format!("read ZIP central directory: {e}"))?;

        let mut entries = Vec::with_capacity(total_entries as usize);
        let mut pos = 0usize;
        for _ in 0..total_entries {
            if pos + 46 > cd.len() {
                return Err("truncated ZIP central directory header".into());
            }
            if u32_le(&cd, pos) != CD_FILE_SIG {
                return Err("invalid ZIP central directory entry signature".into());
            }
            let flags = u16_le(&cd, pos + 8);
            let method = u16_le(&cd, pos + 10);
            let crc32 = u32_le(&cd, pos + 16);
            let mut comp_size = u32_le(&cd, pos + 20) as u64;
            let mut uncomp_size = u32_le(&cd, pos + 24) as u64;
            let name_len = u16_le(&cd, pos + 28) as usize;
            let extra_len = u16_le(&cd, pos + 30) as usize;
            let comment_len = u16_le(&cd, pos + 32) as usize;
            let mut local_off = u32_le(&cd, pos + 42) as u64;

            let name_start = pos + 46;
            let extra_start = name_start + name_len;
            let comment_start = extra_start + extra_len;
            let next_pos = comment_start + comment_len;
            if next_pos > cd.len() {
                return Err("ZIP central directory variable fields exceed buffer".into());
            }

            let raw_name = String::from_utf8_lossy(&cd[name_start..extra_start]).into_owned();
            let extra = &cd[extra_start..comment_start];
            if uncomp_size == 0xFFFF_FFFF
                || comp_size == 0xFFFF_FFFF
                || local_off == 0xFFFF_FFFF
            {
                parse_zip64_extra(extra, &mut uncomp_size, &mut comp_size, &mut local_off);
            }

            let is_dir = raw_name.ends_with('/') || raw_name.ends_with('\\');
            entries.push(ZipEntryInfo {
                name: raw_name,
                method,
                crc32,
                compressed_size: comp_size,
                uncompressed_size: uncomp_size,
                local_header_offset: local_off,
                is_dir,
                encrypted: (flags & 1) != 0,
            });
            pos = next_pos;
        }

        Ok(Self {
            file,
            file_len,
            entries,
        })
    }

    pub fn entries(&self) -> &[ZipEntryInfo] {
        &self.entries
    }

    pub fn read_entry(&mut self, index: usize, max_bytes: usize) -> Result<Vec<u8>, String> {
        let ent = self
            .entries
            .get(index)
            .ok_or_else(|| format!("ZIP entry index {index} out of bounds"))?
            .clone();
        if ent.is_dir {
            return Ok(Vec::new());
        }
        if ent.encrypted {
            return Err(format!("ZIP entry '{}' is encrypted", ent.name));
        }
        let limit = max_bytes.min(MAX_SINGLE_ENTRY_BYTES);
        if ent.uncompressed_size as usize > limit || ent.uncompressed_size > limit as u64 {
            return Err(format!(
                "ZIP entry '{}' ({} bytes) exceeds limit ({limit} bytes)",
                ent.name, ent.uncompressed_size
            ));
        }
        if ent
            .local_header_offset
            .checked_add(30)
            .map_or(true, |end| end > self.file_len)
        {
            return Err(format!("ZIP local header for '{}' out of bounds", ent.name));
        }

        self.file
            .seek(SeekFrom::Start(ent.local_header_offset))
            .map_err(|e| format!("seek ZIP entry '{}': {e}", ent.name))?;
        let mut lfh = [0u8; 30];
        self.file
            .read_exact(&mut lfh)
            .map_err(|e| format!("read ZIP local header '{}': {e}", ent.name))?;
        if u32_le(&lfh, 0) != LOCAL_FILE_SIG {
            return Err(format!("invalid local file header signature for '{}'", ent.name));
        }
        let local_name_len = u16_le(&lfh, 26) as u64;
        let local_extra_len = u16_le(&lfh, 28) as u64;
        let data_off = ent
            .local_header_offset
            .checked_add(30)
            .and_then(|v| v.checked_add(local_name_len))
            .and_then(|v| v.checked_add(local_extra_len))
            .ok_or_else(|| format!("ZIP data offset overflow for '{}'", ent.name))?;
        if data_off
            .checked_add(ent.compressed_size)
            .map_or(true, |end| end > self.file_len)
        {
            return Err(format!("ZIP payload for '{}' extends past EOF", ent.name));
        }
        if ent.compressed_size > (limit as u64).saturating_add(1024 * 1024) {
            return Err(format!(
                "ZIP compressed payload for '{}' ({} bytes) exceeds limit",
                ent.name, ent.compressed_size
            ));
        }

        self.file
            .seek(SeekFrom::Start(data_off))
            .map_err(|e| format!("seek ZIP payload '{}': {e}", ent.name))?;
        let mut comp = vec![0u8; ent.compressed_size as usize];
        self.file
            .read_exact(&mut comp)
            .map_err(|e| format!("read ZIP payload '{}': {e}", ent.name))?;

        let out = match ent.method {
            0 => {
                if comp.len() as u64 != ent.uncompressed_size {
                    return Err(format!(
                        "ZIP STORE entry '{}' size mismatch ({} vs {})",
                        ent.name,
                        comp.len(),
                        ent.uncompressed_size
                    ));
                }
                comp
            }
            8 => inflate_raw(&comp, Some(ent.uncompressed_size as usize), limit)
                .map_err(|e| format!("inflate ZIP entry '{}': {e}", ent.name))?,
            other => {
                return Err(format!(
                    "ZIP entry '{}' uses unsupported compression method {other}",
                    ent.name
                ));
            }
        };

        if out.len() as u64 != ent.uncompressed_size {
            return Err(format!(
                "ZIP entry '{}' uncompressed length mismatch (expected {}, got {})",
                ent.name,
                ent.uncompressed_size,
                out.len()
            ));
        }
        let actual_crc = crc32_ieee(&out);
        if actual_crc != ent.crc32 {
            return Err(format!(
                "ZIP entry '{}' CRC-32 mismatch (expected 0x{:08X}, got 0x{actual_crc:08X})",
                ent.name, ent.crc32
            ));
        }
        Ok(out)
    }

    /// Safely extract all regular files from the ZIP archive into `dest_dir`,
    /// ignoring macOS metadata (`__MACOSX/`, `._*`, `.DS_Store`) and rejecting
    /// path traversal entries.
    pub fn extract_to_dir(&mut self, dest_dir: &Path, max_total_bytes: usize) -> Result<usize, String> {
        fs::create_dir_all(dest_dir)
            .map_err(|e| format!("create extract dir {}: {e}", dest_dir.display()))?;
        let mut total_written: usize = 0;
        let mut files_written: usize = 0;
        let count = self.entries.len();

        for idx in 0..count {
            let ent = self.entries[idx].clone();
            let Some(rel) = sanitize_zip_rel_path(&ent.name)? else {
                continue;
            };
            if is_ignored_archive_rel_path(&rel) {
                continue;
            }
            let mut out_path = PathBuf::from(dest_dir);
            for seg in rel.split('/') {
                out_path.push(seg);
            }
            if ent.is_dir {
                fs::create_dir_all(&out_path)
                    .map_err(|e| format!("create dir {}: {e}", out_path.display()))?;
                continue;
            }
            let remaining = max_total_bytes.saturating_sub(total_written);
            if ent.uncompressed_size > remaining as u64 {
                return Err(format!(
                    "ZIP archive extracted size exceeds safety limit ({max_total_bytes} bytes)"
                ));
            }
            let data = self.read_entry(idx, remaining)?;
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
            }
            fs::write(&out_path, &data)
                .map_err(|e| format!("write extracted file {}: {e}", out_path.display()))?;
            total_written = total_written.saturating_add(data.len());
            files_written += 1;
        }
        Ok(files_written)
    }
}

fn is_ignored_archive_rel_path(rel: &str) -> bool {
    for seg in rel.split('/') {
        if seg == "__MACOSX" || seg == ".DS_Store" || seg.starts_with("._") {
            return true;
        }
    }
    false
}

fn parse_zip64_extra(
    extra: &[u8],
    uncomp_size: &mut u64,
    comp_size: &mut u64,
    local_off: &mut u64,
) {
    let mut pos = 0usize;
    while pos + 4 <= extra.len() {
        let id = u16_le(extra, pos);
        let sz = u16_le(extra, pos + 2) as usize;
        pos += 4;
        if pos + sz > extra.len() {
            break;
        }
        if id == 0x0001 {
            let mut fpos = pos;
            if *uncomp_size == 0xFFFF_FFFF && fpos + 8 <= pos + sz {
                *uncomp_size = u64_le(extra, fpos);
                fpos += 8;
            }
            if *comp_size == 0xFFFF_FFFF && fpos + 8 <= pos + sz {
                *comp_size = u64_le(extra, fpos);
                fpos += 8;
            }
            if *local_off == 0xFFFF_FFFF && fpos + 8 <= pos + sz {
                *local_off = u64_le(extra, fpos);
            }
            break;
        }
        pos += sz;
    }
}

// =============================================================================
// RFC 1951 Raw DEFLATE (Inflate) Decoder
// =============================================================================

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_count: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    #[inline]
    fn ensure_bits(&mut self, n: u32) -> Result<(), String> {
        while self.bit_count < n {
            if self.byte_pos >= self.data.len() {
                return Err("unexpected end of DEFLATE stream".into());
            }
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_count;
            self.byte_pos += 1;
            self.bit_count += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure_bits(n)?;
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    #[inline]
    fn read_bit(&mut self) -> Result<u32, String> {
        self.read_bits(1)
    }

    fn align_to_byte(&mut self) {
        let drop_bits = self.bit_count & 7;
        self.bit_buf >>= drop_bits;
        self.bit_count -= drop_bits;
    }

    fn read_aligned_u16(&mut self) -> Result<u16, String> {
        self.align_to_byte();
        Ok(self.read_bits(16)? as u16)
    }

    fn read_aligned_bytes(&mut self, len: usize, out: &mut Vec<u8>) -> Result<(), String> {
        self.align_to_byte();
        let mut remaining = len;
        while remaining > 0 && self.bit_count >= 8 {
            out.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_count -= 8;
            remaining -= 1;
        }
        if remaining > 0 {
            let end = self
                .byte_pos
                .checked_add(remaining)
                .ok_or("DEFLATE stored block overflow")?;
            if end > self.data.len() {
                return Err("DEFLATE stored block truncated".into());
            }
            out.extend_from_slice(&self.data[self.byte_pos..end]);
            self.byte_pos = end;
        }
        Ok(())
    }
}

const MAX_HUFF_BITS: usize = 15;

struct HuffmanTable {
    count: [u16; MAX_HUFF_BITS + 1],
    first_code: [u32; MAX_HUFF_BITS + 1],
    first_sym: [usize; MAX_HUFF_BITS + 1],
    symbols: Vec<u16>,
}

impl HuffmanTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut count = [0u16; MAX_HUFF_BITS + 1];
        for &len in lengths {
            let l = len as usize;
            if l > MAX_HUFF_BITS {
                return Err(format!("invalid Huffman code length {l}"));
            }
            if l > 0 {
                count[l] += 1;
            }
        }

        let mut first_code = [0u32; MAX_HUFF_BITS + 1];
        let mut first_sym = [0usize; MAX_HUFF_BITS + 1];
        let mut offsets = [0usize; MAX_HUFF_BITS + 1];
        let mut code: u32 = 0;
        let mut sym_idx: usize = 0;

        for bits in 1..=MAX_HUFF_BITS {
            code <<= 1;
            first_code[bits] = code;
            first_sym[bits] = sym_idx;
            offsets[bits] = sym_idx;
            let c = count[bits] as u32;
            code = code
                .checked_add(c)
                .ok_or("Huffman code space overflow")?;
            if code > (1u32 << bits) {
                return Err("oversubscribed Huffman tree".into());
            }
            sym_idx += count[bits] as usize;
        }

        let mut symbols = vec![0u16; sym_idx];
        for (sym, &len) in lengths.iter().enumerate() {
            let l = len as usize;
            if l > 0 {
                symbols[offsets[l]] = sym as u16;
                offsets[l] += 1;
            }
        }

        Ok(Self {
            count,
            first_code,
            first_sym,
            symbols,
        })
    }

    #[inline]
    fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code: u32 = 0;
        for bits in 1..=MAX_HUFF_BITS {
            code = (code << 1) | reader.read_bit()?;
            let c = self.count[bits] as u32;
            if c > 0 {
                let first = self.first_code[bits];
                if code >= first && (code - first) < c {
                    let idx = self.first_sym[bits] + (code - first) as usize;
                    return Ok(self.symbols[idx]);
                }
            }
        }
        Err("invalid Huffman code in DEFLATE stream".into())
    }
}

fn fixed_huffman_tables() -> (HuffmanTable, HuffmanTable) {
    let mut lit_lens = [0u8; 288];
    lit_lens[0..=143].fill(8);
    lit_lens[144..=255].fill(9);
    lit_lens[256..=279].fill(7);
    lit_lens[280..=287].fill(8);
    let dist_lens = [5u8; 32];
    (
        HuffmanTable::from_lengths(&lit_lens).expect("fixed litlen table"),
        HuffmanTable::from_lengths(&dist_lens).expect("fixed dist table"),
    )
}

fn decode_dynamic_tables(reader: &mut BitReader<'_>) -> Result<(HuffmanTable, HuffmanTable), String> {
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let hlit = reader.read_bits(5)? as usize + 257;
    let hdist = reader.read_bits(5)? as usize + 1;
    let hclen = reader.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 32 {
        return Err("invalid dynamic Huffman header counts".into());
    }

    let mut cl_lens = [0u8; 19];
    for &idx in CL_ORDER.iter().take(hclen) {
        cl_lens[idx] = reader.read_bits(3)? as u8;
    }
    let cl_table = HuffmanTable::from_lengths(&cl_lens)?;

    let total = hlit + hdist;
    let mut lengths = Vec::with_capacity(total);
    while lengths.len() < total {
        let sym = cl_table.decode(reader)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                let Some(&prev) = lengths.last() else {
                    return Err("DEFLATE repeat code 16 with no previous length".into());
                };
                let rep = reader.read_bits(2)? as usize + 3;
                if lengths.len() + rep > total {
                    return Err("DEFLATE code length repeat 16 overflows table".into());
                }
                for _ in 0..rep {
                    lengths.push(prev);
                }
            }
            17 => {
                let rep = reader.read_bits(3)? as usize + 3;
                if lengths.len() + rep > total {
                    return Err("DEFLATE code length repeat 17 overflows table".into());
                }
                lengths.resize(lengths.len() + rep, 0);
            }
            18 => {
                let rep = reader.read_bits(7)? as usize + 11;
                if lengths.len() + rep > total {
                    return Err("DEFLATE code length repeat 18 overflows table".into());
                }
                lengths.resize(lengths.len() + rep, 0);
            }
            _ => return Err(format!("invalid code length symbol {sym}")),
        }
    }

    let lit_table = HuffmanTable::from_lengths(&lengths[..hlit])?;
    let dist_table = HuffmanTable::from_lengths(&lengths[hlit..total])?;
    Ok((lit_table, dist_table))
}

const LEN_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Decompress a raw RFC 1951 DEFLATE byte stream.
pub fn inflate_raw(
    input: &[u8],
    expected_len: Option<usize>,
    max_out: usize,
) -> Result<Vec<u8>, String> {
    let mut reader = BitReader::new(input);
    let mut out = Vec::with_capacity(expected_len.unwrap_or(0).min(max_out));

    loop {
        let bfinal = reader.read_bit()?;
        let btype = reader.read_bits(2)?;
        match btype {
            0 => {
                // Stored (uncompressed) block.
                let len = reader.read_aligned_u16()?;
                let nlen = reader.read_aligned_u16()?;
                if len != !nlen {
                    return Err("DEFLATE stored block length complement mismatch".into());
                }
                let len = len as usize;
                if out.len().saturating_add(len) > max_out {
                    return Err(format!("DEFLATE output exceeds limit ({max_out} bytes)"));
                }
                reader.read_aligned_bytes(len, &mut out)?;
            }
            1 | 2 => {
                let (lit_table, dist_table) = if btype == 1 {
                    fixed_huffman_tables()
                } else {
                    decode_dynamic_tables(&mut reader)?
                };
                loop {
                    let sym = lit_table.decode(&mut reader)?;
                    if sym < 256 {
                        if out.len() >= max_out {
                            return Err(format!("DEFLATE output exceeds limit ({max_out} bytes)"));
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let lidx = (sym - 257) as usize;
                        let length = LEN_BASE[lidx] + reader.read_bits(LEN_EXTRA[lidx])? as usize;
                        let dsym = dist_table.decode(&mut reader)? as usize;
                        if dsym >= DIST_BASE.len() {
                            return Err(format!("invalid DEFLATE distance symbol {dsym}"));
                        }
                        let dist = DIST_BASE[dsym] + reader.read_bits(DIST_EXTRA[dsym])? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err(format!(
                                "DEFLATE back-reference distance {dist} exceeds output length {}",
                                out.len()
                            ));
                        }
                        if out.len().saturating_add(length) > max_out {
                            return Err(format!("DEFLATE output exceeds limit ({max_out} bytes)"));
                        }
                        let start = out.len() - dist;
                        for offset in 0..length {
                            let b = out[start + offset];
                            out.push(b);
                        }
                    } else {
                        return Err(format!("invalid DEFLATE literal/length symbol {sym}"));
                    }
                }
            }
            _ => return Err("invalid DEFLATE block type 3".into()),
        }
        if bfinal != 0 {
            break;
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zip_store::build_store_zip;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("starboard_zip_read_{tag}_{nanos}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Build a minimal ZIP archive with a single raw-DEFLATE entry (optionally
    /// setting general-purpose bit 3 data descriptor so local header sizes are 0).
    fn build_single_deflate_zip(name: &str, raw_deflate: &[u8], uncompressed: &[u8], data_descriptor: bool) -> Vec<u8> {
        let crc = crc32_ieee(uncompressed);
        let comp_sz = raw_deflate.len() as u32;
        let uncomp_sz = uncompressed.len() as u32;
        let name_bytes = name.as_bytes();
        let flags: u16 = if data_descriptor { 0x0008 } else { 0 };
        let (lh_crc, lh_comp, lh_uncomp) = if data_descriptor {
            (0u32, 0u32, 0u32)
        } else {
            (crc, comp_sz, uncomp_sz)
        };

        let mut out = Vec::new();
        out.extend_from_slice(&LOCAL_FILE_SIG.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes()); // DEFLATE
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0x5821u16.to_le_bytes());
        out.extend_from_slice(&lh_crc.to_le_bytes());
        out.extend_from_slice(&lh_comp.to_le_bytes());
        out.extend_from_slice(&lh_uncomp.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(raw_deflate);
        if data_descriptor {
            out.extend_from_slice(&0x0807_4B50u32.to_le_bytes());
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&comp_sz.to_le_bytes());
            out.extend_from_slice(&uncomp_sz.to_le_bytes());
        }

        let cd_off = out.len() as u32;
        let mut cd = Vec::new();
        cd.extend_from_slice(&CD_FILE_SIG.to_le_bytes());
        cd.extend_from_slice(&0x0314u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&flags.to_le_bytes());
        cd.extend_from_slice(&8u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0x5821u16.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&comp_sz.to_le_bytes());
        cd.extend_from_slice(&uncomp_sz.to_le_bytes());
        cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0x81A4_0000u32.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(name_bytes);

        let cd_sz = cd.len() as u32;
        out.extend_from_slice(&cd);

        out.extend_from_slice(&EOCD_SIG.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&cd_sz.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn inflate_stored_fixed_and_dynamic_blocks() {
        // 1. Stored block (bfinal=1, btype=0): "hello"
        let stored = [0x01u8, 0x05, 0x00, 0xFA, 0xFF, b'h', b'e', b'l', b'l', b'o'];
        assert_eq!(inflate_raw(&stored, Some(5), 1024).unwrap(), b"hello");

        // 2. Fixed Huffman with overlapping LZ77 RLE copy:
        // "AB" + copy len=6, dist=2 -> "ABABABAB"
        // Using bit writer in test:
        // bfinal=1 (1b), btype=1 (01 -> 2b LSB: 1,0)
        // 'A' (65 -> fixed 8-bit code = 0x30+65 = 0x71 = 01110001 MSB-first)
        // 'B' (66 -> fixed 8-bit code = 0x30+66 = 0x72 = 01110010 MSB-first)
        // len 6 -> sym 260 (fixed 7-bit code = 260-256 = 4 = 0000100 MSB-first), 0 extra bits
        // dist 2 -> sym 1 (fixed 5-bit code = 00001 MSB-first), 0 extra bits
        // EOB -> sym 256 (fixed 7-bit code = 0000000)
        struct BitWriter {
            bytes: Vec<u8>,
            cur: u8,
            nbits: u8,
        }
        impl BitWriter {
            fn new() -> Self {
                Self { bytes: Vec::new(), cur: 0, nbits: 0 }
            }
            fn push_lsb(&mut self, mut val: u32, count: u8) {
                for _ in 0..count {
                    self.cur |= ((val & 1) as u8) << self.nbits;
                    self.nbits += 1;
                    if self.nbits == 8 {
                        self.bytes.push(self.cur);
                        self.cur = 0;
                        self.nbits = 0;
                    }
                    val >>= 1;
                }
            }
            fn push_msb(&mut self, val: u32, count: u8) {
                for bit in (0..count).rev() {
                    self.push_lsb((val >> bit) & 1, 1);
                }
            }
            fn finish(mut self) -> Vec<u8> {
                if self.nbits > 0 {
                    self.bytes.push(self.cur);
                }
                self.bytes
            }
        }
        let mut bw = BitWriter::new();
        bw.push_lsb(1, 1); // bfinal
        bw.push_lsb(1, 2); // fixed Huffman
        bw.push_msb(0x30 + b'A' as u32, 8);
        bw.push_msb(0x30 + b'B' as u32, 8);
        bw.push_msb(4, 7); // sym 260 => len 6
        bw.push_msb(1, 5); // dist sym 1 => dist 2
        bw.push_msb(0, 7); // EOB 256
        let fixed_stream = bw.finish();
        assert_eq!(inflate_raw(&fixed_stream, Some(8), 1024).unwrap(), b"ABABABAB");

        // 3. Dynamic Huffman block encoding "AAAABAAAAB" (verifies dynamic CL table, repeat code 18, lit/dist decoding).
        // litlen symbols used: 'A' (65, len=2, code=00), 'B' (66, len=2, code=01),
        //                      EOB (256, len=2, code=10), len=5 (259, len=2, code=11)
        // hlit = 260, hdist = 5 (dist sym 4 = dist 5, len=1, code=0)
        // CL symbols: 18(len 1 -> 0), 0(len 2 -> 10), 1(len 3 -> 110), 2(len 3 -> 111).
        let cl_order = [16usize, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1];
        let mut db = BitWriter::new();
        db.push_lsb(1, 1);
        db.push_lsb(2, 2);
        db.push_lsb(260 - 257, 5); // hlit = 260
        db.push_lsb(5 - 1, 5); // hdist = 5
        db.push_lsb(18 - 4, 4); // hclen = 18
        for &s in &cl_order {
            let bits = match s {
                18 => 1u32,
                0 => 2u32,
                1 | 2 => 3u32,
                _ => 0u32,
            };
            db.push_lsb(bits, 3);
        }
        // Litlen lengths (260 total):
        // 0..65: 65 zeros (18 + 54)
        db.push_msb(0b0, 1);
        db.push_lsb(65 - 11, 7);
        // 65 ('A'): 2, 66 ('B'): 2
        db.push_msb(0b111, 3);
        db.push_msb(0b111, 3);
        // 67..256: 189 zeros = 138 + 51
        db.push_msb(0b0, 1);
        db.push_lsb(138 - 11, 7);
        db.push_msb(0b0, 1);
        db.push_lsb(51 - 11, 7);
        // 256 (EOB): 2, 257: 0, 258: 0, 259 (len=5): 2
        db.push_msb(0b111, 3);
        db.push_msb(0b10, 2);
        db.push_msb(0b10, 2);
        db.push_msb(0b111, 3);
        // Dist lengths (5 total): 0..4: 0,0,0,0, 4 (dist=5): 1
        for _ in 0..4 {
            db.push_msb(0b10, 2);
        }
        db.push_msb(0b110, 3);
        // Payload: "AAAAB" + (len=5, dist=5) + EOB
        // Canonical litlen codes (len 2): 65->00, 66->01, 256->10, 259->11
        // Canonical dist codes (len 1): 4->0 (extra 1 bit, base=5, extra=0 -> dist=5)
        for _ in 0..4 {
            db.push_msb(0b00, 2); // 'A'
        }
        db.push_msb(0b01, 2); // 'B'
        db.push_msb(0b11, 2); // len 5
        db.push_msb(0b0, 1); // dist sym 4
        db.push_lsb(0, 1); // dist extra = 0 => dist 5
        db.push_msb(0b10, 2); // EOB
        let dyn_stream = db.finish();
        assert_eq!(inflate_raw(&dyn_stream, Some(10), 1024).unwrap(), b"AAAABAAAAB");

        // Verify ZIP reader handles DEFLATE + bit-3 data descriptor cleanly!
        let dir = tmp_dir("deflate_dd");
        let zip_path = dir.join("test.zip");
        fs::write(
            &zip_path,
            build_single_deflate_zip("v110/3ds/code.bps", &dyn_stream, b"AAAABAAAAB", true),
        )
        .unwrap();
        let mut za = ZipArchive::open(&zip_path).expect("open deflate zip");
        assert_eq!(za.entries().len(), 1);
        assert_eq!(za.read_entry(0, 1024).unwrap(), b"AAAABAAAAB");

        let out_dir = dir.join("extracted");
        assert_eq!(za.extract_to_dir(&out_dir, 4096).unwrap(), 1);
        assert_eq!(fs::read(out_dir.join("v110/3ds/code.bps")).unwrap(), b"AAAABAAAAB");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn store_zip_extraction_ignores_macos_junk_and_rejects_traversal() {
        let dir = tmp_dir("store_sec");
        let good_zip = build_store_zip(&[
            ("mod_v1/", &[]),
            ("mod_v1/v110/code.bps", b"BPS1DATA"),
            ("__MACOSX/mod_v1/._code.bps", b"junk"),
            ("mod_v1/.DS_Store", b"junk"),
        ]);
        let good_path = dir.join("good.zip");
        fs::write(&good_path, &good_zip).unwrap();

        let mut za = ZipArchive::open(&good_path).unwrap();
        let out = dir.join("out");
        assert_eq!(za.extract_to_dir(&out, 4096).unwrap(), 1);
        assert_eq!(fs::read(out.join("mod_v1/v110/code.bps")).unwrap(), b"BPS1DATA");
        assert!(!out.join("__MACOSX").exists());
        assert!(!out.join("mod_v1/.DS_Store").exists());

        // Path traversal must fail cleanly without writing outside dest_dir.
        let evil_zip = build_store_zip(&[("../escape.txt", b"nope")]);
        let evil_path = dir.join("evil.zip");
        fs::write(&evil_path, &evil_zip).unwrap();
        let mut evil_za = ZipArchive::open(&evil_path).unwrap();
        assert!(evil_za.extract_to_dir(&dir.join("jail"), 4096).is_err());
        assert!(!dir.join("escape.txt").exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
