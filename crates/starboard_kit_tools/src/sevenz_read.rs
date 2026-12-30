//! Pure-Rust, zero-dependency 7z archive reader.
//!
//! Supports standard `.7z` containers (plain and LZMA/LZMA2-encoded headers,
//! solid and non-solid archives) and all common codecs used by 3DS code patch
//! and RomFS archives: Copy, LZMA, LZMA2, Deflate, BCJ (x86), BCJ2, ARM,
//! ARMT (Thumb), and Delta.
//!
//! Designed for fast header-only inspection (without decompressing large ROM
//! archives) and safe extraction into temporary directories, mirroring
//! `zip_read.rs`.

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::zip_read::{inflate_raw, sanitize_zip_rel_path};
use crate::zip_store::crc32_ieee;

const SEVENZ_SIGNATURE: [u8; 6] = [0x37, 0x7A, 0xBC, 0xAF, 0x27, 0x1C];

const MAX_7Z_ENTRIES: usize = 4096;
const MAX_7Z_HEADER_BYTES: usize = 16 * 1024 * 1024;
const MAX_7Z_FOLDER_UNPACK_BYTES: usize = 128 * 1024 * 1024;
const MAX_7Z_PACKED_STREAM_BYTES: usize = 128 * 1024 * 1024;

// 7z property IDs.
const PID_END: u8 = 0x00;
const PID_HEADER: u8 = 0x01;
const PID_ARCHIVE_PROPERTIES: u8 = 0x02;
const PID_ADDITIONAL_STREAMS_INFO: u8 = 0x03;
const PID_MAIN_STREAMS_INFO: u8 = 0x04;
const PID_FILES_INFO: u8 = 0x05;
const PID_PACK_INFO: u8 = 0x06;
const PID_UNPACK_INFO: u8 = 0x07;
const PID_SUBSTREAMS_INFO: u8 = 0x08;
const PID_SIZE: u8 = 0x09;
const PID_CRC: u8 = 0x0A;
const PID_FOLDER: u8 = 0x0B;
const PID_CODERS_UNPACK_SIZE: u8 = 0x0C;
const PID_NUM_UNPACK_STREAM: u8 = 0x0D;
const PID_EMPTY_STREAM: u8 = 0x0E;
const PID_EMPTY_FILE: u8 = 0x0F;
const PID_ANTI: u8 = 0x10;
const PID_NAME: u8 = 0x11;
const PID_ENCODED_HEADER: u8 = 0x17;

// Standard 7z codec IDs.
const CODEC_COPY: &[u8] = &[0x00];
const CODEC_DELTA: &[u8] = &[0x03];
const CODEC_LZMA: &[u8] = &[0x03, 0x01, 0x01];
const CODEC_BCJ_X86: &[u8] = &[0x03, 0x03, 0x01, 0x03];
const CODEC_BCJ2: &[u8] = &[0x03, 0x03, 0x01, 0x1B];
const CODEC_ARM: &[u8] = &[0x03, 0x03, 0x05, 0x01];
const CODEC_ARMT: &[u8] = &[0x03, 0x03, 0x07, 0x01];
const CODEC_DEFLATE: &[u8] = &[0x04, 0x01, 0x08];
const CODEC_AES256: &[u8] = &[0x06, 0xF1, 0x07, 0x01];
const CODEC_LZMA2: &[u8] = &[0x21];

#[derive(Debug, Clone)]
pub struct SevenZEntryInfo {
    pub name: String,
    pub uncompressed_size: u64,
    pub crc32: Option<u32>,
    pub is_dir: bool,
    pub encrypted: bool,
    folder_index: Option<usize>,
    offset_in_folder: u64,
}

#[derive(Debug, Clone)]
struct CoderInfo {
    codec_id: Vec<u8>,
    num_in: usize,
    num_out: usize,
    in_start: usize,
    out_start: usize,
    props: Vec<u8>,
}

#[derive(Debug, Clone)]
struct FolderInfo {
    coders: Vec<CoderInfo>,
    bind_pairs: Vec<(usize, usize)>,
    packed_in_indices: Vec<usize>,
    out_stream_sizes: Vec<u64>,
    final_out_idx: usize,
    pack_stream_start: usize,
    crc: Option<u32>,
}

impl FolderInfo {
    fn final_unpack_size(&self) -> Result<u64, String> {
        self.out_stream_sizes
            .get(self.final_out_idx)
            .copied()
            .ok_or_else(|| "7z folder missing final unpack size".to_string())
    }

    fn is_encrypted(&self) -> bool {
        self.coders
            .iter()
            .any(|c| c.codec_id.as_slice() == CODEC_AES256)
    }
}

#[derive(Debug, Clone)]
struct SubStreamInfo {
    folder_index: usize,
    offset_in_folder: u64,
    size: u64,
    crc: Option<u32>,
}

#[derive(Debug, Default)]
struct StreamsInfo {
    pack_pos: u64,
    pack_sizes: Vec<u64>,
    folders: Vec<FolderInfo>,
    substreams: Vec<SubStreamInfo>,
}

pub struct SevenZArchive {
    file: File,
    file_len: u64,
    pack_base_offset: u64,
    pack_sizes: Vec<u64>,
    folders: Vec<FolderInfo>,
    entries: Vec<SevenZEntryInfo>,
    cached_folder: Option<(usize, Vec<u8>)>,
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

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        if self.pos >= self.data.len() {
            return Err("unexpected end of 7z header".into());
        }
        let b = self.data[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_u32_le(&mut self) -> Result<u32, String> {
        let slice = self.read_bytes(4)?;
        Ok(u32_le(slice, 0))
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| "7z header slice overflow".to_string())?;
        if end > self.data.len() {
            return Err("unexpected end of 7z header".into());
        }
        let out = &self.data[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn read_7z_u64(&mut self) -> Result<u64, String> {
        let first = self.read_u8()?;
        let mut mask: u8 = 0x80;
        let mut value: u64 = 0;
        for i in 0..8u32 {
            if (first & mask) == 0 {
                let high = (first & (mask - 1)) as u64;
                return Ok(value | (high << (8 * i)));
            }
            let extra = self.read_u8()? as u64;
            value |= extra << (8 * i);
            mask >>= 1;
        }
        Ok(value)
    }

    fn read_7z_usize(&mut self, max_val: usize, label: &str) -> Result<usize, String> {
        let raw = self.read_7z_u64()?;
        let val = usize::try_from(raw).map_err(|_| format!("7z {label} overflows usize"))?;
        if val > max_val {
            return Err(format!("7z {label} ({val}) exceeds limit ({max_val})"));
        }
        Ok(val)
    }

    fn read_bool_vector(&mut self, count: usize) -> Result<Vec<bool>, String> {
        let num_bytes = count.div_ceil(8);
        let bytes = self.read_bytes(num_bytes)?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let b = bytes[i >> 3];
            let bit = (b >> (7 - (i & 7))) & 1;
            out.push(bit != 0);
        }
        Ok(out)
    }

    fn read_all_or_defined(&mut self, count: usize) -> Result<Vec<bool>, String> {
        let all_defined = self.read_u8()?;
        if all_defined != 0 {
            Ok(vec![true; count])
        } else {
            self.read_bool_vector(count)
        }
    }

    fn read_digests(&mut self, count: usize) -> Result<Vec<Option<u32>>, String> {
        let defined = self.read_all_or_defined(count)?;
        let mut out = Vec::with_capacity(count);
        for is_def in defined {
            if is_def {
                out.push(Some(self.read_u32_le()?));
            } else {
                out.push(None);
            }
        }
        Ok(out)
    }
}

fn parse_streams_info(cur: &mut Cursor<'_>) -> Result<StreamsInfo, String> {
    let mut info = StreamsInfo::default();
    let mut pid = cur.read_u8()?;

    if pid == PID_PACK_INFO {
        info.pack_pos = cur.read_7z_u64()?;
        let num_pack_streams = cur.read_7z_usize(MAX_7Z_ENTRIES * 4, "pack stream count")?;
        loop {
            let sub = cur.read_u8()?;
            match sub {
                PID_END => break,
                PID_SIZE => {
                    info.pack_sizes.clear();
                    info.pack_sizes.reserve(num_pack_streams);
                    for _ in 0..num_pack_streams {
                        info.pack_sizes.push(cur.read_7z_u64()?);
                    }
                }
                PID_CRC => {
                    let _ = cur.read_digests(num_pack_streams)?;
                }
                other => {
                    return Err(format!("unexpected 7z PackInfo property 0x{other:02X}"));
                }
            }
        }
        pid = cur.read_u8()?;
    }

    if pid == PID_UNPACK_INFO {
        let mut pack_stream_cursor: usize = 0;
        loop {
            let sub = cur.read_u8()?;
            match sub {
                PID_END => break,
                PID_FOLDER => {
                    let num_folders = cur.read_7z_usize(MAX_7Z_ENTRIES, "folder count")?;
                    let external = cur.read_u8()?;
                    if external != 0 {
                        return Err("external 7z folder streams are not supported".into());
                    }
                    info.folders.clear();
                    info.folders.reserve(num_folders);
                    for _ in 0..num_folders {
                        let folder = parse_folder(cur, &mut pack_stream_cursor)?;
                        info.folders.push(folder);
                    }
                }
                PID_CODERS_UNPACK_SIZE => {
                    for folder in &mut info.folders {
                        let total_out: usize = folder.coders.iter().map(|c| c.num_out).sum();
                        folder.out_stream_sizes.clear();
                        folder.out_stream_sizes.reserve(total_out);
                        for _ in 0..total_out {
                            folder.out_stream_sizes.push(cur.read_7z_u64()?);
                        }
                    }
                }
                PID_CRC => {
                    let digests = cur.read_digests(info.folders.len())?;
                    for (folder, crc) in info.folders.iter_mut().zip(digests) {
                        folder.crc = crc;
                    }
                }
                other => {
                    return Err(format!("unexpected 7z UnPackInfo property 0x{other:02X}"));
                }
            }
        }
        pid = cur.read_u8()?;
    }

    let mut num_unpack_streams: Vec<usize> = vec![1; info.folders.len()];
    let mut sub_sizes_per_folder: Option<Vec<Vec<u64>>> = None;
    let mut sub_digests: Option<Vec<Option<u32>>> = None;

    if pid == PID_SUBSTREAMS_INFO {
        loop {
            let sub = cur.read_u8()?;
            match sub {
                PID_END => break,
                PID_NUM_UNPACK_STREAM => {
                    num_unpack_streams.clear();
                    num_unpack_streams.reserve(info.folders.len());
                    for _ in 0..info.folders.len() {
                        num_unpack_streams
                            .push(cur.read_7z_usize(MAX_7Z_ENTRIES, "substream count")?);
                    }
                }
                PID_SIZE => {
                    let mut per_folder = Vec::with_capacity(info.folders.len());
                    for (f_idx, &count) in num_unpack_streams.iter().enumerate() {
                        let folder_total = info.folders[f_idx].final_unpack_size()?;
                        if count == 0 {
                            per_folder.push(Vec::new());
                            continue;
                        }
                        let mut sizes = Vec::with_capacity(count);
                        let mut sum: u64 = 0;
                        for _ in 0..(count - 1) {
                            let s = cur.read_7z_u64()?;
                            sum = sum
                                .checked_add(s)
                                .ok_or_else(|| "7z substream size overflow".to_string())?;
                            sizes.push(s);
                        }
                        let last = folder_total.checked_sub(sum).ok_or_else(|| {
                            "7z substream sizes exceed folder unpack size".to_string()
                        })?;
                        sizes.push(last);
                        per_folder.push(sizes);
                    }
                    sub_sizes_per_folder = Some(per_folder);
                }
                PID_CRC => {
                    let mut num_digests: usize = 0;
                    for (f_idx, &count) in num_unpack_streams.iter().enumerate() {
                        if count != 1 || info.folders[f_idx].crc.is_none() {
                            num_digests = num_digests
                                .checked_add(count)
                                .ok_or_else(|| "7z substream digest count overflow".to_string())?;
                        }
                    }
                    sub_digests = Some(cur.read_digests(num_digests)?);
                }
                other => {
                    return Err(format!("unexpected 7z SubStreamsInfo property 0x{other:02X}"));
                }
            }
        }
        pid = cur.read_u8()?;
    }

    if pid != PID_END {
        return Err(format!(
            "expected 7z StreamsInfo kEnd (0x00), got 0x{pid:02X}"
        ));
    }

    // Materialize flat substream table with exact offsets inside each folder.
    let mut digest_cursor: usize = 0;
    for (f_idx, &count) in num_unpack_streams.iter().enumerate() {
        let folder_total = info.folders[f_idx].final_unpack_size()?;
        let folder_crc = info.folders[f_idx].crc;
        let sizes: Vec<u64> = match &sub_sizes_per_folder {
            Some(per_f) => per_f[f_idx].clone(),
            None => {
                if count == 0 {
                    Vec::new()
                } else if count == 1 {
                    vec![folder_total]
                } else {
                    return Err("7z folder has multiple substreams without kSize table".into());
                }
            }
        };
        let mut offset: u64 = 0;
        for (s_i, &sz) in sizes.iter().enumerate() {
            let crc = if count == 1 && folder_crc.is_some() {
                folder_crc
            } else if let Some(ref digs) = sub_digests {
                let d = digs.get(digest_cursor).copied().flatten();
                digest_cursor += 1;
                d
            } else {
                let _ = s_i;
                None
            };
            info.substreams.push(SubStreamInfo {
                folder_index: f_idx,
                offset_in_folder: offset,
                size: sz,
                crc,
            });
            offset = offset
                .checked_add(sz)
                .ok_or_else(|| "7z substream offset overflow".to_string())?;
        }
    }

    Ok(info)
}

fn parse_folder(cur: &mut Cursor<'_>, pack_stream_cursor: &mut usize) -> Result<FolderInfo, String> {
    let num_coders = cur.read_7z_usize(64, "folder coder count")?;
    if num_coders == 0 {
        return Err("7z folder has zero coders".into());
    }
    let mut coders = Vec::with_capacity(num_coders);
    let mut total_in: usize = 0;
    let mut total_out: usize = 0;

    for _ in 0..num_coders {
        let flags = cur.read_u8()?;
        if (flags & 0x80) != 0 {
            return Err("unsupported 7z coder flag bit 7".into());
        }
        let id_size = (flags & 0x0F) as usize;
        let is_complex = (flags & 0x10) != 0;
        let has_attrs = (flags & 0x20) != 0;
        let codec_id = cur.read_bytes(id_size)?.to_vec();
        let (num_in, num_out) = if is_complex {
            (
                cur.read_7z_usize(64, "coder input stream count")?,
                cur.read_7z_usize(64, "coder output stream count")?,
            )
        } else {
            (1, 1)
        };
        if num_in == 0 || num_out == 0 {
            return Err("7z coder has zero input or output streams".into());
        }
        let props = if has_attrs {
            let prop_sz = cur.read_7z_usize(4096, "coder properties size")?;
            cur.read_bytes(prop_sz)?.to_vec()
        } else {
            Vec::new()
        };
        coders.push(CoderInfo {
            codec_id,
            num_in,
            num_out,
            in_start: total_in,
            out_start: total_out,
            props,
        });
        total_in = total_in
            .checked_add(num_in)
            .ok_or_else(|| "7z folder input stream overflow".to_string())?;
        total_out = total_out
            .checked_add(num_out)
            .ok_or_else(|| "7z folder output stream overflow".to_string())?;
    }

    if total_out == 0 || total_in < total_out {
        return Err("invalid 7z folder stream counts".into());
    }
    let num_bind_pairs = total_out - 1;
    let mut bind_pairs = Vec::with_capacity(num_bind_pairs);
    let mut bound_in = vec![false; total_in];
    let mut bound_out = vec![false; total_out];
    for _ in 0..num_bind_pairs {
        let in_idx = cur.read_7z_usize(total_in.saturating_sub(1), "bind pair in_index")?;
        let out_idx = cur.read_7z_usize(total_out.saturating_sub(1), "bind pair out_index")?;
        if bound_in[in_idx] || bound_out[out_idx] {
            return Err("duplicate 7z folder bind pair index".into());
        }
        bound_in[in_idx] = true;
        bound_out[out_idx] = true;
        bind_pairs.push((in_idx, out_idx));
    }

    let num_packed = total_in - num_bind_pairs;
    let mut packed_in_indices = Vec::with_capacity(num_packed);
    if num_packed == 1 {
        let unbound_in = bound_in
            .iter()
            .position(|&b| !b)
            .ok_or_else(|| "7z folder missing unbound input stream".to_string())?;
        packed_in_indices.push(unbound_in);
    } else {
        for _ in 0..num_packed {
            let idx = cur.read_7z_usize(total_in.saturating_sub(1), "packed stream index")?;
            packed_in_indices.push(idx);
        }
    }

    let final_out_idx = bound_out
        .iter()
        .position(|&b| !b)
        .ok_or_else(|| "7z folder missing final output stream".to_string())?;

    let pack_stream_start = *pack_stream_cursor;
    *pack_stream_cursor = pack_stream_cursor
        .checked_add(num_packed)
        .ok_or_else(|| "7z packed stream index overflow".to_string())?;

    Ok(FolderInfo {
        coders,
        bind_pairs,
        packed_in_indices,
        out_stream_sizes: Vec::new(),
        final_out_idx,
        pack_stream_start,
        crc: None,
    })
}

fn skip_archive_properties(cur: &mut Cursor<'_>) -> Result<(), String> {
    loop {
        let pid = cur.read_u8()?;
        if pid == PID_END {
            return Ok(());
        }
        let sz = cur.read_7z_usize(cur.remaining(), "archive property size")?;
        let _ = cur.read_bytes(sz)?;
    }
}

fn parse_files_info(
    cur: &mut Cursor<'_>,
    streams: &StreamsInfo,
) -> Result<Vec<SevenZEntryInfo>, String> {
    let num_files = cur.read_7z_usize(MAX_7Z_ENTRIES, "file entry count")?;
    let mut empty_streams: Vec<bool> = vec![false; num_files];
    let mut empty_files: Option<Vec<bool>> = None;
    let mut anti_files: Option<Vec<bool>> = None;
    let mut names: Vec<String> = Vec::new();

    loop {
        let pid = cur.read_u8()?;
        if pid == PID_END {
            break;
        }
        let prop_size = cur.read_7z_usize(cur.remaining(), "file property size")?;
        let prop_bytes = cur.read_bytes(prop_size)?;
        let mut sub = Cursor::new(prop_bytes);
        match pid {
            PID_EMPTY_STREAM => {
                empty_streams = sub.read_bool_vector(num_files)?;
            }
            PID_EMPTY_FILE => {
                let num_empty = empty_streams.iter().filter(|&&b| b).count();
                empty_files = Some(sub.read_bool_vector(num_empty)?);
            }
            PID_ANTI => {
                let num_empty = empty_streams.iter().filter(|&&b| b).count();
                anti_files = Some(sub.read_bool_vector(num_empty)?);
            }
            PID_NAME => {
                let external = sub.read_u8()?;
                if external != 0 {
                    return Err("external 7z file names are not supported".into());
                }
                let raw = sub.read_bytes(sub.remaining())?;
                if (raw.len() & 1) != 0 {
                    return Err("7z UTF-16LE file name table has odd byte length".into());
                }
                names.clear();
                names.reserve(num_files);
                let mut units = Vec::new();
                let mut pos = 0usize;
                while pos + 2 <= raw.len() {
                    let u = u16_le(raw, pos);
                    pos += 2;
                    if u == 0 {
                        names.push(String::from_utf16_lossy(&units));
                        units.clear();
                    } else {
                        units.push(u);
                    }
                }
                if !units.is_empty() {
                    names.push(String::from_utf16_lossy(&units));
                }
            }
            _ => {
                // Ignore timestamps, attributes, comments, start positions, dummy padding.
            }
        }
    }

    let mut entries = Vec::with_capacity(num_files);
    let mut sub_idx: usize = 0;
    let mut empty_idx: usize = 0;

    for (i, &is_empty) in empty_streams.iter().enumerate() {
        let name = names.get(i).cloned().unwrap_or_default();
        if is_empty {
            let is_anti = anti_files
                .as_ref()
                .and_then(|v| v.get(empty_idx).copied())
                .unwrap_or(false);
            let is_empty_file = empty_files
                .as_ref()
                .and_then(|v| v.get(empty_idx).copied())
                .unwrap_or(false);
            empty_idx += 1;
            if is_anti {
                continue;
            }
            entries.push(SevenZEntryInfo {
                name,
                uncompressed_size: 0,
                crc32: if is_empty_file { Some(0) } else { None },
                is_dir: !is_empty_file,
                encrypted: false,
                folder_index: None,
                offset_in_folder: 0,
            });
        } else {
            let sub = streams
                .substreams
                .get(sub_idx)
                .ok_or_else(|| "7z file entry references missing substream".to_string())?;
            sub_idx += 1;
            let encrypted = streams
                .folders
                .get(sub.folder_index)
                .is_some_and(FolderInfo::is_encrypted);
            entries.push(SevenZEntryInfo {
                name,
                uncompressed_size: sub.size,
                crc32: sub.crc,
                is_dir: false,
                encrypted,
                folder_index: Some(sub.folder_index),
                offset_in_folder: sub.offset_in_folder,
            });
        }
    }

    Ok(entries)
}

fn parse_header_body(body: &[u8]) -> Result<(StreamsInfo, Vec<SevenZEntryInfo>), String> {
    let mut cur = Cursor::new(body);
    let mut main_streams = StreamsInfo::default();
    let mut entries = Vec::new();
    loop {
        let pid = cur.read_u8()?;
        match pid {
            PID_END => break,
            PID_ARCHIVE_PROPERTIES => skip_archive_properties(&mut cur)?,
            PID_ADDITIONAL_STREAMS_INFO => {
                let _ = parse_streams_info(&mut cur)?;
            }
            PID_MAIN_STREAMS_INFO => {
                main_streams = parse_streams_info(&mut cur)?;
            }
            PID_FILES_INFO => {
                entries = parse_files_info(&mut cur, &main_streams)?;
            }
            other => {
                return Err(format!("unexpected 7z Header property 0x{other:02X}"));
            }
        }
    }
    Ok((main_streams, entries))
}

fn read_packed_stream(
    file: &mut File,
    file_len: u64,
    pack_base_offset: u64,
    pack_sizes: &[u64],
    stream_index: usize,
) -> Result<Vec<u8>, String> {
    let size = *pack_sizes
        .get(stream_index)
        .ok_or_else(|| format!("7z packed stream index {stream_index} out of bounds"))?;
    if size > MAX_7Z_PACKED_STREAM_BYTES as u64 {
        return Err(format!(
            "7z packed stream ({size} bytes) exceeds limit ({MAX_7Z_PACKED_STREAM_BYTES} bytes)"
        ));
    }
    let mut off = pack_base_offset;
    for &prev_sz in &pack_sizes[..stream_index] {
        off = off
            .checked_add(prev_sz)
            .ok_or_else(|| "7z packed stream offset overflow".to_string())?;
    }
    if off.checked_add(size).is_none_or(|end| end > file_len) {
        return Err("7z packed stream extends past end of file".into());
    }
    file.seek(SeekFrom::Start(off))
        .map_err(|e| format!("seek 7z packed stream: {e}"))?;
    let mut buf = vec![0u8; size as usize];
    file.read_exact(&mut buf)
        .map_err(|e| format!("read 7z packed stream: {e}"))?;
    Ok(buf)
}

fn decode_folder(
    file: &mut File,
    file_len: u64,
    pack_base_offset: u64,
    pack_sizes: &[u64],
    folder: &FolderInfo,
    max_unpack: usize,
) -> Result<Vec<u8>, String> {
    if folder.is_encrypted() {
        return Err("encrypted 7z archives are not supported".into());
    }
    let out = eval_folder_stream(
        file,
        file_len,
        pack_base_offset,
        pack_sizes,
        folder,
        folder.final_out_idx,
        max_unpack,
        0,
    )?;
    if let Some(expected_crc) = folder.crc {
        let actual = crc32_ieee(&out);
        if actual != expected_crc {
            return Err(format!(
                "7z folder CRC-32 mismatch (expected 0x{expected_crc:08X}, got 0x{actual:08X})"
            ));
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn eval_folder_stream(
    file: &mut File,
    file_len: u64,
    pack_base_offset: u64,
    pack_sizes: &[u64],
    folder: &FolderInfo,
    out_idx: usize,
    max_unpack: usize,
    depth: usize,
) -> Result<Vec<u8>, String> {
    if depth > 16 {
        return Err("7z folder coder graph exceeds max depth".into());
    }
    let coder = folder
        .coders
        .iter()
        .find(|c| out_idx >= c.out_start && out_idx < c.out_start + c.num_out)
        .ok_or_else(|| format!("7z folder missing coder for output stream {out_idx}"))?;
    if coder.num_out != 1 {
        return Err("multi-output 7z coders are not supported".into());
    }

    let unpack_size_u64 = *folder
        .out_stream_sizes
        .get(out_idx)
        .ok_or_else(|| format!("7z folder missing unpack size for stream {out_idx}"))?;
    let unpack_size = usize::try_from(unpack_size_u64)
        .map_err(|_| "7z stream unpack size overflows usize".to_string())?;
    if unpack_size > max_unpack {
        return Err(format!(
            "7z stream unpack size ({unpack_size} bytes) exceeds limit ({max_unpack} bytes)"
        ));
    }

    let mut inputs: Vec<Vec<u8>> = Vec::with_capacity(coder.num_in);
    for rel_in in 0..coder.num_in {
        let in_idx = coder.in_start + rel_in;
        if let Some(&(_, src_out_idx)) = folder.bind_pairs.iter().find(|&&(bi, _)| bi == in_idx) {
            let buf = eval_folder_stream(
                file,
                file_len,
                pack_base_offset,
                pack_sizes,
                folder,
                src_out_idx,
                max_unpack,
                depth + 1,
            )?;
            inputs.push(buf);
        } else if let Some(pack_rel) = folder.packed_in_indices.iter().position(|&pi| pi == in_idx)
        {
            let buf = read_packed_stream(
                file,
                file_len,
                pack_base_offset,
                pack_sizes,
                folder.pack_stream_start + pack_rel,
            )?;
            inputs.push(buf);
        } else {
            return Err(format!("7z coder input stream {in_idx} is neither bound nor packed"));
        }
    }

    apply_coder(coder, &inputs, unpack_size)
}

fn apply_coder(
    coder: &CoderInfo,
    inputs: &[Vec<u8>],
    unpack_size: usize,
) -> Result<Vec<u8>, String> {
    match coder.codec_id.as_slice() {
        CODEC_COPY => {
            let inp = inputs.first().ok_or("7z Copy coder missing input")?;
            if inp.len() < unpack_size {
                return Err(format!(
                    "7z Copy stream truncated ({} < {unpack_size} bytes)",
                    inp.len()
                ));
            }
            Ok(inp[..unpack_size].to_vec())
        }
        CODEC_LZMA => {
            let inp = inputs.first().ok_or("7z LZMA coder missing input")?;
            decode_lzma(&coder.props, inp, unpack_size)
        }
        CODEC_LZMA2 => {
            let inp = inputs.first().ok_or("7z LZMA2 coder missing input")?;
            decode_lzma2(&coder.props, inp, unpack_size)
        }
        CODEC_DEFLATE => {
            let inp = inputs.first().ok_or("7z Deflate coder missing input")?;
            let out = inflate_raw(inp, Some(unpack_size), unpack_size)?;
            if out.len() != unpack_size {
                return Err(format!(
                    "7z Deflate size mismatch (expected {unpack_size}, got {})",
                    out.len()
                ));
            }
            Ok(out)
        }
        CODEC_BCJ_X86 => {
            let inp = inputs.first().ok_or("7z BCJ coder missing input")?;
            let mut out = inp[..inp.len().min(unpack_size)].to_vec();
            if out.len() != unpack_size {
                return Err("7z BCJ input size mismatch".into());
            }
            let start_ip = parse_filter_start_ip(&coder.props)?;
            decode_bcj_x86(&mut out, start_ip);
            Ok(out)
        }
        CODEC_BCJ2 => {
            if inputs.len() != 4 {
                return Err(format!("7z BCJ2 expects 4 inputs, got {}", inputs.len()));
            }
            decode_bcj2(&inputs[0], &inputs[1], &inputs[2], &inputs[3], unpack_size)
        }
        CODEC_ARM => {
            let inp = inputs.first().ok_or("7z ARM coder missing input")?;
            let mut out = inp[..inp.len().min(unpack_size)].to_vec();
            if out.len() != unpack_size {
                return Err("7z ARM filter input size mismatch".into());
            }
            let start_ip = parse_filter_start_ip(&coder.props)?;
            decode_arm_filter(&mut out, start_ip);
            Ok(out)
        }
        CODEC_ARMT => {
            let inp = inputs.first().ok_or("7z ARMT coder missing input")?;
            let mut out = inp[..inp.len().min(unpack_size)].to_vec();
            if out.len() != unpack_size {
                return Err("7z ARMT filter input size mismatch".into());
            }
            let start_ip = parse_filter_start_ip(&coder.props)?;
            decode_armt_filter(&mut out, start_ip);
            Ok(out)
        }
        CODEC_DELTA => {
            let inp = inputs.first().ok_or("7z Delta coder missing input")?;
            let mut out = inp[..inp.len().min(unpack_size)].to_vec();
            if out.len() != unpack_size {
                return Err("7z Delta filter input size mismatch".into());
            }
            let delta = if coder.props.is_empty() {
                1usize
            } else {
                (coder.props[0] as usize) + 1
            };
            decode_delta_filter(&mut out, delta);
            Ok(out)
        }
        CODEC_AES256 => Err("encrypted 7z archives are not supported".into()),
        other => {
            let hex: Vec<String> = other.iter().map(|b| format!("{b:02X}")).collect();
            Err(format!("unsupported 7z codec [{}]", hex.join(" ")))
        }
    }
}

fn parse_filter_start_ip(props: &[u8]) -> Result<u32, String> {
    match props.len() {
        0 => Ok(0),
        4 => Ok(u32_le(props, 0)),
        n => Err(format!("invalid 7z branch filter property length {n}")),
    }
}

impl SevenZArchive {
    /// Open a `.7z` archive and parse ONLY its header (decoding `kEncodedHeader`
    /// if compressed, never reading file payloads).
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| format!("open 7z {}: {e}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("stat 7z {}: {e}", path.display()))?
            .len();
        if file_len < 32 {
            return Err("file is too small to be a 7z archive".into());
        }

        let mut sig = [0u8; 32];
        file.read_exact(&mut sig)
            .map_err(|e| format!("read 7z signature header: {e}"))?;
        if sig[0..6] != SEVENZ_SIGNATURE {
            return Err("missing 7z signature magic".into());
        }
        if sig[6] != 0 {
            return Err(format!("unsupported 7z format major version {}", sig[6]));
        }
        let start_crc = u32_le(&sig, 8);
        let actual_start_crc = crc32_ieee(&sig[12..32]);
        if actual_start_crc != start_crc {
            return Err(format!(
                "7z start header CRC-32 mismatch (expected 0x{start_crc:08X}, got 0x{actual_start_crc:08X})"
            ));
        }

        let next_hdr_off = u64_le(&sig, 12);
        let next_hdr_size = u64_le(&sig, 20);
        let next_hdr_crc = u32_le(&sig, 28);

        if next_hdr_size == 0 {
            return Ok(Self {
                file,
                file_len,
                pack_base_offset: 32,
                pack_sizes: Vec::new(),
                folders: Vec::new(),
                entries: Vec::new(),
                cached_folder: None,
            });
        }
        if next_hdr_size > MAX_7Z_HEADER_BYTES as u64 {
            return Err(format!(
                "7z header too large ({next_hdr_size} bytes > {MAX_7Z_HEADER_BYTES})"
            ));
        }
        let abs_hdr_off = 32u64
            .checked_add(next_hdr_off)
            .ok_or_else(|| "7z header offset overflow".to_string())?;
        if abs_hdr_off
            .checked_add(next_hdr_size)
            .is_none_or(|end| end > file_len)
        {
            return Err("7z header extends past end of file".into());
        }

        file.seek(SeekFrom::Start(abs_hdr_off))
            .map_err(|e| format!("seek 7z header: {e}"))?;
        let mut hdr_buf = vec![0u8; next_hdr_size as usize];
        file.read_exact(&mut hdr_buf)
            .map_err(|e| format!("read 7z header: {e}"))?;

        let actual_hdr_crc = crc32_ieee(&hdr_buf);
        if actual_hdr_crc != next_hdr_crc {
            return Err(format!(
                "7z header CRC-32 mismatch (expected 0x{next_hdr_crc:08X}, got 0x{actual_hdr_crc:08X})"
            ));
        }

        let decoded_header: Vec<u8> = match hdr_buf[0] {
            PID_HEADER => hdr_buf,
            PID_ENCODED_HEADER => {
                let mut cur = Cursor::new(&hdr_buf[1..]);
                let enc_streams = parse_streams_info(&mut cur)?;
                if enc_streams.folders.len() != 1 {
                    return Err(format!(
                        "7z encoded header has {} folders (expected 1)",
                        enc_streams.folders.len()
                    ));
                }
                let enc_base = 32u64
                    .checked_add(enc_streams.pack_pos)
                    .ok_or_else(|| "7z encoded header pack_pos overflow".to_string())?;
                let unpacked = decode_folder(
                    &mut file,
                    file_len,
                    enc_base,
                    &enc_streams.pack_sizes,
                    &enc_streams.folders[0],
                    MAX_7Z_HEADER_BYTES,
                )?;
                if unpacked.first().copied() != Some(PID_HEADER) {
                    return Err("7z decoded header does not begin with kHeader (0x01)".into());
                }
                unpacked
            }
            other => {
                return Err(format!("unexpected 7z top-level header id 0x{other:02X}"));
            }
        };

        let (main_streams, entries) = parse_header_body(&decoded_header[1..])?;
        let pack_base_offset = 32u64
            .checked_add(main_streams.pack_pos)
            .ok_or_else(|| "7z pack_pos overflow".to_string())?;

        Ok(Self {
            file,
            file_len,
            pack_base_offset,
            pack_sizes: main_streams.pack_sizes,
            folders: main_streams.folders,
            entries,
            cached_folder: None,
        })
    }

    pub fn entries(&self) -> &[SevenZEntryInfo] {
        &self.entries
    }

    fn load_folder(&mut self, folder_index: usize) -> Result<&[u8], String> {
        let is_cached = self
            .cached_folder
            .as_ref()
            .is_some_and(|(idx, _)| *idx == folder_index);
        if !is_cached {
            let folder = self
                .folders
                .get(folder_index)
                .ok_or_else(|| format!("7z folder index {folder_index} out of bounds"))?
                .clone();
            let unpacked = decode_folder(
                &mut self.file,
                self.file_len,
                self.pack_base_offset,
                &self.pack_sizes,
                &folder,
                MAX_7Z_FOLDER_UNPACK_BYTES,
            )?;
            self.cached_folder = Some((folder_index, unpacked));
        }
        Ok(&self.cached_folder.as_ref().unwrap().1)
    }

    pub fn read_entry(&mut self, index: usize, max_bytes: usize) -> Result<Vec<u8>, String> {
        let ent = self
            .entries
            .get(index)
            .ok_or_else(|| format!("7z entry index {index} out of bounds"))?
            .clone();
        if ent.is_dir {
            return Ok(Vec::new());
        }
        if ent.encrypted {
            return Err(format!("7z entry '{}' is encrypted", ent.name));
        }
        let limit = max_bytes.min(MAX_7Z_FOLDER_UNPACK_BYTES);
        if ent.uncompressed_size > limit as u64 {
            return Err(format!(
                "7z entry '{}' ({} bytes) exceeds limit ({limit} bytes)",
                ent.name, ent.uncompressed_size
            ));
        }
        let Some(folder_index) = ent.folder_index else {
            return Ok(Vec::new());
        };
        let folder_buf = self.load_folder(folder_index)?;
        let start = usize::try_from(ent.offset_in_folder)
            .map_err(|_| format!("7z entry '{}' offset overflow", ent.name))?;
        let len = ent.uncompressed_size as usize;
        let end = start
            .checked_add(len)
            .ok_or_else(|| format!("7z entry '{}' range overflow", ent.name))?;
        if end > folder_buf.len() {
            return Err(format!(
                "7z entry '{}' ({start}..{end}) exceeds unpacked folder size ({})",
                ent.name,
                folder_buf.len()
            ));
        }
        let out = folder_buf[start..end].to_vec();
        if let Some(expected_crc) = ent.crc32 {
            let actual = crc32_ieee(&out);
            if actual != expected_crc {
                return Err(format!(
                    "7z entry '{}' CRC-32 mismatch (expected 0x{expected_crc:08X}, got 0x{actual:08X})",
                    ent.name
                ));
            }
        }
        Ok(out)
    }

    /// Safely extract all regular files from the `.7z` archive into `dest_dir`,
    /// ignoring macOS metadata (`__MACOSX/`, `._*`, `.DS_Store`) and rejecting
    /// path traversal entries.
    pub fn extract_to_dir(
        &mut self,
        dest_dir: &Path,
        max_total_bytes: usize,
    ) -> Result<usize, String> {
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
            if is_ignored_7z_rel_path(&rel) {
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
                    "7z archive extracted size exceeds safety limit ({max_total_bytes} bytes)"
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

fn is_ignored_7z_rel_path(rel: &str) -> bool {
    rel.split('/')
        .any(|seg| seg == "__MACOSX" || seg == ".DS_Store" || seg.starts_with("._"))
}

// =============================================================================
// Pure-Rust LZMA1 & LZMA2 Decoder
// =============================================================================

const LZMA_PROB_INIT: u16 = 1024;
const LZMA_TOP_VALUE: u32 = 0x0100_0000;
const LZMA_NUM_STATES: usize = 12;
const LZMA_NUM_POS_STATES_MAX: usize = 16;

struct RangeDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    range: u32,
    code: u32,
}

impl<'a> RangeDecoder<'a> {
    fn new(data: &'a [u8], check_leading_zero: bool) -> Result<Self, String> {
        if data.len() < 5 {
            return Err("LZMA range stream is truncated (< 5 bytes)".into());
        }
        if check_leading_zero && data[0] != 0 {
            return Err("corrupt LZMA range stream (leading byte is non-zero)".into());
        }
        let code = u32::from_be_bytes([data[1], data[2], data[3], data[4]]);
        Ok(Self {
            data,
            pos: 5,
            range: 0xFFFF_FFFF,
            code,
        })
    }

    #[inline]
    fn normalize(&mut self) -> Result<(), String> {
        if self.range < LZMA_TOP_VALUE {
            if self.pos >= self.data.len() {
                return Err("unexpected end of LZMA range stream".into());
            }
            self.range <<= 8;
            self.code = (self.code << 8) | (self.data[self.pos] as u32);
            self.pos += 1;
        }
        Ok(())
    }

    #[inline]
    fn decode_bit(&mut self, prob: &mut u16) -> Result<u32, String> {
        let p = *prob as u32;
        let bound = (self.range >> 11) * p;
        let bit = if self.code < bound {
            self.range = bound;
            *prob = (p + ((2048 - p) >> 5)) as u16;
            0
        } else {
            self.range -= bound;
            self.code -= bound;
            *prob = (p - (p >> 5)) as u16;
            1
        };
        self.normalize()?;
        Ok(bit)
    }

    fn decode_direct_bits(&mut self, num_bits: u32) -> Result<u32, String> {
        let mut res: u32 = 0;
        for _ in 0..num_bits {
            self.range >>= 1;
            res <<= 1;
            if self.code >= self.range {
                self.code -= self.range;
                res |= 1;
            }
            self.normalize()?;
        }
        Ok(res)
    }

    fn decode_bit_tree(&mut self, probs: &mut [u16], num_bits: u32) -> Result<u32, String> {
        let mut m: usize = 1;
        for _ in 0..num_bits {
            m = (m << 1) | (self.decode_bit(&mut probs[m])? as usize);
        }
        Ok((m - (1usize << num_bits)) as u32)
    }

    fn decode_bit_tree_reverse(&mut self, probs: &mut [u16], num_bits: u32) -> Result<u32, String> {
        let mut m: usize = 1;
        let mut symbol: u32 = 0;
        for i in 0..num_bits {
            let bit = self.decode_bit(&mut probs[m])?;
            m = (m << 1) | (bit as usize);
            symbol |= bit << i;
        }
        Ok(symbol)
    }
}

struct LenDecoder {
    choice: u16,
    choice2: u16,
    low: [[u16; 8]; LZMA_NUM_POS_STATES_MAX],
    mid: [[u16; 8]; LZMA_NUM_POS_STATES_MAX],
    high: [u16; 256],
}

impl LenDecoder {
    fn new() -> Self {
        Self {
            choice: LZMA_PROB_INIT,
            choice2: LZMA_PROB_INIT,
            low: [[LZMA_PROB_INIT; 8]; LZMA_NUM_POS_STATES_MAX],
            mid: [[LZMA_PROB_INIT; 8]; LZMA_NUM_POS_STATES_MAX],
            high: [LZMA_PROB_INIT; 256],
        }
    }

    fn reset(&mut self) {
        self.choice = LZMA_PROB_INIT;
        self.choice2 = LZMA_PROB_INIT;
        for row in &mut self.low {
            row.fill(LZMA_PROB_INIT);
        }
        for row in &mut self.mid {
            row.fill(LZMA_PROB_INIT);
        }
        self.high.fill(LZMA_PROB_INIT);
    }

    fn decode(&mut self, rc: &mut RangeDecoder<'_>, pos_state: usize) -> Result<usize, String> {
        if rc.decode_bit(&mut self.choice)? == 0 {
            Ok(rc.decode_bit_tree(&mut self.low[pos_state], 3)? as usize + 2)
        } else if rc.decode_bit(&mut self.choice2)? == 0 {
            Ok(rc.decode_bit_tree(&mut self.mid[pos_state], 3)? as usize + 10)
        } else {
            Ok(rc.decode_bit_tree(&mut self.high, 8)? as usize + 18)
        }
    }
}

struct LzmaState {
    lc: u32,
    lp: u32,
    pb: u32,
    state: usize,
    rep0: u32,
    rep1: u32,
    rep2: u32,
    rep3: u32,
    is_match: [u16; LZMA_NUM_STATES * LZMA_NUM_POS_STATES_MAX],
    is_rep: [u16; LZMA_NUM_STATES],
    is_rep_g0: [u16; LZMA_NUM_STATES],
    is_rep_g1: [u16; LZMA_NUM_STATES],
    is_rep_g2: [u16; LZMA_NUM_STATES],
    is_rep0_long: [u16; LZMA_NUM_STATES * LZMA_NUM_POS_STATES_MAX],
    len_decoder: LenDecoder,
    rep_len_decoder: LenDecoder,
    pos_slot: [[u16; 64]; 4],
    pos_decoders: [u16; 115],
    pos_align: [u16; 16],
    lit_probs: Vec<u16>,
}

fn parse_lzma_props_byte(byte: u8) -> Result<(u32, u32, u32), String> {
    if byte >= 9 * 5 * 5 {
        return Err(format!("invalid LZMA properties byte 0x{byte:02X}"));
    }
    let lc = (byte % 9) as u32;
    let rem = byte / 9;
    let lp = (rem % 5) as u32;
    let pb = (rem / 5) as u32;
    Ok((lc, lp, pb))
}

impl LzmaState {
    fn new(lc: u32, lp: u32, pb: u32) -> Self {
        let lit_count = 0x300usize << (lc + lp);
        Self {
            lc,
            lp,
            pb,
            state: 0,
            rep0: 0,
            rep1: 0,
            rep2: 0,
            rep3: 0,
            is_match: [LZMA_PROB_INIT; LZMA_NUM_STATES * LZMA_NUM_POS_STATES_MAX],
            is_rep: [LZMA_PROB_INIT; LZMA_NUM_STATES],
            is_rep_g0: [LZMA_PROB_INIT; LZMA_NUM_STATES],
            is_rep_g1: [LZMA_PROB_INIT; LZMA_NUM_STATES],
            is_rep_g2: [LZMA_PROB_INIT; LZMA_NUM_STATES],
            is_rep0_long: [LZMA_PROB_INIT; LZMA_NUM_STATES * LZMA_NUM_POS_STATES_MAX],
            len_decoder: LenDecoder::new(),
            rep_len_decoder: LenDecoder::new(),
            pos_slot: [[LZMA_PROB_INIT; 64]; 4],
            pos_decoders: [LZMA_PROB_INIT; 115],
            pos_align: [LZMA_PROB_INIT; 16],
            lit_probs: vec![LZMA_PROB_INIT; lit_count],
        }
    }

    fn set_props(&mut self, lc: u32, lp: u32, pb: u32) {
        self.lc = lc;
        self.lp = lp;
        self.pb = pb;
        let lit_count = 0x300usize << (lc + lp);
        self.lit_probs.resize(lit_count, LZMA_PROB_INIT);
        self.reset_state();
    }

    fn reset_state(&mut self) {
        self.state = 0;
        self.rep0 = 0;
        self.rep1 = 0;
        self.rep2 = 0;
        self.rep3 = 0;
        self.is_match.fill(LZMA_PROB_INIT);
        self.is_rep.fill(LZMA_PROB_INIT);
        self.is_rep_g0.fill(LZMA_PROB_INIT);
        self.is_rep_g1.fill(LZMA_PROB_INIT);
        self.is_rep_g2.fill(LZMA_PROB_INIT);
        self.is_rep0_long.fill(LZMA_PROB_INIT);
        self.len_decoder.reset();
        self.rep_len_decoder.reset();
        for row in &mut self.pos_slot {
            row.fill(LZMA_PROB_INIT);
        }
        self.pos_decoders.fill(LZMA_PROB_INIT);
        self.pos_align.fill(LZMA_PROB_INIT);
        self.lit_probs.fill(LZMA_PROB_INIT);
    }

    fn decode_into(
        &mut self,
        packed: &[u8],
        out: &mut Vec<u8>,
        dict_start: usize,
        target_len: usize,
    ) -> Result<(), String> {
        let mut rc = RangeDecoder::new(packed, true)?;
        let pb_mask = (1usize << self.pb) - 1;
        let lp_mask = (1usize << self.lp) - 1;

        while out.len() < target_len {
            let dict_len = out.len() - dict_start;
            let pos_state = dict_len & pb_mask;
            let match_idx = (self.state << 4) + pos_state;

            if rc.decode_bit(&mut self.is_match[match_idx])? == 0 {
                // Literal byte.
                let prev_byte = if dict_len == 0 {
                    0u8
                } else {
                    out[out.len() - 1]
                };
                let lit_state =
                    ((dict_len & lp_mask) << self.lc) + ((prev_byte as usize) >> (8 - self.lc));
                let probs = &mut self.lit_probs[lit_state * 0x300..(lit_state + 1) * 0x300];
                let byte = if self.state < 7 {
                    let mut sym: usize = 1;
                    while sym < 0x100 {
                        sym = (sym << 1) | (rc.decode_bit(&mut probs[sym])? as usize);
                    }
                    (sym - 0x100) as u8
                } else {
                    let dist = (self.rep0 as usize)
                        .checked_add(1)
                        .ok_or_else(|| "LZMA rep0 distance overflow".to_string())?;
                    if dist > dict_len {
                        return Err(format!(
                            "LZMA matched-literal distance {dist} exceeds dictionary ({dict_len})"
                        ));
                    }
                    let mut match_byte = out[out.len() - dist] as usize;
                    let mut offs: usize = 0x100;
                    let mut sym: usize = 1;
                    while sym < 0x100 {
                        match_byte <<= 1;
                        let match_bit = match_byte & offs;
                        let bit = rc.decode_bit(&mut probs[offs + match_bit + sym])? as usize;
                        sym = (sym << 1) | bit;
                        if (match_bit != 0) != (bit != 0) {
                            offs = 0;
                        }
                    }
                    (sym - 0x100) as u8
                };
                out.push(byte);
                self.state = if self.state < 4 {
                    0
                } else if self.state < 10 {
                    self.state - 3
                } else {
                    self.state - 6
                };
            } else {
                // Match or repeated match.
                let len: usize;
                if rc.decode_bit(&mut self.is_rep[self.state])? == 1 {
                    if rc.decode_bit(&mut self.is_rep_g0[self.state])? == 0 {
                        if rc.decode_bit(&mut self.is_rep0_long[match_idx])? == 0 {
                            // ShortRep: 1 byte at rep0.
                            let dist = (self.rep0 as usize) + 1;
                            if dist > dict_len {
                                return Err(format!(
                                    "LZMA short-rep distance {dist} exceeds dictionary ({dict_len})"
                                ));
                            }
                            let b = out[out.len() - dist];
                            out.push(b);
                            self.state = if self.state < 7 { 9 } else { 11 };
                            continue;
                        }
                    } else {
                        let dist = if rc.decode_bit(&mut self.is_rep_g1[self.state])? == 0 {
                            self.rep1
                        } else if rc.decode_bit(&mut self.is_rep_g2[self.state])? == 0 {
                            let d = self.rep2;
                            self.rep2 = self.rep1;
                            d
                        } else {
                            let d = self.rep3;
                            self.rep3 = self.rep2;
                            self.rep2 = self.rep1;
                            d
                        };
                        self.rep1 = self.rep0;
                        self.rep0 = dist;
                    }
                    len = self.rep_len_decoder.decode(&mut rc, pos_state)?;
                    self.state = if self.state < 7 { 8 } else { 11 };
                } else {
                    self.rep3 = self.rep2;
                    self.rep2 = self.rep1;
                    self.rep1 = self.rep0;
                    len = self.len_decoder.decode(&mut rc, pos_state)?;
                    self.state = if self.state < 7 { 7 } else { 10 };

                    let len_state = (len - 2).min(3);
                    let pos_slot = rc.decode_bit_tree(&mut self.pos_slot[len_state], 6)?;
                    if pos_slot < 4 {
                        self.rep0 = pos_slot;
                    } else {
                        let num_direct = (pos_slot >> 1) - 1;
                        let mut dist = (2 | (pos_slot & 1)) << num_direct;
                        if pos_slot < 14 {
                            let base_idx = (dist - pos_slot) as usize;
                            dist += rc.decode_bit_tree_reverse(
                                &mut self.pos_decoders[base_idx..],
                                num_direct,
                            )?;
                        } else {
                            dist += rc.decode_direct_bits(num_direct - 4)? << 4;
                            dist += rc.decode_bit_tree_reverse(&mut self.pos_align, 4)?;
                            if dist == 0xFFFF_FFFF {
                                // Explicit LZMA end-of-stream marker.
                                break;
                            }
                        }
                        self.rep0 = dist;
                    }
                }

                let dist = (self.rep0 as usize)
                    .checked_add(1)
                    .ok_or_else(|| "LZMA match distance overflow".to_string())?;
                if dist > dict_len {
                    return Err(format!(
                        "LZMA match distance {dist} exceeds dictionary ({dict_len})"
                    ));
                }
                if out.len().checked_add(len).is_none_or(|end| end > target_len) {
                    return Err(format!(
                        "LZMA match length {len} exceeds expected unpack size ({target_len})"
                    ));
                }
                for _ in 0..len {
                    let b = out[out.len() - dist];
                    out.push(b);
                }
            }
        }

        if out.len() != target_len {
            return Err(format!(
                "LZMA decoded length mismatch (expected {target_len}, got {})",
                out.len()
            ));
        }
        Ok(())
    }
}

fn decode_lzma(props: &[u8], packed: &[u8], unpack_size: usize) -> Result<Vec<u8>, String> {
    if props.len() != 5 {
        return Err(format!(
            "invalid LZMA properties length {} (expected 5)",
            props.len()
        ));
    }
    let (lc, lp, pb) = parse_lzma_props_byte(props[0])?;
    let mut out = Vec::with_capacity(unpack_size);
    if unpack_size == 0 {
        return Ok(out);
    }
    let mut state = LzmaState::new(lc, lp, pb);
    state.decode_into(packed, &mut out, 0, unpack_size)?;
    Ok(out)
}

fn decode_lzma2(props: &[u8], packed: &[u8], unpack_size: usize) -> Result<Vec<u8>, String> {
    if props.len() != 1 {
        return Err(format!(
            "invalid LZMA2 properties length {} (expected 1)",
            props.len()
        ));
    }
    if props[0] > 40 {
        return Err(format!("invalid LZMA2 dictionary property 0x{:02X}", props[0]));
    }

    let mut out = Vec::with_capacity(unpack_size);
    let mut pos = 0usize;
    let mut dict_start = 0usize;
    let mut need_init_dic = true;
    let mut need_init_state = true;
    let mut need_props = true;
    let mut state = LzmaState::new(3, 0, 2);

    while pos < packed.len() {
        let ctrl = packed[pos];
        pos += 1;
        if ctrl == 0x00 {
            break;
        }
        if ctrl == 0x01 || ctrl == 0x02 {
            // Uncompressed chunk.
            if ctrl == 0x01 {
                dict_start = out.len();
                need_init_dic = false;
                need_init_state = true;
            } else if need_init_dic {
                return Err("LZMA2 uncompressed chunk without dictionary reset".into());
            }
            if pos + 2 > packed.len() {
                return Err("LZMA2 uncompressed chunk header truncated".into());
            }
            let chunk_len = (u16::from_be_bytes([packed[pos], packed[pos + 1]]) as usize) + 1;
            pos += 2;
            if pos + chunk_len > packed.len() {
                return Err("LZMA2 uncompressed chunk payload truncated".into());
            }
            if out.len().saturating_add(chunk_len) > unpack_size {
                return Err("LZMA2 uncompressed chunk exceeds unpack size".into());
            }
            out.extend_from_slice(&packed[pos..pos + chunk_len]);
            pos += chunk_len;
        } else if (ctrl & 0x80) != 0 {
            // LZMA-compressed chunk.
            let mode = (ctrl >> 5) & 3;
            if pos + 4 > packed.len() {
                return Err("LZMA2 LZMA chunk header truncated".into());
            }
            let chunk_unpack = (((ctrl & 0x1F) as usize) << 16)
                + (u16::from_be_bytes([packed[pos], packed[pos + 1]]) as usize)
                + 1;
            let chunk_pack =
                (u16::from_be_bytes([packed[pos + 2], packed[pos + 3]]) as usize) + 1;
            pos += 4;

            match mode {
                3 => {
                    // Reset dictionary + state + read new props.
                    if pos >= packed.len() {
                        return Err("LZMA2 chunk missing properties byte".into());
                    }
                    let (lc, lp, pb) = parse_lzma_props_byte(packed[pos])?;
                    pos += 1;
                    dict_start = out.len();
                    state.set_props(lc, lp, pb);
                    need_init_dic = false;
                    need_init_state = false;
                    need_props = false;
                }
                2 => {
                    // Reset state + read new props (preserve dictionary).
                    if need_init_dic {
                        return Err("LZMA2 chunk requires dictionary reset first".into());
                    }
                    if pos >= packed.len() {
                        return Err("LZMA2 chunk missing properties byte".into());
                    }
                    let (lc, lp, pb) = parse_lzma_props_byte(packed[pos])?;
                    pos += 1;
                    state.set_props(lc, lp, pb);
                    need_init_state = false;
                    need_props = false;
                }
                1 => {
                    // Reset state only (preserve dictionary and props).
                    if need_init_dic || need_props {
                        return Err("LZMA2 chunk missing dictionary or properties".into());
                    }
                    state.reset_state();
                    need_init_state = false;
                }
                0 => {
                    // Continue existing dictionary, state, and props.
                    if need_init_dic || need_init_state || need_props {
                        return Err("LZMA2 continuation chunk without initialized state".into());
                    }
                }
                _ => unreachable!(),
            }

            if pos + chunk_pack > packed.len() {
                return Err("LZMA2 compressed chunk payload truncated".into());
            }
            let target = out
                .len()
                .checked_add(chunk_unpack)
                .ok_or_else(|| "LZMA2 output size overflow".to_string())?;
            if target > unpack_size {
                return Err("LZMA2 compressed chunk exceeds unpack size".into());
            }
            state.decode_into(&packed[pos..pos + chunk_pack], &mut out, dict_start, target)?;
            pos += chunk_pack;
        } else {
            return Err(format!("invalid LZMA2 chunk control byte 0x{ctrl:02X}"));
        }
    }

    if out.len() != unpack_size {
        return Err(format!(
            "LZMA2 decoded length mismatch (expected {unpack_size}, got {})",
            out.len()
        ));
    }
    Ok(out)
}

// =============================================================================
// Executable Branch & Delta Pre-Filters (BCJ, BCJ2, ARM, ARMT, Delta)
// =============================================================================

#[inline]
fn bcj_test_ms_byte(b: u8) -> bool {
    b == 0x00 || b == 0xFF
}

fn decode_bcj_x86(data: &mut [u8], ip: u32) {
    const MASK_TO_ALLOWED: [bool; 8] = [true, true, true, false, true, false, false, false];
    const MASK_TO_BIT_NUM: [u8; 8] = [0, 1, 2, 2, 3, 3, 3, 3];

    if data.len() < 5 {
        return;
    }
    let limit = data.len() - 4;
    let mut prev_mask: u32 = 0;
    let mut prev_pos: isize = -5;
    let mut pos: usize = 0;

    while pos < limit {
        let b = data[pos];
        if b != 0xE8 && b != 0xE9 {
            pos += 1;
            continue;
        }
        let diff = (pos as isize) - prev_pos;
        if diff > 3 {
            prev_mask = 0;
        } else {
            prev_mask = (prev_mask << ((diff - 1) as u32)) & 7;
            if prev_mask != 0 {
                let check = data[pos + 4 - (MASK_TO_BIT_NUM[prev_mask as usize] as usize)];
                if !MASK_TO_ALLOWED[prev_mask as usize] || bcj_test_ms_byte(check) {
                    prev_pos = pos as isize;
                    prev_mask = ((prev_mask << 1) & 7) | 1;
                    pos += 1;
                    continue;
                }
            }
        }
        prev_pos = pos as isize;

        if bcj_test_ms_byte(data[pos + 4]) {
            let mut src = u32::from_le_bytes([
                data[pos + 1],
                data[pos + 2],
                data[pos + 3],
                data[pos + 4],
            ]);
            let mut dest: u32;
            loop {
                dest = src.wrapping_sub(ip.wrapping_add(pos as u32).wrapping_add(5));
                if prev_mask == 0 {
                    break;
                }
                let idx = MASK_TO_BIT_NUM[prev_mask as usize] as u32;
                let msb = (dest >> (24 - idx * 8)) as u8;
                if !bcj_test_ms_byte(msb) {
                    break;
                }
                src = dest ^ ((1u32 << (32 - idx * 8)).wrapping_sub(1));
            }
            let top = if ((dest >> 24) & 1) != 0 { 0xFF } else { 0x00 };
            data[pos + 1] = dest as u8;
            data[pos + 2] = (dest >> 8) as u8;
            data[pos + 3] = (dest >> 16) as u8;
            data[pos + 4] = top;
            pos += 5;
            prev_mask = 0;
        } else {
            prev_mask = ((prev_mask << 1) & 7) | 1;
            pos += 1;
        }
    }
}

fn decode_bcj2(
    buf0: &[u8],
    buf1: &[u8],
    buf2: &[u8],
    buf3: &[u8],
    unpack_size: usize,
) -> Result<Vec<u8>, String> {
    let mut rc = RangeDecoder::new(buf3, false)?;
    let mut probs = [LZMA_PROB_INIT; 258];
    let mut out = Vec::with_capacity(unpack_size);
    let mut i0 = 0usize;
    let mut i1 = 0usize;
    let mut i2 = 0usize;
    let mut prev_byte: u8 = 0;

    while out.len() < unpack_size {
        if i0 >= buf0.len() {
            return Err("7z BCJ2 main stream ended unexpectedly".into());
        }
        let b = buf0[i0];
        i0 += 1;
        out.push(b);

        let is_jcc = prev_byte == 0x0F && (b & 0xF0) == 0x80;
        if b == 0xE8 || b == 0xE9 || is_jcc {
            let p_idx = if b == 0xE8 {
                prev_byte as usize
            } else if b == 0xE9 {
                256
            } else {
                257
            };
            if rc.decode_bit(&mut probs[p_idx])? == 1 {
                let src = if b == 0xE8 {
                    if i1 + 4 > buf1.len() {
                        return Err("7z BCJ2 call stream truncated".into());
                    }
                    let v = u32::from_be_bytes([buf1[i1], buf1[i1 + 1], buf1[i1 + 2], buf1[i1 + 3]]);
                    i1 += 4;
                    v
                } else {
                    if i2 + 4 > buf2.len() {
                        return Err("7z BCJ2 jump stream truncated".into());
                    }
                    let v = u32::from_be_bytes([buf2[i2], buf2[i2 + 1], buf2[i2 + 2], buf2[i2 + 3]]);
                    i2 += 4;
                    v
                };
                let dest = src.wrapping_sub((out.len() as u32).wrapping_add(4));
                let le = dest.to_le_bytes();
                let take = 4.min(unpack_size - out.len());
                out.extend_from_slice(&le[..take]);
                prev_byte = le[take - 1];
                continue;
            }
        }
        prev_byte = b;
    }

    Ok(out)
}

fn decode_arm_filter(data: &mut [u8], ip: u32) {
    let mut i = 0usize;
    while i + 4 <= data.len() {
        if data[i + 3] == 0xEB {
            let src = (((data[i + 2] as u32) << 16)
                | ((data[i + 1] as u32) << 8)
                | (data[i] as u32))
                << 2;
            let dest = src.wrapping_sub(ip.wrapping_add(i as u32).wrapping_add(8)) >> 2;
            data[i + 2] = (dest >> 16) as u8;
            data[i + 1] = (dest >> 8) as u8;
            data[i] = dest as u8;
        }
        i += 4;
    }
}

fn decode_armt_filter(data: &mut [u8], ip: u32) {
    let mut i = 0usize;
    while i + 4 <= data.len() {
        if (data[i + 1] & 0xF8) == 0xF0 && (data[i + 3] & 0xF8) == 0xF8 {
            let src = ((((data[i + 1] as u32) & 0x07) << 19)
                | ((data[i] as u32) << 11)
                | (((data[i + 3] as u32) & 0x07) << 8)
                | (data[i + 2] as u32))
                << 1;
            let dest = src.wrapping_sub(ip.wrapping_add(i as u32).wrapping_add(4)) >> 1;
            data[i + 1] = (0xF0 | ((dest >> 19) & 0x07)) as u8;
            data[i] = (dest >> 11) as u8;
            data[i + 3] = (0xF8 | ((dest >> 8) & 0x07)) as u8;
            data[i + 2] = dest as u8;
            i += 2;
        }
        i += 2;
    }
}

fn decode_delta_filter(data: &mut [u8], delta: usize) {
    if delta == 0 || data.len() <= delta {
        return;
    }
    for i in delta..data.len() {
        data[i] = data[i].wrapping_add(data[i - delta]);
    }
}

// =============================================================================
// Minimal Test-Only 7z Archive Builders & Unit Tests
// =============================================================================

#[cfg(test)]
fn push_7z_u64(out: &mut Vec<u8>, val: u64) {
    if val < 0x80 {
        out.push(val as u8);
        return;
    }
    let mut extra = 1u32;
    while extra < 8 && val >= (1u64 << (7 * (extra + 1))) {
        extra += 1;
    }
    if extra == 8 {
        out.push(0xFF);
        out.extend_from_slice(&val.to_le_bytes());
    } else {
        let prefix = (!((1u8 << (8 - extra)) - 1)) | ((val >> (8 * extra)) as u8);
        out.push(prefix);
        for i in 0..extra {
            out.push(((val >> (8 * i)) & 0xFF) as u8);
        }
    }
}

/// Build a valid solid `.7z` archive using the Copy (uncompressed) codec for
/// deterministic unit & integration testing with zero external binaries.
/// Entries whose name ends with `/` are encoded as directory entries.
#[cfg(test)]
pub(crate) fn build_store_7z(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut payload = Vec::new();
    let mut non_empty_sizes: Vec<u64> = Vec::new();
    let mut non_empty_crcs: Vec<u32> = Vec::new();
    let mut is_empty_stream: Vec<bool> = Vec::with_capacity(entries.len());
    let mut empty_is_file: Vec<bool> = Vec::new();

    for &(name, data) in entries {
        let is_dir = name.ends_with('/');
        if is_dir || data.is_empty() {
            is_empty_stream.push(true);
            empty_is_file.push(!is_dir);
        } else {
            is_empty_stream.push(false);
            payload.extend_from_slice(data);
            non_empty_sizes.push(data.len() as u64);
            non_empty_crcs.push(crc32_ieee(data));
        }
    }

    let mut hdr = Vec::new();
    hdr.push(PID_HEADER);

    if !non_empty_sizes.is_empty() {
        hdr.push(PID_MAIN_STREAMS_INFO);
        // PackInfo
        hdr.push(PID_PACK_INFO);
        push_7z_u64(&mut hdr, 0); // pack_pos
        push_7z_u64(&mut hdr, 1); // 1 packed stream
        hdr.push(PID_SIZE);
        push_7z_u64(&mut hdr, payload.len() as u64);
        hdr.push(PID_END);
        // UnPackInfo
        hdr.push(PID_UNPACK_INFO);
        hdr.push(PID_FOLDER);
        push_7z_u64(&mut hdr, 1); // 1 folder
        hdr.push(0); // external = 0
        push_7z_u64(&mut hdr, 1); // 1 coder
        hdr.push(1); // id_size = 1, simple, no attrs
        hdr.push(0x00); // Copy codec
        hdr.push(PID_CODERS_UNPACK_SIZE);
        push_7z_u64(&mut hdr, payload.len() as u64);
        hdr.push(PID_END);
        // SubStreamsInfo
        hdr.push(PID_SUBSTREAMS_INFO);
        hdr.push(PID_NUM_UNPACK_STREAM);
        push_7z_u64(&mut hdr, non_empty_sizes.len() as u64);
        if non_empty_sizes.len() > 1 {
            hdr.push(PID_SIZE);
            for &sz in &non_empty_sizes[..non_empty_sizes.len() - 1] {
                push_7z_u64(&mut hdr, sz);
            }
        }
        hdr.push(PID_CRC);
        hdr.push(1); // all defined
        for crc in &non_empty_crcs {
            hdr.extend_from_slice(&crc.to_le_bytes());
        }
        hdr.push(PID_END);
        hdr.push(PID_END); // end MainStreamsInfo
    }

    // FilesInfo
    hdr.push(PID_FILES_INFO);
    push_7z_u64(&mut hdr, entries.len() as u64);

    if is_empty_stream.iter().any(|&b| b) {
        let mut bits = vec![0u8; entries.len().div_ceil(8)];
        for (i, &b) in is_empty_stream.iter().enumerate() {
            if b {
                bits[i >> 3] |= 1 << (7 - (i & 7));
            }
        }
        hdr.push(PID_EMPTY_STREAM);
        push_7z_u64(&mut hdr, bits.len() as u64);
        hdr.extend_from_slice(&bits);

        if empty_is_file.iter().any(|&b| b) {
            let mut fbits = vec![0u8; empty_is_file.len().div_ceil(8)];
            for (i, &b) in empty_is_file.iter().enumerate() {
                if b {
                    fbits[i >> 3] |= 1 << (7 - (i & 7));
                }
            }
            hdr.push(PID_EMPTY_FILE);
            push_7z_u64(&mut hdr, fbits.len() as u64);
            hdr.extend_from_slice(&fbits);
        }
    }

    let mut name_buf = vec![0u8]; // external = 0
    for &(name, _) in entries {
        let trimmed = name.trim_end_matches('/');
        for u in trimmed.encode_utf16() {
            name_buf.extend_from_slice(&u.to_le_bytes());
        }
        name_buf.extend_from_slice(&0u16.to_le_bytes());
    }
    hdr.push(PID_NAME);
    push_7z_u64(&mut hdr, name_buf.len() as u64);
    hdr.extend_from_slice(&name_buf);

    hdr.push(PID_END); // end FilesInfo
    hdr.push(PID_END); // end Header

    let next_hdr_off = payload.len() as u64;
    let next_hdr_size = hdr.len() as u64;
    let next_hdr_crc = crc32_ieee(&hdr);
    let mut start_hdr = Vec::with_capacity(20);
    start_hdr.extend_from_slice(&next_hdr_off.to_le_bytes());
    start_hdr.extend_from_slice(&next_hdr_size.to_le_bytes());
    start_hdr.extend_from_slice(&next_hdr_crc.to_le_bytes());
    let start_hdr_crc = crc32_ieee(&start_hdr);

    let mut out = Vec::with_capacity(32 + payload.len() + hdr.len());
    out.extend_from_slice(&SEVENZ_SIGNATURE);
    out.extend_from_slice(&[0x00, 0x04]); // version 0.4
    out.extend_from_slice(&start_hdr_crc.to_le_bytes());
    out.extend_from_slice(&start_hdr);
    out.extend_from_slice(&payload);
    out.extend_from_slice(&hdr);
    out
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
        let dir = std::env::temp_dir().join(format!("starboard_7z_read_{tag}_{nanos}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn reads_and_extracts_store_7z_with_dirs_and_empty_files() {
        let root = tmp_dir("store");
        let arc_path = root.join("sample.7z");
        let bytes = build_store_7z(&[
            ("v100/", &[]),
            ("v100/3ds/code.bps", b"BPS1_SAMPLE_PAYLOAD_123456"),
            ("v100/3ds/empty.txt", &[]),
            ("v110/3ds/code.bps", b"BPS1_REV1_PAYLOAD_ABCDEF"),
            ("__MACOSX/._junk", b"ignored"),
        ]);
        fs::write(&arc_path, &bytes).unwrap();

        let mut arc = SevenZArchive::open(&arc_path).expect("open store 7z");
        assert_eq!(arc.entries().len(), 5);
        assert!(arc.entries()[0].is_dir);
        assert!(!arc.entries()[1].is_dir);
        assert!(!arc.entries()[2].is_dir);
        assert_eq!(arc.entries()[2].uncompressed_size, 0);

        assert_eq!(
            arc.read_entry(1, 1024).unwrap(),
            b"BPS1_SAMPLE_PAYLOAD_123456"
        );
        assert_eq!(arc.read_entry(2, 1024).unwrap(), b"");
        assert_eq!(arc.read_entry(3, 1024).unwrap(), b"BPS1_REV1_PAYLOAD_ABCDEF");

        let out_dir = root.join("extracted");
        let written = arc.extract_to_dir(&out_dir, 1024 * 1024).expect("extract 7z");
        assert_eq!(written, 3);
        assert_eq!(
            fs::read(out_dir.join("v100/3ds/code.bps")).unwrap(),
            b"BPS1_SAMPLE_PAYLOAD_123456"
        );
        assert_eq!(fs::read(out_dir.join("v100/3ds/empty.txt")).unwrap(), b"");
        assert_eq!(
            fs::read(out_dir.join("v110/3ds/code.bps")).unwrap(),
            b"BPS1_REV1_PAYLOAD_ABCDEF"
        );
        assert!(!out_dir.join("__MACOSX").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_corrupt_crc_traversal_and_invalid_magic() {
        let root = tmp_dir("errors");
        let bad_magic = root.join("bad.7z");
        fs::write(&bad_magic, b"NOT_A_7Z_ARCHIVE_AT_ALL_0123456789").unwrap();
        assert!(SevenZArchive::open(&bad_magic).is_err());

        // Path traversal rejected on extract.
        let trav_path = root.join("traversal.7z");
        fs::write(&trav_path, build_store_7z(&[("../escape.txt", b"boom")])).unwrap();
        let mut trav = SevenZArchive::open(&trav_path).expect("open traversal 7z");
        assert!(trav.extract_to_dir(&root.join("out"), 1024).is_err());

        // Corrupted payload byte fails entry CRC-32 check.
        let mut good = build_store_7z(&[("code.bps", b"VALID_BYTES_1234")]);
        good[32] ^= 0xFF;
        let corrupt_path = root.join("corrupt.7z");
        fs::write(&corrupt_path, &good).unwrap();
        let mut corrupt = SevenZArchive::open(&corrupt_path).expect("open corrupt payload 7z");
        assert!(corrupt.read_entry(0, 1024).is_err());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn decodes_lzma2_uncompressed_and_multi_chunk_and_filters() {
        // Synthetic LZMA2 stream with reset-dict uncompressed chunk (0x01) +
        // continuation uncompressed chunk (0x02) + end marker (0x00).
        let mut lzma2 = Vec::new();
        lzma2.push(0x01); // uncompressed + reset dict
        lzma2.extend_from_slice(&4u16.to_be_bytes()); // len = 5
        lzma2.extend_from_slice(b"HELLO");
        lzma2.push(0x02); // uncompressed continuation
        lzma2.extend_from_slice(&5u16.to_be_bytes()); // len = 6
        lzma2.extend_from_slice(b"_WORLD");
        lzma2.push(0x00); // end
        let out = decode_lzma2(&[0x18], &lzma2, 11).expect("decode uncompressed lzma2");
        assert_eq!(&out, b"HELLO_WORLD");

        // Delta filter round-trip (delta = 4).
        let orig = b"0123456789ABCDEF0123456789ABCDEF".to_vec();
        let mut encoded = orig.clone();
        for i in (4..encoded.len()).rev() {
            encoded[i] = encoded[i].wrapping_sub(encoded[i - 4]);
        }
        decode_delta_filter(&mut encoded, 4);
        assert_eq!(encoded, orig);

        // ARM BL filter round-trip.
        let mut arm = vec![0x10, 0x00, 0x00, 0xEB, 0x00, 0x00, 0xA0, 0xE1, 0xFE, 0xFF, 0xFF, 0xEB];
        let arm_orig = arm.clone();
        // Forward encode (add ip + i + 8)
        for i in (0..arm.len()).step_by(4) {
            if arm[i + 3] == 0xEB {
                let src = (((arm[i + 2] as u32) << 16)
                    | ((arm[i + 1] as u32) << 8)
                    | (arm[i] as u32))
                    << 2;
                let enc = src.wrapping_add((i as u32) + 8) >> 2;
                arm[i + 2] = (enc >> 16) as u8;
                arm[i + 1] = (enc >> 8) as u8;
                arm[i] = enc as u8;
            }
        }
        decode_arm_filter(&mut arm, 0);
        assert_eq!(arm, arm_orig);
    }

    #[test]
    fn decodes_real_lzma1_lzma2_deflate_7z_and_liblzma_filters() {
        // Real solid .7z archives with encoded headers created by libarchive/liblzma
        // containing `v100/3ds/code.bps`, `v110/3ds/code.bps`, and `v110/3ds/empty.txt`.
        const REAL_LZMA1_7Z: &[u8] = &[
            0x37, 0x7A, 0xBC, 0xAF, 0x27, 0x1C, 0x00, 0x03, 0x7F, 0x2C, 0xBD, 0xEF, 0x30, 0x01, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x22, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xAF, 0xC2, 0xCC, 0xE9,
            0x00, 0x21, 0x14, 0x06, 0x96, 0x32, 0xFA, 0x74, 0xE8, 0xD1, 0x7D, 0x39, 0x74, 0x20, 0x9C, 0xA9,
            0x29, 0xD0, 0x7F, 0xE6, 0xEE, 0xB6, 0x7C, 0xB2, 0xC4, 0x94, 0xA6, 0x50, 0xB6, 0x97, 0xB6, 0x44,
            0xFA, 0x26, 0xD5, 0x98, 0xE9, 0x75, 0x1E, 0x99, 0x30, 0x81, 0x2D, 0xE9, 0xAE, 0xFB, 0x43, 0x02,
            0x43, 0x0F, 0x4A, 0x61, 0x36, 0xD3, 0xD4, 0x5E, 0x81, 0xAD, 0x5F, 0xB5, 0x59, 0x41, 0xC5, 0xBC,
            0x68, 0xB7, 0xB3, 0xCC, 0xEF, 0x45, 0xFE, 0xBF, 0x07, 0xFC, 0x3F, 0x59, 0xE3, 0xC5, 0x39, 0xD5,
            0xF6, 0x8E, 0x93, 0xD0, 0x5C, 0xBF, 0x63, 0xE4, 0xCD, 0x1F, 0x68, 0xCB, 0x70, 0xD7, 0xAF, 0x12,
            0xCF, 0xCC, 0x6A, 0x78, 0x6D, 0xB3, 0xFF, 0xFF, 0xF7, 0xEF, 0xC0, 0x00, 0x00, 0x00, 0x81, 0x33,
            0x07, 0xAE, 0x0F, 0xD4, 0x2A, 0xBA, 0xFD, 0x40, 0xC0, 0x90, 0xD3, 0x43, 0xC4, 0xE1, 0xF9, 0xE8,
            0x51, 0xD5, 0x77, 0xF8, 0x0D, 0x66, 0xF9, 0xFC, 0x43, 0x5D, 0x07, 0x99, 0xA6, 0x0A, 0x17, 0x9B,
            0x7F, 0x42, 0x3C, 0x4B, 0x34, 0x9E, 0xFA, 0xC2, 0xC9, 0x88, 0xFF, 0xE8, 0x4F, 0xF5, 0x36, 0x3B,
            0x8E, 0x8C, 0x4E, 0xFB, 0x9E, 0x12, 0x7D, 0x65, 0xC5, 0x97, 0x1C, 0x4F, 0xEE, 0x64, 0xFE, 0xD2,
            0x52, 0x0D, 0x25, 0xC5, 0xFE, 0x3B, 0xD5, 0xBC, 0xEC, 0x8E, 0x80, 0x13, 0x73, 0xC4, 0xEB, 0xA1,
            0x19, 0x3B, 0x8C, 0x0A, 0x27, 0xBE, 0x16, 0xD6, 0x94, 0xEE, 0x6F, 0x25, 0x49, 0xBF, 0x6D, 0xC0,
            0xF0, 0x14, 0xC0, 0xE8, 0x58, 0xD3, 0xEC, 0x1B, 0x63, 0x45, 0x6C, 0x33, 0xAF, 0xFD, 0xC4, 0xD7,
            0x3E, 0xB5, 0xF6, 0x80, 0x85, 0xC1, 0xAA, 0x94, 0x86, 0x8C, 0xDE, 0xAB, 0x9C, 0xD2, 0x2E, 0x8D,
            0xE2, 0x0D, 0x50, 0x61, 0xBB, 0x5B, 0x88, 0x94, 0xB5, 0x27, 0x04, 0x10, 0x00, 0x57, 0x0E, 0xF9,
            0x29, 0x97, 0x66, 0xCB, 0xAB, 0xDD, 0x66, 0x92, 0x0F, 0x4F, 0x71, 0xAB, 0x96, 0x25, 0xB5, 0x07,
            0x51, 0xC8, 0x04, 0x7C, 0x09, 0x6D, 0x8A, 0xCB, 0xB4, 0x4A, 0x65, 0x8D, 0xA0, 0x2D, 0x47, 0x62,
            0x8E, 0x9F, 0xCC, 0x4F, 0xD7, 0x3E, 0xD9, 0x85, 0xE7, 0x1B, 0xFF, 0xFF, 0xBC, 0xEE, 0x00, 0x00,
            0x17, 0x06, 0x6C, 0x01, 0x09, 0x80, 0xC4, 0x00, 0x07, 0x0B, 0x01, 0x00, 0x01, 0x23, 0x03, 0x01,
            0x01, 0x05, 0x5D, 0x00, 0x00, 0x80, 0x00, 0x0C, 0x81, 0xB4, 0x0A, 0x01, 0xD3, 0xBE, 0x12, 0x1E,
            0x00, 0x00,
        ];
        const REAL_LZMA2_7Z: &[u8] = &[
            0x37, 0x7A, 0xBC, 0xAF, 0x27, 0x1C, 0x00, 0x03, 0xD8, 0x02, 0x23, 0x6E, 0x34, 0x01, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x1C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xF6, 0x69, 0x49, 0x77,
            0xE0, 0x00, 0xB3, 0x00, 0x66, 0x5D, 0x00, 0x21, 0x14, 0x06, 0x96, 0x32, 0xFA, 0x74, 0xE8, 0xD1,
            0x7D, 0x39, 0x74, 0x20, 0x9C, 0xA9, 0x29, 0xD0, 0x7F, 0xE6, 0xEE, 0xB6, 0x7C, 0xB2, 0xC4, 0x94,
            0xA6, 0x50, 0xB6, 0x97, 0xB6, 0x44, 0xFA, 0x26, 0xD5, 0x98, 0xE9, 0x75, 0x1E, 0x99, 0x30, 0x81,
            0x2D, 0xE9, 0xAE, 0xFB, 0x43, 0x02, 0x43, 0x0F, 0x4A, 0x61, 0x36, 0xD3, 0xD4, 0x5E, 0x81, 0xAD,
            0x5F, 0xB5, 0x59, 0x41, 0xC5, 0xBC, 0x68, 0xB7, 0xB3, 0xCC, 0xEF, 0x45, 0xFE, 0xBF, 0x07, 0xFC,
            0x3F, 0x59, 0xE3, 0xC5, 0x39, 0xD5, 0xF6, 0x8E, 0x93, 0xD0, 0x5C, 0xBF, 0x63, 0xE4, 0xCD, 0x1F,
            0x68, 0xCB, 0x70, 0xD7, 0xAF, 0x12, 0xCF, 0xCC, 0x6A, 0x67, 0xCB, 0xE0, 0x00, 0x00, 0xE0, 0x01,
            0xAD, 0x00, 0xBE, 0x5D, 0x00, 0x00, 0x81, 0x33, 0x07, 0xAE, 0x0F, 0xD4, 0x44, 0x89, 0x7D, 0x40,
            0xC0, 0x90, 0xD2, 0xFF, 0x74, 0xA1, 0xF8, 0x71, 0xE9, 0xEA, 0xA5, 0x52, 0x9E, 0xFE, 0xA7, 0xF6,
            0xF1, 0x5B, 0x12, 0xF3, 0x99, 0xE4, 0x52, 0x85, 0x28, 0xC5, 0x5F, 0x9F, 0x80, 0x5B, 0x30, 0x68,
            0x1A, 0xA3, 0x77, 0x88, 0x3F, 0xC1, 0x1E, 0xB2, 0x67, 0xDA, 0x26, 0xA8, 0xCC, 0x32, 0x18, 0x90,
            0x0D, 0x3A, 0x2F, 0x69, 0xB1, 0xFB, 0x78, 0x3F, 0x34, 0x50, 0x16, 0xEC, 0x92, 0xC8, 0x93, 0x7B,
            0x71, 0x54, 0x5F, 0x96, 0xF5, 0x13, 0x46, 0x31, 0x7A, 0xD8, 0x82, 0xC4, 0x9A, 0xE1, 0xD5, 0xDA,
            0x22, 0xDB, 0x6C, 0x27, 0x85, 0xFE, 0x0C, 0x03, 0x3E, 0x0D, 0xD9, 0xD9, 0x91, 0xB9, 0xC3, 0xA1,
            0x53, 0x20, 0xC3, 0xBB, 0x11, 0xBE, 0xA4, 0x62, 0xED, 0xE3, 0xD3, 0x7A, 0x22, 0x51, 0x7A, 0x49,
            0x6F, 0xB6, 0xF9, 0x31, 0xEB, 0x42, 0xBA, 0xA4, 0xC3, 0xAB, 0xF7, 0x90, 0x4B, 0x9E, 0x00, 0x3C,
            0xA4, 0x84, 0x4E, 0xEE, 0x71, 0xDC, 0x5D, 0x8E, 0x67, 0x62, 0x8B, 0x43, 0x97, 0x4E, 0x2F, 0x9E,
            0x58, 0xAD, 0x18, 0x0C, 0xE2, 0xB7, 0x53, 0x71, 0xE9, 0xFD, 0x66, 0x1A, 0x35, 0x44, 0x15, 0xBA,
            0x61, 0x00, 0x0A, 0x76, 0x5D, 0xB4, 0xE9, 0xF0, 0xC4, 0x74, 0xEF, 0xB6, 0x17, 0xBF, 0x13, 0x0C,
            0x00, 0x00, 0x00, 0x00, 0x17, 0x06, 0x6E, 0x01, 0x09, 0x80, 0xC6, 0x00, 0x07, 0x0B, 0x01, 0x00,
            0x01, 0x21, 0x21, 0x01, 0x16, 0x0C, 0x81, 0xAE, 0x0A, 0x01, 0x76, 0x35, 0x77, 0x40, 0x00, 0x00,
        ];
        const REAL_DEFLATE_7Z: &[u8] = &[
            0x37, 0x7A, 0xBC, 0xAF, 0x27, 0x1C, 0x00, 0x03, 0x5D, 0x62, 0xD8, 0x96, 0x28, 0x01, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x22, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFE, 0x4C, 0x9C, 0xD9,
            0x73, 0x0A, 0x08, 0x36, 0x8C, 0x0F, 0x33, 0x34, 0x30, 0x88, 0x77, 0x74, 0x72, 0x76, 0x31, 0x34,
            0x32, 0x36, 0x21, 0x97, 0x76, 0x82, 0x98, 0x64, 0x68, 0x10, 0xCF, 0xAE, 0xE2, 0x18, 0x57, 0x3D,
            0x63, 0xEB, 0xA5, 0xF7, 0x3C, 0x9A, 0x6E, 0xC9, 0x0D, 0x73, 0x77, 0x5D, 0xFF, 0x22, 0xA8, 0xE7,
            0x9D, 0xD1, 0xBA, 0x68, 0xFF, 0x9D, 0x9F, 0x62, 0xC6, 0x01, 0xB9, 0x5D, 0xCB, 0x8F, 0x3C, 0xFC,
            0x27, 0x6D, 0x11, 0x5A, 0xD4, 0xBF, 0xE6, 0xE4, 0x33, 0x66, 0x05, 0xDB, 0xA8, 0xF2, 0x29, 0x1B,
            0xCF, 0xBD, 0xE6, 0x50, 0x75, 0x8A, 0xAF, 0x99, 0xB9, 0xED, 0xF2, 0x07, 0x5E, 0xAD, 0x88, 0xC8,
            0xA8, 0x78, 0x7C, 0x18, 0x00, 0x00, 0x00, 0x81, 0x33, 0x07, 0xAE, 0x0F, 0xD3, 0xD0, 0x68, 0x3D,
            0x40, 0xC0, 0x90, 0xCE, 0xE5, 0xCB, 0x32, 0x9F, 0x19, 0x50, 0xBF, 0x55, 0xAF, 0x91, 0xB2, 0x01,
            0x53, 0x52, 0x2B, 0x60, 0x86, 0x0F, 0xBB, 0x74, 0x03, 0x48, 0x55, 0xC2, 0x60, 0x86, 0x67, 0x26,
            0xB1, 0xC0, 0x3A, 0x98, 0x4E, 0x23, 0x45, 0x80, 0x53, 0x32, 0x1E, 0x4D, 0x78, 0xBC, 0xDB, 0xC6,
            0x35, 0x19, 0x05, 0xBC, 0x8B, 0xED, 0x86, 0xB6, 0xE2, 0x75, 0x26, 0x08, 0x75, 0xD2, 0x25, 0xA5,
            0xE4, 0xCB, 0x36, 0xE5, 0x2D, 0x93, 0xB1, 0x22, 0xE7, 0x6F, 0xA2, 0xEF, 0x72, 0x5D, 0x4A, 0x50,
            0x7F, 0x94, 0x4E, 0x3B, 0xC3, 0xF8, 0x7B, 0xE9, 0x19, 0xF8, 0x3B, 0x6D, 0xCD, 0x75, 0x4F, 0x1F,
            0x75, 0x38, 0xD4, 0x22, 0x6D, 0xF6, 0xAF, 0xCE, 0xE7, 0xDA, 0x5B, 0x51, 0x4B, 0x61, 0x6C, 0x85,
            0x62, 0xC8, 0xF1, 0x2E, 0x7C, 0xD4, 0xD5, 0x59, 0xF0, 0x25, 0x05, 0x5A, 0x36, 0x7D, 0xB7, 0xE7,
            0x36, 0x55, 0x3D, 0xC8, 0xB7, 0x8D, 0x6E, 0xD2, 0x77, 0xE4, 0xA8, 0x42, 0xB2, 0x6D, 0x99, 0xFE,
            0xC6, 0xA9, 0x42, 0x2D, 0xAF, 0x6F, 0xF1, 0xDC, 0x73, 0x1A, 0x42, 0x01, 0xCF, 0xC2, 0xAE, 0xD6,
            0x2C, 0x56, 0x3F, 0xC5, 0xB3, 0xFA, 0x55, 0xEB, 0x1D, 0xE8, 0x00, 0xB7, 0x12, 0x46, 0xAD, 0x5C,
            0x05, 0x4A, 0x73, 0xFF, 0xFE, 0x30, 0xC0, 0x00, 0x17, 0x06, 0x65, 0x01, 0x09, 0x80, 0xC3, 0x00,
            0x07, 0x0B, 0x01, 0x00, 0x01, 0x23, 0x03, 0x01, 0x01, 0x05, 0x5D, 0x00, 0x00, 0x80, 0x00, 0x0C,
            0x81, 0xAE, 0x0A, 0x01, 0x24, 0x25, 0xE4, 0x06, 0x00, 0x00,
        ];
        const LIBLZMA_BCJ_X86_LZMA2: &[u8] = &[
            0xE0, 0x00, 0x1F, 0x00, 0x1E, 0x5D, 0x00, 0x48, 0x63, 0x9C, 0x2E, 0x00, 0xC7, 0xE2, 0xDD, 0xB6,
            0xDD, 0xFB, 0xB7, 0x46, 0xF5, 0xE9, 0x52, 0xE6, 0x93, 0x08, 0x93, 0x17, 0x9D, 0xF8, 0x97, 0xE8,
            0x8F, 0x16, 0x4B, 0xBF, 0x00, 0x00,
        ];
        const LIBLZMA_ARM_LZMA2: &[u8] = &[
            0xE0, 0x00, 0x17, 0x00, 0x15, 0x5D, 0x00, 0x03, 0x00, 0x34, 0x4E, 0x9E, 0x5B, 0xA2, 0x21, 0x9D,
            0x31, 0x44, 0x9D, 0x7B, 0x64, 0x06, 0xAF, 0x1E, 0x70, 0x04, 0x00, 0x00, 0x00,
        ];
        const LIBLZMA_ARMT_LZMA2: &[u8] = &[
            0x01, 0x00, 0x15, 0x00, 0xF0, 0x06, 0xF8, 0x01, 0x20, 0x00, 0xF0, 0x0D, 0xF8, 0x70, 0x47, 0x00,
            0xF0, 0x02, 0xF8, 0x00, 0xF0, 0x1A, 0xF8, 0x70, 0x47, 0x00,
        ];
        const LIBLZMA_DELTA4_LZMA2: &[u8] = &[
            0xE0, 0x00, 0x3F, 0x00, 0x0B, 0x5D, 0x00, 0x00, 0x02, 0x0F, 0x57, 0x02, 0xA7, 0xE2, 0x57, 0xD2,
            0x00, 0x00, 0x00,
        ];

        let mut expected_v100 = b"BPS1_V100_".to_vec();
        for _ in 0..8 {
            expected_v100.extend_from_slice(b"ABCD1234");
        }
        let mut expected_v110 = b"BPS1_V110_".to_vec();
        for i in 0..64u32 {
            expected_v110.push(((i * 29 + 7) & 0xFF) as u8);
        }
        for _ in 0..8 {
            expected_v110.extend_from_slice(b"XYZ_");
        }

        let root = tmp_dir("real_codecs");
        for (label, blob) in [
            ("lzma1", REAL_LZMA1_7Z),
            ("lzma2", REAL_LZMA2_7Z),
            ("deflate", REAL_DEFLATE_7Z),
        ] {
            let p = root.join(format!("{label}.7z"));
            fs::write(&p, blob).unwrap();
            let mut arc = SevenZArchive::open(&p)
                .unwrap_or_else(|e| panic!("open real {label} 7z: {e}"));
            let out_dir = root.join(format!("out_{label}"));
            let count = arc
                .extract_to_dir(&out_dir, 1024 * 1024)
                .unwrap_or_else(|e| panic!("extract real {label} 7z: {e}"));
            assert_eq!(count, 3, "{label} extracted file count");
            assert_eq!(
                fs::read(out_dir.join("v100/3ds/code.bps")).unwrap(),
                expected_v100,
                "{label} v100 mismatch"
            );
            assert_eq!(
                fs::read(out_dir.join("v110/3ds/code.bps")).unwrap(),
                expected_v110,
                "{label} v110 mismatch"
            );
            assert_eq!(
                fs::read(out_dir.join("v110/3ds/empty.txt")).unwrap(),
                b"",
                "{label} empty.txt mismatch"
            );
        }

        // Verify real liblzma BCJ x86, ARM, ARMT, and Delta4 filter outputs.
        let expected_x86 = b"\x90\x90\xE8\x10\x00\x00\x00\x90\xE9\xF0\xFF\xFF\xFF\xE8\x00\x01\x00\x00\xC3\x90\xE8\xFC\xFF\xFF\xFF\x90\xE8\x00\x00\x00\x00\xC3";
        let mut x86 = decode_lzma2(&[0x00], LIBLZMA_BCJ_X86_LZMA2, expected_x86.len()).unwrap();
        decode_bcj_x86(&mut x86, 0);
        assert_eq!(x86.as_slice(), expected_x86);

        let expected_arm = b"\x04\x00\x00\xEB\x00\x00\xA0\xE1\xFE\xFF\xFF\xEB\x1E\xFF\x2F\xE1\x10\x00\x00\xEB\x00\x00\xA0\xE1";
        let mut arm = decode_lzma2(&[0x00], LIBLZMA_ARM_LZMA2, expected_arm.len()).unwrap();
        decode_arm_filter(&mut arm, 0);
        assert_eq!(arm.as_slice(), expected_arm);

        let expected_armt = b"\x00\xF0\x04\xF8\x01\x20\x00\xF0\x08\xF8\x70\x47\xFF\xF7\xFA\xFF\x00\xF0\x10\xF8\x70\x47";
        let mut armt = decode_lzma2(&[0x00], LIBLZMA_ARMT_LZMA2, expected_armt.len()).unwrap();
        decode_armt_filter(&mut armt, 0);
        assert_eq!(armt.as_slice(), expected_armt);

        let expected_delta: Vec<u8> = (0..64u32).map(|i| ((i * 7 + (i / 4) * 3) & 0xFF) as u8).collect();
        let mut delta = decode_lzma2(&[0x00], LIBLZMA_DELTA4_LZMA2, expected_delta.len()).unwrap();
        decode_delta_filter(&mut delta, 4);
        assert_eq!(delta, expected_delta);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn multi_coder_filter_chain_folder_and_encrypted_rejection() {
        // Build a synthetic 7z archive with a 2-coder folder: Delta(dist=4) <- LZMA2!
        let expected: Vec<u8> = (0..64u32)
            .map(|i| ((i * 7 + (i / 4) * 3) & 0xFF) as u8)
            .collect();
        const DELTA4_LZMA2_PACKED: &[u8] = &[
            0xE0, 0x00, 0x3F, 0x00, 0x0B, 0x5D, 0x00, 0x00, 0x02, 0x0F, 0x57, 0x02, 0xA7, 0xE2,
            0x57, 0xD2, 0x00, 0x00, 0x00,
        ];

        let mut hdr = Vec::new();
        hdr.push(PID_HEADER);
        hdr.push(PID_MAIN_STREAMS_INFO);
        // PackInfo
        hdr.push(PID_PACK_INFO);
        push_7z_u64(&mut hdr, 0);
        push_7z_u64(&mut hdr, 1);
        hdr.push(PID_SIZE);
        push_7z_u64(&mut hdr, DELTA4_LZMA2_PACKED.len() as u64);
        hdr.push(PID_END);
        // UnPackInfo: 1 folder with 2 coders:
        //   coder 0: Delta (props = [3] => delta 4), in=0, out=0
        //   coder 1: LZMA2 (props = [0]), in=1, out=1
        //   bind_pair: (in=0, out=1) -> LZMA2 output feeds Delta input; packed_in = 1; final_out = 0
        hdr.push(PID_UNPACK_INFO);
        hdr.push(PID_FOLDER);
        push_7z_u64(&mut hdr, 1);
        hdr.push(0); // external = 0
        push_7z_u64(&mut hdr, 2); // 2 coders
        // Coder 0: Delta (id_size=1, has_attrs=0x20)
        hdr.push(0x21);
        hdr.push(0x03); // CODEC_DELTA
        push_7z_u64(&mut hdr, 1);
        hdr.push(3); // delta = 3 + 1 = 4
        // Coder 1: LZMA2 (id_size=1, has_attrs=0x20)
        hdr.push(0x21);
        hdr.push(0x21); // CODEC_LZMA2
        push_7z_u64(&mut hdr, 1);
        hdr.push(0); // dict prop 0
        // BindPair (in=0, out=1)
        push_7z_u64(&mut hdr, 0);
        push_7z_u64(&mut hdr, 1);
        // CodersUnPackSize: out0 = 64, out1 = 64
        hdr.push(PID_CODERS_UNPACK_SIZE);
        push_7z_u64(&mut hdr, expected.len() as u64);
        push_7z_u64(&mut hdr, expected.len() as u64);
        // Folder CRC
        hdr.push(PID_CRC);
        hdr.push(1);
        hdr.extend_from_slice(&crc32_ieee(&expected).to_le_bytes());
        hdr.push(PID_END); // end UnPackInfo
        hdr.push(PID_END); // end MainStreamsInfo

        // FilesInfo: 1 file "delta.bin"
        hdr.push(PID_FILES_INFO);
        push_7z_u64(&mut hdr, 1);
        let mut name_buf = vec![0u8];
        for u in "delta.bin".encode_utf16() {
            name_buf.extend_from_slice(&u.to_le_bytes());
        }
        name_buf.extend_from_slice(&0u16.to_le_bytes());
        hdr.push(PID_NAME);
        push_7z_u64(&mut hdr, name_buf.len() as u64);
        hdr.extend_from_slice(&name_buf);
        hdr.push(PID_END);
        hdr.push(PID_END);

        let mut start_hdr = Vec::with_capacity(20);
        start_hdr.extend_from_slice(&(DELTA4_LZMA2_PACKED.len() as u64).to_le_bytes());
        start_hdr.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        start_hdr.extend_from_slice(&crc32_ieee(&hdr).to_le_bytes());
        let mut arc_bytes = Vec::new();
        arc_bytes.extend_from_slice(&SEVENZ_SIGNATURE);
        arc_bytes.extend_from_slice(&[0x00, 0x04]);
        arc_bytes.extend_from_slice(&crc32_ieee(&start_hdr).to_le_bytes());
        arc_bytes.extend_from_slice(&start_hdr);
        arc_bytes.extend_from_slice(DELTA4_LZMA2_PACKED);
        arc_bytes.extend_from_slice(&hdr);

        let root = tmp_dir("multicoder");
        let p = root.join("chain.7z");
        fs::write(&p, &arc_bytes).unwrap();
        let mut arc = SevenZArchive::open(&p).expect("open multi-coder 7z");
        assert_eq!(arc.entries().len(), 1);
        assert!(!arc.entries()[0].encrypted);
        assert_eq!(arc.read_entry(0, 1024).unwrap(), expected);

        // Now verify AES-256 encrypted folder is flagged as encrypted and rejected cleanly.
        let mut enc_hdr = Vec::new();
        enc_hdr.push(PID_HEADER);
        enc_hdr.push(PID_MAIN_STREAMS_INFO);
        enc_hdr.push(PID_PACK_INFO);
        push_7z_u64(&mut enc_hdr, 0);
        push_7z_u64(&mut enc_hdr, 1);
        enc_hdr.push(PID_SIZE);
        push_7z_u64(&mut enc_hdr, 16);
        enc_hdr.push(PID_END);
        enc_hdr.push(PID_UNPACK_INFO);
        enc_hdr.push(PID_FOLDER);
        push_7z_u64(&mut enc_hdr, 1);
        enc_hdr.push(0);
        push_7z_u64(&mut enc_hdr, 1);
        enc_hdr.push(0x04); // id_size=4, simple, no attrs
        enc_hdr.extend_from_slice(CODEC_AES256);
        enc_hdr.push(PID_CODERS_UNPACK_SIZE);
        push_7z_u64(&mut enc_hdr, 16);
        enc_hdr.push(PID_END);
        enc_hdr.push(PID_END);
        enc_hdr.push(PID_FILES_INFO);
        push_7z_u64(&mut enc_hdr, 1);
        enc_hdr.push(PID_NAME);
        push_7z_u64(&mut enc_hdr, name_buf.len() as u64);
        enc_hdr.extend_from_slice(&name_buf);
        enc_hdr.push(PID_END);
        enc_hdr.push(PID_END);

        let mut enc_start = Vec::with_capacity(20);
        enc_start.extend_from_slice(&16u64.to_le_bytes());
        enc_start.extend_from_slice(&(enc_hdr.len() as u64).to_le_bytes());
        enc_start.extend_from_slice(&crc32_ieee(&enc_hdr).to_le_bytes());
        let mut enc_bytes = Vec::new();
        enc_bytes.extend_from_slice(&SEVENZ_SIGNATURE);
        enc_bytes.extend_from_slice(&[0x00, 0x04]);
        enc_bytes.extend_from_slice(&crc32_ieee(&enc_start).to_le_bytes());
        enc_bytes.extend_from_slice(&enc_start);
        enc_bytes.extend_from_slice(&[0xAAu8; 16]);
        enc_bytes.extend_from_slice(&enc_hdr);

        let ep = root.join("enc.7z");
        fs::write(&ep, &enc_bytes).unwrap();
        let mut earc = SevenZArchive::open(&ep).expect("open encrypted-body 7z header");
        assert!(earc.entries()[0].encrypted);
        let err = earc.read_entry(0, 1024).unwrap_err();
        assert!(err.contains("encrypted"), "{err}");

        let _ = fs::remove_dir_all(&root);
    }
}
