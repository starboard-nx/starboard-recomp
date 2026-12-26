//! Build a native CTR process layout manifest from ExHeader, decompressed `.code`, and RomFS.
//!
//! Byte-for-byte JSON-compatible replacement for
//! `tools/sm3dl/native_a32_runtime/build_process_manifest.py` plus `--relative-paths`
//! for SD-card packaging in `kit/inside.sh`.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use starboard_arm32::sha256::sha256_hex;

const PAGE_SIZE: u64 = 0x1000;
const HEAP_VADDR_END: u64 = 0x1000_0000;
const TLS_AREA_VADDR: u64 = 0x1FF8_2000;
const TLS_PAGE_SIZE: u64 = 0x1000;
const CONFIG_MEMORY_VADDR: u64 = 0x1FF8_0000;
const SHARED_PAGE_VADDR: u64 = 0x1FF8_1000;
const DSP_RAM_VADDR: u64 = 0x1FF0_0000;
const DSP_RAM_SIZE: u64 = 0x0008_0000;
const LEGACY_LINEAR_HEAP_VADDR: u64 = 0x1400_0000;
const HEAP_VADDR: u64 = 0x0800_0000;
const HEAP_SIZE: u64 = 0x0800_0000;
const USER32_CPSR: u64 = 0x10;
const CTR_MAIN_FPSCR: u64 = 0x03C0_0010;
const NCCH_ROMFS_SUPERBLOCK_SIZE: u64 = 0x1000;

const CTR_MEMORY_REGION_SIZES: [(u64, u64, u64); 8] = [
    (0x0400_0000, 0x02C0_0000, 0x0140_0000),
    (0, 0, 0),
    (0x0600_0000, 0x00C0_0000, 0x0140_0000),
    (0x0500_0000, 0x01C0_0000, 0x0140_0000),
    (0x0480_0000, 0x0240_0000, 0x0140_0000),
    (0x0200_0000, 0x04C0_0000, 0x0140_0000),
    (0x07C0_0000, 0x0640_0000, 0x0200_0000),
    (0x0B20_0000, 0x02E0_0000, 0x0200_0000),
];

#[derive(Clone, Copy)]
struct Seg {
    address: u64,
    physical_pages: u64,
    code_size: u64,
}

fn u32_le(data: &[u8], off: usize) -> Result<u64, String> {
    if off + 4 > data.len() {
        return Err(format!("u32 at 0x{off:x} is outside ExHeader"));
    }
    Ok(u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]) as u64)
}

fn u64_le(data: &[u8], off: usize) -> Result<u64, String> {
    if off + 8 > data.len() {
        return Err(format!("u64 at 0x{off:x} is outside ExHeader"));
    }
    Ok(u64::from_le_bytes([
        data[off],
        data[off + 1],
        data[off + 2],
        data[off + 3],
        data[off + 4],
        data[off + 5],
        data[off + 6],
        data[off + 7],
    ]))
}

fn align_up(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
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

fn romfs_service_window(path: &Path, file_size: u64) -> Result<(u64, u64), String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut prefix = [0u8; 4];
    f.read_exact(&mut prefix)
        .map_err(|e| format!("read RomFS prefix {}: {e}", path.display()))?;
    if &prefix == b"IVFC" {
        if file_size <= NCCH_ROMFS_SUPERBLOCK_SIZE {
            return Err("raw NCCH RomFS is smaller than its IVFC superblock".into());
        }
        f.seek(SeekFrom::Start(NCCH_ROMFS_SUPERBLOCK_SIZE))
            .map_err(|e| format!("seek RomFS: {e}"))?;
        let mut l3 = [0u8; 4];
        f.read_exact(&mut l3).map_err(|e| format!("read RomFS L3: {e}"))?;
        if l3 != 0x28u32.to_le_bytes() {
            return Err("raw NCCH RomFS has no Level-3 header after its IVFC superblock".into());
        }
        return Ok((NCCH_ROMFS_SUPERBLOCK_SIZE, file_size - NCCH_ROMFS_SUPERBLOCK_SIZE));
    }
    if prefix == 0x28u32.to_le_bytes() {
        return Ok((0, file_size));
    }
    Err("RomFS image is neither raw NCCH IVFC nor a Level-3 service view".into())
}

fn parse_segment(exheader: &[u8], off: usize, name: &str) -> Result<Seg, String> {
    let seg = Seg {
        address: u32_le(exheader, off)?,
        physical_pages: u32_le(exheader, off + 4)?,
        code_size: u32_le(exheader, off + 8)?,
    };
    if !seg.address.is_multiple_of(PAGE_SIZE) {
        return Err(format!("{name} address is not page aligned"));
    }
    if seg.physical_pages == 0 {
        return Err(format!("{name} has no physical pages"));
    }
    let mapped_size = seg.physical_pages * PAGE_SIZE;
    if seg.code_size > mapped_size {
        return Err(format!("{name} code size exceeds mapped pages"));
    }
    Ok(seg)
}

/// SMDH flags (u32 at 0x2028) bit 12: the title runs only on a New 3DS (Azahar's
/// `AppLoader_NCCH::IsN3DSExclusive` reads the same bit).
const SMDH_FLAG_NEW_3DS_EXCLUSIVE: u64 = 0x1000;

/// Whether the title's icon (`exefs/icon`, an SMDH) marks it as running only on a New 3DS.
/// Without an icon file the title counts as one for every 3DS.
fn new_3ds_exclusive(exefs_dir: Option<&Path>) -> bool {
    let Some(smdh) = exefs_dir.and_then(|dir| fs::read(dir.join("icon")).ok()) else {
        return false;
    };
    smdh.len() >= 0x202C
        && &smdh[0..4] == b"SMDH"
        && u32_le(&smdh, 0x2028).is_ok_and(|flags| flags & SMDH_FLAG_NEW_3DS_EXCLUSIVE != 0)
}

/// The process's memory layout from the exheader's Old 3DS system mode (bits 4-7 of byte
/// 0x20E, ARM11 flag0). A title for every 3DS gets it even when byte 0x20D holds a New 3DS
/// system mode: the runtime reports an Old 3DS (as Azahar does with its New 3DS setting off),
/// and such a title also has an Old 3DS mode (e.g. New 3DS mode 1 next to Old 3DS mode 0).
/// A title that runs only on a New 3DS gets its New 3DS mode: 1 (124 MB, memory mode 6),
/// since a New 3DS-exclusive title can have Old 3DS mode 0 (64 MB) while planning its heap
/// for 124 MB (with 64 MB its first heap allocation would ask for a negative size).
fn ctr_memory_layout(exheader: &[u8], new_3ds_only: bool) -> Result<(u64, u64, u64, u64), String> {
    if new_3ds_only {
        match exheader[0x20D] & 0xF {
            0 => {}
            1 => {
                let (app, sys, base) = CTR_MEMORY_REGION_SIZES[6];
                return Ok((6, app, sys, base));
            }
            // 178 MB does not fit below the I/O area from the linear heap base 0x14000000.
            other => {
                return Err(format!(
                    "unsupported New 3DS memory mode {other} (a developer mode)"
                ))
            }
        }
    }
    let memory_mode = (exheader[0x20E] >> 4) as usize;
    if memory_mode >= CTR_MEMORY_REGION_SIZES.len() {
        return Err(format!("unsupported CTR memory mode {memory_mode}"));
    }
    let (app, sys, base) = CTR_MEMORY_REGION_SIZES[memory_mode];
    if app == 0 {
        return Err(format!("unused CTR memory mode {memory_mode}"));
    }
    Ok((memory_mode as u64, app, sys, base))
}

fn resolve_abs(p: &Path) -> Result<String, String> {
    fs::canonicalize(p)
        .map(|abs| abs.to_string_lossy().into_owned())
        .map_err(|e| format!("canonicalize {}: {e}", p.display()))
}

pub struct ProcessManifestResult {
    pub json: String,
    pub entrypoint: u64,
    pub code_sha256: String,
    pub segment_count: usize,
}

/// Build the exact `sm3dl_native_process_manifest_v1` JSON (2-space indented, keys sorted,
/// matching `json.dumps(manifest, indent=2, sort_keys=True) + "\n"` in `build_process_manifest.py`).
/// If `relative_paths` is true, writes `"code.bin"`, `"exheader.bin"`, `"romfs.bin"`, `"exefs"`
/// in `source` (matching `kit/inside.sh` SD-card staging).
pub fn build_process_manifest(
    exheader_path: &Path,
    code_path: &Path,
    romfs_path: &Path,
    exefs_dir: Option<&Path>,
    relative_paths: bool,
) -> Result<ProcessManifestResult, String> {
    if relative_paths {
        build_process_manifest_with_source_paths(
            exheader_path,
            code_path,
            romfs_path,
            exefs_dir,
            Some((
                "exheader.bin",
                "code.bin",
                "romfs.bin",
                exefs_dir.map(|_| "exefs"),
            )),
        )
    } else {
        build_process_manifest_with_source_paths(exheader_path, code_path, romfs_path, exefs_dir, None)
    }
}

/// Build the exact `sm3dl_native_process_manifest_v1` JSON while optionally overriding
/// the recorded `source` paths `(exheader_path, code_bin_path, romfs_image_path, exefs_directory)`.
///
/// Used by side-by-side code patch slots (`game/patches/code_patch/`) so the manifest
/// references local `"code.bin"` and `"exheader.bin"` alongside shared `"../../romfs.bin"`
/// and `"../../exefs"`.
pub fn build_process_manifest_with_source_paths(
    exheader_path: &Path,
    code_path: &Path,
    romfs_path: &Path,
    exefs_dir: Option<&Path>,
    source_paths: Option<(&str, &str, &str, Option<&str>)>,
) -> Result<ProcessManifestResult, String> {
    let exheader =
        fs::read(exheader_path).map_err(|e| format!("read {}: {e}", exheader_path.display()))?;
    let code = fs::read(code_path).map_err(|e| format!("read {}: {e}", code_path.display()))?;
    if exheader.len() < 0x400 {
        return Err("ExHeader is truncated".into());
    }
    if !romfs_path.is_file() {
        return Err(format!("RomFS image does not exist: {}", romfs_path.display()));
    }
    let romfs_size = fs::metadata(romfs_path)
        .map_err(|e| format!("stat {}: {e}", romfs_path.display()))?
        .len();
    if romfs_size == 0 {
        return Err("RomFS image is empty".into());
    }
    let (romfs_service_offset, romfs_service_size) = romfs_service_window(romfs_path, romfs_size)?;

    let text = parse_segment(&exheader, 0x10, "text")?;
    let ro = parse_segment(&exheader, 0x20, "ro")?;
    let data = parse_segment(&exheader, 0x30, "data")?;

    let text_pages = text.physical_pages * PAGE_SIZE;
    let ro_pages = ro.physical_pages * PAGE_SIZE;
    let data_pages = data.physical_pages * PAGE_SIZE;
    let initialized_size = text_pages + ro_pages + data_pages;
    if code.len() as u64 != initialized_size {
        return Err(format!(
            "decompressed code size 0x{:x} does not match ExHeader page total 0x{initialized_size:x}",
            code.len()
        ));
    }
    if text.address + text_pages > ro.address {
        return Err("text and ro virtual ranges overlap".into());
    }
    if ro.address + ro_pages > data.address {
        return Err("ro and data virtual ranges overlap".into());
    }

    let stack_size = u32_le(&exheader, 0x1C)?;
    let bss_size = u32_le(&exheader, 0x3C)?;
    if stack_size == 0 || stack_size % PAGE_SIZE != 0 {
        return Err("main stack size is zero or not page aligned".into());
    }
    let bss_pages = align_up(bss_size, PAGE_SIZE);
    let data_mapped_size = data_pages + bss_pages;
    if data.address + data_mapped_size >= HEAP_VADDR_END - stack_size {
        return Err("process image collides with the main stack".into());
    }

    let raw_name = &exheader[0..8];
    let nul_pos = raw_name.iter().position(|&b| b == 0).unwrap_or(8);
    let process_name = std::str::from_utf8(&raw_name[..nul_pos])
        .map_err(|_| "process name in ExHeader is not ASCII")?;
    if !process_name.is_ascii() {
        return Err("process name in ExHeader is not ASCII".into());
    }
    let title_id = u64_le(&exheader, 0x200)?;
    let (memory_mode, app_memory, system_memory, base_memory) =
        ctr_memory_layout(&exheader, new_3ds_exclusive(exefs_dir))?;
    let initial_commit = text_pages + ro_pages + data_mapped_size + stack_size;
    let priority = exheader[0x20F] as u64;

    let exheader_sha = sha256_hex(&exheader);
    let code_sha = sha256_hex(&code);

    let (exheader_str, code_str, romfs_str, exefs_str) =
        if let Some((exh_s, code_s, romfs_s, exefs_s)) = source_paths {
            let exefs_opt = match (exefs_dir, exefs_s) {
                (Some(d), Some(label)) => {
                    if !d.is_dir() {
                        return Err(format!("ExeFS directory does not exist: {}", d.display()));
                    }
                    Some(label.to_string())
                }
                _ => None,
            };
            (
                exh_s.to_string(),
                code_s.to_string(),
                romfs_s.to_string(),
                exefs_opt,
            )
        } else {
            let exefs_opt = match exefs_dir {
                Some(d) => {
                    if !d.is_dir() {
                        return Err(format!("ExeFS directory does not exist: {}", d.display()));
                    }
                    Some(resolve_abs(d)?)
                }
                None => None,
            };
            (
                resolve_abs(exheader_path)?,
                resolve_abs(code_path)?,
                resolve_abs(romfs_path)?,
                exefs_opt,
            )
        };

    let config_values: [(u64, u64, u64); 15] = [
        (0x01, 1, 0x3A),
        (0x03, 1, 0x02),
        (0x08, 8, 0x0004_0130_0000_8002),
        (0x10, 4, 0x02),
        (0x14, 1, 0x01),
        (0x16, 1, 0x01),
        (0x18, 4, 0x0000_F450),
        (0x30, 4, memory_mode),
        (0x40, 4, app_memory),
        (0x44, 4, system_memory),
        (0x48, 4, base_memory),
        (0x62, 1, 0x3A),
        (0x63, 1, 0x02),
        (0x64, 4, 0x02),
        (0x68, 4, 0x0000_F450),
    ];
    let shared_values: [(u64, u64, u64); 5] = [
        (0x04, 1, 0x01),
        (0x66, 1, 0x03),
        (0x67, 1, 0x02),
        (0x85, 1, 0x17),
        (0x86, 1, 0x01),
    ];

    let fmt_init_vals = |vals: &[(u64, u64, u64)]| -> String {
        if vals.is_empty() {
            return "[]".to_string();
        }
        let mut s = String::from("[\n");
        for (i, &(off, sz, val)) in vals.iter().enumerate() {
            let comma = if i + 1 < vals.len() { "," } else { "" };
            let _ = write!(
                s,
                "          {{\n\
                 \x20           \"offset\": {off},\n\
                 \x20           \"size\": {sz},\n\
                 \x20           \"value\": {val}\n\
                 \x20         }}{comma}\n"
            );
        }
        s.push_str("        ]");
        s
    };

    let cfg_json = fmt_init_vals(&config_values);
    let shr_json = fmt_init_vals(&shared_values);

    let exefs_line = match exefs_str {
        Some(ref s) => format!("    \"exefs_directory\": {},\n", json_escape(s)),
        None => String::new(),
    };

    // Keys sorted alphabetically at every object level to match `json.dumps(..., indent=2, sort_keys=True)`.
    let json = format!(
        "{{\n\
         \x20 \"format\": \"sm3dl_native_process_manifest_v1\",\n\
         \x20 \"primary_thread\": {{\n\
         \x20   \"argument0\": 0,\n\
         \x20   \"initial_cpsr\": {USER32_CPSR},\n\
         \x20   \"initial_fpscr\": {CTR_MAIN_FPSCR},\n\
         \x20   \"priority\": {priority},\n\
         \x20   \"stack_base_address\": {},\n\
         \x20   \"stack_size\": {stack_size},\n\
         \x20   \"thread_pointer\": {TLS_AREA_VADDR},\n\
         \x20   \"tls_base_address\": {TLS_AREA_VADDR},\n\
         \x20   \"tls_size\": {TLS_PAGE_SIZE}\n\
         \x20 }},\n\
         \x20 \"process\": {{\n\
         \x20   \"bss_declared_size\": {bss_size},\n\
         \x20   \"bss_mapped_size\": {bss_pages},\n\
         \x20   \"entrypoint\": {},\n\
         \x20   \"heap\": {{\n\
         \x20     \"base_address\": {HEAP_VADDR},\n\
         \x20     \"size\": {HEAP_SIZE}\n\
         \x20   }},\n\
         \x20   \"linear_heap\": {{\n\
         \x20     \"base_address\": {LEGACY_LINEAR_HEAP_VADDR},\n\
         \x20     \"size\": {app_memory}\n\
         \x20   }},\n\
         \x20   \"name\": {},\n\
         \x20   \"page_size\": {PAGE_SIZE},\n\
         \x20   \"resource_limit\": {{\n\
         \x20     \"initial_values\": [\n\
         \x20       0,\n\
         \x20       {initial_commit},\n\
         \x20       1,\n\
         \x20       0,\n\
         \x20       0,\n\
         \x20       0,\n\
         \x20       0,\n\
         \x20       0,\n\
         \x20       0,\n\
         \x20       0\n\
         \x20     ],\n\
         \x20     \"limit_values\": [\n\
         \x20       24,\n\
         \x20       {app_memory},\n\
         \x20       32,\n\
         \x20       32,\n\
         \x20       32,\n\
         \x20       8,\n\
         \x20       8,\n\
         \x20       16,\n\
         \x20       2,\n\
         \x20       0\n\
         \x20     ]\n\
         \x20   }},\n\
         \x20   \"segments\": [\n\
         \x20     {{\n\
         \x20       \"address\": {},\n\
         \x20       \"declared_code_size\": {},\n\
         \x20       \"executable\": true,\n\
         \x20       \"file_offset\": 0,\n\
         \x20       \"file_size\": {text_pages},\n\
         \x20       \"mapped_size\": {text_pages},\n\
         \x20       \"name\": \"text\",\n\
         \x20       \"writable\": false\n\
         \x20     }},\n\
         \x20     {{\n\
         \x20       \"address\": {},\n\
         \x20       \"declared_code_size\": {},\n\
         \x20       \"executable\": false,\n\
         \x20       \"file_offset\": {text_pages},\n\
         \x20       \"file_size\": {ro_pages},\n\
         \x20       \"mapped_size\": {ro_pages},\n\
         \x20       \"name\": \"rodata\",\n\
         \x20       \"writable\": false\n\
         \x20     }},\n\
         \x20     {{\n\
         \x20       \"address\": {},\n\
         \x20       \"declared_code_size\": {},\n\
         \x20       \"executable\": false,\n\
         \x20       \"file_offset\": {},\n\
         \x20       \"file_size\": {data_pages},\n\
         \x20       \"mapped_size\": {data_mapped_size},\n\
         \x20       \"name\": \"data_bss\",\n\
         \x20       \"writable\": true\n\
         \x20     }}\n\
         \x20   ],\n\
         \x20   \"system_regions\": [\n\
         \x20     {{\n\
         \x20       \"address\": 520093696,\n\
         \x20       \"executable\": false,\n\
         \x20       \"initial_values\": [],\n\
         \x20       \"mapped_size\": 6291456,\n\
         \x20       \"name\": \"ctr_vram\",\n\
         \x20       \"writable\": true\n\
         \x20     }},\n\
         \x20     {{\n\
         \x20       \"address\": {DSP_RAM_VADDR},\n\
         \x20       \"executable\": false,\n\
         \x20       \"initial_values\": [],\n\
         \x20       \"mapped_size\": {DSP_RAM_SIZE},\n\
         \x20       \"name\": \"ctr_dsp_ram\",\n\
         \x20       \"writable\": true\n\
         \x20     }},\n\
         \x20     {{\n\
         \x20       \"address\": {CONFIG_MEMORY_VADDR},\n\
         \x20       \"executable\": false,\n\
         \x20       \"initial_values\": {cfg_json},\n\
         \x20       \"mapped_size\": {PAGE_SIZE},\n\
         \x20       \"name\": \"ctr_config_memory\",\n\
         \x20       \"writable\": false\n\
         \x20     }},\n\
         \x20     {{\n\
         \x20       \"address\": {SHARED_PAGE_VADDR},\n\
         \x20       \"executable\": false,\n\
         \x20       \"initial_values\": {shr_json},\n\
         \x20       \"mapped_size\": {PAGE_SIZE},\n\
         \x20       \"name\": \"ctr_shared_page\",\n\
         \x20       \"writable\": false\n\
         \x20     }}\n\
         \x20   ],\n\
         \x20   \"title_id\": {title_id}\n\
         \x20 }},\n\
         \x20 \"source\": {{\n\
         \x20   \"code_bin_path\": {},\n\
         \x20   \"code_bin_sha256\": \"{code_sha}\",\n\
         \x20   \"code_bin_size\": {},\n\
         {exefs_line}\
         \x20   \"exheader_path\": {},\n\
         \x20   \"exheader_sha256\": \"{exheader_sha}\",\n\
         \x20   \"layout_authority\": \"CTR ExHeader; page/BSS/stack/TLS semantics verified against Azahar NCCH loader\",\n\
         \x20   \"romfs_image_file_size\": {romfs_size},\n\
         \x20   \"romfs_image_path\": {},\n\
         \x20   \"romfs_service_offset\": {romfs_service_offset},\n\
         \x20   \"romfs_service_size\": {romfs_service_size}\n\
         \x20 }}\n\
         }}\n",
        HEAP_VADDR_END - stack_size,
        text.address,
        json_escape(process_name),
        text.address,
        text.code_size,
        ro.address,
        ro.code_size,
        data.address,
        data.code_size,
        text_pages + ro_pages,
        json_escape(&code_str),
        code.len(),
        json_escape(&exheader_str),
        json_escape(&romfs_str),
    );

    Ok(ProcessManifestResult {
        json,
        entrypoint: text.address,
        code_sha256: code_sha,
        segment_count: 3,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exheader_with_modes(flag2: u8, flag0: u8) -> Vec<u8> {
        let mut exheader = vec![0u8; 0x400];
        exheader[0x20D] = flag2;
        exheader[0x20E] = flag0;
        exheader
    }

    fn ctr_memory_layout_o3ds(exheader: &[u8]) -> Result<(u64, u64, u64, u64), String> {
        ctr_memory_layout(exheader, false)
    }

    #[test]
    fn a_title_only_for_the_new_3ds_gets_its_new_3ds_memory_mode() {
        let new_prod = Ok((6, 0x07C0_0000, 0x0640_0000, 0x0200_0000));
        // New 3DS-exclusive title: New 3DS mode 1, Old 3DS mode 0, SMDH flag 0x1000.
        assert_eq!(ctr_memory_layout(&exheader_with_modes(1, 0x04), true), new_prod);
        // New 3DS mode 0 (legacy): the Old 3DS mode.
        let dev1 = Ok((2, 0x0600_0000, 0x00C0_0000, 0x0140_0000));
        assert_eq!(ctr_memory_layout(&exheader_with_modes(0, 0x24), true), dev1);
        assert_eq!(
            ctr_memory_layout(&exheader_with_modes(2, 0x04), true),
            Err("unsupported New 3DS memory mode 2 (a developer mode)".to_string())
        );

        // The flag comes from the SMDH icon in the ExeFS directory.
        let dir = std::env::temp_dir().join(format!("sb-n3ds-flag-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        assert!(!new_3ds_exclusive(None));
        assert!(!new_3ds_exclusive(Some(&dir)), "no icon file");
        let mut smdh = vec![0u8; 0x36C0];
        smdh[0..4].copy_from_slice(b"SMDH");
        // Dual-mode / Old 3DS titles: SMDH flags without bit 12.
        smdh[0x2028..0x202C].copy_from_slice(&0x05C5u32.to_le_bytes());
        fs::write(dir.join("icon"), &smdh).unwrap();
        assert!(!new_3ds_exclusive(Some(&dir)));
        smdh[0x2028..0x202C].copy_from_slice(&0x11C5u32.to_le_bytes());
        fs::write(dir.join("icon"), &smdh).unwrap();
        assert!(new_3ds_exclusive(Some(&dir)));
        smdh[0..4].copy_from_slice(b"XXXX");
        fs::write(dir.join("icon"), &smdh).unwrap();
        assert!(!new_3ds_exclusive(Some(&dir)), "not an SMDH");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn memory_layout_uses_the_old_3ds_system_mode() {
        let prod = Ok((0, 0x0400_0000, 0x02C0_0000, 0x0140_0000));
        let dev1 = Ok((2, 0x0600_0000, 0x00C0_0000, 0x0140_0000));
        let dev4 = Ok((5, 0x0200_0000, 0x04C0_0000, 0x0140_0000));
        // Standard Old 3DS title (e.g. SM3DL): both modes 0, affinity mask 1.
        assert_eq!(ctr_memory_layout_o3ds(&exheader_with_modes(0, 0x04)), prod);
        // New 3DS-enhanced title: New 3DS mode 1 (124 MB) next to Old 3DS mode 0.
        assert_eq!(ctr_memory_layout_o3ds(&exheader_with_modes(1, 0x04)), prod);
        // The low bits of flag0 (ideal processor, affinity mask) are not part of the mode.
        assert_eq!(ctr_memory_layout_o3ds(&exheader_with_modes(0, 0x2F)), dev1);
        assert_eq!(ctr_memory_layout_o3ds(&exheader_with_modes(2, 0x50)), dev4);
        let unused = ctr_memory_layout_o3ds(&exheader_with_modes(0, 0x10));
        assert_eq!(unused, Err("unused CTR memory mode 1".to_string()));
        let mode8 = ctr_memory_layout_o3ds(&exheader_with_modes(0, 0x80));
        assert_eq!(mode8, Err("unsupported CTR memory mode 8".to_string()));
    }
}
