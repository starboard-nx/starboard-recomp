//! 3DS ExHeader segment parser, `.rodata`/`.data` & PC-relative code-pointer
//! scanners, basic-block builder, complementary-branch normalisation, and
//! function-closure recovery (matching `discover_functions.py` & `whole_aot_program.py`).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use starboard_arm32::{
    complementary_cond, cond_str_opt, sha256_hex, DecodedArm, InsnKind, SemanticCat, Sha256,
    COND_NAMES,
};

use crate::flow::{
    add_pc_branch_tables_indexed, address_aware_flow_with_precomp_opts,
    base_relative_switch_tables_indexed, build_literal_sources, constant_pc_targets_indexed,
    CodeImage, EmbeddedPrecomp,
};

pub const PAGE_SIZE: u32 = 0x1000;

#[derive(Debug, Clone, Copy)]
pub struct SegmentInfo {
    pub address: u32,
    pub offset: usize,
    pub size: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct CodeSegments {
    pub text: SegmentInfo,
    pub ro: SegmentInfo,
    pub data: SegmentInfo,
}

pub fn parse_exheader_segments(exheader: &[u8]) -> Result<CodeSegments, String> {
    if exheader.len() < 0x40 {
        return Err(format!("exheader too small ({} bytes)", exheader.len()));
    }
    let mut offset = 0usize;
    let mut parse_seg = |at: usize| -> SegmentInfo {
        let address = u32::from_le_bytes(exheader[at..at + 4].try_into().unwrap());
        let pages = u32::from_le_bytes(exheader[at + 4..at + 8].try_into().unwrap());
        let size = u32::from_le_bytes(exheader[at + 8..at + 12].try_into().unwrap()) as usize;
        let seg = SegmentInfo {
            address,
            offset,
            size,
        };
        offset += (pages as usize) * (PAGE_SIZE as usize);
        seg
    };
    let text = parse_seg(0x10);
    let ro = parse_seg(0x20);
    let data = parse_seg(0x30);
    Ok(CodeSegments { text, ro, data })
}

pub fn data_code_pointers(code: &[u8], segs: &CodeSegments) -> BTreeSet<u32> {
    let text_start = segs.text.address;
    let text_end = text_start.wrapping_add(segs.text.size as u32);
    let mut ptrs = BTreeSet::new();
    for seg in [segs.ro, segs.data] {
        let limit = (seg.offset + seg.size).min(code.len());
        if limit < seg.offset + 4 {
            continue;
        }
        let aligned_end = seg.offset + ((limit - seg.offset) & !3);
        for chunk in code[seg.offset..aligned_end].chunks_exact(4) {
            let val = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if val >= text_start && val < text_end && (val & 3) == 0 {
                ptrs.insert(val);
            }
        }
    }
    ptrs
}

/// Runs of at least 8 consecutive words in `.rodata`/`.data` that each hold an offset
/// relative to their own address, pointing at either an ARM instruction or a Thumb entry
/// in `.text`. RVCT puts the C++ static initializer table there (`__cpp_initialize__aeabi_`
/// adds each word to its own address and calls the result), and some titles interleave ARM
/// and Thumb initializers within the same table (e.g. Metroid: Samus Returns).
fn data_relative_table_entries(
    code: &[u8],
    segs: &CodeSegments,
    img: &CodeImage,
) -> (BTreeSet<u32>, BTreeSet<u32>) {
    let text_start = segs.text.address;
    let text_end = text_start.wrapping_add(segs.text.size as u32);
    let mut arm_out = BTreeSet::new();
    let mut thumb_out = BTreeSet::new();
    for seg in [segs.ro, segs.data] {
        let limit = (seg.offset + seg.size).min(code.len());
        if limit < seg.offset + 4 {
            continue;
        }
        let words = (limit - seg.offset) / 4;
        // (true, target): a Thumb entry; (false, target): an ARM entry; None: neither.
        let entry_of = |i: usize| -> Option<(bool, u32)> {
            let o = seg.offset + i * 4;
            let w = u32::from_le_bytes([code[o], code[o + 1], code[o + 2], code[o + 3]]);
            let target = seg.address.wrapping_add((i * 4) as u32).wrapping_add(w);
            if target & 1 != 0 {
                let thumb = target & !1;
                if thumb < text_start || thumb >= text_end {
                    return None;
                }
                let hw = text_halfword(code, segs, thumb)?;
                // Reject obvious non-code halfwords (0x0000, 0xFFFF, UDF 0xDE**, BKPT 0xBE**)
                // while keeping both PUSH {..., lr} and leaf LDR/BX Thumb initializers.
                if hw == 0x0000 || hw == 0xFFFF || (hw & 0xFF00) == 0xDE00 || (hw & 0xFF00) == 0xBE00 {
                    return None;
                }
                return Some((true, thumb));
            }
            if target & 3 != 0 || target < text_start || target >= text_end {
                return None;
            }
            let slot = img.pc_to_slot(target)?;
            let d = img.decoded[slot];
            ((d.raw >> 28) == 0xE && !matches!(d.kind, InsnKind::Unknown))
                .then_some((false, target))
        };
        let mut i = 0;
        while i < words {
            if entry_of(i).is_none() {
                i += 1;
                continue;
            }
            let lo = i;
            while i < words && entry_of(i).is_some() {
                i += 1;
            }
            if i - lo >= 8 {
                for (is_thumb, target) in (lo..i).filter_map(entry_of) {
                    if is_thumb {
                        thumb_out.insert(target);
                    } else {
                        arm_out.insert(target);
                    }
                }
            }
        }
    }
    (arm_out, thumb_out)
}

/// ARM entries in `.rodata`/`.data` self-relative initializer tables (runs of at least 8
/// valid ARM or Thumb relative entries).
pub fn data_relative_code_pointers(
    code: &[u8],
    segs: &CodeSegments,
    img: &CodeImage,
) -> BTreeSet<u32> {
    data_relative_table_entries(code, segs, img).0
}

/// Thumb entries in `.rodata`/`.data` self-relative initializer tables (runs of at least 8
/// valid ARM or Thumb relative entries).
pub fn data_relative_thumb_pointers(
    code: &[u8],
    segs: &CodeSegments,
    img: &CodeImage,
) -> BTreeSet<u32> {
    data_relative_table_entries(code, segs, img).1
}

/// Signs that an executable mixes in Thumb code, which the ARM32 -> AArch64
/// translator does not decode (its Thumb targets are never translated and a
/// call into one stops the program at run time):
/// - ARM `BLX <imm>` calls in discovered blocks (they always enter Thumb state);
/// - words in `.rodata`/`.data` holding an odd address in `.text` whose first
///   halfword is a Thumb `PUSH {..., lr}` (16-bit `0xB5xx` or 32-bit `PUSH.W`).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ThumbInterworkingReport {
    /// (call site, Thumb target with bit 0 set), in address order.
    pub blx_immediate_sites: Vec<(u32, u32)>,
    /// Thumb functions (even addresses) that data words point at.
    pub thumb_function_pointers: BTreeSet<u32>,
}

impl ThumbInterworkingReport {
    pub fn is_empty(&self) -> bool {
        self.blx_immediate_sites.is_empty() && self.thumb_function_pointers.is_empty()
    }
}

fn text_halfword(code: &[u8], segs: &CodeSegments, address: u32) -> Option<u16> {
    let rel = address.checked_sub(segs.text.address)? as usize;
    if rel + 2 > segs.text.size {
        return None;
    }
    let at = segs.text.offset.checked_add(rel)?;
    let bytes = code.get(at..at + 2)?;
    Some(u16::from_le_bytes([bytes[0], bytes[1]]))
}

/// Whether the Thumb code at `target` starts with a `PUSH` that saves LR (16-bit, or
/// the 32-bit `PUSH.W` encoding): how a Thumb function a pointer names begins.
fn thumb_push_lr_at(code: &[u8], segs: &CodeSegments, target: u32) -> bool {
    let Some(first) = text_halfword(code, segs, target) else {
        return false;
    };
    (first & 0xFF00) == 0xB500
        || (first == 0xE92D
            && text_halfword(code, segs, target.wrapping_add(2))
                .map_or(false, |h| (h & 0x4000) != 0))
}

/// The report for `code`, looking for `BLX <imm>` only inside `blocks`
/// (start PC and instruction count of each discovered block).
pub fn thumb_interworking_report(
    code: &[u8],
    segs: &CodeSegments,
    blocks: impl IntoIterator<Item = (u32, usize)>,
) -> ThumbInterworkingReport {
    let mut report = ThumbInterworkingReport::default();
    let text_start = segs.text.address;
    let text_end = text_start.wrapping_add(segs.text.size as u32);
    for (pc, count) in blocks {
        for i in 0..count {
            let site = pc.wrapping_add((i as u32) * 4);
            let (Some(lo), Some(hi)) = (
                text_halfword(code, segs, site),
                text_halfword(code, segs, site.wrapping_add(2)),
            ) else {
                break;
            };
            let raw = u32::from(lo) | (u32::from(hi) << 16);
            if (raw & 0xFE00_0000) == 0xFA00_0000 {
                let imm24 = (raw & 0x00FF_FFFF) as i32;
                let offset = ((imm24 << 8) >> 6) as u32 | ((raw >> 23) & 2);
                report
                    .blx_immediate_sites
                    .push((site, site.wrapping_add(8).wrapping_add(offset) | 1));
            }
        }
    }
    report.blx_immediate_sites.sort_unstable();
    report.blx_immediate_sites.dedup();
    for seg in [segs.ro, segs.data] {
        let limit = (seg.offset + seg.size).min(code.len());
        if limit < seg.offset + 4 {
            continue;
        }
        let aligned_end = seg.offset + ((limit - seg.offset) & !3);
        for chunk in code[seg.offset..aligned_end].chunks_exact(4) {
            let val = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if (val & 1) == 0 || val < text_start || val >= text_end {
                continue;
            }
            let target = val & !1;
            if thumb_push_lr_at(code, segs, target) {
                report.thumb_function_pointers.insert(target);
            }
        }
    }
    report
}

/// ARM functions that Thumb code calls with a `BL`/`BLX` pair whose second half
/// switches to ARM state. ARM-only discovery never reaches them (some mixed ARM/Thumb
/// titles have them, including thread entries). The walk starts at the report's Thumb entries
/// and follows Thumb branches and Thumb `BL` calls (ARMv6K Thumb: 16-bit instructions
/// and the BL/BLX pair); it stops at `BX`, `POP {pc}`, a write to the PC, `UDF`, `BKPT`
/// and anything outside `.text`. A Thumb `LDR Rd, [PC, #imm]` that loads an odd pointer
/// to a Thumb `PUSH {..., lr}` starts a walk there too (some titles reach Thumb functions
/// only through such literals). Only word-aligned targets inside `.text` are
/// returned.
///
/// With `arm_code` (true for an address inside ARM code already reached), the walk also
/// starts at the Thumb function that follows a walked one: a Thumb `PUSH {..., lr}` within
/// 32 bytes after a walked `POP {pc}` or `BX`, with nothing walked between (a literal pool
/// or padding may be). RVCT puts the Thumb library functions next to each other, and some
/// are reached only through pointers computed at run time (calling an ARM stub only from
/// such a Thumb helper).
pub fn thumb_called_arm_functions(
    code: &[u8],
    segs: &CodeSegments,
    report: &ThumbInterworkingReport,
    arm_code: Option<&dyn Fn(u32) -> bool>,
) -> BTreeSet<u32> {
    let text_start = segs.text.address;
    let text_end = text_start.wrapping_add(segs.text.size as u32);
    let sext = |value: u32, bits: u32| ((value << (32 - bits)) as i32 >> (32 - bits)) as u32;
    let mut seen = BTreeSet::new();
    let mut out = BTreeSet::new();
    let mut work: Vec<u32> = report
        .blx_immediate_sites
        .iter()
        .map(|&(_, target)| target & !1)
        .chain(report.thumb_function_pointers.iter().copied())
        .collect();
    let mut function_ends: Vec<u32> = Vec::new();
    loop {
        while let Some(start) = work.pop() {
            let mut pc = start;
            while seen.insert(pc) {
                let Some(hw) = text_halfword(code, segs, pc) else {
                    break;
                };
                let hw = u32::from(hw);
                if (hw & 0xF800) == 0xF000 {
                    // BL/BLX pair: LR = PC + (imm11 << 12), then + (imm11 << 1).
                    let Some(next) = text_halfword(code, segs, pc.wrapping_add(2)) else {
                        break;
                    };
                    let next = u32::from(next);
                    let offset = sext(((hw & 0x7FF) << 12) | ((next & 0x7FF) << 1), 23);
                    let target = pc.wrapping_add(4).wrapping_add(offset);
                    if (next & 0xF800) == 0xF800 {
                        work.push(target);
                    } else if (next & 0xF801) == 0xE800 {
                        let arm = target & !3;
                        if arm >= text_start && arm < text_end {
                            out.insert(arm);
                        }
                    } else {
                        break;
                    }
                    seen.insert(pc.wrapping_add(2));
                    pc = pc.wrapping_add(4);
                    continue;
                }
                if (hw & 0xF000) == 0xD000 {
                    match (hw >> 8) & 0xF {
                        0xE => break, // UDF
                        0xF => {}     // SVC
                        _ => work.push(pc.wrapping_add(4).wrapping_add(sext(hw & 0xFF, 8) << 1)),
                    }
                    pc = pc.wrapping_add(2);
                    continue;
                }
                if (hw & 0xF800) == 0xE000 {
                    pc = pc.wrapping_add(4).wrapping_add(sext(hw & 0x7FF, 11) << 1);
                    continue;
                }
                if (hw & 0xF800) == 0x4800 {
                    // LDR Rd, [PC, #imm8 * 4]: a Thumb function pointer in the literal pool.
                    let literal = (pc.wrapping_add(4) & !3).wrapping_add((hw & 0xFF) << 2);
                    if let (Some(lo), Some(hi)) = (
                        text_halfword(code, segs, literal),
                        text_halfword(code, segs, literal.wrapping_add(2)),
                    ) {
                        let value = u32::from(lo) | (u32::from(hi) << 16);
                        if (value & 1) != 0 && thumb_push_lr_at(code, segs, value & !1) {
                            work.push(value & !1);
                        }
                    }
                }
                let ends = (hw & 0xFF80) == 0x4700 // BX Rm
                    || (hw & 0xFF00) == 0xBD00 // POP {..., pc}
                    || (hw & 0xFC87) == 0x4487 // ADD/MOV pc, Rm
                    || (hw & 0xFF00) == 0xBE00 // BKPT
                    || (hw & 0xF800) == 0xE800; // a BLX suffix on its own
                if ends {
                    if (hw & 0xFF80) == 0x4700 || (hw & 0xFF00) == 0xBD00 {
                        function_ends.push(pc);
                    }
                    break;
                }
                pc = pc.wrapping_add(2);
            }
        }
        let Some(arm_code) = arm_code else { break };
        for end in std::mem::take(&mut function_ends) {
            for next in (1..=16u32).map(|k| end.wrapping_add(2 * k)) {
                if seen.contains(&next) {
                    break;
                }
                if thumb_push_lr_at(code, segs, next) {
                    if !arm_code(next & !3) {
                        work.push(next);
                    }
                    break;
                }
            }
        }
        if work.is_empty() {
            break;
        }
    }
    out
}

fn pc_relative_use(code: &[u8], offset: usize, end: usize, register: u32) -> Option<bool> {
    // Returns Some(true) for "code", Some(false) for "data", None for unknown.
    let stop = (offset + 4 * 8).min(end);
    let mut at = offset + 4;
    while at + 4 <= stop {
        let word = u32::from_le_bytes(code[at..at + 4].try_into().unwrap());
        let rn = (word >> 16) & 15;
        let rd = (word >> 12) & 15;
        let rm = word & 15;
        if (word & 0x0C00_0000) == 0x0400_0000 {
            if (word & (1 << 20)) == 0 && rd == register {
                return Some(true);
            }
            if rn == register {
                return Some(false);
            }
        }
        if (word & 0x0E00_0090) == 0x0000_0090 && (word & 0x60) != 0 && rn == register {
            return Some(false);
        }
        if (word & 0x0E00_0000) == 0x0800_0000 && rn == register {
            return Some(false);
        }
        if (word & 0x0FFF_FFD0) == 0x012F_FF10 && rm == register {
            return Some(true);
        }
        if (word & 0x0FFF_FFF0) == 0x01A0_F000 && rm == register {
            return Some(true);
        }
        if (word & 0x0FF0_F000) == 0x0150_0000 && (register == rn || register == rm) {
            return Some(false);
        }
        if (word & 0x0E00_0000) == 0x0A00_0000 {
            return if (word & (1 << 24)) != 0 && register <= 3 {
                Some(true)
            } else {
                None
            };
        }
        if (word & 0x0C00_0000) == 0x0000_0000 && rd == register {
            return None;
        }
        at += 4;
    }
    None
}

pub fn pc_relative_code_pointers(code: &[u8], segs: &CodeSegments) -> BTreeSet<u32> {
    let text_addr = segs.text.address;
    let end = segs.text.size.min(code.len());
    let text_end = text_addr.wrapping_add(segs.text.size as u32);
    let code_end = text_addr.wrapping_add(code.len() as u32);
    let aligned_end = end & !3;

    let mut literals: [Option<u32>; 16] = [None; 16];
    let mut has_any = false;
    let mut pointers = BTreeSet::new();

    for (idx, chunk) in code[..aligned_end].chunks_exact(4).enumerate() {
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if (word & 0x0F7F_0000) == 0x051F_0000 {
            let addr = text_addr.wrapping_add((idx as u32) << 2);
            let imm = word & 0xFFF;
            let lit = if (word & (1 << 23)) != 0 {
                addr.wrapping_add(8).wrapping_add(imm)
            } else {
                addr.wrapping_add(8).wrapping_sub(imm)
            };
            if lit >= text_addr && lit.wrapping_add(4) <= code_end {
                let off = (lit - text_addr) as usize;
                let val = u32::from_le_bytes(code[off..off + 4].try_into().unwrap());
                literals[((word >> 12) & 15) as usize] = Some(val);
                has_any = true;
            }
            continue;
        }
        // ADR (ADD/SUB rd, pc, #imm): a function whose address is built in a register and
        // stored, as in a handler table filled at run time. ADR points at literal data in
        // .text far more often, so only a target that starts with PUSH {..., lr} counts.
        // ADRL adds a second ADD/SUB rd, rd, #imm for a target out of one immediate's reach
        // (e.g. picking one of two copy routines that way and calling it with BLX).
        if (word & 0xFFFF_0000) == 0xE28F_0000 || (word & 0xFFFF_0000) == 0xE24F_0000 {
            let imm = (word & 0xFF).rotate_right(((word >> 8) & 15) * 2);
            let pc = text_addr.wrapping_add((idx as u32) << 2).wrapping_add(8);
            let target = if (word & (1 << 23)) != 0 {
                pc.wrapping_add(imm)
            } else {
                pc.wrapping_sub(imm)
            };
            let rd = (word >> 12) & 15;
            let mut targets = [target, 0];
            let mut n_targets = 1usize;
            let next_off = (idx + 1) << 2;
            if next_off + 4 <= aligned_end {
                let next = u32::from_le_bytes(code[next_off..next_off + 4].try_into().unwrap());
                let add = (next & 0xFFF0_0000) == 0xE280_0000;
                if (add || (next & 0xFFF0_0000) == 0xE240_0000)
                    && (next >> 16) & 15 == rd
                    && (next >> 12) & 15 == rd
                {
                    let imm2 = (next & 0xFF).rotate_right(((next >> 8) & 15) * 2);
                    targets[1] = if add {
                        target.wrapping_add(imm2)
                    } else {
                        target.wrapping_sub(imm2)
                    };
                    n_targets = 2;
                }
            }
            for &target in &targets[..n_targets] {
                if target >= text_addr && target < text_end && (target & 3) == 0 {
                    let off = (target - text_addr) as usize;
                    if off + 4 <= aligned_end {
                        let first = u32::from_le_bytes(code[off..off + 4].try_into().unwrap());
                        if (first & 0xFFFF_4000) == 0xE92D_4000 {
                            pointers.insert(target);
                        }
                    }
                }
            }
            continue;
        }
        if (word & 0x0FE0_0FF0) == 0x0080_0000 {
            let rd = ((word >> 12) & 15) as usize;
            if has_any {
                let rn = ((word >> 16) & 15) as usize;
                let rm = (word & 15) as usize;
                let other = if rn == 15 {
                    Some(rm)
                } else if rm == 15 {
                    Some(rn)
                } else {
                    None
                };
                if let Some(o) = other {
                    if let Some(lit_val) = literals[o] {
                        let offset = idx << 2;
                        let target = text_addr
                            .wrapping_add(offset as u32)
                            .wrapping_add(8)
                            .wrapping_add(lit_val);
                        if target >= text_addr
                            && target < text_end
                            && (target & 3) == 0
                            && pc_relative_use(code, offset, end, rd as u32) == Some(true)
                        {
                            pointers.insert(target);
                        }
                    }
                }
                literals[rd] = None;
                has_any = literals.iter().any(|x| x.is_some());
            }
            continue;
        }
        if has_any && ((word & 0x0E00_0000) == 0x0A00_0000 || (word & 0x0FFF_FFD0) == 0x012F_FF10) {
            literals = [None; 16];
            has_any = false;
        }
    }
    pointers
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct AotEdge {
    pub site: u32,
    pub kind: &'static str,
    pub target: Option<u32>,
    pub condition: Option<&'static str>,
    pub value: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct AotBlock {
    pub id: usize,
    pub pc: u32,
    pub end_pc: u32,
    pub instruction_count: usize,
    pub categories: [u32; NUM_SEMANTIC_CATS],
    pub successors: Vec<AotEdge>,
    pub body_sha256: [u8; 32],
}

#[derive(Debug, Clone)]
pub struct AotFunction {
    pub entry: u32,
    pub end: Option<u32>,
    pub name: String,
    pub origin: &'static str,
    pub block_ids: Vec<usize>,
    pub direct_calls: Vec<(u32, u32)>,
    pub tail_calls: Vec<(u32, u32)>,
    pub indirect_sites: Vec<(u32, &'static str)>,
    pub unresolved_static_edges: Vec<AotEdge>,
    pub closed_static_cfg: bool,
    pub body_sha256: [u8; 32],
}

#[derive(Debug, Clone)]
pub struct AotProgram {
    pub base: u32,
    pub executable_size: u32,
    pub code_sha256: String,
    pub inventory_sha256: String,
    pub boundary_audit_sha256: String,
    pub fixed_point_iterations: usize,
    pub literal_words_count: usize,
    pub pointer_roots_count: usize,
    pub blocks: Vec<AotBlock>,
    pub functions: Vec<AotFunction>,
    pub unclaimed_blocks: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiscoverOptions {
    /// Compute SHA-256 digests for `code.bin`, every basic block, and every function.
    /// Needed for JSON/CSV manifest output (`starboard-ctr-discover`), skipped when
    /// compiling Switch AOT plugins directly.
    pub compute_hashes: bool,
    /// Populate per-block `SemanticCat` instruction histograms (used in JSON/CSV).
    pub compute_categories: bool,
    /// Optional `(start_va, end_va)` range past `.text` holding executable code added by
    /// a Luma3DS / Magikoopa code patch. `None` for vanilla titles.
    pub extended_code_range: Option<(u32, u32)>,
}

impl DiscoverOptions {
    pub const fn full() -> Self {
        Self {
            compute_hashes: true,
            compute_categories: true,
            extended_code_range: None,
        }
    }

    pub const fn for_aot() -> Self {
        Self {
            compute_hashes: false,
            compute_categories: false,
            extended_code_range: None,
        }
    }
}

fn switch_targets(
    img: &CodeImage,
    emb: &EmbeddedPrecomp,
    literal_sources: &BTreeMap<u32, Vec<u32>>,
    valid_pcs: &[bool],
) -> HashMap<u32, Vec<u32>> {
    let mut mutable: HashMap<u32, BTreeSet<u32>> = HashMap::new();
    for (src, tgt) in
        constant_pc_targets_indexed(img, valid_pcs, Some(valid_pcs), &emb.const_pc_candidates)
    {
        mutable.entry(src).or_default().insert(tgt);
    }
    for (src, cases) in add_pc_branch_tables_indexed(img, valid_pcs, &emb.add_pc_candidates) {
        let entry = mutable.entry(src).or_default();
        for c in cases {
            if img.pc_to_slot(c).map(|s| valid_pcs[s]).unwrap_or(false) {
                entry.insert(c);
            }
        }
    }
    let mut lit_or_valid = valid_pcs.to_vec();
    for &w in literal_sources.keys() {
        if let Some(s) = img.pc_to_slot(w) {
            lit_or_valid[s] = true;
        }
    }
    for (src, (base, words)) in base_relative_switch_tables_indexed(
        img,
        valid_pcs,
        Some(&lit_or_valid),
        &emb.base_rel_candidates,
    ) {
        let entry = mutable.entry(src).or_default();
        for w in words {
            if let Some(raw_off) = img.word_at_pc(w) {
                if raw_off != 0 {
                    let tgt = base.wrapping_add(raw_off);
                    if img.pc_to_slot(tgt).map(|s| valid_pcs[s]).unwrap_or(false) {
                        entry.insert(tgt);
                    }
                }
            }
        }
    }
    for (&word, srcs) in literal_sources {
        let Some(tgt) = img.word_at_pc(word) else {
            continue;
        };
        if !img.pc_to_slot(tgt).map(|s| valid_pcs[s]).unwrap_or(false) {
            continue;
        }
        for &src in srcs {
            if let Some(d) = img.get(src) {
                if (d.raw & 0x0FFF_FFF0) == 0x079F_F100 {
                    mutable.entry(src).or_default().insert(tgt);
                }
            }
        }
    }
    mutable
        .into_iter()
        .map(|(k, s)| (k, s.into_iter().collect()))
        .collect()
}

fn compute_successors(
    img: &CodeImage,
    literal_data: &[bool],
    item: DecodedArm,
    pc: u32,
    explicit_lr_returns: &HashMap<u32, u32>,
    sw_targets: &HashMap<u32, Vec<u32>>,
) -> Vec<AotEdge> {
    let fallthrough = pc.wrapping_add(4);
    let cond = cond_str_opt(item.cond);
    let lr_ret = explicit_lr_returns.get(&pc).copied();

    match item.kind {
        InsnKind::Branch => {
            let tgt = item.branch_target(pc);
            if cond.is_none() && lr_ret.is_none() {
                return match tgt {
                    Some(t) => vec![AotEdge {
                        site: pc,
                        kind: "branch",
                        target: Some(t),
                        condition: None,
                        value: None,
                    }],
                    None => Vec::new(),
                };
            }
            let mut edges = Vec::with_capacity(3);
            if let Some(t) = tgt {
                edges.push(AotEdge {
                    site: pc,
                    kind: "branch",
                    target: Some(t),
                    condition: cond,
                    value: None,
                });
            }
            if let Some(r) = lr_ret {
                edges.push(AotEdge {
                    site: pc,
                    kind: "resume",
                    target: Some(r),
                    condition: cond,
                    value: None,
                });
            }
            if cond.is_some() {
                edges.push(AotEdge {
                    site: pc,
                    kind: "fallthrough",
                    target: Some(fallthrough),
                    condition: cond,
                    value: None,
                });
            }
            edges
        }
        InsnKind::Call => {
            let mut edges = Vec::with_capacity(2);
            if let Some(t) = item.branch_target(pc) {
                edges.push(AotEdge {
                    site: pc,
                    kind: "direct_call",
                    target: Some(t),
                    condition: cond,
                    value: None,
                });
            }
            // A call to an inline-argument callee resumes past the argument word.
            if let Some(r) = lr_ret {
                edges.push(AotEdge {
                    site: pc,
                    kind: "resume",
                    target: Some(r),
                    condition: cond,
                    value: None,
                });
                return edges;
            }
            let fallthrough_is_lit = cond.is_none()
                && img
                    .pc_to_slot(fallthrough)
                    .map_or(false, |s| literal_data[s]);
            if !fallthrough_is_lit {
                edges.push(AotEdge {
                    site: pc,
                    kind: "resume",
                    target: Some(fallthrough),
                    condition: cond,
                    value: None,
                });
            }
            edges
        }
        InsnKind::IndirectBranch => {
            if item.is_return() {
                let mut edges = vec![AotEdge {
                    site: pc,
                    kind: "return",
                    target: None,
                    condition: cond,
                    value: None,
                }];
                if cond.is_some() {
                    edges.push(AotEdge {
                        site: pc,
                        kind: "fallthrough",
                        target: Some(fallthrough),
                        condition: cond,
                        value: None,
                    });
                }
                return edges;
            }
            if item.is_register_call() || lr_ret.is_some() {
                return vec![
                    AotEdge {
                        site: pc,
                        kind: "indirect_call",
                        target: None,
                        condition: cond,
                        value: None,
                    },
                    AotEdge {
                        site: pc,
                        kind: "resume",
                        target: Some(lr_ret.unwrap_or(fallthrough)),
                        condition: cond,
                        value: None,
                    },
                ];
            }
            let mut edges = if let Some(tgts) = sw_targets.get(&pc) {
                tgts.iter()
                    .map(|&t| AotEdge {
                        site: pc,
                        kind: "switch_case",
                        target: Some(t),
                        condition: cond,
                        value: None,
                    })
                    .collect()
            } else {
                vec![AotEdge {
                    site: pc,
                    kind: "indirect_branch",
                    target: None,
                    condition: cond,
                    value: None,
                }]
            };
            if cond.is_some() {
                edges.push(AotEdge {
                    site: pc,
                    kind: "fallthrough",
                    target: Some(fallthrough),
                    condition: cond,
                    value: None,
                });
            }
            edges
        }
        InsnKind::Svc => vec![
            AotEdge {
                site: pc,
                kind: "svc",
                target: None,
                condition: cond,
                value: Some(item.imm as u32),
            },
            AotEdge {
                site: pc,
                kind: "resume",
                target: Some(fallthrough),
                condition: cond,
                value: None,
            },
        ],
        InsnKind::Unknown => vec![AotEdge {
            site: pc,
            kind: "unknown",
            target: None,
            condition: cond,
            value: None,
        }],
        _ if item.writes_pc() => {
            if item.is_return() {
                let mut edges = vec![AotEdge {
                    site: pc,
                    kind: "return",
                    target: None,
                    condition: cond,
                    value: None,
                }];
                if cond.is_some() {
                    edges.push(AotEdge {
                        site: pc,
                        kind: "fallthrough",
                        target: Some(fallthrough),
                        condition: cond,
                        value: None,
                    });
                }
                return edges;
            }
            if let Some(r) = lr_ret {
                return vec![
                    AotEdge {
                        site: pc,
                        kind: "indirect_call",
                        target: None,
                        condition: cond,
                        value: None,
                    },
                    AotEdge {
                        site: pc,
                        kind: "resume",
                        target: Some(r),
                        condition: cond,
                        value: None,
                    },
                ];
            }
            let mut edges = if let Some(tgts) = sw_targets.get(&pc) {
                tgts.iter()
                    .map(|&t| AotEdge {
                        site: pc,
                        kind: "switch_case",
                        target: Some(t),
                        condition: cond,
                        value: None,
                    })
                    .collect()
            } else {
                vec![AotEdge {
                    site: pc,
                    kind: "indirect_branch",
                    target: None,
                    condition: cond,
                    value: None,
                }]
            };
            if cond.is_some() {
                edges.push(AotEdge {
                    site: pc,
                    kind: "fallthrough",
                    target: Some(fallthrough),
                    condition: cond,
                    value: None,
                });
            }
            edges
        }
        _ => vec![AotEdge {
            site: pc,
            kind: "fallthrough",
            target: Some(fallthrough),
            condition: None,
            value: None,
        }],
    }
}

pub const NUM_SEMANTIC_CATS: usize = 18;

/// All `SemanticCat` variants in strict ascending `as_str()` alphabetical order so
/// fixed-array histograms serialize identically to sorted maps without allocation or sorting.
pub const ALL_SEMANTIC_CATS: [SemanticCat; NUM_SEMANTIC_CATS] = [
    SemanticCat::Control,
    SemanticCat::CoreAlu,
    SemanticCat::CoreMemory,
    SemanticCat::CoreSystem,
    SemanticCat::DecodedBlockMemory,
    SemanticCat::DecodedCoprocessor,
    SemanticCat::DecodedDataProcessing,
    SemanticCat::DecodedDataProcessingExtended,
    SemanticCat::DecodedMediaBitfield,
    SemanticCat::DecodedMemoryExtended,
    SemanticCat::DecodedMultiplyAccumulate,
    SemanticCat::DecodedOtherArchitectural,
    SemanticCat::DecodedSystem,
    SemanticCat::DecodedVfpSimd,
    SemanticCat::Service,
    SemanticCat::Unknown,
    SemanticCat::VfpScalar,
    SemanticCat::VfpTransport,
];

#[inline]
pub const fn semantic_cat_index(cat: SemanticCat) -> usize {
    match cat {
        SemanticCat::Control => 0,
        SemanticCat::CoreAlu => 1,
        SemanticCat::CoreMemory => 2,
        SemanticCat::CoreSystem => 3,
        SemanticCat::DecodedBlockMemory => 4,
        SemanticCat::DecodedCoprocessor => 5,
        SemanticCat::DecodedDataProcessing => 6,
        SemanticCat::DecodedDataProcessingExtended => 7,
        SemanticCat::DecodedMediaBitfield => 8,
        SemanticCat::DecodedMemoryExtended => 9,
        SemanticCat::DecodedMultiplyAccumulate => 10,
        SemanticCat::DecodedOtherArchitectural => 11,
        SemanticCat::DecodedSystem => 12,
        SemanticCat::DecodedVfpSimd => 13,
        SemanticCat::Service => 14,
        SemanticCat::Unknown => 15,
        SemanticCat::VfpScalar => 16,
        SemanticCat::VfpTransport => 17,
    }
}

fn make_blocks(
    img: &CodeImage,
    valid: &[bool],
    literal_data: &[bool],
    block_starts: &[bool],
    explicit_lr_returns: &HashMap<u32, u32>,
    sw_targets: &HashMap<u32, Vec<u32>>,
    opts: DiscoverOptions,
) -> Vec<AotBlock> {
    let mut blocks: Vec<AotBlock> = Vec::with_capacity(img.num_slots / 6);
    let mut cur_start_slot: usize = 0;
    let mut cur_count: usize = 0;
    let mut prev_slot: usize = usize::MAX;
    let mut prev_ends = false;
    let mut cat_counts = [0u32; NUM_SEMANTIC_CATS];

    let flush = |blocks: &mut Vec<AotBlock>,
                 cur_start_slot: usize,
                 cur_count: &mut usize,
                 prev_slot: usize,
                 prev_ends: bool,
                 cat_counts: &mut [u32; NUM_SEMANTIC_CATS]| {
        if *cur_count == 0 {
            return;
        }
        let start_pc = img.slot_to_pc(cur_start_slot);
        let prev_pc = img.slot_to_pc(prev_slot);

        let categories = if opts.compute_categories {
            let out = *cat_counts;
            *cat_counts = [0; NUM_SEMANTIC_CATS];
            out
        } else {
            [0; NUM_SEMANTIC_CATS]
        };

        let successors = if !prev_ends {
            vec![AotEdge {
                site: prev_pc,
                kind: "fallthrough",
                target: Some(prev_pc.wrapping_add(4)),
                condition: None,
                value: None,
            }]
        } else {
            compute_successors(
                img,
                literal_data,
                img.decoded[prev_slot],
                prev_pc,
                explicit_lr_returns,
                sw_targets,
            )
        };

        let id = blocks.len();
        blocks.push(AotBlock {
            id,
            pc: start_pc,
            end_pc: prev_pc.wrapping_add(4),
            instruction_count: *cur_count,
            categories,
            successors,
            body_sha256: [0u8; 32],
        });
        *cur_count = 0;
    };

    for slot in 0..img.num_slots {
        if !valid[slot] {
            continue;
        }
        if cur_count > 0 && (slot != prev_slot.wrapping_add(1) || block_starts[slot] || prev_ends) {
            flush(
                &mut blocks,
                cur_start_slot,
                &mut cur_count,
                prev_slot,
                prev_ends,
                &mut cat_counts,
            );
        }
        if cur_count == 0 {
            cur_start_slot = slot;
        }
        let item = img.decoded[slot];
        if opts.compute_categories {
            cat_counts[semantic_cat_index(item.semantic)] += 1;
        }
        cur_count += 1;
        prev_slot = slot;
        prev_ends = item.ends_block();
    }
    flush(
        &mut blocks,
        cur_start_slot,
        &mut cur_count,
        prev_slot,
        prev_ends,
        &mut cat_counts,
    );

    if opts.compute_hashes && !blocks.is_empty() {
        let base = img.base;
        let bytes = img.bytes;
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8);
        if workers <= 1 || blocks.len() < 1024 {
            for b in &mut blocks {
                let mut h = Sha256::new();
                h.update(&b.pc.to_le_bytes());
                let off = (b.pc.wrapping_sub(base)) as usize;
                h.update(&bytes[off..off + b.instruction_count * 4]);
                b.body_sha256 = h.finalize();
            }
        } else {
            let chunk = (blocks.len() + workers - 1) / workers;
            std::thread::scope(|scope| {
                for slice in blocks.chunks_mut(chunk) {
                    scope.spawn(move || {
                        for b in slice {
                            let mut h = Sha256::new();
                            h.update(&b.pc.to_le_bytes());
                            let off = (b.pc.wrapping_sub(base)) as usize;
                            h.update(&bytes[off..off + b.instruction_count * 4]);
                            b.body_sha256 = h.finalize();
                        }
                    });
                }
            });
        }
    }

    blocks
}

fn normalize_complementary_branch_chains(
    img: &CodeImage,
    blocks: &mut [AotBlock],
    is_protected: &[bool],
) {
    // Dense per-slot sole-predecessor state:
    //   0 = unseen, 1..=16 = unique cond fallthrough (cond_idx + 1), 255 = ineligible/multi.
    let mut sole_state = vec![0u8; img.num_slots];
    let mut sole_end = vec![0u32; img.num_slots];
    for pred in blocks.iter() {
        for edge in &pred.successors {
            let Some(tgt) = edge.target else { continue };
            let Some(ts) = img.pc_to_slot(tgt) else {
                continue;
            };
            if sole_state[ts] != 0 {
                sole_state[ts] = 255;
            } else if edge.kind == "fallthrough" {
                if let Some(cstr) = edge.condition {
                    if let Some(ci) = COND_NAMES.iter().position(|&c| c == cstr) {
                        sole_state[ts] = (ci as u8) + 1;
                        sole_end[ts] = pred.end_pc;
                    } else {
                        sole_state[ts] = 255;
                    }
                } else {
                    sole_state[ts] = 255;
                }
            } else {
                sole_state[ts] = 255;
            }
        }
    }

    for blk in blocks.iter_mut() {
        let Some(start_slot) = img.pc_to_slot(blk.pc) else {
            continue;
        };
        let st = sole_state[start_slot];
        if st == 0 || st == 255 {
            continue;
        }
        let pred_end = sole_end[start_slot];
        let pred_cond = st - 1;
        if pred_end != blk.pc || is_protected[start_slot] || blk.instruction_count == 0 {
            continue;
        }
        let Some(exp_cond) = complementary_cond(pred_cond) else {
            continue;
        };
        let exp_str = COND_NAMES[exp_cond as usize];

        let mut br_idx = None;
        let mut br_count = 0usize;
        let mut ft_count = 0usize;
        for (i, e) in blk.successors.iter().enumerate() {
            if e.kind == "branch" {
                br_count += 1;
                br_idx = Some(i);
            } else if e.kind == "fallthrough" {
                ft_count += 1;
            }
        }
        if br_count != 1 || ft_count != 1 {
            continue;
        }
        let br_edge = &blk.successors[br_idx.unwrap()];
        if br_edge.condition != Some(exp_str) {
            continue;
        }
        let mut all_match = true;
        let mut writes_flags = false;
        for i in 0..blk.instruction_count {
            let insn = img.decoded[start_slot + i];
            if insn.cond != exp_cond {
                all_match = false;
                break;
            }
            if i + 1 < blk.instruction_count {
                let raw = insn.raw;
                if insn.setflags
                    || ((raw & 0x0FFF_0FFF) == 0x0EF1_0A10 && ((raw >> 12) & 0xF) == 15)
                    || ((raw & 0x0FB0_FFF0) == 0x0120_F000 && ((raw >> 16) & 0x8) != 0)
                    || ((raw & 0x0E00_0000) == 0x0800_0000
                        && (raw & (1 << 20)) != 0
                        && (raw & (1 << 22)) != 0
                        && (raw & (1 << 15)) != 0)
                {
                    writes_flags = true;
                    break;
                }
            }
        }
        if !all_match || writes_flags {
            continue;
        }
        let guaranteed = AotEdge {
            site: br_edge.site,
            kind: "branch",
            target: br_edge.target,
            condition: None,
            value: br_edge.value,
        };
        blk.successors = vec![guaranteed];
    }
}

struct ClosureScratch {
    seen: Vec<u32>,
    gen: u32,
    stack: Vec<usize>,
}

impl ClosureScratch {
    fn new(block_count: usize) -> Self {
        Self {
            seen: vec![0u32; block_count],
            gen: 0,
            stack: Vec::with_capacity(64),
        }
    }

    fn next_gen(&mut self) -> u32 {
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.seen.fill(0);
            self.gen = 1;
        }
        self.gen
    }
}

#[inline]
fn insn_saves_lr_to_sp(w: u32) -> bool {
    // Unconditional `STM/PUSH sp[!], {..., lr}` or `STR lr, [sp, #+/-imm][!]`.
    (w & 0xFE5F_4000) == 0xE80D_4000 || (w & 0xFF5F_F000) == 0xE50D_E000
}

#[inline]
fn insn_pops_pc_from_sp(w: u32) -> bool {
    // Any (cond != 0xF) `LDM/POP sp[!], {..., pc}` or `LDR pc, [sp, ...]`.
    (w >> 28) != 0xF
        && ((w & 0x0E5F_8000) == 0x081D_8000 || (w & 0x0E5F_F000) == 0x041D_F000)
}

#[inline]
fn block_starts_with_push_lr(img: &CodeImage, blk: &AotBlock) -> bool {
    if blk.instruction_count == 0 {
        return false;
    }
    img.pc_to_slot(blk.pc)
        .map_or(false, |s| insn_saves_lr_to_sp(img.words[s]))
}

#[inline]
fn sorted_usize_is_subset(sub: &[usize], sup: &[usize]) -> bool {
    if sub.len() > sup.len() {
        return false;
    }
    let mut i = 0usize;
    let mut j = 0usize;
    while i < sub.len() && j < sup.len() {
        if sub[i] == sup[j] {
            i += 1;
            j += 1;
        } else if sub[i] > sup[j] {
            j += 1;
        } else {
            return false;
        }
    }
    i == sub.len()
}

/// Returns true iff there exists a path from `entry` within `allowed_blocks` that
/// executes `POP {..., pc}` or `LDR pc, [sp, ...]` before any unconditional save of
/// `lr` to `sp`. Such blocks depend on an enclosing caller's stack frame and cannot
/// be standalone AAPCS entries without breaking `returns_entry_lr`.
fn function_has_unmatched_stack_return(
    entry: u32,
    block_ids: &[usize],
    img: &CodeImage,
    entry_to_block: &[u32],
    blocks: &[AotBlock],
    allowed: &mut [u32],
    allowed_gen: &mut u32,
    scratch: &mut ClosureScratch,
) -> bool {
    let Some(es) = img.pc_to_slot(entry) else {
        return false;
    };
    let start = entry_to_block[es];
    if start == u32::MAX {
        return false;
    }
    *allowed_gen = allowed_gen.wrapping_add(1);
    if *allowed_gen == 0 {
        allowed.fill(0);
        *allowed_gen = 1;
    }
    let agen = *allowed_gen;
    for &bid in block_ids {
        allowed[bid] = agen;
    }
    let gen = scratch.next_gen();
    scratch.stack.clear();
    scratch.stack.push(start as usize);
    while let Some(bid) = scratch.stack.pop() {
        if scratch.seen[bid] == gen {
            continue;
        }
        scratch.seen[bid] = gen;
        let blk = &blocks[bid];
        let Some(start_slot) = img.pc_to_slot(blk.pc) else {
            continue;
        };
        let mut saved_lr = false;
        for i in 0..blk.instruction_count {
            let w = img.words[start_slot + i];
            if insn_saves_lr_to_sp(w) {
                saved_lr = true;
                break;
            }
            if insn_pops_pc_from_sp(w) {
                return true;
            }
        }
        if saved_lr {
            continue;
        }
        for edge in &blk.successors {
            if !matches!(edge.kind, "branch" | "fallthrough" | "resume" | "switch_case") {
                continue;
            }
            let Some(t) = edge.target else { continue };
            let Some(ts) = img.pc_to_slot(t) else { continue };
            let tbid = entry_to_block[ts];
            if tbid == u32::MAX {
                continue;
            }
            let tbid = tbid as usize;
            if allowed[tbid] == agen && scratch.seen[tbid] != gen {
                scratch.stack.push(tbid);
            }
        }
    }
    false
}

/// Inspect a candidate shared-tail subgraph rooted at `start_bid`, stopping at
/// existing `is_func_entry` boundaries (other than `start_pc`).
/// Returns `(tail_insns, reaches_self, unmatched_stack_ret, has_svc)`.
fn inspect_shared_tail_candidate(
    start_bid: usize,
    img: &CodeImage,
    entry_to_block: &[u32],
    blocks: &[AotBlock],
    is_func_entry: &[bool],
    scratch: &mut ClosureScratch,
    visited_out: &mut Vec<usize>,
) -> (usize, bool, bool, bool) {
    let start_pc = blocks[start_bid].pc;
    if scratch.gen >= u32::MAX - 2 {
        scratch.seen.fill(0);
        scratch.gen = 0;
    }
    let gen = scratch.next_gen();
    scratch.stack.clear();
    scratch.stack.push(start_bid);
    visited_out.clear();
    let mut tail_insns = 0usize;
    let mut reaches_self = false;
    let mut has_svc = false;

    while let Some(bid) = scratch.stack.pop() {
        if scratch.seen[bid] == gen {
            continue;
        }
        scratch.seen[bid] = gen;
        visited_out.push(bid);
        let blk = &blocks[bid];
        tail_insns += blk.instruction_count;
        for edge in &blk.successors {
            if edge.kind == "svc" {
                has_svc = true;
                continue;
            }
            if !matches!(edge.kind, "branch" | "fallthrough" | "resume" | "switch_case") {
                continue;
            }
            let Some(t) = edge.target else { continue };
            let Some(ts) = img.pc_to_slot(t) else { continue };
            let tbid = entry_to_block[ts];
            if tbid == u32::MAX {
                continue;
            }
            let tbid = tbid as usize;
            if tbid == start_bid {
                reaches_self = true;
                continue;
            }
            if matches!(edge.kind, "branch" | "fallthrough") && is_func_entry[ts] && t != start_pc {
                continue;
            }
            if scratch.seen[tbid] != gen {
                scratch.stack.push(tbid);
            }
        }
    }

    // Check whether any path from `start_bid` within `visited_out` pops `pc` from `sp`
    // without saving `lr` first.
    let gen2 = scratch.next_gen();
    scratch.stack.clear();
    scratch.stack.push(start_bid);
    let mut unmatched_stack_ret = false;
    while let Some(bid) = scratch.stack.pop() {
        if scratch.seen[bid] == gen2 {
            continue;
        }
        scratch.seen[bid] = gen2;
        let blk = &blocks[bid];
        let Some(start_slot) = img.pc_to_slot(blk.pc) else {
            continue;
        };
        let mut saved_lr = false;
        for i in 0..blk.instruction_count {
            let w = img.words[start_slot + i];
            if insn_saves_lr_to_sp(w) {
                saved_lr = true;
                break;
            }
            if insn_pops_pc_from_sp(w) {
                unmatched_stack_ret = true;
                break;
            }
        }
        if unmatched_stack_ret {
            break;
        }
        if saved_lr {
            continue;
        }
        for edge in &blk.successors {
            if !matches!(edge.kind, "branch" | "fallthrough" | "resume" | "switch_case") {
                continue;
            }
            let Some(t) = edge.target else { continue };
            let Some(ts) = img.pc_to_slot(t) else { continue };
            let tbid = entry_to_block[ts];
            if tbid == u32::MAX {
                continue;
            }
            let tbid = tbid as usize;
            if matches!(edge.kind, "branch" | "fallthrough") && is_func_entry[ts] && t != start_pc {
                continue;
            }
            if scratch.seen[tbid] == gen {
                scratch.stack.push(tbid);
            }
        }
    }

    (tail_insns, reaches_self, unmatched_stack_ret, has_svc)
}

fn function_closure(
    entry: u32,
    base: u32,
    num_slots: usize,
    entry_to_block: &[u32],
    blocks: &[AotBlock],
    is_func_entry: &[bool],
    is_fallthrough_stop: &[bool],
    scratch: &mut ClosureScratch,
) -> (
    Vec<usize>,
    Vec<(u32, u32)>,
    Vec<(u32, u32)>,
    Vec<(u32, &'static str)>,
    Vec<AotEdge>,
    bool,
) {
    #[inline]
    fn slot_of(pc: u32, base: u32, num_slots: usize) -> Option<usize> {
        if pc < base || (pc & 3) != 0 {
            return None;
        }
        let s = ((pc - base) >> 2) as usize;
        if s < num_slots {
            Some(s)
        } else {
            None
        }
    }

    let Some(es) = slot_of(entry, base, num_slots) else {
        return (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            false,
        );
    };
    let start = entry_to_block[es];
    if start == u32::MAX {
        return (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            false,
        );
    }

    let gen = scratch.next_gen();
    scratch.stack.clear();
    scratch.stack.push(start as usize);
    let mut visited: Vec<usize> = Vec::with_capacity(16);
    let mut direct_calls: Vec<(u32, u32)> = Vec::new();
    let mut tail_calls: Vec<(u32, u32)> = Vec::new();
    let mut indirect_sites: Vec<(u32, &'static str)> = Vec::new();
    let mut unresolved: Vec<AotEdge> = Vec::new();
    let mut closed = true;

    while let Some(bid) = scratch.stack.pop() {
        if scratch.seen[bid] == gen {
            continue;
        }
        scratch.seen[bid] = gen;
        visited.push(bid);
        for edge in &blocks[bid].successors {
            match edge.kind {
                "direct_call" => {
                    if let Some(t) = edge.target {
                        direct_calls.push((edge.site, t));
                        let ok = slot_of(t, base, num_slots)
                            .map_or(false, |s| entry_to_block[s] != u32::MAX);
                        if !ok {
                            unresolved.push(edge.clone());
                            closed = false;
                        }
                    } else {
                        unresolved.push(edge.clone());
                        closed = false;
                    }
                }
                "indirect_call" | "indirect_branch" => {
                    indirect_sites.push((edge.site, edge.kind));
                }
                "unknown" => {
                    indirect_sites.push((edge.site, "unknown"));
                    unresolved.push(edge.clone());
                    closed = false;
                }
                "branch" | "fallthrough" | "resume" | "switch_case" => {
                    let Some(t) = edge.target else {
                        unresolved.push(edge.clone());
                        closed = false;
                        continue;
                    };
                    let Some(ts) = slot_of(t, base, num_slots) else {
                        unresolved.push(edge.clone());
                        closed = false;
                        continue;
                    };
                    let tbid = entry_to_block[ts];
                    if tbid == u32::MAX {
                        unresolved.push(edge.clone());
                        closed = false;
                        continue;
                    }
                    if ((edge.kind == "branch" && is_func_entry[ts])
                        || (edge.kind == "fallthrough" && is_fallthrough_stop[ts]))
                        && t != entry
                    {
                        tail_calls.push((edge.site, t));
                        continue;
                    }
                    let tbid = tbid as usize;
                    if scratch.seen[tbid] != gen {
                        scratch.stack.push(tbid);
                    }
                }
                _ => {}
            }
        }
    }

    visited.sort_unstable();
    direct_calls.sort_unstable();
    direct_calls.dedup();
    tail_calls.sort_unstable();
    tail_calls.dedup();
    indirect_sites.sort_unstable();
    indirect_sites.dedup();
    unresolved.sort_by(|a, b| {
        (a.site, a.kind, a.target.map(|v| v as i64).unwrap_or(-1)).cmp(&(
            b.site,
            b.kind,
            b.target.map(|v| v as i64).unwrap_or(-1),
        ))
    });
    unresolved.dedup();

    (
        visited,
        direct_calls,
        tail_calls,
        indirect_sites,
        unresolved,
        closed,
    )
}

fn body_hash(block_ids: &[usize], blocks: &[AotBlock]) -> [u8; 32] {
    let mut h = Sha256::new();
    for &bid in block_ids {
        h.update(&blocks[bid].body_sha256);
    }
    h.finalize()
}

/// Top-level 3DS discovery entry point (matches `discover_functions.discover` 100% identically).
pub fn discover_program(
    code: &[u8],
    exheader: &[u8],
    profile: &str,
) -> Result<(AotProgram, usize), String> {
    discover_program_with_options(code, exheader, profile, DiscoverOptions::full())
}

/// Fast discovery entry point for AOT Switch plugin compilation: skips unused per-block/function
/// SHA-256 hashes and instruction category histograms while producing identical CFG/functions.
pub fn discover_program_fast(
    code: &[u8],
    exheader: &[u8],
    profile: &str,
) -> Result<(AotProgram, usize), String> {
    discover_program_with_options(code, exheader, profile, DiscoverOptions::for_aot())
}

pub fn discover_program_with_options(
    code: &[u8],
    exheader: &[u8],
    profile: &str,
    opts: DiscoverOptions,
) -> Result<(AotProgram, usize), String> {
    let segs = parse_exheader_segments(exheader)?;
    let text_addr = segs.text.address;
    let text_size = segs.text.size as u32;
    if text_size == 0 || (text_size as usize) > code.len() {
        return Err("executable size is outside code image".into());
    }
    let text_end = text_addr.wrapping_add(text_size);
    let ext_range = opts.extended_code_range.and_then(|(s, e)| {
        let s = s & !3;
        let e = e & !3;
        if s >= text_end && e > s && ((e.wrapping_sub(text_addr)) as usize) <= code.len() {
            Some((s, e))
        } else {
            None
        }
    });
    let exec_size = ext_range.map_or(text_size, |(_, e)| e.wrapping_sub(text_addr));

    let mut extra_roots = data_code_pointers(code, &segs);
    let mut raw_seed_roots = pc_relative_code_pointers(code, &segs);

    // Match seed CSV & empty audit CSV hashes from discover_functions.py exactly.
    let seed_csv = format!(
        "profile,entry,end,size,name,status\r\n{},0x{:08X},0x{:08X},40,ctr_entry,seed\r\n",
        profile,
        text_addr,
        text_addr + 0x27
    );
    let audit_csv =
        "entry,size,name,boundary_kind,body_status,abi_status,classification,evidence,notes\r\n";

    let img = CodeImage::new_with_gap(
        code,
        text_addr,
        exec_size,
        ext_range.map(|(ext_start, _)| (text_end, ext_start)),
    );
    let emb = EmbeddedPrecomp::build_with_extended(
        &img,
        ext_range.map(|(ext_start, ext_end)| (text_end, ext_start, ext_end)),
    );
    raw_seed_roots.extend(data_relative_code_pointers(code, &segs, &img));
    if let Some((ext_start, ext_end)) = ext_range {
        // Scan patched code/data pointers (vtables, callbacks) targeting
        // the extended patched code range `[ext_start .. ext_end)` without scanning vanilla
        // `.data` pointers into vanilla `.data` or zero-filled BSS gaps.
        for seg in [segs.ro, segs.data] {
            let limit = (seg.offset + seg.size).min(code.len());
            if limit < seg.offset + 4 {
                continue;
            }
            let aligned_end = seg.offset + ((limit - seg.offset) & !3);
            for chunk in code[seg.offset..aligned_end].chunks_exact(4) {
                let val = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if val >= ext_start && val < ext_end && (val & 3) == 0 {
                    if let Some(slot) = img.pc_to_slot(val) {
                        if !emb.is_masked_non_code(slot) {
                            let d = img.decoded[slot];
                            if (d.raw >> 28) == 0xE && !matches!(d.kind, InsnKind::Unknown) {
                                extra_roots.insert(val);
                            }
                        }
                    }
                }
            }
        }
        // Also seed direct `B` / `BL` targets from `.text` into `[ext_start .. ext_end)`.
        let text_slots = (text_size as usize) >> 2;
        for slot in 0..text_slots.min(img.words.len()) {
            let raw = img.words[slot];
            if (raw >> 28) != 0xF && (raw & 0x0E00_0000) == 0x0A00_0000 {
                let imm24 = ((raw & 0x00FF_FFFF) as i32) << 8 >> 6;
                let pc = img.slot_to_pc(slot);
                let tgt = pc.wrapping_add(8).wrapping_add(imm24 as u32);
                if tgt >= ext_start && tgt < ext_end && (tgt & 3) == 0 {
                    raw_seed_roots.insert(tgt);
                }
            }
        }
    }
    let mut flow = address_aware_flow_with_precomp_opts(&img, &emb, &[text_addr], false);

    let seed_roots: BTreeSet<u32> = raw_seed_roots
        .iter()
        .copied()
        .filter(|&s| {
            img.pc_to_slot(s)
                .map(|slot| {
                    !emb.is_masked_non_code(slot)
                        && (flow.reachable[slot]
                            || (!flow.literal_data[slot] && !flow.unknown_stops[slot]))
                })
                .unwrap_or(false)
        })
        .collect();
    let has_missing_seeds = seed_roots.iter().any(|&s| {
        img.pc_to_slot(s)
            .map(|slot| !flow.reachable[slot])
            .unwrap_or(false)
    });

    let mut total_iters = flow.fixed_point_iterations;
    if has_missing_seeds {
        let mut entries = vec![text_addr];
        entries.extend(seed_roots.iter().copied());
        flow = address_aware_flow_with_precomp_opts(&img, &emb, &entries, false);
        total_iters += flow.fixed_point_iterations;
    }

    // Pre-scan `.rodata`/`.data` once for Thumb function pointers (immutable across iterations).
    let mut data_thumb_ptrs: BTreeSet<u32> = data_relative_thumb_pointers(code, &segs, &img);
    {
        let text_start = segs.text.address;
        let text_end = text_start.wrapping_add(segs.text.size as u32);
        for seg in [segs.ro, segs.data] {
            let limit = (seg.offset + seg.size).min(code.len());
            if limit < seg.offset + 4 {
                continue;
            }
            let aligned_end = seg.offset + ((limit - seg.offset) & !3);
            for chunk in code[seg.offset..aligned_end].chunks_exact(4) {
                let val = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if (val & 1) == 0 || val < text_start || val >= text_end {
                    continue;
                }
                let target = val & !1;
                if thumb_push_lr_at(code, &segs, target) {
                    data_thumb_ptrs.insert(target);
                }
            }
        }
    }

    // ARM functions only Thumb code calls: from BLX <imm> sites in reached ARM code (and
    // Thumb function pointers in data), walk the Thumb code and walk again with the ARM
    // functions it calls, until nothing new is found. Code without Thumb is unchanged.
    let mut thumb_called: BTreeSet<u32> = BTreeSet::new();
    for _ in 0..8 {
        let mut report = ThumbInterworkingReport {
            blx_immediate_sites: Vec::new(),
            thumb_function_pointers: data_thumb_ptrs.clone(),
        };
        for slot in 0..img.num_slots {
            let raw = img.words[slot];
            if flow.reachable[slot] {
                if (raw & 0xFE00_0000) == 0xFA00_0000 {
                    let site = img.slot_to_pc(slot);
                    let imm24 = (raw & 0x00FF_FFFF) as i32;
                    let offset = ((imm24 << 8) >> 6) as u32 | ((raw >> 23) & 2);
                    report
                        .blx_immediate_sites
                        .push((site, site.wrapping_add(8).wrapping_add(offset) | 1));
                }
            } else if flow.literal_data[slot]
                && (raw & 1) != 0
                && thumb_push_lr_at(code, &segs, raw & !1)
            {
                report.thumb_function_pointers.insert(raw & !1);
            }
        }
        if report.is_empty() {
            break;
        }
        // A target inside code already reached (a block another function falls into)
        // still becomes a function entry: the BLX enters there.
        let arm_code = |address: u32| {
            img.pc_to_slot(address)
                .map_or(false, |slot| flow.reachable[slot])
        };
        let new: Vec<u32> = thumb_called_arm_functions(code, &segs, &report, Some(&arm_code))
            .into_iter()
            .filter(|&t| !thumb_called.contains(&t))
            .filter(|&t| img.pc_to_slot(t).map_or(false, |s| !flow.literal_data[s]))
            .collect();
        if new.is_empty() {
            break;
        }
        thumb_called.extend(new);
        let mut entries = vec![text_addr];
        entries.extend(seed_roots.iter().copied());
        entries.extend(thumb_called.iter().copied());
        flow = address_aware_flow_with_precomp_opts(&img, &emb, &entries, false);
        total_iters += flow.fixed_point_iterations;
    }

    let mut valid = vec![false; img.num_slots];
    for i in 0..img.num_slots {
        valid[i] = flow.reachable[i] || flow.unknown_stops[i];
    }

    let literal_sources = build_literal_sources(&img, &emb, &flow.reachable, &flow.literal_data);
    let sw_targets = switch_targets(&img, &emb, &literal_sources, &valid);
    let mut blocks = make_blocks(
        &img,
        &valid,
        &flow.literal_data,
        &flow.block_starts,
        &flow.explicit_lr_returns,
        &sw_targets,
        opts,
    );
    let mut entry_to_block: Vec<u32> = vec![u32::MAX; img.num_slots];
    for b in &blocks {
        if let Some(s) = img.pc_to_slot(b.pc) {
            entry_to_block[s] = b.id as u32;
        }
    }
    let has_block = |pc: u32| -> bool {
        img.pc_to_slot(pc)
            .map_or(false, |s| entry_to_block[s] != u32::MAX)
    };

    let mut roots: BTreeSet<u32> = BTreeSet::new();
    if has_block(text_addr) {
        roots.insert(text_addr);
    }
    for &p in &flow.pointer_roots {
        if has_block(p) {
            roots.insert(p);
        }
    }
    let mut direct_call_targets: BTreeSet<u32> = BTreeSet::new();
    for b in &blocks {
        for e in &b.successors {
            if e.kind == "direct_call" {
                if let Some(t) = e.target {
                    if has_block(t) {
                        roots.insert(t);
                        direct_call_targets.insert(t);
                    }
                }
            }
        }
    }
    for &p in &extra_roots {
        if has_block(p) {
            roots.insert(p);
        }
    }
    for &p in &seed_roots {
        if has_block(p) {
            roots.insert(p);
        }
    }
    for &p in &thumb_called {
        if has_block(p) {
            roots.insert(p);
        }
    }

    let mut is_func_entry = vec![false; img.num_slots];
    for &r in &roots {
        if let Some(s) = img.pc_to_slot(r) {
            is_func_entry[s] = true;
        }
    }

    normalize_complementary_branch_chains(&img, &mut blocks, &is_func_entry);

    let root_vec: Vec<u32> = roots.iter().copied().collect();
    let base = img.base;
    let num_slots = img.num_slots;
    let block_count = blocks.len();

    let empty_ft_stop = vec![false; num_slots];
    let build_root_fn = |entry: u32,
                         is_fe: &[bool],
                         is_ft: &[bool],
                         scratch: &mut ClosureScratch|
     -> AotFunction {
        let (end, name, origin) = if entry == text_addr {
            (Some(text_addr + 0x28), "ctr_entry".to_owned(), "inventory")
        } else if flow.pointer_roots.contains(&entry) {
            (None, format!("address_taken_{entry:08X}"), "address_taken")
        } else if extra_roots.contains(&entry) {
            (None, format!("data_pointer_{entry:08X}"), "data_pointer")
        } else if seed_roots.contains(&entry) {
            (None, format!("pc_relative_{entry:08X}"), "pc_relative")
        } else if thumb_called.contains(&entry) {
            (None, format!("thumb_called_{entry:08X}"), "thumb_call")
        } else {
            (None, format!("direct_target_{entry:08X}"), "direct_target")
        };
        let (block_ids, calls, tails, indirect, unresolved, closed) = function_closure(
            entry,
            base,
            num_slots,
            &entry_to_block,
            &blocks,
            is_fe,
            is_ft,
            scratch,
        );
        let bhash = if opts.compute_hashes {
            body_hash(&block_ids, &blocks)
        } else {
            [0u8; 32]
        };
        AotFunction {
            entry,
            end,
            name,
            origin,
            block_ids,
            direct_calls: calls,
            tail_calls: tails,
            indirect_sites: indirect,
            unresolved_static_edges: unresolved,
            closed_static_cfg: closed,
            body_sha256: bhash,
        }
    };

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8);
    let mut functions: Vec<AotFunction> = if workers <= 1 || root_vec.len() < 512 {
        let mut scratch = ClosureScratch::new(block_count);
        root_vec
            .iter()
            .map(|&entry| build_root_fn(entry, &is_func_entry, &empty_ft_stop, &mut scratch))
            .collect()
    } else {
        let chunk = (root_vec.len() + workers - 1) / workers;
        let parts: Vec<Vec<AotFunction>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for slice in root_vec.chunks(chunk) {
                let build_ref = &build_root_fn;
                let is_fe = &is_func_entry;
                let is_ft = &empty_ft_stop;
                handles.push(scope.spawn(move || {
                    let mut scratch = ClosureScratch::new(block_count);
                    let mut out = Vec::with_capacity(slice.len());
                    for &entry in slice {
                        out.push(build_ref(entry, is_fe, is_ft, &mut scratch));
                    }
                    out
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut out = Vec::with_capacity(root_vec.len() + 64);
        for part in parts {
            out.extend(part);
        }
        out
    };

    // Rank 5 dedup pass:
    // 1. Subsume noisy mid-function `address_taken`/`data_pointer` roots that have an
    //    unmatched stack-pop return (`POP {..., pc}` without saving `lr`) and whose entire
    //    block closure is strictly covered by an enclosing function (keeping them dispatchable
    //    via the enclosing function's resume table with zero body cloning).
    // 2. Stop fallthrough closure at genuine self-contained function entries (`!unmatched_stack_ret`)
    //    so multi-entry thunks/veneers emit a direct `b target_fn` tail-call instead of cloning.
    // 3. Promote self-contained multi-owner shared tails (e.g. tail-called `PUSH {..., lr}`
    //    functions and large leaf shared tails) above break-even thresholds.
    let mut is_fallthrough_stop = vec![false; num_slots];
    let mut dedup_scratch = ClosureScratch::new(block_count);
    {
        let n_fns = functions.len();
        let mut allowed = vec![0u32; block_count];
        let mut allowed_gen = 0u32;
        let mut unmatched_stack_ret = vec![false; n_fns];
        for (fi, f) in functions.iter().enumerate() {
            unmatched_stack_ret[fi] = function_has_unmatched_stack_return(
                f.entry,
                &f.block_ids,
                &img,
                &entry_to_block,
                &blocks,
                &mut allowed,
                &mut allowed_gen,
                &mut dedup_scratch,
            );
        }

        // Count external `tail_calls` targeting each root from functions that do NOT own
        // that root's entry block. Subsuming a root with external branch callers could cause
        // those callers to clone it, so skip subsumption when such callers exist.
        let mut block_owners: Vec<Vec<usize>> = vec![Vec::new(); block_count];
        for (fi, f) in functions.iter().enumerate() {
            for &bid in &f.block_ids {
                block_owners[bid].push(fi);
            }
        }
        let mut ext_tail_callers: HashMap<u32, u32> = HashMap::new();
        for f in &functions {
            for &(_, tgt) in &f.tail_calls {
                if let Some(ts) = img.pc_to_slot(tgt) {
                    let tbid = entry_to_block[ts];
                    if tbid != u32::MAX && f.block_ids.binary_search(&(tbid as usize)).is_err() {
                        *ext_tail_callers.entry(tgt).or_insert(0) += 1;
                    }
                }
            }
        }

        // Process smallest closures first so transitive subsumption settles cleanly.
        let mut order: Vec<usize> = (0..n_fns).collect();
        order.sort_by_key(|&fi| (functions[fi].block_ids.len(), functions[fi].entry));

        let mut subsumed = vec![false; n_fns];
        let mut removed_entries: BTreeSet<u32> = BTreeSet::new();
        for fi in order {
            let f = &functions[fi];
            if !unmatched_stack_ret[fi]
                || f.block_ids.is_empty()
                || !matches!(f.origin, "address_taken" | "data_pointer")
                || f.entry == text_addr
                || direct_call_targets.contains(&f.entry)
                || seed_roots.contains(&f.entry)
                || thumb_called.contains(&f.entry)
                || ext_tail_callers.get(&f.entry).copied().unwrap_or(0) > 0
            {
                continue;
            }
            let Some(es) = img.pc_to_slot(f.entry) else {
                continue;
            };
            let start_bid = entry_to_block[es];
            if start_bid == u32::MAX {
                continue;
            }
            let mut covered = false;
            for &oj in &block_owners[start_bid as usize] {
                if oj == fi || subsumed[oj] {
                    continue;
                }
                let parent = &functions[oj];
                if f.closed_static_cfg && !parent.closed_static_cfg {
                    continue;
                }
                let parent_strictly_better = parent.block_ids.len() > f.block_ids.len()
                    || (parent.block_ids.len() == f.block_ids.len()
                        && (!matches!(parent.origin, "address_taken" | "data_pointer")
                            || direct_call_targets.contains(&parent.entry)
                            || parent.entry < f.entry));
                if parent_strictly_better
                    && sorted_usize_is_subset(&f.block_ids, &parent.block_ids)
                {
                    covered = true;
                    break;
                }
            }
            if covered {
                subsumed[fi] = true;
                is_func_entry[es] = false;
                removed_entries.insert(f.entry);
            }
        }

        // Mark self-contained surviving roots as fallthrough-stop boundaries.
        for (fi, f) in functions.iter().enumerate() {
            if subsumed[fi] || unmatched_stack_ret[fi] {
                continue;
            }
            if let Some(es) = img.pc_to_slot(f.entry) {
                is_fallthrough_stop[es] = true;
            }
        }

        // Compact non-subsumed functions and re-close only those impacted by removed entries
        // or newly active fallthrough stops.
        let mut kept: Vec<AotFunction> = Vec::with_capacity(n_fns);
        for (fi, mut f) in functions.into_iter().enumerate() {
            if subsumed[fi] {
                continue;
            }
            let hits_ft_stop = f.block_ids.iter().any(|&bid| {
                let pc = blocks[bid].pc;
                pc != f.entry
                    && img
                        .pc_to_slot(pc)
                        .map_or(false, |s| is_fallthrough_stop[s])
            });
            let hits_removed = !removed_entries.is_empty()
                && f.tail_calls.iter().any(|&(_, t)| removed_entries.contains(&t));
            if hits_ft_stop || hits_removed {
                let (block_ids, calls, tails, indirect, unresolved, closed) = function_closure(
                    f.entry,
                    base,
                    num_slots,
                    &entry_to_block,
                    &blocks,
                    &is_func_entry,
                    &is_fallthrough_stop,
                    &mut dedup_scratch,
                );
                f.body_sha256 = if opts.compute_hashes {
                    body_hash(&block_ids, &blocks)
                } else {
                    [0u8; 32]
                };
                f.block_ids = block_ids;
                f.direct_calls = calls;
                f.tail_calls = tails;
                f.indirect_sites = indirect;
                f.unresolved_static_edges = unresolved;
                f.closed_static_cfg = closed;
            }
            kept.push(f);
        }
        functions = kept;

        // Pass 3: Shared-tail promotion for self-contained multi-owner join heads.
        let mut owner_count = vec![0u32; block_count];
        for f in &functions {
            for &bid in &f.block_ids {
                owner_count[bid] = owner_count[bid].saturating_add(1);
            }
        }
        let mut has_fewer_owner_pred = vec![false; block_count];
        for (pbid, blk) in blocks.iter().enumerate() {
            let pc_owners = owner_count[pbid];
            if pc_owners == 0 {
                continue;
            }
            for edge in &blk.successors {
                if !matches!(edge.kind, "branch" | "fallthrough") {
                    continue;
                }
                let Some(t) = edge.target else { continue };
                let Some(ts) = img.pc_to_slot(t) else { continue };
                let tbid = entry_to_block[ts];
                if tbid != u32::MAX && pc_owners < owner_count[tbid as usize] {
                    has_fewer_owner_pred[tbid as usize] = true;
                }
            }
        }

        let mut candidates: Vec<(usize, u32, usize)> = Vec::new();
        let mut cand_vis: Vec<usize> = Vec::with_capacity(64);
        for bid in 0..block_count {
            let oc = owner_count[bid] as usize;
            if oc < 2 || !has_fewer_owner_pred[bid] {
                continue;
            }
            let pc = blocks[bid].pc;
            let Some(slot) = img.pc_to_slot(pc) else {
                continue;
            };
            if is_func_entry[slot] {
                continue;
            }
            let (tail_insns, reaches_self, unmatched_ret, has_svc) = inspect_shared_tail_candidate(
                bid,
                &img,
                &entry_to_block,
                &blocks,
                &is_func_entry,
                &mut dedup_scratch,
                &mut cand_vis,
            );
            if reaches_self || unmatched_ret {
                continue;
            }
            let is_push_lr = block_starts_with_push_lr(&img, &blocks[bid]);
            if !is_push_lr && has_svc {
                continue;
            }
            let waste = (oc - 1).saturating_mul(tail_insns);
            let qualifies = if is_push_lr {
                tail_insns >= 8 && waste >= 32
            } else {
                tail_insns >= 12 && waste >= 64
            };
            if qualifies {
                candidates.push((waste, pc, bid));
            }
        }

        if !candidates.is_empty() {
            candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut covered_promoted = vec![false; block_count];
            let mut promoted_bids: Vec<(usize, u32)> = Vec::new();
            let mut is_promoted_bid = vec![false; block_count];
            for &(_, pc, bid) in &candidates {
                if covered_promoted[bid] {
                    continue;
                }
                let Some(slot) = img.pc_to_slot(pc) else {
                    continue;
                };
                if is_func_entry[slot] {
                    continue;
                }
                // Re-inspect against already-promoted tails so nested sub-tails are not double-counted.
                let oc = owner_count[bid] as usize;
                let (tail_insns, reaches_self, unmatched_ret, has_svc) =
                    inspect_shared_tail_candidate(
                        bid,
                        &img,
                        &entry_to_block,
                        &blocks,
                        &is_func_entry,
                        &mut dedup_scratch,
                        &mut cand_vis,
                    );
                let is_push_lr = block_starts_with_push_lr(&img, &blocks[bid]);
                let waste = (oc - 1).saturating_mul(tail_insns);
                let still_ok = !reaches_self
                    && !unmatched_ret
                    && (is_push_lr || !has_svc)
                    && if is_push_lr {
                        tail_insns >= 8 && waste >= 32
                    } else {
                        tail_insns >= 12 && waste >= 64
                    };
                if !still_ok {
                    continue;
                }
                is_func_entry[slot] = true;
                is_fallthrough_stop[slot] = true;
                is_promoted_bid[bid] = true;
                for &vbid in &cand_vis {
                    covered_promoted[vbid] = true;
                }
                promoted_bids.push((bid, pc));
            }

            if !promoted_bids.is_empty() {
                for f in &mut functions {
                    if f.block_ids.iter().any(|&b| is_promoted_bid[b]) {
                        let (block_ids, calls, tails, indirect, unresolved, closed) =
                            function_closure(
                                f.entry,
                                base,
                                num_slots,
                                &entry_to_block,
                                &blocks,
                                &is_func_entry,
                                &is_fallthrough_stop,
                                &mut dedup_scratch,
                            );
                        f.body_sha256 = if opts.compute_hashes {
                            body_hash(&block_ids, &blocks)
                        } else {
                            [0u8; 32]
                        };
                        f.block_ids = block_ids;
                        f.direct_calls = calls;
                        f.tail_calls = tails;
                        f.indirect_sites = indirect;
                        f.unresolved_static_edges = unresolved;
                        f.closed_static_cfg = closed;
                    }
                }
                for &(_, pc) in &promoted_bids {
                    let (block_ids, calls, tails, indirect, unresolved, closed) = function_closure(
                        pc,
                        base,
                        num_slots,
                        &entry_to_block,
                        &blocks,
                        &is_func_entry,
                        &is_fallthrough_stop,
                        &mut dedup_scratch,
                    );
                    let bhash = if opts.compute_hashes {
                        body_hash(&block_ids, &blocks)
                    } else {
                        [0u8; 32]
                    };
                    functions.push(AotFunction {
                        entry: pc,
                        end: None,
                        name: format!("shared_tail_{pc:08X}"),
                        origin: "shared_tail",
                        block_ids,
                        direct_calls: calls,
                        tail_calls: tails,
                        indirect_sites: indirect,
                        unresolved_static_edges: unresolved,
                        closed_static_cfg: closed,
                        body_sha256: bhash,
                    });
                }
            }
        }
    }

    let mut claimed = vec![false; block_count];
    for f in &functions {
        for &bid in &f.block_ids {
            claimed[bid] = true;
        }
    }

    let mut residue_scratch: Option<ClosureScratch> = None;
    for bid in 0..blocks.len() {
        if claimed[bid] {
            continue;
        }
        let scratch = residue_scratch.get_or_insert_with(|| ClosureScratch::new(block_count));
        let entry = blocks[bid].pc;
        if let Some(s) = img.pc_to_slot(entry) {
            is_func_entry[s] = true;
        }
        let (mut block_ids, calls, tails, indirect, unresolved, mut closed) = function_closure(
            entry,
            base,
            num_slots,
            &entry_to_block,
            &blocks,
            &is_func_entry,
            &is_fallthrough_stop,
            scratch,
        );
        if block_ids.is_empty() {
            block_ids.push(bid);
            closed = false;
        }
        for &id in &block_ids {
            claimed[id] = true;
        }
        let bhash = if opts.compute_hashes {
            body_hash(&block_ids, &blocks)
        } else {
            [0u8; 32]
        };
        functions.push(AotFunction {
            entry,
            end: None,
            name: format!("cfg_residue_{entry:08X}"),
            origin: "cfg_residue",
            block_ids,
            direct_calls: calls,
            tail_calls: tails,
            indirect_sites: indirect,
            unresolved_static_edges: unresolved,
            closed_static_cfg: closed,
            body_sha256: bhash,
        });
    }

    functions.sort_by_key(|f| f.entry);
    let unclaimed_blocks: Vec<usize> = (0..blocks.len()).filter(|&i| !claimed[i]).collect();
    let literal_words_count = flow.literal_data.iter().filter(|&&b| b).count();
    let total_ptrs = extra_roots.union(&raw_seed_roots).count();

    let (code_sha256, inventory_sha256, boundary_audit_sha256) = if opts.compute_hashes {
        (
            sha256_hex(code),
            sha256_hex(seed_csv.as_bytes()),
            sha256_hex(audit_csv.as_bytes()),
        )
    } else {
        (String::new(), String::new(), String::new())
    };

    let prog = AotProgram {
        base: text_addr,
        executable_size: text_size,
        code_sha256,
        inventory_sha256,
        boundary_audit_sha256,
        fixed_point_iterations: total_iters,
        literal_words_count,
        pointer_roots_count: flow.pointer_roots.len(),
        blocks,
        functions,
        unclaimed_blocks,
    };
    Ok((prog, total_ptrs))
}
