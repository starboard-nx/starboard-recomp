//! Core ARM32 -> AArch64 direct binary function emitter (`FnEmitter`).
//!
//! Emits directly into `A64ObjectBuilder` + reusable `ColdBuf` streams with
//! zero assembly-text formatting and zero external dependencies.

pub mod alu;
pub mod coalesce;
pub mod control;
pub mod frameless;
pub mod memory;
pub mod vfp;

use std::collections::{BTreeMap, BTreeSet, HashMap as StdHashMap, HashSet as StdHashSet};

use starboard_a64_elf::builder::{A64ObjectBuilder, LabelId, SymId};
use starboard_a64_elf::encode::*;
use starboard_a64_elf::fxhash::{
    fx_map, fx_map_cap, fx_set, fx_set_cap, FxHashMap as HashMap, FxHashSet as HashSet,
};

use crate::abi::*;
use crate::emit_ops::*;
use crate::helpers::{ShardHelper, ShardHelperTable};
use crate::ir::{EdgeKind, IrBlock, IrFunction, IrInsn, LiteralImage};
use crate::liveness::{
    analyze_function_liveness, find_self_killing_flag_blocks, instruction_effects_raw,
    InterproceduralFlags,
};
use crate::planner::{plan_function_resources_ex, FunctionPlan};
use crate::program_info::AsmProgramInfo;

/// Global codegen options for a shard compilation.
#[derive(Debug, Clone, Copy)]
pub struct EmitConfig {
    /// 0 = software VFP, 1 = native AArch64 VFP, 2 = native VFP + zero-aware fast paths.
    pub vfp_mode: u8,
    pub block_entry_hooks: bool,
    pub lean_stats: bool,
    pub fast_indirect: bool,
    pub omit_cpp_wrapper: bool,
    pub fold_literals: bool,
    /// Opt-in 500us guest-PC sampling profiler + per-function slow counters (off by default).
    pub sample_profile: bool,
    /// Enable zero-spill write-page cache (`wcache`; `--no-wcache` / `SM3DL_AOT_NO_WCACHE=1` disables).
    pub enable_wcache: bool,
    /// Outline zero-aware VFP arithmetic checks into `.cold` (default ON — settled B59 on native
    /// ARM64: inline `.cold` ZA inside loops + shared `Za*` helpers outside loops; `--no-za-outline`
    /// or `SM3DL_AOT_NO_ZA_OUTLINE=1` keeps checks inline in `.hot`).
    pub enable_za_outline: bool,
    /// Target runtime/plugin memory-write-observation & register ABI version (`3` = default ABI-v3,
    /// `4` = Phase-2A ABI-v4 with bit-0 tagged `mFlatRead` and unified `x21` `Sm3dlAotRunState`).
    pub abi_version: u32,
}

impl Default for EmitConfig {
    fn default() -> Self {
        Self {
            vfp_mode: 2,
            block_entry_hooks: false,
            lean_stats: true,
            fast_indirect: true,
            omit_cpp_wrapper: true,
            fold_literals: true,
            sample_profile: false,
            enable_wcache: true,
            enable_za_outline: true,
            abi_version: 3,
        }
    }
}

/// Shared immutable context across all functions in a shard.
pub struct ShardContext<'a> {
    pub cfg: EmitConfig,
    pub function_symbols: &'a StdHashMap<u32, String>,
    pub function_entries: &'a StdHashSet<u32>,
    pub external_entries: &'a StdHashSet<u32>,
    pub external_access: &'a StdHashMap<u32, ExternalAccess>,
    pub literal_image: Option<&'a LiteralImage<'a>>,
    pub callee_flags: Option<&'a InterproceduralFlags>,
    pub program_info: Option<&'a AsmProgramInfo>,
}

/// Chunk caps for `.text` hot/cold splitting (`hot + cold + 4 KiB align <= 836 KiB < 1 MiB`),
/// guaranteeing every hot-to-cold `b.cond`/`cbz`/`cbnz`/`adr` stays well within signed
/// `imm19`/`imm21` +-1 MiB reach with zero veneers while packing hot functions into pure
/// 4 KiB hot pages for Cortex-A57 L1 ITLB / L2 I-cache efficiency.
pub const CHUNK_HOT_CAP: usize = 384 * 1024;
pub const CHUNK_COLD_CAP: usize = 384 * 1024;
pub const CHUNK_TOTAL_CAP: usize = 832 * 1024;

pub struct ColdFdeInfo {
    pub fs: u32,
    pub omit_fp_lr: bool,
    pub save_pairs: Vec<(u32, bool, u8, Option<u8>)>,
}

pub struct DeferredLocalHelper {
    pub name: String,
    pub buf: ColdBuf,
}

pub struct DeferredColdEntry {
    pub cold_sym_name: Option<String>,
    pub cold_fde: Option<ColdFdeInfo>,
    pub buf: ColdBuf,
    pub extra_helpers: Vec<DeferredLocalHelper>,
}

impl DeferredColdEntry {
    pub fn byte_len_upper_bound(&self) -> usize {
        let mut total = self.buf.byte_len_upper_bound();
        for h in &self.extra_helpers {
            total += h.buf.byte_len_upper_bound();
        }
        total + 16
    }

    pub fn emit_into(self, obj: &mut A64ObjectBuilder) {
        if !self.buf.ops.is_empty() {
            let sym = self
                .cold_sym_name
                .as_deref()
                .map(|name| obj.define_local_func_sym(name));
            if let Some(ref fde) = self.cold_fde {
                obj.cfi_startproc();
                if fde.fs > 0 {
                    obj.cfi_def_cfa_offset(fde.fs);
                    if !fde.omit_fp_lr {
                        obj.cfi_offset(29, -(fde.fs as i32));
                        obj.cfi_offset(30, -((fde.fs - 8) as i32));
                    }
                    for &(off, is_d, r0, r1_opt) in &fde.save_pairs {
                        let base_reg = if is_d { 64 } else { 0 };
                        obj.cfi_offset(base_reg + r0 as u32, -((fde.fs - off) as i32));
                        if let Some(r1) = r1_opt {
                            obj.cfi_offset(base_reg + r1 as u32, -((fde.fs - (off + 8)) as i32));
                        }
                    }
                }
                self.buf.flush_into(obj);
                obj.cfi_endproc();
            } else {
                self.buf.flush_into_no_cfi(obj);
            }
            if let Some(s) = sym {
                obj.end_sym_size(s);
            }
        }
        for helper in self.extra_helpers {
            let hsym = obj.define_local_func_sym(&helper.name);
            helper.buf.flush_into_no_cfi(obj);
            obj.end_sym_size(hsym);
        }
    }
}

pub struct HotColdChunk {
    pub enabled: bool,
    pub hot_bytes: usize,
    pub cold_bytes: usize,
    pub entries: Vec<DeferredColdEntry>,
}

impl HotColdChunk {
    pub fn new() -> Self {
        Self {
            enabled: false,
            hot_bytes: 0,
            cold_bytes: 0,
            entries: Vec::new(),
        }
    }
}

/// Reusable scratch buffers carried across functions in a shard (zero per-fn Vec allocs).
pub struct ShardScratch {
    pub body: ColdBuf,
    pub cold: ColdBuf,
    pub helpers: ShardHelperTable,
    pub folded_literals: HashSet<u32>,
    pub hot_cold: HotColdChunk,
    sym_cache: HashMap<String, SymId>,
}

impl ShardScratch {
    pub fn new() -> Self {
        Self {
            body: ColdBuf::with_capacity(4096),
            cold: ColdBuf::with_capacity(2048),
            helpers: ShardHelperTable::new(),
            folded_literals: fx_set(),
            hot_cold: HotColdChunk::new(),
            sym_cache: fx_map(),
        }
    }

    /// Flush all deferred cold entries in the current chunk on a fresh 4 KiB page boundary.
    pub fn flush_cold_chunk(&mut self, obj: &mut A64ObjectBuilder) {
        if !self.hot_cold.entries.is_empty() {
            obj.align(4096);
            for entry in self.hot_cold.entries.drain(..) {
                entry.emit_into(obj);
            }
        }
        self.hot_cold.hot_bytes = 0;
        self.hot_cold.cold_bytes = 0;
    }

    pub fn intern_sym(&mut self, obj: &mut A64ObjectBuilder, name: &str) -> SymId {
        if let Some(&id) = self.sym_cache.get(name) {
            return id;
        }
        let id = obj.intern_sym(name);
        self.sym_cache.insert(name.to_string(), id);
        id
    }
}

// ---------------------------------------------------------------------------
// O(1) AArch64 binary instruction tracker for HW NZCV & [x21]/[x23] forwarding
// ---------------------------------------------------------------------------

#[inline]
pub fn insn_clobbers_nzcv(w: u32) -> bool {
    // ADDS/SUBS imm (includes CMP/CMN imm)
    if (w & 0x3F00_0000) == 0x3100_0000 { return true; }
    // ADDS/SUBS shifted or extended (includes CMP/CMN reg)
    if (w & 0x3F20_0000) == 0x2B00_0000 || (w & 0x3FE0_0000) == 0x2B20_0000 { return true; }
    // ANDS imm (includes TST imm)
    if (w & 0x7F80_0000) == 0x7200_0000 { return true; }
    // ANDS/BICS shifted (includes TST reg)
    if (w & 0x7F00_0000) == 0x6A00_0000 { return true; }
    // ADCS/SBCS
    if (w & 0x3FE0_FC00) == 0x3A00_0000 { return true; }
    // CCMP/CCMN
    if (w & 0x3FE0_0410) == 0x3A40_0000 { return true; }
    // FCMP/FCMPE
    if (w & 0xFF20_FC00) == 0x1E20_2000 { return true; }
    // MSR (only bit21=0 writes NZCV/sysregs; MRS 0xD53xxxxx only reads and preserves HW NZCV)
    if (w & 0xFFF0_0000) == 0xD510_0000 { return true; }
    // BR/BLR/RET
    if (w & 0xFE1F_FC1F) == 0xD61F_0000 { return true; }
    false
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum X3DeferredWord {
    Safe,
    AddX3Imm,
    Unsafe,
}

/// Rank 2A: Ultra-conservative AArch64 word classifier for intra-block sinking of
/// `stur x3, [x22, #-32]` (`mRangeGeneration` flush). Returns `Safe` only for
/// straight-line instructions proven never to branch/call/barrier/atomic, never to
/// read `[x22, #-32]` (or write `[x22, ...]`), never to write `x22`, and never to
/// read/write `x3`/`w3` (except `str x3, [fp_reg, #16]` stamping a fast-page entry).
#[inline]
fn classify_word_for_deferred_x3(w: u32) -> X3DeferredWord {
    let op0 = (w >> 25) & 0xF;
    match op0 {
        // Branches / Exception / System: only allow NZCV save/restore and NOP.
        0b1010 | 0b1011 => {
            if matches!(w, 0xD53B_4218 | 0xD51B_4218 | 0xD503_201F) {
                X3DeferredWord::Safe
            } else {
                X3DeferredWord::Unsafe
            }
        }
        // Data Processing - Immediate
        0b1000 | 0b1001 => {
            // `add x3, x3, #uimm12` (sh = 0): exact generation bump before the next `stur x3`.
            if (w & 0xFFC0_03FF) == 0x9100_0063 {
                return X3DeferredWord::AddX3Imm;
            }
            let rd = w & 0x1F;
            if rd == 3 || rd == 22 {
                return X3DeferredWord::Unsafe;
            }
            // MOVZ/MOVN/MOVK and ADR/ADRP have immediate bits in [9:5], not Rn.
            if (w & 0x1F80_0000) == 0x1280_0000 || (w & 0x1F00_0000) == 0x1000_0000 {
                return X3DeferredWord::Safe;
            }
            let rn = (w >> 5) & 0x1F;
            if rn == 3 {
                return X3DeferredWord::Unsafe;
            }
            // EXTR also reads Rm in [20:16].
            if (w & 0x1F80_0000) == 0x1380_0000 && ((w >> 16) & 0x1F) == 3 {
                return X3DeferredWord::Unsafe;
            }
            X3DeferredWord::Safe
        }
        // Data Processing - Register
        0b0101 | 0b1101 => {
            // CCMP/CCMN: bits [3:0] are NZCV imm (never writes a GPR).
            if (w & 0x3FE0_0410) == 0x3A40_0000 {
                let rn = (w >> 5) & 0x1F;
                let is_imm = (w & (1 << 11)) != 0;
                let rm = (w >> 16) & 0x1F;
                if rn == 3 || (!is_imm && rm == 3) {
                    return X3DeferredWord::Unsafe;
                }
                return X3DeferredWord::Safe;
            }
            let rd = w & 0x1F;
            let rn = (w >> 5) & 0x1F;
            if rd == 3 || rd == 22 || rn == 3 {
                return X3DeferredWord::Unsafe;
            }
            // 1-source DP (`rbit`/`rev`/`clz`) has opcode in [20:16], not Rm.
            if (w & 0x5FE0_0000) != 0x5AC0_0000 && ((w >> 16) & 0x1F) == 3 {
                return X3DeferredWord::Unsafe;
            }
            // 3-source DP (`madd`/`msub`/`smaddl`/`umaddl`) also reads Ra in [14:10].
            if (w & 0x1F00_0000) == 0x1B00_0000 && ((w >> 10) & 0x1F) == 3 {
                return X3DeferredWord::Unsafe;
            }
            X3DeferredWord::Safe
        }
        // Scalar FP & NEON
        0b0111 | 0b1111 => {
            // Scalar FP <-> GPR conversion / FMOV.
            if (w & 0x5F20_FC00) == 0x1E20_0000 {
                let rd = w & 0x1F;
                let rn = (w >> 5) & 0x1F;
                if rd == 3 || rd == 22 || rn == 3 {
                    return X3DeferredWord::Unsafe;
                }
                return X3DeferredWord::Safe;
            }
            // Vector copy / DUP / INS / UMOV / SMOV.
            if (w & 0x9F20_0400) == 0x0E00_0400 {
                let rd = w & 0x1F;
                let rn = (w >> 5) & 0x1F;
                if rd == 3 || rd == 22 || rn == 3 {
                    return X3DeferredWord::Unsafe;
                }
                return X3DeferredWord::Safe;
            }
            // Pure scalar FP arithmetic / compare / select or pure NEON bitwise ops (no GPR access).
            if (w & 0x5F00_0000) == 0x1E00_0000 || (w & 0x9F20_0000) == 0x0E20_0000 {
                return X3DeferredWord::Safe;
            }
            X3DeferredWord::Unsafe
        }
        // Loads and Stores
        0b0100 | 0b0110 | 0b1100 | 0b1110 => {
            // Reject all exclusives / ordered / atomics (`ldxr`/`stxr`/`ldaxr`/`stlxr`/etc.).
            if (w & 0x3F00_0000) == 0x0800_0000 {
                return X3DeferredWord::Unsafe;
            }
            // LDP / STP
            if (w & 0x3A00_0000) == 0x2800_0000 {
                let is_fp = (w & (1 << 26)) != 0;
                let rn = (w >> 5) & 0x1F;
                let rt = w & 0x1F;
                let rt2 = (w >> 10) & 0x1F;
                if rn == 3 || rn == 22 {
                    return X3DeferredWord::Unsafe;
                }
                if !is_fp && (rt == 3 || rt == 22 || rt2 == 3 || rt2 == 22) {
                    return X3DeferredWord::Unsafe;
                }
                return X3DeferredWord::Safe;
            }
            // Single-register LDR / STR / LDUR / STUR
            if (w & 0x3B00_0000) == 0x3800_0000 || (w & 0x3B00_0000) == 0x3900_0000 {
                let is_unsigned = (w & 0x0100_0000) != 0;
                let is_fp = (w & (1 << 26)) != 0;
                let opc = (w >> 22) & 3;
                let is_load = if is_fp { (opc & 1) != 0 } else { opc != 0 };
                let rn = (w >> 5) & 0x1F;
                let rt = w & 0x1F;
                if rn == 3 {
                    return X3DeferredWord::Unsafe;
                }
                if !is_unsigned {
                    if (w & 0x0020_0C00) == 0x0020_0800 {
                        // Register-offset load/store: `[rn, rm, ext #sh]`.
                        let rm = (w >> 16) & 0x1F;
                        if rm == 3 {
                            return X3DeferredWord::Unsafe;
                        }
                        if rn == 22 {
                            // Allow only unsigned-index reads of `mFastPageGroups[idx >= 0]`.
                            let opt = (w >> 13) & 7;
                            if !is_load || !matches!(opt, 2 | 3) {
                                return X3DeferredWord::Unsafe;
                            }
                        }
                    } else if (w & 0x0020_0C00) == 0x0000_0000 || (w & 0x0020_0400) == 0x0000_0400 {
                        // Unscaled LDUR/STUR or pre/post-index writeback: never touch x22 (protects [x22, #-32]).
                        if rn == 22 {
                            return X3DeferredWord::Unsafe;
                        }
                    } else {
                        return X3DeferredWord::Unsafe;
                    }
                } else if !is_load && rn == 22 {
                    return X3DeferredWord::Unsafe;
                }
                if !is_fp && is_load && (rt == 3 || rt == 22) {
                    return X3DeferredWord::Unsafe;
                }
                // Note: `!is_fp && !is_load && rt == 3 && rn != 22 && rn != 3` is `str x3, [fp, #16]`,
                // which stamps the fast-page WriteGeneration with the live bumped `x3` -> Safe!
                return X3DeferredWord::Safe;
            }
            X3DeferredWord::Unsafe
        }
        _ => X3DeferredWord::Unsafe,
    }
}

/// Rank 2A: Intra-block sinking of redundant `stur x3, [x22, #-32]` (`mRangeGeneration`) flushes.
///
/// Within a single straight-line basic-block segment, if store `S1` emits `stur x3, [x22, #-32]`
/// and a subsequent store `S2` emits `add x3, x3, #c2; stur x3, [x22, #-32]` with no intervening
/// branches-in (other than pure cold-return labels), no calls/barriers/atomics, and no reads/writes
/// of `x3` or `[x22, #-32]`, we delete `S1`'s hot `stur x3, [x22, #-32]` and insert a compensating
/// `stur x3, [x22, #-32]` at the entry of each per-instruction `.cold` slow-path stub jumped to
/// strictly between `S1` and `S2`. Every fast-path page stamp (`str x3, [fp, #16]`) remains intact
/// and every slow-path/fault/exit observes the exact same `mRangeGeneration` value.
fn sink_block_range_gen_flushes(
    body_ops: &mut Vec<ColdOp>,
    blk_body_start: usize,
    cold_ops: &mut Vec<ColdOp>,
    blk_cold_start: usize,
) {
    let stur_word = starboard_a64_elf::encode::enc_ldst_simm9(
        3,
        false,
        0,
        0,
        3,
        22,
        OFF_MEM_REL_RANGE_GEN as i64,
    )
    .unwrap();
    let body_slice = &body_ops[blk_body_start..];
    let mut stur_positions: Vec<usize> = Vec::new();
    for (i, &op) in body_slice.iter().enumerate() {
        if matches!(op, ColdOp::Word(w) if w == stur_word) {
            stur_positions.push(i);
        }
    }
    if stur_positions.len() < 2 {
        return;
    }

    let cold_slice = &cold_ops[blk_cold_start..];

    // Index all labels referenced in `body_slice` (`min_idx..=max_idx`) and in `cold_slice`.
    let mut hot_ref_span: HashMap<LabelId, (usize, usize)> = fx_map();
    for (i, &op) in body_slice.iter().enumerate() {
        let lbl_opt = match op {
            ColdOp::BLbl(l)
            | ColdOp::BlLbl(l)
            | ColdOp::BCondLbl(_, l)
            | ColdOp::CbzLbl(_, _, l)
            | ColdOp::CbnzLbl(_, _, l)
            | ColdOp::TbzLbl(_, _, l)
            | ColdOp::TbnzLbl(_, _, l)
            | ColdOp::AdrLbl(_, l)
            | ColdOp::AdrpLbl(_, l)
            | ColdOp::AddLo12Lbl(_, _, l) => Some(l),
            ColdOp::WordLabelDiff(t, b) => {
                for l in [t, b] {
                    hot_ref_span
                        .entry(l)
                        .and_modify(|e| { e.0 = e.0.min(i); e.1 = e.1.max(i); })
                        .or_insert((i, i));
                }
                None
            }
            _ => None,
        };
        if let Some(l) = lbl_opt {
            hot_ref_span
                .entry(l)
                .and_modify(|e| { e.0 = e.0.min(i); e.1 = e.1.max(i); })
                .or_insert((i, i));
        }
    }

    let mut cold_bind_pos: HashMap<LabelId, usize> = fx_map();
    let mut cold_refs: HashSet<LabelId> = fx_set();
    for (ci, &op) in cold_slice.iter().enumerate() {
        match op {
            ColdOp::Bind(l) => {
                cold_bind_pos.insert(l, ci);
            }
            ColdOp::BLbl(l)
            | ColdOp::BlLbl(l)
            | ColdOp::BCondLbl(_, l)
            | ColdOp::CbzLbl(_, _, l)
            | ColdOp::CbnzLbl(_, _, l)
            | ColdOp::TbzLbl(_, _, l)
            | ColdOp::TbnzLbl(_, _, l)
            | ColdOp::AdrLbl(_, l)
            | ColdOp::AdrpLbl(_, l)
            | ColdOp::AddLo12Lbl(_, _, l) => {
                cold_refs.insert(l);
            }
            ColdOp::WordLabelDiff(t, b) => {
                cold_refs.insert(t);
                cold_refs.insert(b);
            }
            _ => {}
        }
    }

    let mut delete_body_rel: Vec<usize> = Vec::new();
    let mut patch_cold_rel: Vec<usize> = Vec::new();
    let mut patched_cold_labels: HashSet<LabelId> = fx_set();

    for w in stur_positions.windows(2) {
        let pos1 = w[0];
        let pos2 = w[1];
        let mut ok = true;
        let mut seen_add_x3 = false;
        let mut pair_cold_lbls: Vec<(LabelId, usize)> = Vec::new();

        for i in (pos1 + 1)..pos2 {
            match body_slice[i] {
                ColdOp::Bind(l) => {
                    // Only pure cold-return `done_lbl`s may appear inside (pos1, pos2).
                    if hot_ref_span.contains_key(&l) || !cold_refs.contains(&l) {
                        ok = false;
                        break;
                    }
                }
                ColdOp::BCondLbl(_, l)
                | ColdOp::CbzLbl(_, _, l)
                | ColdOp::CbnzLbl(_, _, l)
                | ColdOp::TbzLbl(_, _, l)
                | ColdOp::TbnzLbl(_, _, l) => {
                    if seen_add_x3 {
                        ok = false;
                        break;
                    }
                    let Some(&ci) = cold_bind_pos.get(&l) else {
                        ok = false;
                        break;
                    };
                    // `l` must be exclusively entered from inside `(pos1, pos2)` (no outside hot
                    // refs, no cold refs, and no fallthrough from a preceding cold stub).
                    let &(min_r, max_r) = hot_ref_span.get(&l).unwrap();
                    if min_r <= pos1 || max_r >= pos2 || cold_refs.contains(&l) {
                        ok = false;
                        break;
                    }
                    // Verify zero fallthrough into `cold_slice[ci]`: preceding non-CFI op must
                    // be absent (`ci == 0`) or an unconditional terminator (`b`, `b_sym`, `ret`).
                    let mut prev_ok = true;
                    let mut p = ci;
                    while p > 0 {
                        p -= 1;
                        match cold_slice[p] {
                            ColdOp::CfiDefCfa(_)
                            | ColdOp::CfiOff(_, _)
                            | ColdOp::CfiRemember
                            | ColdOp::CfiRestore => continue,
                            ColdOp::BLbl(_) | ColdOp::BSym(_) | ColdOp::Word(0xD65F_03C0) => {
                                prev_ok = true;
                                break;
                            }
                            _ => {
                                prev_ok = false;
                                break;
                            }
                        }
                    }
                    if !prev_ok {
                        ok = false;
                        break;
                    }
                    if matches!(
                        cold_slice.get(ci + 1),
                        Some(ColdOp::DataWord(_) | ColdOp::WordLabelDiff(_, _) | ColdOp::Align(_))
                    ) {
                        ok = false;
                        break;
                    }
                    if !pair_cold_lbls.iter().any(|&(pl, _)| pl == l) {
                        pair_cold_lbls.push((l, ci));
                        if pair_cold_lbls.len() > 3 {
                            ok = false;
                            break;
                        }
                    }
                }
                ColdOp::Word(word) => match classify_word_for_deferred_x3(word) {
                    X3DeferredWord::Safe => {}
                    X3DeferredWord::AddX3Imm => {
                        if seen_add_x3 {
                            ok = false;
                            break;
                        }
                        seen_add_x3 = true;
                    }
                    X3DeferredWord::Unsafe => {
                        ok = false;
                        break;
                    }
                },
                _ => {
                    ok = false;
                    break;
                }
            }
        }

        if ok {
            delete_body_rel.push(pos1);
            for (l, ci) in pair_cold_lbls {
                if patched_cold_labels.insert(l) {
                    patch_cold_rel.push(ci);
                }
            }
        }
    }

    if delete_body_rel.is_empty() {
        return;
    }

    // Remove eliminated hot `stur x3, [x22, #-32]` words in a single linear pass.
    let mut del_idx = 0usize;
    let mut write_idx = blk_body_start;
    let old_len = body_ops.len();
    for read_idx in blk_body_start..old_len {
        if del_idx < delete_body_rel.len() && read_idx == blk_body_start + delete_body_rel[del_idx] {
            del_idx += 1;
            continue;
        }
        body_ops[write_idx] = body_ops[read_idx];
        write_idx += 1;
    }
    body_ops.truncate(write_idx);

    // Insert compensating `stur x3, [x22, #-32]` immediately after each patched cold `Bind(l)`.
    if !patch_cold_rel.is_empty() {
        patch_cold_rel.sort_unstable();
        let add_n = patch_cold_rel.len();
        let old_cold_len = cold_ops.len();
        let mut new_cold_tail = Vec::with_capacity((old_cold_len - blk_cold_start) + add_n);
        let mut p_idx = 0usize;
        for (ci, &op) in cold_ops[blk_cold_start..].iter().enumerate() {
            new_cold_tail.push(op);
            if p_idx < patch_cold_rel.len() && ci == patch_cold_rel[p_idx] {
                new_cold_tail.push(ColdOp::Word(stur_word));
                p_idx += 1;
            }
        }
        cold_ops.truncate(blk_cold_start);
        cold_ops.extend_from_slice(&new_cold_tail);
    }
}

#[inline]
fn inv_gpr(recent: &mut [u8; 15], host_reg: u32) {
    if host_reg < 31 {
        let h = host_reg as u8;
        for slot in recent.iter_mut() {
            if *slot == h {
                *slot = 0xFF;
            }
        }
    }
}

#[inline]
fn inv_vfp(recent: &mut [u8; 32], host_s: u32) {
    let h = host_s as u8;
    for slot in recent.iter_mut() {
        if *slot == h {
            *slot = 0xFF;
        }
    }
}

/// Sound O(1) update of `recent_gpr` (`[x21, #r*4]`) and `recent_vfp`
/// (`[x23, #76 + lane*4]` in ABI-v3; `[x21, #76 + lane*4]` in ABI-v4) for a single emitted word.
pub fn track_emitted_word(w: u32, recent_gpr: &mut [u8; 15], recent_vfp: &mut [u8; 32]) {
    track_emitted_word_for_abi(w, recent_gpr, recent_vfp, false);
}

pub fn track_emitted_word_for_abi(
    w: u32,
    recent_gpr: &mut [u8; 15],
    recent_vfp: &mut [u8; 32],
    abi_v4: bool,
) {
    let vfp_rn: u32 = if abi_v4 { 21 } else { 23 };
    let vfp_rn_bits: u32 = vfp_rn << 5; // 0x02A0 (v4) or 0x02E0 (v3)

    // 1. Exact unsigned-imm LDR/STR W on [x21, #off]
    let hi_ldst = w & 0xFFC0_03E0;
    if hi_ldst == 0xB940_02A0 {
        // ldr wRt, [x21, #off]
        let rt = w & 31;
        inv_gpr(recent_gpr, rt);
        let off = ((w >> 10) & 0xFFF) * 4;
        if off < 60 && (rt < 29 || rt == 31) {
            recent_gpr[(off / 4) as usize] = rt as u8;
        }
        return;
    }
    if hi_ldst == 0xB900_02A0 {
        // str wRt, [x21, #off]
        let rt = w & 31;
        let off = ((w >> 10) & 0xFFF) * 4;
        if off < 60 {
            recent_gpr[(off / 4) as usize] = if rt < 29 || rt == 31 { rt as u8 } else { 0xFF };
        } else if abi_v4 && off >= OFF_GUEST_VFP && off < OFF_GUEST_VFP + 128 {
            // ABI-v4: STR W to [x21, #76..203] (e.g. VMOV sN, rT) invalidates that VFP lane!
            recent_vfp[((off - OFF_GUEST_VFP) / 4) as usize] = 0xFF;
        }
        return;
    }
    // 2. Exact unsigned-imm LDR/STR S on [x21/x23, #off]
    if hi_ldst == (0xBD40_0000 | vfp_rn_bits) {
        let rt = w & 31;
        inv_vfp(recent_vfp, rt);
        let off = ((w >> 10) & 0xFFF) * 4;
        if off >= OFF_GUEST_VFP && off < OFF_GUEST_VFP + 128 {
            recent_vfp[((off - OFF_GUEST_VFP) / 4) as usize] = rt as u8;
        }
        return;
    }
    if hi_ldst == (0xBD00_0000 | vfp_rn_bits) {
        let rt = w & 31;
        let off = ((w >> 10) & 0xFFF) * 4;
        if off >= OFF_GUEST_VFP && off < OFF_GUEST_VFP + 128 {
            recent_vfp[((off - OFF_GUEST_VFP) / 4) as usize] = rt as u8;
        }
        return;
    }
    // CO-1c (ABI-v3): Exact unsigned-imm STR W on [x23, #off] (e.g. VMOV sN, rT or FPSCR write)
    // only invalidates the single written VFP lane instead of clearing all 32 `recent_vfp` entries.
    if !abi_v4 && hi_ldst == 0xB900_02E0 {
        let off = ((w >> 10) & 0xFFF) * 4;
        if off >= OFF_GUEST_VFP && off < OFF_GUEST_VFP + 128 {
            recent_vfp[((off - OFF_GUEST_VFP) / 4) as usize] = 0xFF;
        }
        return;
    }
    // 3. Exact signed-offset LDP/STP W on [x21, #off]
    if (w & 0xFFC0_03E0) == 0x2940_02A0 || (w & 0xFFC0_03E0) == 0x2900_02A0 {
        let is_load = (w & (1 << 22)) != 0;
        let rt1 = w & 31;
        let rt2 = (w >> 10) & 31;
        let imm7 = (((w >> 15) & 0x7F) as i32) << 25 >> 25;
        let off = imm7 * 4;
        if is_load {
            inv_gpr(recent_gpr, rt1);
            inv_gpr(recent_gpr, rt2);
        }
        if off >= 0 && off < 60 {
            let r0 = (off / 4) as usize;
            recent_gpr[r0] = if rt1 < 29 || rt1 == 31 { rt1 as u8 } else { 0xFF };
            if r0 + 1 < 15 {
                recent_gpr[r0 + 1] = if rt2 < 29 || rt2 == 31 { rt2 as u8 } else { 0xFF };
            }
        } else if abi_v4
            && !is_load
            && off + 8 > OFF_GUEST_VFP as i32
            && off < (OFF_GUEST_VFP + 128) as i32
        {
            // ABI-v4: STP W to [x21, #76..203] (e.g. VMOV dM, rLo, rHi) invalidates written lanes!
            let l0 = (off - OFF_GUEST_VFP as i32) / 4;
            if l0 >= 0 && (l0 as usize) < 32 {
                recent_vfp[l0 as usize] = 0xFF;
            }
            if l0 + 1 >= 0 && ((l0 + 1) as usize) < 32 {
                recent_vfp[(l0 + 1) as usize] = 0xFF;
            }
        }
        return;
    }
    // 4. Exact signed-offset LDP/STP S on [x21/x23, #off]
    if (w & 0xFFC0_03E0) == (0x2D40_0000 | vfp_rn_bits)
        || (w & 0xFFC0_03E0) == (0x2D00_0000 | vfp_rn_bits)
    {
        let is_load = (w & (1 << 22)) != 0;
        let rt1 = w & 31;
        let rt2 = (w >> 10) & 31;
        let imm7 = (((w >> 15) & 0x7F) as i32) << 25 >> 25;
        let off = imm7 * 4;
        if is_load {
            inv_vfp(recent_vfp, rt1);
            inv_vfp(recent_vfp, rt2);
        }
        if off >= OFF_GUEST_VFP as i32 && off < (OFF_GUEST_VFP + 128) as i32 {
            let l0 = ((off - OFF_GUEST_VFP as i32) / 4) as usize;
            recent_vfp[l0] = rt1 as u8;
            if l0 + 1 < 32 {
                recent_vfp[l0 + 1] = rt2 as u8;
            }
        }
        return;
    }
    // 5. Any store to [x21/x23, #off] (e.g. STR W / STP W / STUR X / STR D) invalidates cache conservatively.
    let rn = (w >> 5) & 31;
    // NOP / DMB / MSR / CMP / CMN / TST / CCMP / CCMN / FCMP / FCMPE write no GPR/FP dst
    if w == INSN_NOP
        || (w & 0xFFFF_F0FF) == 0xD503_30BF
        || (w & 0xFFF0_0000) == 0xD510_0000
        || (w & 0x3FE0_0410) == 0x3A40_0000
        || (w & 0xFF20_FC00) == 0x1E20_2000
    {
        return;
    }
    // Branches / calls -> clear both
    if (w & 0xFE1F_FC1F) == 0xD61F_0000 {
        *recent_gpr = [0xFF; 15];
        *recent_vfp = [0xFF; 32];
        return;
    }
    // Load/store space: bits [27:25] = x10x (0x0A000000 mask -> bit27=1, bit25=0)
    if (w & 0x0A00_0000) == 0x0800_0000 {
        let is_fp = (w & (1 << 26)) != 0;
        let is_pair = (w & 0x3A00_0000) == 0x2800_0000;
        if is_pair {
            let is_load = (w & (1 << 22)) != 0;
            let mode = (w >> 23) & 3;
            if mode == 1 || mode == 3 {
                inv_gpr(recent_gpr, rn);
            }
            if is_load {
                let rt1 = w & 31;
                let rt2 = (w >> 10) & 31;
                if is_fp {
                    inv_vfp(recent_vfp, rt1);
                    inv_vfp(recent_vfp, rt2);
                } else {
                    inv_gpr(recent_gpr, rt1);
                    inv_gpr(recent_gpr, rt2);
                }
            } else {
                if rn == 21 { *recent_gpr = [0xFF; 15]; }
                if rn == vfp_rn { *recent_vfp = [0xFF; 32]; }
            }
            return;
        }
        // Single load/store (uimm, simm9, reg)
        let opc = (w >> 22) & 3;
        let is_store = if is_fp { (opc & 1) == 0 } else { opc == 0 };
        if is_store {
            if rn == 21 { *recent_gpr = [0xFF; 15]; }
            if rn == vfp_rn { *recent_vfp = [0xFF; 32]; }
            // Check pre/post-index writeback on simm9
            if (w & 0x3B20_0400) == 0x3800_0400 {
                inv_gpr(recent_gpr, rn);
            }
        } else {
            let rt = w & 31;
            if is_fp {
                inv_vfp(recent_vfp, rt);
            } else {
                inv_gpr(recent_gpr, rt);
            }
            if (w & 0x3B20_0400) == 0x3800_0400 {
                inv_gpr(recent_gpr, rn);
            }
        }
        return;
    }
    // Scalar FP / SIMD space: bits [28:25] == 0b1111 or 0b0111
    if (w & 0x0E00_0000) == 0x0E00_0000 {
        let rd = w & 31;
        // FP -> GPR: FMOV w/x, s/d or FCVTZS/FCVTZU w/x, s/d: (w & 0x7F20_FC00) == 0x1E20_0000 with opcode in {0,1,6}
        if (w & 0x7F20_FC00) == 0x1E20_0000 {
            let op = (w >> 16) & 7;
            if matches!(op, 0 | 1 | 6) {
                inv_gpr(recent_gpr, rd);
                return;
            }
        }
        inv_vfp(recent_vfp, rd);
        return;
    }
    // General GPR instruction (ALU, shift, mul, csel, movw, mrs, etc.)
    let rd = w & 31;
    inv_gpr(recent_gpr, rd);
}

/// Checked hot instruction stream (isomorphic to Python `self._emit(...)`).
pub struct HotStream<'a> {
    body: &'a mut ColdBuf,
    hw_nzcv_valid: &'a mut bool,
    hw_nz_valid: &'a mut bool,
    nzcv_in_hw_only: &'a mut bool,
    hw_cond_test: &'a mut Option<(u32, u32, u32)>,
    touched_w24: &'a mut bool,
    recent_gpr: &'a mut [u8; 15],
    recent_vfp: &'a mut [u8; 32],
    overwrite_all_nzcv: bool,
    abi_v4: bool,
}

impl<'a> HotStream<'a> {
    #[inline]
    fn flush_nzcv_for_branch(&mut self) {
        if *self.hw_nzcv_valid || *self.hw_nz_valid {
            if self.overwrite_all_nzcv {
                *self.nzcv_in_hw_only = false;
            } else if *self.nzcv_in_hw_only {
                self.body.mrs_nzcv(24);
                *self.touched_w24 = true;
                *self.nzcv_in_hw_only = false;
            }
            *self.hw_nzcv_valid = false;
            *self.hw_nz_valid = false;
        }
        *self.hw_cond_test = None;
        *self.recent_gpr = [0xFF; 15];
        *self.recent_vfp = [0xFF; 32];
    }
}

impl<'a> EmitA64 for HotStream<'a> {
    #[inline]
    fn word(&mut self, w: u32) {
        let clobbers = insn_clobbers_nzcv(w);
        if clobbers && (*self.hw_nzcv_valid || *self.hw_nz_valid) {
            if self.overwrite_all_nzcv {
                *self.nzcv_in_hw_only = false;
            } else if *self.nzcv_in_hw_only {
                self.body.mrs_nzcv(24);
                *self.touched_w24 = true;
                *self.nzcv_in_hw_only = false;
            }
            *self.hw_nzcv_valid = false;
            *self.hw_nz_valid = false;
        }
        if self.hw_cond_test.is_some()
            && (clobbers
                || (w & 31) == 24
                || (((w >> 10) & 31) == 24 && (w & 0x3A00_0000) == 0x2800_0000))
        {
            *self.hw_cond_test = None;
        }
        track_emitted_word_for_abi(w, self.recent_gpr, self.recent_vfp, self.abi_v4);
        self.body.word(w);
    }
    #[inline] fn bind(&mut self, lbl: LabelId) { self.flush_nzcv_for_branch(); self.body.bind(lbl); }
    #[inline] fn b_lbl(&mut self, lbl: LabelId) { self.flush_nzcv_for_branch(); self.body.b_lbl(lbl); }
    #[inline] fn bl_lbl(&mut self, lbl: LabelId) { self.flush_nzcv_for_branch(); self.body.bl_lbl(lbl); }
    #[inline] fn b_cond_lbl(&mut self, cond: u32, lbl: LabelId) { self.flush_nzcv_for_branch(); self.body.b_cond_lbl(cond, lbl); }
    #[inline] fn cbz_lbl(&mut self, sf: u32, rt: u32, lbl: LabelId) { self.flush_nzcv_for_branch(); self.body.cbz_lbl(sf, rt, lbl); }
    #[inline] fn cbnz_lbl(&mut self, sf: u32, rt: u32, lbl: LabelId) { self.flush_nzcv_for_branch(); self.body.cbnz_lbl(sf, rt, lbl); }
    #[inline] fn tbz_lbl(&mut self, rt: u32, bit: u32, lbl: LabelId) { self.flush_nzcv_for_branch(); self.body.tbz_lbl(rt, bit, lbl); }
    #[inline] fn tbnz_lbl(&mut self, rt: u32, bit: u32, lbl: LabelId) { self.flush_nzcv_for_branch(); self.body.tbnz_lbl(rt, bit, lbl); }
    #[inline] fn adr_lbl(&mut self, rd: u32, lbl: LabelId) { inv_gpr(self.recent_gpr, rd); self.body.adr_lbl(rd, lbl); }
    #[inline] fn adrp_lbl(&mut self, rd: u32, lbl: LabelId) { inv_gpr(self.recent_gpr, rd); self.body.adrp_lbl(rd, lbl); }
    #[inline] fn add_lo12_lbl(&mut self, rd: u32, rn: u32, lbl: LabelId) { inv_gpr(self.recent_gpr, rd); self.body.add_lo12_lbl(rd, rn, lbl); }
    #[inline] fn data_word(&mut self, w: u32) { self.body.data_word(w); }
    #[inline] fn word_label_diff(&mut self, t: LabelId, b: LabelId) { self.body.word_label_diff(t, b); }
    #[inline] fn b_sym(&mut self, sym: SymId) { self.flush_nzcv_for_branch(); self.body.b_sym(sym); }
    #[inline] fn bl_sym(&mut self, sym: SymId) { self.flush_nzcv_for_branch(); self.body.bl_sym(sym); }
    #[inline] fn adrp_sym(&mut self, rd: u32, sym: SymId) { inv_gpr(self.recent_gpr, rd); self.body.adrp_sym(rd, sym); }
    #[inline] fn add_lo12_sym(&mut self, rd: u32, rn: u32, sym: SymId) { inv_gpr(self.recent_gpr, rd); self.body.add_lo12_sym(rd, rn, sym); }
    #[inline] fn align(&mut self, a: usize) { self.body.align(a); }
    #[inline] fn cfi_def_cfa_offset(&mut self, off: u32) { self.body.cfi_def_cfa_offset(off); }
    #[inline] fn cfi_offset(&mut self, reg: u32, off: i32) { self.body.cfi_offset(reg, off); }
    #[inline] fn cfi_remember_state(&mut self) { self.body.cfi_remember_state(); }
    #[inline] fn cfi_restore_state(&mut self) { self.body.cfi_restore_state(); }
}

// ---------------------------------------------------------------------------
// rcache & nz_only_hw scanners (exact port of whole_aot_aarch64_asm.py)
// ---------------------------------------------------------------------------

/// CS-1: Find unconditional single-precision VFP producer PCs writing an unpromoted lane `dst`
/// that is read by a following VFP op (possibly across pure integer ALU ops) before `recent_vfp`
/// is cleared by a branch, call, memory op, or overwrite.
fn compute_vfp_recent_useful_pcs(
    insns: &[IrInsn],
    vfp_map: &[Option<u8>; 32],
) -> HashSet<u32> {
    let mut out = fx_set();
    let n = insns.len();
    for i in 0..n.saturating_sub(1) {
        let raw = insns[i].raw;
        if (raw >> 28) != 0xE {
            continue;
        }
        let dst = if (raw & 0x0FF0_0F7F) == 0x0E00_0A10 {
            // CV-4: `VMOV sN, rT` writing an unpromoted lane read by a following VFP op.
            ((((raw >> 16) & 0xF) * 2) + ((raw >> 7) & 1)) as usize
        } else if (raw & 0xFF3F_0F00) == 0xED1F_0A00 {
            // CW-2: Folded `VLDR.32 sN, [pc, #±imm]` writing an unpromoted lane read by a following VFP op.
            ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as usize
        } else if (raw & 0x0F00_0F10) == 0x0E00_0A00 {
            let unary = raw & 0x0FBF_0FD0;
            let ternary = raw & 0x0FB0_0F50;
            let is_producer = matches!(
                unary,
                0x0EB0_0AC0 | 0x0EB1_0A40 | 0x0EB8_0AC0 | 0x0EB8_0A40 | 0x0EBC_0AC0 | 0x0EBD_0AC0 | 0x0EB1_0AC0
            ) || matches!(
                ternary,
                0x0E00_0A00
                    | 0x0E00_0A40
                    | 0x0E10_0A40
                    | 0x0E10_0A00
                    | 0x0E20_0A00
                    | 0x0E20_0A40
                    | 0x0E30_0A00
                    | 0x0E30_0A40
                    | 0x0E80_0A00
            );
            if !is_producer {
                continue;
            }
            ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as usize
        } else {
            continue;
        };
        if vfp_map[dst].is_some() {
            continue;
        }
        for ins in &insns[i + 1..n] {
            let r = ins.raw;
            if (r >> 28) != 0xE {
                break;
            }
            // Pure integer ALU (no branches, no memory, no flagless-clobbering calls) leaves s0..s4 live.
            if matches!(r & 0x0FF0_0000, 0x0300_0000 | 0x0340_0000) {
                if ((r >> 12) & 0xF) == 15 {
                    break;
                }
                continue;
            }
            if ((r >> 26) & 3) == 0 && (r & 0x0190_0000) != 0x0100_0000 {
                let is_imm = (r & (1 << 25)) != 0;
                let is_plain_dp = is_imm || (r & 0x90) != 0x90;
                let is_mul = !is_imm && (r & 0x0FC0_00F0) == 0x0000_0090;
                if is_plain_dp || is_mul {
                    let rd = if is_mul { (r >> 16) & 0xF } else { (r >> 12) & 0xF };
                    if rd == 15 && (is_mul || !matches!((r >> 21) & 0xF, 0x8..=0xB)) {
                        break;
                    }
                    continue;
                }
                break;
            }
            // VSTR.32 sD, [rn, #off]
            if (r & 0x0F30_0F00) == 0x0D00_0A00 {
                let lane = ((((r >> 12) & 0xF) * 2) + ((r >> 22) & 1)) as usize;
                if lane == dst {
                    out.insert(insns[i].pc);
                }
                break;
            }
            // VMOV sN, rT to a different lane (leaves s0/s1 available when paired).
            if (r & 0x0FF0_0F7F) == 0x0E00_0A10 {
                let lane = ((((r >> 16) & 0xF) * 2) + ((r >> 7) & 1)) as usize;
                if lane == dst {
                    break;
                }
                continue;
            }
            // VMOV rT, sN (reads sN without clobbering s0..s4)
            if (r & 0x0FF0_0F7F) == 0x0E10_0A10 {
                let lane = ((((r >> 16) & 0xF) * 2) + ((r >> 7) & 1)) as usize;
                if lane == dst {
                    out.insert(insns[i].pc);
                    break;
                }
                continue;
            }
            // VMOV.F32 sD, sM
            if (r & 0x0FBF_0FD0) == 0x0EB0_0A40 {
                let src = (((r & 0xF) * 2) + ((r >> 5) & 1)) as usize;
                if src == dst {
                    out.insert(insns[i].pc);
                }
                break;
            }
            // Scalar binary32 VFP consumer
            if (r & 0x0F00_0F10) == 0x0E00_0A00 {
                let ru = r & 0x0FBF_0FD0;
                let rt = r & 0x0FB0_0F50;
                let d = ((((r >> 12) & 0xF) * 2) + ((r >> 22) & 1)) as usize;
                let l = ((((r >> 16) & 0xF) * 2) + ((r >> 7) & 1)) as usize;
                let rm = (((r & 0xF) * 2) + ((r >> 5) & 1)) as usize;
                let reads_dst = if matches!(
                    ru,
                    0x0EB0_0AC0 | 0x0EB1_0A40 | 0x0EB8_0AC0 | 0x0EB8_0A40 | 0x0EBC_0AC0 | 0x0EBD_0AC0 | 0x0EB1_0AC0
                ) {
                    rm == dst
                } else if matches!(ru, 0x0EB4_0A40 | 0x0EB4_0AC0) {
                    d == dst || rm == dst
                } else if matches!(rt, 0x0E00_0A00 | 0x0E00_0A40 | 0x0E10_0A40 | 0x0E10_0A00) {
                    l == dst || rm == dst || d == dst
                } else if matches!(rt, 0x0E20_0A00 | 0x0E20_0A40 | 0x0E30_0A00 | 0x0E30_0A40 | 0x0E80_0A00) {
                    l == dst || rm == dst
                } else {
                    false
                };
                if reads_dst {
                    out.insert(insns[i].pc);
                }
                break;
            }
            break;
        }
    }
    out
}

#[inline]
pub fn rcache_delta_ok(size: u32, delta: i32) -> bool {
    if delta < -256 || delta + size as i32 > 512 {
        return false;
    }
    if delta < 0 || size == 1 {
        return true;
    }
    ((delta as u32) & (size - 1)) == 0 || delta <= 255
}

/// BE1b: True for stack-pop return `LDR{cond} pc, [sp], #imm`
/// (`cond != 0xF, L=1, B=0, I=0, P=0, U=1, W=0, rn=13, rd=15, imm>=4`).
#[inline]
pub fn is_ldr_pc_stack_pop(raw: u32) -> bool {
    (raw >> 28) != 0xF && (raw & 0x0FFF_F000) == 0x049D_F000 && (raw & 0xFFF) >= 4
}

/// AH3: Conservative detector for ARM32 instructions that may execute a guest memory write
/// (used to compute the `x3_need` backward fixed-point for hoisted `mRangeGeneration`).
#[inline]
fn is_store_insn(raw: u32) -> bool {
    let top = (raw >> 26) & 3;
    match top {
        // STR / STRB (imm or reg), excluding media insns (bit25=1 & bit4=1)
        1 => (raw & (1 << 20)) == 0 && (raw & 0x0200_0010) != 0x0200_0010,
        // STM / PUSH (bit25=0, bit20=0)
        2 => (raw & 0x0210_0000) == 0,
        // VSTR / VSTM / VPUSH (coproc 10/11, bit25=0, bit20=0)
        3 => (raw & 0x0210_0E00) == 0x0000_0A00,
        // CG2: STRH (op=1, 0xB0), STRD (op=3, 0xF0), STREX* / SWP* (bit24=1 & bits[6:5]==00, 0x90);
        // excludes MUL/MLA (bit24=0) and pre-indexed LDRD (op=2, 0xD0, bit24=1)!
        _ => (raw & 0x0210_0090) == 0x0000_0090
            && ((raw & 0x20) != 0 || (raw & 0x0100_0060) == 0x0100_0000),
    }
}

pub fn emit_a64_ldr_imm<E: EmitA64 + ?Sized>(
    out: &mut E,
    rt: u32,
    base: u32,
    size: u32,
    delta: i32,
    signed: bool,
    is_fp: bool,
) -> bool {
    if delta < -256 || delta + size as i32 > 0xFFF {
        return false;
    }
    if is_fp {
        if delta < 0 {
            match size {
                4 => { out.ldur_s(rt, base, delta); true }
                8 => { out.ldur_d(rt, base, delta); true }
                _ => false,
            }
        } else {
            let u = delta as u32;
            match size {
                4 if (u & 3) == 0 => { out.ldr_s(rt, base, u); true }
                4 if delta <= 255 => { out.ldur_s(rt, base, delta); true }
                8 if (u & 7) == 0 => { out.ldr_d(rt, base, u); true }
                8 if delta <= 255 => { out.ldur_d(rt, base, delta); true }
                _ => false,
            }
        }
    } else if delta < 0 {
        match size {
            1 => { if signed { out.ldursb_w(rt, base, delta); } else { out.ldur_b(rt, base, delta); } true }
            2 => { if signed { out.ldursh_w(rt, base, delta); } else { out.ldurh(rt, base, delta); } true }
            4 => { out.ldur_w(rt, base, delta); true }
            8 => { out.ldur_x(rt, base, delta); true }
            _ => false,
        }
    } else {
        let u = delta as u32;
        match size {
            1 => { if signed { out.ldrsb_w(rt, base, u); } else { out.ldrb(rt, base, u); } true }
            2 if (u & 1) == 0 => { if signed { out.ldrsh_w(rt, base, u); } else { out.ldrh(rt, base, u); } true }
            2 if delta <= 255 => { if signed { out.ldursh_w(rt, base, delta); } else { out.ldurh(rt, base, delta); } true }
            4 if (u & 3) == 0 => { out.ldr_w(rt, base, u); true }
            4 if delta <= 255 => { out.ldur_w(rt, base, delta); true }
            8 if (u & 7) == 0 => { out.ldr_x(rt, base, u); true }
            8 if delta <= 255 => { out.ldur_x(rt, base, delta); true }
            _ => false,
        }
    }
}

pub fn emit_a64_str_imm<E: EmitA64 + ?Sized>(
    out: &mut E,
    rt: u32,
    base: u32,
    size: u32,
    delta: i32,
    is_fp: bool,
) -> bool {
    if delta < -256 || delta + size as i32 > 0xFFF {
        return false;
    }
    if is_fp {
        if delta < 0 {
            match size {
                4 => { out.stur_s(rt, base, delta); true }
                8 => { out.stur_d(rt, base, delta); true }
                _ => false,
            }
        } else {
            let u = delta as u32;
            match size {
                4 if (u & 3) == 0 => { out.str_s(rt, base, u); true }
                4 if delta <= 255 => { out.stur_s(rt, base, delta); true }
                8 if (u & 7) == 0 => { out.str_d(rt, base, u); true }
                8 if delta <= 255 => { out.stur_d(rt, base, delta); true }
                _ => false,
            }
        }
    } else if delta < 0 {
        match size {
            1 => { out.stur_b(rt, base, delta); true }
            2 => { out.sturh(rt, base, delta); true }
            4 => { out.stur_w(rt, base, delta); true }
            8 => { out.stur_x(rt, base, delta); true }
            _ => false,
        }
    } else {
        let u = delta as u32;
        match size {
            1 => { out.strb(rt, base, u); true }
            2 if (u & 1) == 0 => { out.strh(rt, base, u); true }
            2 if delta <= 255 => { out.sturh(rt, base, delta); true }
            4 if (u & 3) == 0 => { out.str_w(rt, base, u); true }
            4 if delta <= 255 => { out.stur_w(rt, base, delta); true }
            8 if (u & 7) == 0 => { out.str_x(rt, base, u); true }
            8 if delta <= 255 => { out.stur_x(rt, base, delta); true }
            _ => false,
        }
    }
}

#[derive(Clone, Copy)]
enum CacheEvent {
    Access {
        pc: u32,
        rn: u8,
        off: i32,
        sz: u32,
        post_shift: i32,
        clobbers: u16,
        allow_seed: bool,
        is_block_op: bool,
    },
    Shift {
        rn: u8,
        delta: i32,
    },
    /// AW1c: Write block op (`STM`/`PUSH`/`VSTM`/`VPUSH`) that can seed `rcache` at zero extra
    /// cost (`x15`/`w16`) without counting as a read hit for an earlier `LDR`.
    SeedOnly {
        pc: u32,
        rn: u8,
        post_off: i32,
        post_shift: i32,
    },
    Clobber(u16),
    ClearAll,
}

#[inline]
fn cache_event_hits(cur_rn: u8, cur_off: i32, rn: u8, off: i32, sz: u32, is_block_op: bool) -> bool {
    if cur_rn != rn {
        return false;
    }
    if off == i32::MIN {
        // AS3b: Register-indexed `[rn, rm{, shift #amt}]` hits iff cache is anchored at `(rn, 0)`.
        return cur_off == 0;
    }
    let delta = off - cur_off;
    if is_block_op {
        if delta >= 0 {
            delta <= 512 && (delta as u32) + sz <= 4096
        } else {
            (-delta) <= 512 && sz <= 4096
        }
    } else {
        rcache_delta_ok(sz, delta)
    }
}

/// BR2 + BS4b: Track unconditional `MOV{S} Rd, Rm` copy aliases (symmetric, `delta == 0`) and
/// `ADD{S}/SUB{S} Rd, Rm, #imm` affine aliases (`rd == base + delta`) within a basic block so
/// accesses like `MOV r4, r0; LDR r0, [r0, #8]` AND `ADD r1, r4, #8; VLDM r1, {s0, s1}`
/// (`#8 0x001D4034`) seed and hit `rcache`/`wcache` under the surviving base register `r4`.
#[inline]
fn unlink_copy_alias(aliases: &mut [u8; 15], alias_mask: &mut u16, r: u8) {
    if r < 15 && (*alias_mask & (1u16 << r)) != 0 {
        let o = aliases[r as usize];
        aliases[o as usize] = 0xFF;
        aliases[r as usize] = 0xFF;
        *alias_mask &= !((1u16 << r) | (1u16 << o));
    }
}

#[inline]
fn invalidate_affine_reg(
    affine: &mut [Option<(u8, i32)>; 15],
    affine_mask: &mut u16,
    r: u8,
) {
    if *affine_mask == 0 || r >= 15 {
        return;
    }
    if (*affine_mask & (1u16 << r)) != 0 {
        affine[r as usize] = None;
        *affine_mask &= !(1u16 << r);
    }
    let mut m = *affine_mask;
    while m != 0 {
        let i = m.trailing_zeros() as usize;
        m &= m - 1;
        if let Some((base, _)) = affine[i] {
            if base == r {
                affine[i] = None;
                *affine_mask &= !(1u16 << i);
            }
        }
    }
}

fn step_cache_aliases(
    aliases: &mut [u8; 15],
    alias_mask: &mut u16,
    affine: &mut [Option<(u8, i32)>; 15],
    affine_mask: &mut u16,
    raw: u32,
) {
    if (raw & 0x0F00_0000) == 0x0A00_0000 && (raw >> 28) != 0xF {
        return; // branch: no GPR writes
    }
    if (raw >> 28) != 0xE {
        if *alias_mask != 0 {
            aliases.fill(0xFF);
            *alias_mask = 0;
        }
        if *affine_mask != 0 {
            affine.fill(None);
            *affine_mask = 0;
        }
        return;
    }
    if (raw & 0xFFEF_0FF0) == 0xE1A0_0000 {
        let rd = ((raw >> 12) & 0xF) as u8;
        let rm = (raw & 0xF) as u8;
        if rd < 15 && rm < 15 && rd != rm {
            unlink_copy_alias(aliases, alias_mask, rd);
            invalidate_affine_reg(affine, affine_mask, rd);
            if aliases[rm as usize] == 0xFF {
                aliases[rd as usize] = rm;
                aliases[rm as usize] = rd;
                *alias_mask |= (1u16 << rd) | (1u16 << rm);
            }
            if let Some((base, d)) = affine[rm as usize] {
                if base != rd {
                    affine[rd as usize] = Some((base, d));
                    *affine_mask |= 1u16 << rd;
                }
            }
            return;
        }
    }
    // BS4b: Unconditional `ADD{S}/SUB{S} Rd, Rn, #imm` (with `rd != rn`).
    if (raw & 0xFFE0_0000) == 0xE280_0000 || (raw & 0xFFE0_0000) == 0xE240_0000 {
        let is_add = (raw & 0x0080_0000) != 0;
        let rn = ((raw >> 16) & 0xF) as u8;
        let rd = ((raw >> 12) & 0xF) as u8;
        let rot = ((raw >> 8) & 0xF) * 2;
        let imm = (raw & 0xFF).rotate_right(rot);
        if rd < 15 && rn < 15 && rd != rn && imm > 0 && imm <= 2048 {
            let step = if is_add { imm as i32 } else { -(imm as i32) };
            let root = if let Some((b0, d0)) = affine[rn as usize] {
                let nd = d0 + step;
                if b0 != rd && (-2048..=2048).contains(&nd) {
                    Some((b0, nd))
                } else {
                    Some((rn, step))
                }
            } else if aliases[rn as usize] < 15 && aliases[rn as usize] != rd {
                let alt = aliases[rn as usize];
                if rn <= 3 && (4..=11).contains(&alt) {
                    Some((alt, step))
                } else {
                    Some((rn, step))
                }
            } else {
                Some((rn, step))
            };
            unlink_copy_alias(aliases, alias_mask, rd);
            invalidate_affine_reg(affine, affine_mask, rd);
            affine[rd as usize] = root;
            if root.is_some() {
                *affine_mask |= 1u16 << rd;
            }
            return;
        }
    }
    if (*alias_mask | *affine_mask) == 0 {
        return;
    }
    let (_, gw, _, _, may_throw) = crate::program_info::insn_gpr_vfp_rw(raw);
    if may_throw
        || (raw & 0x0F00_0000) == 0x0B00_0000
        || (raw & 0x0FFF_FFF0) == 0x012F_FF30
        || (raw & 0x0F00_0000) == 0x0F00_0000
    {
        if *alias_mask != 0 {
            aliases.fill(0xFF);
            *alias_mask = 0;
        }
        if *affine_mask != 0 {
            affine.fill(None);
            *affine_mask = 0;
        }
        return;
    }
    let mut m = gw & 0x7FFF;
    while m != 0 {
        let r = m.trailing_zeros() as u8;
        unlink_copy_alias(aliases, alias_mask, r);
        invalidate_affine_reg(affine, affine_mask, r);
        m &= m - 1;
    }
}

/// BR2 + BS4b: Compute deterministic `pc -> (alias_rn, extra_off)` overrides for non-writeback
/// `LDR/LDRB`, `STR/STRB`, `LDRH/SB/SH/D`, `STRH/D`, `VLDR/VSTR`, `VLDM/VSTM`, and `LDM/STM`
/// inside one basic block (shared identically by `decode_cache_events` and codegen).
pub(crate) fn compute_block_cache_aliases(insns: &[IrInsn]) -> HashMap<u32, (u8, i32)> {
    let mut map = fx_map();
    if insns.len() <= 1 {
        return map;
    }
    let mut aliases = [0xFFu8; 15];
    let mut alias_mask = 0u16;
    let mut affine: [Option<(u8, i32)>; 15] = [None; 15];
    let mut affine_mask = 0u16;
    let mut seen_rd: u16 = 0;
    let mut seen_wr: u16 = 0;
    for insn in insns {
        let raw = insn.raw;
        if (alias_mask | affine_mask) == 0 {
            if (raw >> 28) == 0xE && ((raw >> 26) & 3) == 1 {
                let rn = ((raw >> 16) & 0xF) as u8;
                if rn < 15 {
                    if (raw & (1 << 20)) != 0 {
                        seen_rd |= 1u16 << rn;
                    } else {
                        seen_wr |= 1u16 << rn;
                    }
                }
            }
            step_cache_aliases(&mut aliases, &mut alias_mask, &mut affine, &mut affine_mask, raw);
            continue;
        }
        if (raw >> 28) == 0xE {
            let top = (raw >> 26) & 3;
            if top == 1 {
                let rn = ((raw >> 16) & 0xF) as u8;
                let rd = ((raw >> 12) & 0xF) as u8;
                if (raw & 0x0330_0000) == 0x0110_0000 && rn < 15 && rd < 15 {
                    let alt = aliases[rn as usize];
                    if alt < 15
                        && alt != rd
                        && (rd == rn
                            || (rn <= 3
                                && (4..=11).contains(&alt)
                                && (seen_rd & (1u16 << rn)) == 0))
                    {
                        map.insert(insn.pc, (alt, 0));
                        seen_rd |= 1u16 << alt;
                    } else if let Some((ar, d)) = affine[rn as usize] {
                        if (seen_rd & (1u16 << rn)) == 0 {
                            map.insert(insn.pc, (ar, d));
                            seen_rd |= 1u16 << ar;
                        } else {
                            seen_rd |= 1u16 << rn;
                        }
                    } else {
                        seen_rd |= 1u16 << rn;
                    }
                } else if (raw & 0x0330_0000) == 0x0100_0000 && rn < 15 && rd < 15 {
                    let alt = aliases[rn as usize];
                    if alt < 15
                        && rn <= 3
                        && (4..=11).contains(&alt)
                        && (seen_wr & (1u16 << rn)) == 0
                    {
                        map.insert(insn.pc, (alt, 0));
                        seen_wr |= 1u16 << alt;
                    } else if let Some((ar, d)) = affine[rn as usize] {
                        if (seen_wr & (1u16 << rn)) == 0 {
                            map.insert(insn.pc, (ar, d));
                            seen_wr |= 1u16 << ar;
                        } else {
                            seen_wr |= 1u16 << rn;
                        }
                    } else {
                        seen_wr |= 1u16 << rn;
                    }
                } else if rn < 15 {
                    if (raw & (1 << 20)) != 0 {
                        seen_rd |= 1u16 << rn;
                    } else {
                        seen_wr |= 1u16 << rn;
                    }
                }
            } else if top == 0 && (raw & 0x0F50_0090) == 0x0140_0090 && (raw & (1 << 21)) == 0 {
                // Non-writeback immediate LDRH/SB/SH/LDRD/STRH/STRD
                let rn = ((raw >> 16) & 0xF) as u8;
                if rn < 15 {
                    if let Some((ar, d)) = affine[rn as usize] {
                        map.insert(insn.pc, (ar, d));
                    }
                }
            } else if top == 3 && (raw & 0x0F20_0E00) == 0x0D00_0A00 {
                // VLDR/VSTR
                let rn = ((raw >> 16) & 0xF) as u8;
                if rn < 15 {
                    if let Some((ar, d)) = affine[rn as usize] {
                        map.insert(insn.pc, (ar, d));
                    }
                }
            } else if top == 3 && ((raw & 0x0FB0_0E00) == 0x0C90_0A00 || (raw & 0x0FB0_0E00) == 0x0C80_0A00) {
                // Non-writeback VLDMIA / VSTMIA (`W == 0`)
                let rn = ((raw >> 16) & 0xF) as u8;
                if rn < 15 {
                    if let Some((ar, d)) = affine[rn as usize] {
                        map.insert(insn.pc, (ar, d));
                    } else {
                        let alt = aliases[rn as usize];
                        if alt < 15 && rn <= 3 && (4..=11).contains(&alt) {
                            map.insert(insn.pc, (alt, 0));
                        }
                    }
                }
            } else if top == 2 && (raw & 0x0220_0000) == 0x0000_0000 {
                // Non-writeback LDM / STM (`W == 0`)
                let rn = ((raw >> 16) & 0xF) as u8;
                if rn < 15 {
                    if let Some((ar, d)) = affine[rn as usize] {
                        map.insert(insn.pc, (ar, d));
                    } else {
                        let alt = aliases[rn as usize];
                        if alt < 15 && rn <= 3 && (4..=11).contains(&alt) {
                            map.insert(insn.pc, (alt, 0));
                        }
                    }
                }
            }
        }
        step_cache_aliases(&mut aliases, &mut alias_mask, &mut affine, &mut affine_mask, raw);
    }
    map
}

/// CP-3: Pure per-block constant-address pre-pass (`pc -> exact 32-bit guest EA`) for unconditional
/// non-writeback immediate loads/stores (`LDR/B/H/SB/SH/D`, `STR/B/H`, `VLDR/VSTR`) fed by literal-
/// folded pools, `MOV/MVN/MOVW/MOVT`, `ADR`, or `ADD/SUB #imm`.
pub(crate) fn compute_block_const_addrs(
    insns: &[IrInsn],
    lit_img: Option<&crate::ir::LiteralImage>,
) -> HashMap<u32, u32> {
    let mut map = fx_map();
    if insns.len() <= 1 {
        return map;
    }
    let mut kconst: [Option<u32>; 15] = [None; 15];
    let mut kconst_mask: u16 = 0;
    #[inline(always)]
    fn set_kc(kconst: &mut [Option<u32>; 15], mask: &mut u16, r: u8, v: Option<u32>) {
        kconst[r as usize] = v;
        if v.is_some() {
            *mask |= 1u16 << r;
        } else {
            *mask &= !(1u16 << r);
        }
    }
    for insn in insns {
        let raw = insn.raw;
        let pc = insn.pc;
        if (raw >> 28) == 0xE {
            let top = (raw >> 26) & 3;
            if top == 1 && (raw & (1 << 25)) == 0 {
                // Immediate LDR/LDRB/STR/STRB
                let pre_index = (raw & (1 << 24)) != 0;
                let add = (raw & (1 << 23)) != 0;
                let byte = (raw & (1 << 22)) != 0;
                let wb = (raw & (1 << 21)) != 0;
                let load = (raw & (1 << 20)) != 0;
                let rn = ((raw >> 16) & 0xF) as u8;
                let rd = ((raw >> 12) & 0xF) as u8;
                let imm = raw & 0xFFF;
                if pre_index && !wb && rn < 15 && (kconst_mask & (1u16 << rn)) != 0 {
                    if let Some(base) = kconst[rn as usize] {
                        let ea = if add { base.wrapping_add(imm) } else { base.wrapping_sub(imm) };
                        map.insert(pc, ea);
                    }
                }
                if load && pre_index && !wb && rn == 15 && rd < 15 {
                    let ea = if add {
                        pc.wrapping_add(8).wrapping_add(imm)
                    } else {
                        pc.wrapping_add(8).wrapping_sub(imm)
                    };
                    let val = lit_img
                        .and_then(|img| img.word(ea, if byte { 1 } else { 4 }))
                        .map(|v| v as u32);
                    set_kc(&mut kconst, &mut kconst_mask, rd, val);
                    continue;
                }
            } else if top == 0 && (raw & 0x0E40_0090) == 0x0040_0090 {
                // Immediate extra load/store: LDRH/LDRSB/LDRSH/STRH/LDRD/STRD
                let op = (raw >> 5) & 3;
                if op != 0 {
                    let pre_index = (raw & (1 << 24)) != 0;
                    let add = (raw & (1 << 23)) != 0;
                    let wb = (raw & (1 << 21)) != 0;
                    let load_bit = (raw & (1 << 20)) != 0;
                    let rn = ((raw >> 16) & 0xF) as u8;
                    let rd = ((raw >> 12) & 0xF) as u8;
                    let imm = ((raw >> 4) & 0xF0) | (raw & 0xF);
                    if pre_index && !wb && rn < 15 && (kconst_mask & (1u16 << rn)) != 0 {
                        if let Some(base) = kconst[rn as usize] {
                            let ea = if add { base.wrapping_add(imm) } else { base.wrapping_sub(imm) };
                            map.insert(pc, ea);
                        }
                    }
                    if pre_index && !wb && rn == 15 && rd < 15 {
                        let ea = if add {
                            pc.wrapping_add(8).wrapping_add(imm)
                        } else {
                            pc.wrapping_add(8).wrapping_sub(imm)
                        };
                        if load_bit {
                            let size = if op == 2 { 1 } else { 2 };
                            let signed = op == 2 || op == 3;
                            let val = lit_img
                                .and_then(|img| img.word(ea, size))
                                .map(|v| {
                                    if signed {
                                        if size == 1 {
                                            (v as i8) as i32 as u32
                                        } else {
                                            (v as i16) as i32 as u32
                                        }
                                    } else {
                                        v as u32
                                    }
                                });
                            set_kc(&mut kconst, &mut kconst_mask, rd, val);
                            continue;
                        } else if op == 2 && (rd & 1) == 0 && rd < 14 {
                            if let Some(v) = lit_img.and_then(|img| img.word(ea, 8)) {
                                set_kc(&mut kconst, &mut kconst_mask, rd, Some(v as u32));
                                set_kc(&mut kconst, &mut kconst_mask, rd + 1, Some((v >> 32) as u32));
                            } else {
                                set_kc(&mut kconst, &mut kconst_mask, rd, None);
                                set_kc(&mut kconst, &mut kconst_mask, rd + 1, None);
                            }
                            continue;
                        }
                    }
                }
            } else if top == 3 && ((raw & 0x0F30_0E00) == 0x0D10_0A00 || (raw & 0x0F30_0E00) == 0x0D00_0A00) {
                // VLDR / VSTR
                let rn = ((raw >> 16) & 0xF) as u8;
                let add = (raw & (1 << 23)) != 0;
                let imm = (raw & 0xFF) << 2;
                if rn < 15 && (kconst_mask & (1u16 << rn)) != 0 {
                    if let Some(base) = kconst[rn as usize] {
                        let ea = if add { base.wrapping_add(imm) } else { base.wrapping_sub(imm) };
                        map.insert(pc, ea);
                    }
                }
                continue;
            } else if (raw & 0x0FF0_0000) == 0x0300_0000 {
                // MOVW rd, #imm16
                let rd = ((raw >> 12) & 0xF) as u8;
                if rd < 15 {
                    let imm16 = ((raw >> 4) & 0xF000) | (raw & 0xFFF);
                    set_kc(&mut kconst, &mut kconst_mask, rd, Some(imm16));
                    continue;
                }
            } else if (raw & 0x0FF0_0000) == 0x0340_0000 {
                // MOVT rd, #imm16
                let rd = ((raw >> 12) & 0xF) as u8;
                if rd < 15 {
                    let hi16 = ((raw >> 4) & 0xF000) | (raw & 0xFFF);
                    let val = kconst[rd as usize].map(|lo| (lo & 0xFFFF) | (hi16 << 16));
                    set_kc(&mut kconst, &mut kconst_mask, rd, val);
                    continue;
                }
            } else if (raw & 0x0FEF_0000) == 0x03A0_0000 {
                // MOV{S} rd, #imm
                let rd = ((raw >> 12) & 0xF) as u8;
                if rd < 15 {
                    let rot = ((raw >> 8) & 0xF) * 2;
                    set_kc(&mut kconst, &mut kconst_mask, rd, Some((raw & 0xFF).rotate_right(rot)));
                    continue;
                }
            } else if (raw & 0x0FEF_0000) == 0x03E0_0000 {
                // MVN{S} rd, #imm
                let rd = ((raw >> 12) & 0xF) as u8;
                if rd < 15 {
                    let rot = ((raw >> 8) & 0xF) * 2;
                    set_kc(&mut kconst, &mut kconst_mask, rd, Some(!(raw & 0xFF).rotate_right(rot)));
                    continue;
                }
            } else if (raw & 0x0FEF_0FF0) == 0x01A0_0000 {
                // MOV{S} rd, rm
                let rd = ((raw >> 12) & 0xF) as u8;
                let rm = (raw & 0xF) as u8;
                if rd < 15 {
                    let val = if rm < 15 { kconst[rm as usize] } else { Some(pc.wrapping_add(8)) };
                    set_kc(&mut kconst, &mut kconst_mask, rd, val);
                    continue;
                }
            } else if (raw & 0x0FE0_0000) == 0x0280_0000 || (raw & 0x0FE0_0000) == 0x0240_0000 {
                // ADD{S}/SUB{S} rd, rn, #imm (including ADR when rn == 15)
                let is_add = (raw & 0x0080_0000) != 0;
                let rn = ((raw >> 16) & 0xF) as u8;
                let rd = ((raw >> 12) & 0xF) as u8;
                if rd < 15 {
                    let rot = ((raw >> 8) & 0xF) * 2;
                    let imm = (raw & 0xFF).rotate_right(rot);
                    let base = if rn == 15 { Some(pc.wrapping_add(8)) } else { kconst[rn as usize] };
                    let val = base.map(|v| if is_add { v.wrapping_add(imm) } else { v.wrapping_sub(imm) });
                    set_kc(&mut kconst, &mut kconst_mask, rd, val);
                    continue;
                }
            }
        }
        if kconst_mask == 0 {
            continue;
        }
        // Conservative invalidation for all other instructions (including conditional & 0xF space).
        if (raw >> 28) == 0xF {
            kconst.fill(None);
            kconst_mask = 0;
            continue;
        }
        let (_, gw, _, _, may_throw) = crate::program_info::insn_gpr_vfp_rw(raw);
        if may_throw
            || (raw & 0x0F00_0000) == 0x0B00_0000
            || (raw & 0x0FFF_FFF0) == 0x012F_FF30
            || (raw & 0x0F00_0000) == 0x0F00_0000
        {
            kconst.fill(None);
            kconst_mask = 0;
            continue;
        }
        let mut m = gw & kconst_mask;
        while m != 0 {
            let r = m.trailing_zeros() as usize;
            kconst[r] = None;
            kconst_mask &= !(1u16 << r);
            m &= m - 1;
        }
    }
    map
}

/// CX-1: Match fused `PUSH [+ VPUSH] + SUB sp, sp, #imm1 [+ SUB sp, sp, #imm2]` when
/// `0 < total_sub <= 512` (the exact prologue range anchored at `sp_final` (`offset 0`)).
fn match_anchored_push_sub_sp(
    insns: &[IrInsn],
    idx: usize,
) -> Option<(u32, u32, Option<usize>, usize, Option<usize>)> {
    let raw = insns[idx].raw;
    if (raw & 0xFFFF_0000) != 0xE92D_0000 {
        return None;
    }
    let gpr_mask = raw & 0xFFFF;
    if gpr_mask == 0 || (gpr_mask & ((1 << 13) | (1 << 15))) != 0 {
        return None;
    }
    let gpr_bytes = gpr_mask.count_ones() * 4;
    let n = insns.len();
    let mut k = idx + 1;
    let k_cap = (idx + 5).min(n);
    while k < k_cap && is_pure_prologue_hoist_ok(insns[k].raw) {
        k += 1;
    }
    if k < n && (insns[k].raw & 0xFFBF_0E00) == 0xED2D_0A00 {
        let raw1 = insns[k].raw;
        let vfp_words = (raw1 & 0xFF) as usize;
        let is_double = (raw1 & (1 << 8)) != 0;
        let high_bit = (raw1 & (1 << 22)) != 0;
        let first = (((raw1 >> 12) & 0xF) * 2
            + if is_double { 0 } else if high_bit { 1 } else { 0 }) as usize;
        if vfp_words == 0
            || (is_double && (high_bit || (vfp_words & 1) != 0))
            || first + vfp_words > 32
        {
            return None;
        }
        let total_bytes = gpr_bytes + (vfp_words as u32) * 4;
        let mut m = k + 1;
        let m_cap = (k + 4).min(n);
        while m < m_cap && is_pure_prologue_hoist_ok(insns[m].raw) {
            m += 1;
        }
        if m >= n || (insns[m].raw & 0xFFFF_F000) != 0xE24D_D000 {
            return None;
        }
        let rm = insns[m].raw;
        let imm1 = (rm & 0xFF).rotate_right(((rm >> 8) & 0xF) * 2);
        if imm1 == 0 || imm1 > 0xFFF {
            return None;
        }
        let mut m2 = m + 1;
        let m2_cap = (m + 4).min(n);
        while m2 < m2_cap && is_pure_prologue_hoist_ok(insns[m2].raw) {
            m2 += 1;
        }
        let (total_sub, sub2) = if m2 < n && (insns[m2].raw & 0xFFFF_F000) == 0xE24D_D000 {
            let rm2 = insns[m2].raw;
            let imm2 = (rm2 & 0xFF).rotate_right(((rm2 >> 8) & 0xF) * 2);
            if imm2 > 0 && imm1 + imm2 <= 0xFFF {
                (imm1 + imm2, Some(m2))
            } else {
                (imm1, None)
            }
        } else {
            (imm1, None)
        };
        if total_sub <= 512 && total_bytes + total_sub <= 0xFFF {
            return Some((total_bytes, total_sub, Some(k), m, sub2));
        }
        return None;
    }
    if k < n && (insns[k].raw & 0xFFFF_F000) == 0xE24D_D000 {
        let rk = insns[k].raw;
        let imm1 = (rk & 0xFF).rotate_right(((rk >> 8) & 0xF) * 2);
        if imm1 == 0 || gpr_bytes + imm1 > 0xFFF {
            return None;
        }
        let mut k2 = k + 1;
        let k2_cap = (k + 4).min(n);
        while k2 < k2_cap && is_pure_prologue_hoist_ok(insns[k2].raw) {
            k2 += 1;
        }
        let (total_sub, sub2) = if k2 < n && (insns[k2].raw & 0xFFFF_F000) == 0xE24D_D000 {
            let rk2 = insns[k2].raw;
            let imm2 = (rk2 & 0xFF).rotate_right(((rk2 >> 8) & 0xF) * 2);
            if imm2 > 0 && gpr_bytes + imm1 + imm2 <= 0xFFF {
                (imm1 + imm2, Some(k2))
            } else {
                (imm1, None)
            }
        } else {
            (imm1, None)
        };
        if total_sub <= 512 && gpr_bytes + total_sub <= 0xFFF {
            return Some((gpr_bytes, total_sub, None, k, sub2));
        }
    }
    None
}

fn decode_cache_events(
    insns: &[IrInsn],
    is_write: bool,
    wcache_claimed: Option<&HashSet<u32>>,
    precomputed_aliases: Option<&HashMap<u32, (u8, i32)>>,
) -> Vec<CacheEvent> {
    let owned_aliases;
    let alias_map = match precomputed_aliases {
        Some(m) => m,
        None => {
            owned_aliases = compute_block_cache_aliases(insns);
            &owned_aliases
        }
    };
    let mut out = Vec::with_capacity(insns.len());
    let mut skip_fused_idx = [usize::MAX; 3];
    // BS4a: Recognize trailing predicated ops sharing the exact terminal `B<tcond>` predicate
    // (`same_cond` fused pred-branch, e.g. `LDREQ r0, [r4, #4]; BEQ tgt` in `#6 0x0025065C`):
    // on the fallthrough path they NEVER execute, so `rcache`/`wcache` pass through untouched!
    let same_cond_tail_start: usize = if insns.len() >= 2 {
        let last = insns.last().unwrap();
        let tcond = (last.raw >> 28) & 0xF;
        if tcond < 0xE && (last.raw & 0x0F00_0000) == 0x0A00_0000 {
            let mut s = insns.len() - 1;
            let mut ops = 0usize;
            while s > 0 && ops < 4 {
                let r = insns[s - 1].raw;
                if crate::emitter::alu::is_prefetch(r) || (r & 0x0FFF_FFFF) == 0x0320_F000 {
                    s -= 1;
                    continue;
                }
                if cond_run_op_ok(r, tcond) && !cond_run_writes_flags(r) && !cond_run_reads_other_flags(r) {
                    s -= 1;
                    ops += 1;
                } else {
                    break;
                }
            }
            if ops > 0 { s } else { insns.len() }
        } else {
            insns.len()
        }
    } else {
        insns.len()
    };
    for (idx, insn) in insns.iter().enumerate() {
        if skip_fused_idx.contains(&idx) {
            continue;
        }
        let raw = insn.raw;
        if (raw & 0xFFFF_0000) == 0xE92D_0000 {
            if let Some((total_bytes, total_sub, vp_i, s1_i, s2_i)) =
                match_anchored_push_sub_sp(insns, idx)
            {
                skip_fused_idx = [vp_i.unwrap_or(usize::MAX), s1_i, s2_i.unwrap_or(usize::MAX)];
                let shift = -((total_bytes + total_sub) as i32);
                out.push(CacheEvent::Clobber(1u16 << 13));
                if is_write {
                    out.push(CacheEvent::Access {
                        pc: insn.pc,
                        rn: 13,
                        off: shift,
                        sz: total_bytes + total_sub,
                        post_shift: shift,
                        clobbers: 0,
                        allow_seed: true,
                        is_block_op: true,
                    });
                } else if !wcache_claimed.map_or(false, |s| s.contains(&insn.pc)) {
                    out.push(CacheEvent::SeedOnly {
                        pc: insn.pc,
                        rn: 13,
                        post_off: 0,
                        post_shift: shift,
                    });
                } else {
                    out.push(CacheEvent::Shift { rn: 13, delta: shift });
                }
                continue;
            }
        }
        if (raw & 0x0F00_0000) == 0x0A00_0000 && (raw >> 28) != 0xF {
            continue;
        }
        if (raw & 0xF000_0000) != 0xE000_0000 {
            let in_same_cond_tail = idx >= same_cond_tail_start && idx + 1 < insns.len();
            if !is_write && (raw >> 28) < 0xE {
                // BS4a: Predicated non-writeback immediate loads can hit live `rcache`/`wcache`
                // via `try_emit_cached_read`! Emit non-seeding `Access` so earlier loads seed for them.
                let top_c = (raw >> 26) & 3;
                let mut pred_rd: Option<(u8, i32, u32, u16)> = None;
                if top_c == 1 && (raw & 0x0330_0000) == 0x0110_0000 {
                    let rn = ((raw >> 16) & 0xF) as u8;
                    let rd = ((raw >> 12) & 0xF) as u8;
                    if rn < 15 && rd < 15 {
                        let imm = (raw & 0xFFF) as i32;
                        let off = if (raw & 0x0080_0000) != 0 { imm } else { -imm };
                        let sz = if (raw & 0x0040_0000) != 0 { 1 } else { 4 };
                        pred_rd = Some((rn, off, sz, 1u16 << rd));
                    }
                } else if top_c == 3 && (raw & 0x0F30_0E00) == 0x0D10_0A00 {
                    let is_double = (raw & 0x100) != 0;
                    let rn = ((raw >> 16) & 0xF) as u8;
                    if rn < 15 && (!is_double || (raw & (1 << 22)) == 0) {
                        let imm = ((raw & 0xFF) << 2) as i32;
                        let off = if (raw & 0x0080_0000) != 0 { imm } else { -imm };
                        pred_rd = Some((rn, off, if is_double { 8 } else { 4 }, 0));
                    }
                }
                if let Some((rn, off, sz, clob)) = pred_rd {
                    out.push(CacheEvent::Access {
                        pc: insn.pc,
                        rn,
                        off,
                        sz,
                        post_shift: 0,
                        clobbers: clob,
                        allow_seed: false,
                        is_block_op: false,
                    });
                    if !in_same_cond_tail {
                        out.push(CacheEvent::ClearAll);
                    }
                    continue;
                }
            } else if is_write && (raw >> 28) < 0xE {
                // CM-2: Predicated non-writeback immediate stores can hit live `wcache`
                // inside `begin_cond` / `try_emit_cond_run` (e.g. `#4 0x0010A470` `LDM r1; CMP; ADDLO; STRLO [r1]`).
                let top_c = (raw >> 26) & 3;
                let mut pred_wr: Option<(u8, i32, u32)> = None;
                if top_c == 1 && (raw & 0x0330_0000) == 0x0100_0000 {
                    let rn = ((raw >> 16) & 0xF) as u8;
                    let rd = ((raw >> 12) & 0xF) as u8;
                    if rn < 15 && rd < 15 {
                        let imm = (raw & 0xFFF) as i32;
                        let off = if (raw & 0x0080_0000) != 0 { imm } else { -imm };
                        let sz = if (raw & 0x0040_0000) != 0 { 1 } else { 4 };
                        pred_wr = Some((rn, off, sz));
                    }
                } else if top_c == 3 && (raw & 0x0F30_0E00) == 0x0D00_0A00 {
                    let is_double = (raw & 0x100) != 0;
                    let rn = ((raw >> 16) & 0xF) as u8;
                    if rn < 15 && (!is_double || (raw & (1 << 22)) == 0) {
                        let imm = ((raw & 0xFF) << 2) as i32;
                        let off = if (raw & 0x0080_0000) != 0 { imm } else { -imm };
                        pred_wr = Some((rn, off, if is_double { 8 } else { 4 }));
                    }
                }
                if let Some((rn, off, sz)) = pred_wr {
                    out.push(CacheEvent::Access {
                        pc: insn.pc,
                        rn,
                        off,
                        sz,
                        post_shift: 0,
                        clobbers: 0,
                        allow_seed: false,
                        is_block_op: false,
                    });
                    if !in_same_cond_tail {
                        out.push(CacheEvent::ClearAll);
                    }
                    continue;
                }
            }
            if cond_body_preserves_caches(raw) {
                let (_, gw, _, _, _) = crate::program_info::insn_gpr_vfp_rw(raw);
                if gw != 0 {
                    out.push(CacheEvent::Clobber(gw));
                }
            } else {
                out.push(CacheEvent::ClearAll);
            }
            continue;
        }
        let top = (raw >> 26) & 3;
        if !is_write {
            // Read accesses: LDR/LDRB, reg-indexed LDR/LDRB, post-inc/pre-inc LDR/LDRB, LDRH/SB/SH, LDRD, VLDR.32/64, non-PC LDM.
            if top == 1 && (raw & 0x03B0_0010) == 0x0390_0000 {
                // AS3b: Register-indexed `LDR/LDRB rd, [rn, rm{, shift #amt}]`
                let rn = ((raw >> 16) & 0xF) as u8;
                let rd = ((raw >> 12) & 0xF) as u8;
                let rm = (raw & 0xF) as u8;
                let sh = (raw >> 5) & 3;
                let amt = (raw >> 7) & 0x1F;
                let can_fuse = sh == 0 || ((sh == 1 || sh == 2) && amt != 0);
                if rn != 15 && rd != 15 && rm != 15 && can_fuse {
                    let sz = if (raw & 0x0040_0000) != 0 { 1 } else { 4 };
                    out.push(CacheEvent::Access {
                        pc: insn.pc,
                        rn,
                        off: i32::MIN,
                        sz,
                        post_shift: 0,
                        clobbers: 1u16 << rd,
                        allow_seed: false,
                        is_block_op: false,
                    });
                    continue;
                }
            }
            if top == 1 && (raw & 0x0330_0000) == 0x0110_0000 {
                let rn = ((raw >> 16) & 0xF) as u8;
                let rd = ((raw >> 12) & 0xF) as u8;
                if rn != 15 && rd != 15 {
                    let imm = (raw & 0xFFF) as i32;
                    let base_off = if (raw & 0x0080_0000) != 0 { imm } else { -imm };
                    let (use_rn, off, alias_d) = alias_map
                        .get(&insn.pc)
                        .copied()
                        .filter(|&(_, d)| (-4095..=4095).contains(&(base_off + d)))
                        .map_or((rn, base_off, 0), |(ar, d)| (ar, base_off + d, d));
                    let sz = if (raw & 0x0040_0000) != 0 { 1 } else { 4 };
                    out.push(CacheEvent::Access {
                        pc: insn.pc,
                        rn: use_rn,
                        off,
                        sz,
                        post_shift: 0,
                        clobbers: 1u16 << rd,
                        allow_seed: alias_d == 0 && rd != use_rn && (-4095..=4095).contains(&off),
                        is_block_op: false,
                    });
                    continue;
                }
            } else if top == 1 && (raw & 0x0330_0000) == 0x0130_0000 {
                // AP2: Pre-index writeback LDR/LDRB rd, [rn, #±imm]!
                let rn = ((raw >> 16) & 0xF) as u8;
                let rd = ((raw >> 12) & 0xF) as u8;
                let imm = (raw & 0xFFF) as i32;
                if rn != 15 && rd != 15 && rd != rn && imm <= 4095 {
                    let signed_imm = if (raw & 0x0080_0000) != 0 { imm } else { -imm };
                    let sz = if (raw & 0x0040_0000) != 0 { 1 } else { 4 };
                    out.push(CacheEvent::Access {
                        pc: insn.pc,
                        rn,
                        off: signed_imm,
                        sz,
                        post_shift: signed_imm,
                        clobbers: 1u16 << rd,
                        allow_seed: true,
                        is_block_op: false,
                    });
                    continue;
                }
            } else if top == 1 && (raw & 0x0330_0000) == 0x0010_0000 {
                let rn = ((raw >> 16) & 0xF) as u8;
                let rd = ((raw >> 12) & 0xF) as u8;
                let imm = (raw & 0xFFF) as i32;
                if rn != 15 && rd != 15 && rd != rn && imm <= 4095 {
                    let signed_imm = if (raw & 0x0080_0000) != 0 { imm } else { -imm };
                    let sz = if (raw & 0x0040_0000) != 0 { 1 } else { 4 };
                    out.push(CacheEvent::Access {
                        pc: insn.pc,
                        rn,
                        off: 0,
                        sz,
                        post_shift: signed_imm,
                        clobbers: 1u16 << rd,
                        allow_seed: (-4095..=4095).contains(&-signed_imm),
                        is_block_op: false,
                    });
                    continue;
                }
            } else if top == 0 && (raw & 0x0E50_0090) == 0x0050_0090 {
                let sh = (raw >> 5) & 3;
                let pre_index = (raw & (1 << 24)) != 0;
                let w_bit = (raw & (1 << 21)) != 0;
                if sh != 0 && (pre_index || !w_bit) {
                    let writeback = w_bit || !pre_index;
                    let rn = ((raw >> 16) & 0xF) as u8;
                    let rd = ((raw >> 12) & 0xF) as u8;
                    if rn != 15 && rd != 15 && (!writeback || rd != rn) {
                        let imm = (((raw >> 4) & 0xF0) | (raw & 0xF)) as i32;
                        let signed_imm = if (raw & 0x0080_0000) != 0 { imm } else { -imm };
                        let sz = if sh == 2 { 1 } else { 2 };
                        let off = if pre_index { signed_imm } else { 0 };
                        let post_shift = if writeback { signed_imm } else { 0 };
                        out.push(CacheEvent::Access {
                            pc: insn.pc,
                            rn,
                            off,
                            sz,
                            post_shift,
                            clobbers: 1u16 << rd,
                            allow_seed: rd != rn,
                            is_block_op: false,
                        });
                        continue;
                    }
                }
            } else if top == 0 && (raw & 0x0E50_00F0) == 0x0040_00D0 {
                let pre_index = (raw & (1 << 24)) != 0;
                let w_bit = (raw & (1 << 21)) != 0;
                if pre_index || !w_bit {
                    let writeback = w_bit || !pre_index;
                    let rn = ((raw >> 16) & 0xF) as u8;
                    let rd = ((raw >> 12) & 0xF) as u8;
                    let clobbers_rn = rd == rn || rd + 1 == rn;
                    if rn != 15 && rd < 14 && (rd & 1) == 0 && (!writeback || !clobbers_rn) {
                        let imm = (((raw >> 4) & 0xF0) | (raw & 0xF)) as i32;
                        let signed_imm = if (raw & 0x0080_0000) != 0 { imm } else { -imm };
                        let off = if pre_index { signed_imm } else { 0 };
                        let post_shift = if writeback { signed_imm } else { 0 };
                        out.push(CacheEvent::Access {
                            pc: insn.pc,
                            rn,
                            off,
                            sz: 8,
                            post_shift,
                            clobbers: (1u16 << rd) | (1u16 << (rd + 1)),
                            allow_seed: !clobbers_rn,
                            is_block_op: false,
                        });
                        continue;
                    }
                }
            } else if top == 3 && (raw & 0x0F30_0E00) == 0x0D10_0A00 {
                let is_double = (raw & 0x100) != 0;
                let rn = ((raw >> 16) & 0xF) as u8;
                if rn != 15 && (!is_double || (raw & (1 << 22)) == 0) {
                    let imm = ((raw & 0xFF) << 2) as i32;
                    let base_off = if (raw & 0x0080_0000) != 0 { imm } else { -imm };
                    let (use_rn, off, alias_d) = alias_map
                        .get(&insn.pc)
                        .copied()
                        .filter(|&(_, d)| (-4095..=4095).contains(&(base_off + d)))
                        .map_or((rn, base_off, 0), |(ar, d)| (ar, base_off + d, d));
                    let sz = if is_double { 8 } else { 4 };
                    out.push(CacheEvent::Access {
                        pc: insn.pc,
                        rn: use_rn,
                        off,
                        sz,
                        post_shift: 0,
                        clobbers: 0,
                        allow_seed: alias_d == 0 && (-4095..=4095).contains(&off),
                        is_block_op: false,
                    });
                    continue;
                }
            } else if top == 3 && ((raw & 0x0FBF_0E00) == 0x0CBD_0A00 || (raw & 0x0F90_0E00) == 0x0C90_0A00) {
                // AP3 + BS4b: VPOP / VLDMIA rcache reuse (including `ADD/SUB #imm` aliases) & zero-cost seeding.
                let is_vpop = (raw & 0x0FBF_0E00) == 0x0CBD_0A00;
                let rn = if is_vpop { 13u8 } else { ((raw >> 16) & 0xF) as u8 };
                let words = (raw & 0xFF) as usize;
                let is_double = (raw & (1 << 8)) != 0;
                let high_bit = (raw & (1 << 22)) != 0;
                let first = (((raw >> 12) & 0xF) * 2 + if is_double { 0 } else if high_bit { 1 } else { 0 }) as usize;
                if rn != 15 && words > 0 && (!is_double || (!high_bit && (words & 1) == 0)) && first + words <= 32 {
                    let byte_count = (words * 4) as i32;
                    let writeback = is_vpop || (raw & (1 << 21)) != 0;
                    let post_shift = if writeback { byte_count } else { 0 };
                    let post_off = -post_shift;
                    let (use_rn, off, alias_d) = if !writeback {
                        alias_map
                            .get(&insn.pc)
                            .copied()
                            .map_or((rn, 0, 0), |(ar, d)| (ar, d, d))
                    } else {
                        (rn, 0, 0)
                    };
                    out.push(CacheEvent::Access {
                        pc: insn.pc,
                        rn: use_rn,
                        off,
                        sz: byte_count as u32,
                        post_shift,
                        clobbers: 0,
                        allow_seed: alias_d == 0 && use_rn == rn && (-4095..=4095).contains(&post_off),
                        is_block_op: true,
                    });
                    continue;
                }
            } else if top == 2 && (raw & 0x0210_0000) == 0x0010_0000 {
                // AM2 + AW1b + BS4b: LDM/POP rcache reuse (including `ADD/SUB #imm` aliases).
                let rn = ((raw >> 16) & 0xF) as u8;
                let mask = raw & 0xFFFF;
                let count = mask.count_ones() as i32;
                let pre_index = (raw & (1 << 24)) != 0;
                let add_offset = (raw & (1 << 23)) != 0;
                let writeback = (raw & (1 << 21)) != 0;
                let has_pc = (mask & (1 << 15)) != 0;
                if rn != 15 && count >= 1 && (mask & (1 << rn)) == 0 {
                    let byte_count = count * 4;
                    let start_off = if add_offset && !pre_index {
                        0
                    } else if add_offset {
                        4
                    } else if pre_index {
                        -byte_count
                    } else {
                        -byte_count + 4
                    };
                    let post_shift = if !writeback {
                        0
                    } else if add_offset {
                        byte_count
                    } else {
                        -byte_count
                    };
                    let post_off = start_off - post_shift;
                    let (use_rn, off, alias_d) = if !writeback {
                        alias_map
                            .get(&insn.pc)
                            .copied()
                            .map_or((rn, start_off, 0), |(ar, d)| (ar, start_off + d, d))
                    } else {
                        (rn, start_off, 0)
                    };
                    out.push(CacheEvent::Access {
                        pc: insn.pc,
                        rn: use_rn,
                        off,
                        sz: byte_count as u32,
                        post_shift,
                        clobbers: (mask & 0x7FFF) as u16,
                        allow_seed: !has_pc && alias_d == 0 && use_rn == rn && (-4095..=4095).contains(&post_off),
                        is_block_op: true,
                    });
                    if has_pc {
                        out.push(CacheEvent::ClearAll);
                    }
                    continue;
                }
            }
        } else {
            // Write accesses: STR/STRB, reg-indexed STR/STRB, pre-inc/post-inc STR/STRB, STRH, STRD, VSTR.32/64, VPUSH/VSTMIA, STM/PUSH.
            if top == 1 && (raw & 0x03B0_0010) == 0x0380_0000 {
                // AS3b: Register-indexed `STR/STRB rd, [rn, rm{, shift #amt}]`
                let rn = ((raw >> 16) & 0xF) as u8;
                let rd = ((raw >> 12) & 0xF) as u8;
                let rm = (raw & 0xF) as u8;
                let sh = (raw >> 5) & 3;
                let amt = (raw >> 7) & 0x1F;
                let can_fuse = sh == 0 || ((sh == 1 || sh == 2) && amt != 0);
                if rn != 15 && rd != 15 && rm != 15 && can_fuse {
                    let sz = if (raw & 0x0040_0000) != 0 { 1 } else { 4 };
                    out.push(CacheEvent::Access {
                        pc: insn.pc,
                        rn,
                        off: i32::MIN,
                        sz,
                        post_shift: 0,
                        clobbers: 0,
                        allow_seed: false,
                        is_block_op: false,
                    });
                    continue;
                }
            }
            if top == 1 && (raw & 0x0330_0000) == 0x0100_0000 {
                let rn = ((raw >> 16) & 0xF) as u8;
                let rd = ((raw >> 12) & 0xF) as u8;
                if rn != 15 && rd != 15 {
                    let imm = (raw & 0xFFF) as i32;
                    let base_off = if (raw & 0x0080_0000) != 0 { imm } else { -imm };
                    let (use_rn, off, alias_d) = alias_map
                        .get(&insn.pc)
                        .copied()
                        .filter(|&(_, d)| (-4095..=4095).contains(&(base_off + d)))
                        .map_or((rn, base_off, 0), |(ar, d)| (ar, base_off + d, d));
                    let sz = if (raw & 0x0040_0000) != 0 { 1 } else { 4 };
                    out.push(CacheEvent::Access {
                        pc: insn.pc,
                        rn: use_rn,
                        off,
                        sz,
                        post_shift: 0,
                        clobbers: 0,
                        allow_seed: alias_d == 0 && (-4095..=4095).contains(&off),
                        is_block_op: false,
                    });
                    continue;
                }
            } else if top == 1 && (raw & 0x0330_0000) == 0x0120_0000 {
                // AP2: Pre-index writeback STR/STRB rd, [rn, #±imm]!
                let rn = ((raw >> 16) & 0xF) as u8;
                let rd = ((raw >> 12) & 0xF) as u8;
                let imm = (raw & 0xFFF) as i32;
                if rn != 15 && rd != 15 && rd != rn && imm <= 4095 {
                    let signed_imm = if (raw & 0x0080_0000) != 0 { imm } else { -imm };
                    let sz = if (raw & 0x0040_0000) != 0 { 1 } else { 4 };
                    out.push(CacheEvent::Access {
                        pc: insn.pc,
                        rn,
                        off: signed_imm,
                        sz,
                        post_shift: signed_imm,
                        clobbers: 0,
                        allow_seed: true,
                        is_block_op: false,
                    });
                    continue;
                }
            } else if top == 1 && (raw & 0x0330_0000) == 0x0000_0000 {
                let rn = ((raw >> 16) & 0xF) as u8;
                let rd = ((raw >> 12) & 0xF) as u8;
                let imm = (raw & 0xFFF) as i32;
                if rn != 15 && rd != 15 && imm <= 4095 {
                    let signed_imm = if (raw & 0x0080_0000) != 0 { imm } else { -imm };
                    let sz = if (raw & 0x0040_0000) != 0 { 1 } else { 4 };
                    out.push(CacheEvent::Access {
                        pc: insn.pc,
                        rn,
                        off: 0,
                        sz,
                        post_shift: signed_imm,
                        clobbers: 0,
                        allow_seed: (-4095..=4095).contains(&-signed_imm),
                        is_block_op: false,
                    });
                    continue;
                }
            } else if top == 0 && (raw & 0x0E50_00F0) == 0x0040_00B0 {
                let pre_index = (raw & (1 << 24)) != 0;
                let w_bit = (raw & (1 << 21)) != 0;
                if pre_index || !w_bit {
                    let writeback = w_bit || !pre_index;
                    let rn = ((raw >> 16) & 0xF) as u8;
                    let rd = ((raw >> 12) & 0xF) as u8;
                    if rn != 15 && rd != 15 && (!pre_index || !writeback || rd != rn) {
                        let imm = (((raw >> 4) & 0xF0) | (raw & 0xF)) as i32;
                        let signed_imm = if (raw & 0x0080_0000) != 0 { imm } else { -imm };
                        let off = if pre_index { signed_imm } else { 0 };
                        let post_shift = if writeback { signed_imm } else { 0 };
                        out.push(CacheEvent::Access {
                            pc: insn.pc,
                            rn,
                            off,
                            sz: 2,
                            post_shift,
                            clobbers: 0,
                            allow_seed: true,
                            is_block_op: false,
                        });
                        continue;
                    }
                }
            } else if top == 0 && (raw & 0x0E50_00F0) == 0x0040_00F0 {
                let pre_index = (raw & (1 << 24)) != 0;
                let w_bit = (raw & (1 << 21)) != 0;
                if pre_index || !w_bit {
                    let writeback = w_bit || !pre_index;
                    let rn = ((raw >> 16) & 0xF) as u8;
                    let rd = ((raw >> 12) & 0xF) as u8;
                    let aliases_rn = rd == rn || rd + 1 == rn;
                    if rn != 15 && rd < 14 && (rd & 1) == 0 && (!pre_index || !writeback || !aliases_rn) {
                        let imm = (((raw >> 4) & 0xF0) | (raw & 0xF)) as i32;
                        let signed_imm = if (raw & 0x0080_0000) != 0 { imm } else { -imm };
                        let off = if pre_index { signed_imm } else { 0 };
                        let post_shift = if writeback { signed_imm } else { 0 };
                        out.push(CacheEvent::Access {
                            pc: insn.pc,
                            rn,
                            off,
                            sz: 8,
                            post_shift,
                            clobbers: 0,
                            allow_seed: true,
                            is_block_op: false,
                        });
                        continue;
                    }
                }
            } else if top == 3 && (raw & 0x0F30_0E00) == 0x0D00_0A00 {
                let is_double = (raw & 0x100) != 0;
                let rn = ((raw >> 16) & 0xF) as u8;
                if rn != 15 && (!is_double || (raw & (1 << 22)) == 0) {
                    let imm = ((raw & 0xFF) << 2) as i32;
                    let base_off = if (raw & 0x0080_0000) != 0 { imm } else { -imm };
                    let (use_rn, off, alias_d) = alias_map
                        .get(&insn.pc)
                        .copied()
                        .filter(|&(_, d)| (-4095..=4095).contains(&(base_off + d)))
                        .map_or((rn, base_off, 0), |(ar, d)| (ar, base_off + d, d));
                    let sz = if is_double { 8 } else { 4 };
                    out.push(CacheEvent::Access {
                        pc: insn.pc,
                        rn: use_rn,
                        off,
                        sz,
                        post_shift: 0,
                        clobbers: 0,
                        allow_seed: alias_d == 0 && (-4095..=4095).contains(&off),
                        is_block_op: false,
                    });
                    continue;
                }
            } else if top == 2 && (raw & 0x0210_0000) == 0x0000_0000 {
                let rn = ((raw >> 16) & 0xF) as u8;
                let mask = raw & 0xFFFF;
                let count = mask.count_ones() as i32;
                let pre_index = (raw & (1 << 24)) != 0;
                let add_offset = (raw & (1 << 23)) != 0;
                let writeback = (raw & (1 << 21)) != 0;
                if rn != 15 && count >= 1 && (mask & (1 << 15)) == 0 && (!writeback || (mask & (1 << rn)) == 0) {
                    let byte_count = count * 4;
                    let start_off = if add_offset && !pre_index {
                        0
                    } else if add_offset {
                        4
                    } else if pre_index {
                        -byte_count
                    } else {
                        -byte_count + 4
                    };
                    let post_shift = if !writeback {
                        0
                    } else if add_offset {
                        byte_count
                    } else {
                        -byte_count
                    };
                    let post_off = start_off - post_shift;
                    let (use_rn, off, alias_d) = if !writeback {
                        alias_map
                            .get(&insn.pc)
                            .copied()
                            .map_or((rn, start_off, 0), |(ar, d)| (ar, start_off + d, d))
                    } else {
                        (rn, start_off, 0)
                    };
                    out.push(CacheEvent::Access {
                        pc: insn.pc,
                        rn: use_rn,
                        off,
                        sz: byte_count as u32,
                        post_shift,
                        clobbers: 0,
                        allow_seed: alias_d == 0 && use_rn == rn && (-4095..=4095).contains(&post_off),
                        is_block_op: true,
                    });
                    continue;
                }
            } else if top == 3 && ((raw & 0x0FBF_0E00) == 0x0D2D_0A00 || (raw & 0x0F90_0E00) == 0x0C80_0A00) {
                // AP3 + BS4b: VPUSH / VSTMIA wcache reuse (including `ADD/SUB #imm` aliases) & zero-cost seeding.
                let is_vpush = (raw & 0x0FBF_0E00) == 0x0D2D_0A00;
                let rn = if is_vpush { 13u8 } else { ((raw >> 16) & 0xF) as u8 };
                let words = (raw & 0xFF) as usize;
                let is_double = (raw & (1 << 8)) != 0;
                let high_bit = (raw & (1 << 22)) != 0;
                let first = (((raw >> 12) & 0xF) * 2 + if is_double { 0 } else if high_bit { 1 } else { 0 }) as usize;
                if rn != 15 && words > 0 && (!is_double || (!high_bit && (words & 1) == 0)) && first + words <= 32 {
                    let byte_count = (words * 4) as i32;
                    let writeback = is_vpush || (raw & (1 << 21)) != 0;
                    let start_off = if is_vpush { -byte_count } else { 0 };
                    let post_shift = if is_vpush {
                        -byte_count
                    } else if writeback {
                        byte_count
                    } else {
                        0
                    };
                    let post_off = start_off - post_shift;
                    let (use_rn, off, alias_d) = if !writeback {
                        alias_map
                            .get(&insn.pc)
                            .copied()
                            .map_or((rn, start_off, 0), |(ar, d)| (ar, start_off + d, d))
                    } else {
                        (rn, start_off, 0)
                    };
                    out.push(CacheEvent::Access {
                        pc: insn.pc,
                        rn: use_rn,
                        off,
                        sz: byte_count as u32,
                        post_shift,
                        clobbers: 0,
                        allow_seed: alias_d == 0 && use_rn == rn && (-4095..=4095).contains(&post_off),
                        is_block_op: true,
                    });
                    continue;
                }
            }
        }

        // Non-access instructions: selective clobbers, base shifts, or full barrier.
        if top == 3 && (raw & 0x0F20_0E00) == 0x0D00_0A00 {
            // AT1d: Opposite-direction native VLDR/VSTR (F32 & F64 D0..D15, not VSTR [pc])
            // never modifies GPRs or clears the opposite cache!
            let is_double = (raw & (1 << 8)) != 0;
            let rn = ((raw >> 16) & 0xF) as u8;
            let is_load = (raw & (1 << 20)) != 0;
            if (!is_double || (raw & (1 << 22)) == 0) && (is_load || rn != 15) {
                continue;
            }
        }
        if top == 3
            && ((raw & 0x0FBF_0E00) == 0x0D2D_0A00
                || (raw & 0x0FBF_0E00) == 0x0CBD_0A00
                || (raw & 0x0F90_0E00) == 0x0C90_0A00
                || (raw & 0x0F90_0E00) == 0x0C80_0A00)
        {
            // AP3 + AW1c: Opposite-direction VPUSH/VPOP/VLDMIA/VSTMIA preserves the other cache;
            // VPUSH/VSTMIA can also seed rcache at zero extra cost when `!is_write`.
            let is_vpush = (raw & 0x0FBF_0E00) == 0x0D2D_0A00;
            let is_vpop = (raw & 0x0FBF_0E00) == 0x0CBD_0A00;
            let is_vstm = (raw & 0x0F90_0E00) == 0x0C80_0A00;
            let rn = if is_vpush || is_vpop { 13u8 } else { ((raw >> 16) & 0xF) as u8 };
            let words = (raw & 0xFF) as usize;
            let is_double = (raw & (1 << 8)) != 0;
            let high_bit = (raw & (1 << 22)) != 0;
            let first = (((raw >> 12) & 0xF) * 2 + if is_double { 0 } else if high_bit { 1 } else { 0 }) as usize;
            if rn != 15 && words > 0 && (!is_double || (!high_bit && (words & 1) == 0)) && first + words <= 32 {
                let writeback = is_vpush || is_vpop || (raw & (1 << 21)) != 0;
                let byte_count = (words * 4) as i32;
                let start_off = if is_vpush { -byte_count } else { 0 };
                let delta = if is_vpush { -byte_count } else if writeback { byte_count } else { 0 };
                if !is_write
                    && (is_vpush || is_vstm)
                    && !wcache_claimed.map_or(false, |s| s.contains(&insn.pc))
                {
                    let post_off = start_off - delta;
                    out.push(CacheEvent::SeedOnly {
                        pc: insn.pc,
                        rn,
                        post_off,
                        post_shift: delta,
                    });
                } else if writeback {
                    out.push(CacheEvent::Shift { rn, delta });
                }
                continue;
            }
        }
        if top == 2 && (raw & 0x0200_0000) == 0 && (raw & 0xFFFF) != 0 && (raw & (1 << 15)) == 0 {
            let is_ldm = (raw & (1 << 20)) != 0;
            let rn = ((raw >> 16) & 0xF) as u8;
            let mask = raw & 0xFFFF;
            let writeback = (raw & (1 << 21)) != 0;
            if !is_write && !is_ldm && rn != 15 && (!writeback || (mask & (1 << rn)) == 0) {
                // AW1c: STM/PUSH can seed rcache (`x15`/`w16`) at zero extra cost when wcache does not claim it.
                let count = mask.count_ones() as i32;
                let byte_count = count * 4;
                let pre_index = (raw & (1 << 24)) != 0;
                let add_offset = (raw & (1 << 23)) != 0;
                let start_off = if add_offset && !pre_index {
                    0
                } else if add_offset {
                    4
                } else if pre_index {
                    -byte_count
                } else {
                    -byte_count + 4
                };
                let post_shift = if !writeback {
                    0
                } else if add_offset {
                    byte_count
                } else {
                    -byte_count
                };
                if !wcache_claimed.map_or(false, |s| s.contains(&insn.pc)) {
                    let post_off = start_off - post_shift;
                    out.push(CacheEvent::SeedOnly {
                        pc: insn.pc,
                        rn,
                        post_off,
                        post_shift,
                    });
                } else if post_shift != 0 {
                    out.push(CacheEvent::Shift { rn, delta: post_shift });
                }
                continue;
            }
            let mut cmask = 0u16;
            if is_ldm {
                cmask |= (mask & 0x7FFF) as u16;
            }
            if writeback && rn < 15 {
                cmask |= 1u16 << rn;
            }
            if cmask != 0 {
                out.push(CacheEvent::Clobber(cmask));
            }
            // CM-2: Non-writeback, non-PC LDM can seed `wcache` for a following same-base store
            // (e.g. `#4 0x0010A470` `LDM r1, {r2, r3}; ...; STRLO r3, [r1]`).
            if is_write && is_ldm && !writeback && rn < 15 && (mask & (1 << rn)) == 0 {
                let count = mask.count_ones() as i32;
                let byte_count = count * 4;
                let pre_index = (raw & (1 << 24)) != 0;
                let add_offset = (raw & (1 << 23)) != 0;
                let start_off = if add_offset && !pre_index {
                    0
                } else if add_offset {
                    4
                } else if pre_index {
                    -byte_count
                } else {
                    -byte_count + 4
                };
                if (-4095..=4095).contains(&start_off) {
                    out.push(CacheEvent::SeedOnly {
                        pc: insn.pc,
                        rn,
                        post_off: start_off,
                        post_shift: 0,
                    });
                }
            }
            continue;
        }
        if top == 3 && matches!(raw & 0x0FF0_0FD0, 0x0C40_0B10 | 0x0C50_0B10) {
            // AU1b: Native VMOV Dm, Rt, Rt2 / VMOV Rt, Rt2, Dm (D0..D15) never clears caches.
            let first_core = ((raw >> 12) & 0xF) as u8;
            let second_core = ((raw >> 16) & 0xF) as u8;
            let dbl_reg = (raw & 0xF) + (((raw >> 5) & 1) * 16);
            if first_core != 15 && second_core != 15 && dbl_reg < 16 {
                if (raw & (1 << 20)) != 0 {
                    out.push(CacheEvent::Clobber((1u16 << first_core) | (1u16 << second_core)));
                }
                continue;
            }
        }
        if top == 2
            || (raw & 0x0F00_0000) == 0x0F00_0000
            || (raw & 0x0FFF_FFF0) == 0x012F_FF30
            || (top == 3 && (raw & 0x0E00_0E00) == 0x0C00_0A00)
        {
            out.push(CacheEvent::ClearAll);
        } else if top == 0 {
            if (raw & 0x0200_0000) != 0 {
                let op = (raw >> 21) & 0xF;
                let rn = ((raw >> 16) & 0xF) as u8;
                let rd = ((raw >> 12) & 0xF) as u8;
                if matches!(op, 0x2 | 0x4) && rd == rn && rn != 15 {
                    let imm_val = (raw & 0xFF).rotate_right(((raw >> 8) & 0xF) * 2);
                    if imm_val <= 4095 {
                        let delta = if op == 0x4 { imm_val as i32 } else { -(imm_val as i32) };
                        out.push(CacheEvent::Shift { rn, delta });
                        continue;
                    }
                }
                if (!matches!(op, 0x8..=0xB) || (raw & (1 << 20)) == 0) && rd < 15 {
                    out.push(CacheEvent::Clobber(1u16 << rd));
                }
            } else if (raw & 0x90) == 0x90 {
                let rd_hi = ((raw >> 16) & 0xF) as u8;
                let rd_lo = ((raw >> 12) & 0xF) as u8;
                let mut cmask = 0u16;
                if (raw & 0x0FC0_00F0) == 0x0000_0090 {
                    // MUL / MLA: writes Rd in bits [19:16] only; bits [15:12] is SBZ/Ra.
                    if rd_hi < 15 { cmask |= 1u16 << rd_hi; }
                } else {
                    if rd_hi < 15 { cmask |= 1u16 << rd_hi; }
                    if rd_lo < 15 { cmask |= 1u16 << rd_lo; }
                }
                if (raw & 0x0010_00F0) == 0x0000_00D0 && rd_lo + 1 < 15 {
                    cmask |= 1u16 << (rd_lo + 1);
                }
                if cmask != 0 {
                    out.push(CacheEvent::Clobber(cmask));
                }
                // CM-2: Non-writeback immediate LDRH/LDRSB/LDRSH can seed `wcache` for a same-base store.
                if is_write
                    && (raw & 0x0F50_0090) == 0x0150_0090
                    && matches!((raw >> 5) & 3, 1..=3)
                {
                    let rn = ((raw >> 16) & 0xF) as u8;
                    let rd = ((raw >> 12) & 0xF) as u8;
                    if rn < 15 && rd < 15 && rd != rn {
                        let imm = (((raw >> 4) & 0xF0) | (raw & 0xF)) as i32;
                        let off = if (raw & 0x0080_0000) != 0 { imm } else { -imm };
                        out.push(CacheEvent::SeedOnly {
                            pc: insn.pc,
                            rn,
                            post_off: off,
                            post_shift: 0,
                        });
                    }
                }
            } else {
                let op = (raw >> 21) & 0xF;
                let rd = ((raw >> 12) & 0xF) as u8;
                if (!matches!(op, 0x8..=0xB) || (raw & (1 << 20)) == 0) && rd < 15 {
                    out.push(CacheEvent::Clobber(1u16 << rd));
                }
            }
        } else if top == 1 {
            if (raw & 0x0200_0010) == 0x0200_0010 {
                // AU1b: Media / dual-multiply ops never do LDR/STR base-register writeback.
                if is_native_media_top1(raw) {
                    let (_, gw, _, _, _) = crate::program_info::insn_gpr_vfp_rw(raw);
                    if gw != 0 {
                        out.push(CacheEvent::Clobber(gw));
                    }
                } else {
                    out.push(CacheEvent::ClearAll);
                }
            } else {
                let mut cmask = 0u16;
                if (raw & 0x0010_0000) != 0 {
                    let rd = ((raw >> 12) & 0xF) as u8;
                    if rd < 15 { cmask |= 1u16 << rd; }
                }
                if (raw & 0x0020_0000) != 0 || (raw & 0x0100_0000) == 0 {
                    let rn = ((raw >> 16) & 0xF) as u8;
                    if rn < 15 { cmask |= 1u16 << rn; }
                }
                if cmask != 0 {
                    out.push(CacheEvent::Clobber(cmask));
                }
                // CM-2: Non-writeback immediate LDR/LDRB can seed `wcache` for a following same-base store.
                if is_write && (raw & 0x0330_0000) == 0x0110_0000 {
                    let rn = ((raw >> 16) & 0xF) as u8;
                    let rd = ((raw >> 12) & 0xF) as u8;
                    if rn < 15 && rd < 15 && rd != rn {
                        let imm = (raw & 0xFFF) as i32;
                        let base_off = if (raw & 0x0080_0000) != 0 { imm } else { -imm };
                        let (use_rn, off, alias_d) = alias_map
                            .get(&insn.pc)
                            .copied()
                            .filter(|&(_, d)| (-4095..=4095).contains(&(base_off + d)))
                            .map_or((rn, base_off, 0), |(ar, d)| (ar, base_off + d, d));
                        if alias_d == 0 && rd != use_rn && (-4095..=4095).contains(&off) {
                            out.push(CacheEvent::SeedOnly {
                                pc: insn.pc,
                                rn: use_rn,
                                post_off: off,
                                post_shift: 0,
                            });
                        }
                    }
                }
            }
        } else if top == 3 && ((raw & 0x0FF0_0F7F) == 0x0E10_0A10 || (raw & 0x0FFF_0FFF) == 0x0EF1_0A10) {
            let rd = ((raw >> 12) & 0xF) as u8;
            if rd < 15 {
                out.push(CacheEvent::Clobber(1u16 << rd));
            }
        }
    }
    out
}

/// Count future hits for `(rn, cur_off)` across `events[start..]` followed by optional `tail`.
fn count_future_cache_hits(
    events: &[CacheEvent],
    start: usize,
    tail: &[CacheEvent],
    rn: u8,
    mut cur_off: i32,
) -> usize {
    let mut hits = 0usize;
    let mut scan = |slice: &[CacheEvent]| -> bool {
        for &ev in slice {
            match ev {
                CacheEvent::Access { rn: arn, off, sz, post_shift, clobbers, is_block_op, .. } => {
                    if cache_event_hits(rn, cur_off, arn, off, sz, is_block_op) {
                        hits += 1;
                        if post_shift != 0 {
                            cur_off -= post_shift;
                            if !(-4095..=4095).contains(&cur_off) {
                                return false;
                            }
                        }
                    } else if arn == rn && post_shift != 0 {
                        return false;
                    }
                    if (clobbers & (1u16 << rn)) != 0 {
                        return false;
                    }
                }
                CacheEvent::Shift { rn: srn, delta } => {
                    if srn == rn {
                        cur_off -= delta;
                        if !(-4095..=4095).contains(&cur_off) {
                            return false;
                        }
                    }
                }
                CacheEvent::SeedOnly { rn: srn, post_shift, .. } => {
                    if srn == rn && post_shift != 0 {
                        cur_off -= post_shift;
                        if !(-4095..=4095).contains(&cur_off) {
                            return false;
                        }
                    }
                }
                CacheEvent::Clobber(mask) => {
                    if (mask & (1u16 << rn)) != 0 {
                        return false;
                    }
                }
                CacheEvent::ClearAll => return false,
            }
        }
        true
    };
    if scan(&events[start..]) && !tail.is_empty() {
        let _ = scan(tail);
    }
    hits
}

#[derive(Clone, Debug)]
pub struct LoopCarryHeader {
    pub fwd_preds: Vec<u32>,
    pub back_preds: Vec<u32>,
    pub body: HashSet<u32>,
}

fn has_block_copy_pair(insns: &[IrInsn]) -> bool {
    if insns.len() < 4 {
        return false;
    }
    for i in 0..insns.len() - 1 {
        let r0 = insns[i].raw;
        let r1 = insns[i + 1].raw;
        if ((r0 & 0xFFF0_0000) == 0xE590_0000 && (r1 & 0xFFF0_0000) == 0xE580_0000)
            || ((r0 & 0xFFF0_0FFF) == 0xE490_0004 && (r1 & 0xFFF0_0FFF) == 0xE480_0004)
            || ((r0 & 0xFFB0_0F00) == 0xED90_0A00 && (r1 & 0xFFB0_0F00) == 0xED80_0A00)
            || ((r0 & 0xFFF0_0F00) == 0xED90_0B00 && (r1 & 0xFFF0_0F00) == 0xED80_0B00)
        {
            return true;
        }
    }
    false
}

fn is_loop_cache_safe_top3(raw: u32, vfp_mode: u8) -> bool {
    if (raw & 0x0F20_0E00) == 0x0D00_0A00 {
        let is_dbl = (raw & (1 << 8)) != 0;
        if is_dbl && (raw & (1 << 22)) != 0 {
            return false;
        }
        let rn = (raw >> 16) & 0xF;
        if rn == 15 && (raw & (1 << 20)) == 0 {
            return false; // VSTR [pc, ...] is not natively emitted
        }
        return true; // VLDR / VSTR (F32 & F64 D0..D15)
    }
    if vfp_mode == 0 {
        return false;
    }
    if (raw & 0x0FFF_0FFF) == 0x0EF1_0A10 {
        return true; // VMRS APSR_nzcv / Rt, FPSCR
    }
    if (raw & 0x0FE0_0F7F) == 0x0E00_0A10 && ((raw >> 12) & 0xF) < 15 {
        return true; // VMOV Sn <-> Rt (Rt != pc)
    }
    if matches!(raw & 0x0FF0_0FD0, 0x0C40_0B10 | 0x0C50_0B10) {
        let first_core = (raw >> 12) & 0xF;
        let second_core = (raw >> 16) & 0xF;
        let dbl_reg = (raw & 0xF) + (((raw >> 5) & 1) * 16);
        if first_core != 15 && second_core != 15 && dbl_reg < 16 {
            return true; // AU1b: VMOV Dm, Rt, Rt2 / VMOV Rt, Rt2, Dm (D0..D15)
        }
    }
    if (raw & 0x0FBF_0FD0) == 0x0EB0_0B40 && (raw & ((1 << 22) | (1 << 5))) == 0 {
        return true; // AU1b: VMOV.F64 Dd, Dm (D0..D15)
    }
    if is_vfp_binary64_supported(raw) {
        let unary = raw & 0x0FBF_0FD0;
        let ternary = raw & 0x0FB0_0F50;
        return matches!(
            unary,
            0x0EB0_0BC0
                | 0x0EB1_0B40
                | 0x0EB8_0B40
                | 0x0EB8_0BC0
                | 0x0EBD_0BC0
                | 0x0EBC_0BC0
                | 0x0EB7_0AC0
                | 0x0EB7_0BC0
                | 0x0EB4_0B40
                | 0x0EB4_0BC0
                | 0x0EB1_0BC0
        ) || matches!(
            ternary,
            0x0E00_0B00
                | 0x0E00_0B40
                | 0x0E10_0B00
                | 0x0E10_0B40
                | 0x0E20_0B00
                | 0x0E20_0B40
                | 0x0E30_0B00
                | 0x0E30_0B40
                | 0x0E80_0B00
        );
    }
    if (raw & 0x0F00_0F10) == 0x0E00_0A00 {
        let unary = raw & 0x0FBF_0FD0;
        if matches!(
            unary,
            0x0EB0_0A40
                | 0x0EB0_0AC0
                | 0x0EB1_0A40
                | 0x0EB1_0AC0
                | 0x0EB4_0A40
                | 0x0EB4_0AC0
                | 0x0EB8_0A40
                | 0x0EB8_0AC0
                | 0x0EBC_0AC0
                | 0x0EBD_0AC0
        ) {
            return true;
        }
        let ternary = raw & 0x0FB0_0F50;
        if matches!(
            ternary,
            0x0E00_0A00
                | 0x0E00_0A40
                | 0x0E10_0A00
                | 0x0E10_0A40
                | 0x0E20_0A00
                | 0x0E20_0A40
                | 0x0E30_0A00
                | 0x0E30_0A40
                | 0x0E80_0A00
        ) {
            return true;
        }
    }
    false
}

/// AU1b: Exact match to `op26 == 1 && (raw & 0x0200_0010) == 0x0200_0010` media / dual-multiply
/// instructions emitted natively in `emitter/alu.rs` without `emit_exec_helper`.
fn is_native_media_top1(raw: u32) -> bool {
    if matches!(raw & 0x0FF0_00D0, 0x0700_0010 | 0x0700_0050 | 0x0740_0010 | 0x0740_0050) {
        return true; // SMUAD/SMUSD/SMLAD/SMLSD, SMLALD/SMLSLD
    }
    if (raw & 0x0F00_0010) != 0x0600_0010 {
        return false;
    }
    if matches!(raw & 0x0FFF_0FF0, 0x06BF_0F30 | 0x06BF_0FB0 | 0x06FF_0FB0) {
        return true; // REV / REV16 / REVSH
    }
    if matches!(raw & 0x0FF0_0070, 0x0680_0010 | 0x0680_0050) {
        return true; // PKHBT / PKHTB
    }
    if matches!(
        raw & 0x0FF0_00F0,
        0x06A0_0070 | 0x06B0_0070 | 0x06E0_0070 | 0x06F0_0070 | 0x0680_0070 | 0x06C0_0070
    ) {
        return true; // SXT* / UXT* / SXTB16 / UXTB16
    }
    if matches!(raw & 0x0FE0_0030, 0x06A0_0010 | 0x06E0_0010)
        || matches!(raw & 0x0FF0_0FF0, 0x06A0_0F30 | 0x06E0_0F30)
    {
        return true; // SSAT / USAT / SSAT16 / USAT16
    }
    if (raw & 0x0F80_0010) == 0x0600_0010 {
        let op1 = (raw >> 20) & 7;
        let op2 = (raw >> 5) & 7;
        if (matches!(op1, 2 | 3 | 6 | 7) && matches!(op2, 0 | 1 | 2 | 3 | 4 | 7))
            || (matches!(op1, 1 | 5) && matches!(op2, 0 | 1 | 2 | 3))
        {
            return true; // Q/H/S/U parallel SIMD add/sub
        }
    }
    false
}

/// Shared conservative whitelist for natural-loop cache & `w8` preservation:
/// returns `Some(gpr_writes)` iff `raw` never calls `begin_cond`, `emit_exec_helper`,
/// `clear_mem_caches`, `BL`/`BLX`, `LDM`/`STM`, `VLDM`/`VSTM`, `LDREX`/`STREX`, or `VMSR`.
fn loop_safe_insn_gpr_writes(raw: u32, vfp_mode: u8) -> Option<u16> {
    if (raw & 0x0F00_0000) == 0x0A00_0000 && (raw >> 28) != 0xF {
        return Some(0);
    }
    if (raw >> 28) != 0xE {
        return None;
    }
    let top = (raw >> 26) & 3;
    if top == 2 {
        return None; // LDM/STM/BL/etc.
    }
    if top == 0
        && ((raw & 0x0FB0_F000) == 0x0320_F000
            || (raw & 0x0FBF_0FFF) == 0x010F_0000
            || (raw & 0x0FB0_FFF0) == 0x0120_F000
            || (raw & 0x0FF0_0090) == 0x0120_0080
            || (raw & 0x0F80_0FF0) == 0x0180_0F90)
    {
        return None; // MSR #imm / MRS / MSR reg / hints / SMULWy / SMLAWy / LDREX* / STREX*
    }
    if top == 1 && (raw & 0x0200_0010) == 0x0200_0010 && !is_native_media_top1(raw) {
        return None;
    }
    if top == 3 && !is_loop_cache_safe_top3(raw, vfp_mode) {
        return None;
    }
    let (_, gw, _, _, may_throw) = crate::program_info::insn_gpr_vfp_rw(raw);
    if may_throw {
        return None;
    }
    Some(gw)
}

/// AU4: True iff executing predicated `raw` inside `begin_cond` preserves `w8_has_fpscr_bad`
/// (i.e. neither fast path nor cold fallback clobbers `w8` without reloading from `[sp, #fpscr_spill_off]`).
pub(crate) fn cond_body_preserves_w8(raw: u32, vfp_mode: u8) -> bool {
    let cond = (raw >> 28) & 0xF;
    if cond >= 0xE {
        return false;
    }
    if (raw & 0x0E00_0000) == 0x0A00_0000
        || (raw & 0x0FFF_FFF0) == 0x012F_FF10
        || (raw & 0x0FFF_FFF0) == 0x012F_FF30
    {
        return false; // B / BL / BX / BLX
    }
    let top = (raw >> 26) & 3;
    if top == 0 && ((raw >> 12) & 0xF) == 15 {
        let op = (raw >> 21) & 0xF;
        if (raw & 0x0200_0000) == 0 && (raw & 0x90) == 0x90 {
            return false;
        }
        if !matches!(op, 0x8..=0xB) {
            return false; // DP writing pc
        }
    }
    if top == 1
        && (raw & 0x0200_0010) != 0x0200_0010
        && (raw & (1 << 20)) != 0
        && ((raw >> 12) & 0xF) == 15
    {
        return false; // LDR pc
    }
    let uncond = (raw & 0x0FFF_FFFF) | 0xE000_0000;
    loop_safe_insn_gpr_writes(uncond, vfp_mode).is_some()
}

/// AW1d: True iff executing predicated `raw` (`cond < 0xE`) performs ZERO memory ops and ZERO
/// helper calls (never touches `x15`/`w16`/`w17`/`wcache_fp_reg`/`wcache_ptr_reg`, never branches
/// or writes PC), so `rcache`/`wcache` remain valid for all non-written GPRs.
pub(crate) fn cond_body_preserves_caches(raw: u32) -> bool {
    let cond = (raw >> 28) & 0xF;
    if cond >= 0xE {
        return false;
    }
    if (raw & 0x0E00_0000) == 0x0A00_0000
        || (raw & 0x0FFF_FFF0) == 0x012F_FF10
        || (raw & 0x0FFF_FFF0) == 0x012F_FF30
    {
        return false; // B / BL / BX / BLX
    }
    let top = (raw >> 26) & 3;
    match top {
        0 => {
            if (raw & 0x0FB0_F000) == 0x0320_F000
                || (raw & 0x0FBF_0FFF) == 0x010F_0000
                || (raw & 0x0FB0_FFF0) == 0x0120_F000
                || (raw & 0x0FF0_0090) == 0x0120_0080
                || (raw & 0x0F80_0FF0) == 0x0180_0F90
            {
                return false; // MSR / MRS / hints / SMULWy / SMLAWy / LDREX / STREX
            }
            if (raw & 0x0200_0000) == 0 && (raw & 0x90) == 0x90 {
                // Only pure integer multiplies (no LDRH/STRH/LDRD/STRD)!
                let is_pure_mul = (raw & 0x0FC0_00F0) == 0x0000_0090
                    || (raw & 0x0FF0_00F0) == 0x0060_0090
                    || (raw & 0x0FF0_00F0) == 0x0040_0090
                    || (raw & 0x0F80_00F0) == 0x0080_0090;
                return is_pure_mul && ((raw >> 16) & 0xF) != 15 && ((raw >> 12) & 0xF) != 15;
            }
            let op = (raw >> 21) & 0xF;
            if ((raw >> 12) & 0xF) == 15 && !matches!(op, 0x8..=0xB) {
                return false; // writing PC
            }
            true
        }
        1 => {
            (raw & 0x0200_0010) == 0x0200_0010 && is_native_media_top1(raw)
        }
        3 => {
            // Pure zero-flag register-to-register VMOVs (no memory, no C++ helper, no VMSR)
            if (raw & 0x0FE0_0F7F) == 0x0E00_0A10 && ((raw >> 12) & 0xF) < 15 {
                return true; // VMOV Sn <-> Rt
            }
            if (raw & 0x0FBF_0FD0) == 0x0EB0_0A40 {
                return true; // VMOV.F32 Sd, Sm
            }
            if (raw & 0x0FBF_0FD0) == 0x0EB0_0B40 && (raw & ((1 << 22) | (1 << 5))) == 0 {
                return true; // VMOV.F64 Dd, Dm (D0..D15)
            }
            if matches!(raw & 0x0FF0_0FD0, 0x0C40_0B10 | 0x0C50_0B10) {
                let c1 = (raw >> 12) & 0xF;
                let c2 = (raw >> 16) & 0xF;
                let dm = (raw & 0xF) + (((raw >> 5) & 1) * 16);
                return c1 < 15 && c2 < 15 && dm < 16;
            }
            false
        }
        _ => false,
    }
}

fn loop_body_preserves_cache_hits(
    blocks: &[IrBlock],
    pc_to_idx: &HashMap<u32, usize>,
    decoded: &[Vec<CacheEvent>],
    body: &HashSet<u32>,
    rn: u8,
    off: i32,
    vfp_mode: u8,
) -> (usize, bool) {
    let mut hits = 0usize;
    let mut has_exact_or_reg = false;
    let rn_bit = 1u16 << rn;
    for &xpc in body {
        let Some(&xi) = pc_to_idx.get(&xpc) else { return (0, false) };
        let blk = &blocks[xi];
        if has_block_copy_pair(&blk.insns) {
            return (0, false);
        }
        let has_succ_in_body = blk
            .successors
            .iter()
            .filter_map(|e| e.target)
            .any(|t| body.contains(&t));
        if has_succ_in_body && !rcache_terminal_preserves_cache(blk) {
            return (0, false);
        }
        for insn in &blk.insns {
            let Some(gw) = loop_safe_insn_gpr_writes(insn.raw, vfp_mode) else {
                return (0, false);
            };
            if (gw & rn_bit) != 0 {
                return (0, false);
            }
        }
        for &ev in &decoded[xi] {
            match ev {
                CacheEvent::ClearAll => return (0, false),
                CacheEvent::Clobber(mask) if (mask & rn_bit) != 0 => return (0, false),
                CacheEvent::Shift { rn: srn, .. } if srn == rn => return (0, false),
                CacheEvent::SeedOnly { rn: srn, post_shift, .. } if srn == rn && post_shift != 0 => return (0, false),
                CacheEvent::Access { rn: arn, off: aoff, sz, post_shift, clobbers, is_block_op, .. } => {
                    if (clobbers & rn_bit) != 0 || (arn == rn && post_shift != 0) {
                        return (0, false);
                    }
                    if cache_event_hits(rn, off, arn, aoff, sz, is_block_op) {
                        hits += 1;
                        if aoff == off || aoff == i32::MIN {
                            has_exact_or_reg = true;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    (hits, has_exact_or_reg)
}

/// AT1c + AU4: Conservative verifier guaranteeing `w8_has_fpscr_bad` remains `true` across every
/// back-edge of a natural loop body (no calls, no `emit_exec_helper`, no `VMSR`,
/// no `inlined_bl_targets`, no `LDM`/`STM`; predicated ops allowed iff `cond_body_preserves_w8`).
/// DA-4b: Saved hardware NZCV state across a flag-free fast-path cold branch (`cbz`/`cbnz`).
/// Hot path emits zero `mrs x24, NZCV`; `.cold` saves `mrs x24, NZCV` (if `nzcv_in_hw_only`)
/// on entry and restores `msr NZCV, x24` before jumping back to `done_lbl`.
#[derive(Clone, Copy, Debug)]
pub struct ColdNzcvSave {
    pub nzcv_in_hw_only: bool,
}

#[inline]
fn is_cmp_or_subs_raw(r: u32) -> bool {
    if ((r >> 26) & 3) != 0
        || (r & (1 << 20)) == 0
        || ((r & (1 << 25)) == 0 && (r & 0x90) == 0x90)
        || (r & 0x0190_0000) == 0x0100_0000
    {
        return false;
    }
    let op = (r >> 21) & 0xF;
    let is_rrx = (r & (1 << 25)) == 0 && (r & (1 << 4)) == 0 && ((r >> 5) & 0x7F) == 0x03;
    !is_rrx && (op == 0xA || (op == 0x2 && ((r >> 12) & 0xF) != 15))
}

#[inline]
fn is_fusable_vcmp_uncond(ur: u32) -> Option<bool> {
    if (ur & 0xFFBF_0F50) == 0xEEB4_0A40 {
        Some(false) // F32
    } else if (ur & 0xFFBF_0F50) == 0xEEB4_0B40 && (ur & ((1 << 22) | (1 << 5))) == 0 {
        Some(true) // F64
    } else {
        None
    }
}

#[inline]
fn is_nz_only_hw_eligible(ur: u32) -> bool {
    let top = (ur >> 26) & 3;
    let is_dp = top == 0
        && ((ur & (1 << 25)) != 0 || (ur & 0x90) != 0x90)
        && (ur & 0x0190_0000) != 0x0100_0000;
    let is_rrx = is_dp
        && (ur & (1 << 25)) == 0
        && (ur & (1 << 4)) == 0
        && ((ur >> 5) & 0x7F) == 0x03;
    (is_dp
        && !is_rrx
        && (ur & (1 << 20)) != 0
        && matches!((ur >> 21) & 0xF, 0x0 | 0x1 | 0x8 | 0x9 | 0xC | 0xD | 0xE | 0xF)
        && (matches!((ur >> 21) & 0xF, 0x8 | 0x9) || ((ur >> 12) & 0xF) != 15))
        || ((ur & 0x0FD0_00F0) == 0x0010_0090 && ((ur >> 16) & 0xF) != 15)
}

fn loop_body_preserves_x3(
    blocks: &[IrBlock],
    pc_to_idx: &HashMap<u32, usize>,
    body: &HashSet<u32>,
    x3_disallowed: &HashSet<u32>,
    inlined_bl_targets: &HashMap<u32, u32>,
) -> bool {
    for &xpc in body {
        if x3_disallowed.contains(&xpc) || inlined_bl_targets.contains_key(&xpc) {
            return false;
        }
        let Some(&xi) = pc_to_idx.get(&xpc) else { return false };
        let blk = &blocks[xi];
        let has_succ_in_body = blk
            .successors
            .iter()
            .filter_map(|e| e.target)
            .any(|t| body.contains(&t));
        if has_succ_in_body && !rcache_terminal_preserves_cache(blk) {
            return false;
        }
        for e in &blk.successors {
            if matches!(
                e.kind,
                EdgeKind::Call | EdgeKind::DirectCall | EdgeKind::IndirectCall | EdgeKind::Resume | EdgeKind::Unknown
            ) {
                return false;
            }
        }
        for insn in &blk.insns {
            let r = insn.raw;
            if crate::emitter::alu::has_unpredictable_operands(r) || (r & 0x0F00_0000) == 0x0F00_0000 {
                return false;
            }
        }
    }
    true
}

fn loop_body_preserves_w8(
    blocks: &[IrBlock],
    pc_to_idx: &HashMap<u32, usize>,
    body: &HashSet<u32>,
    w8_disallowed: &HashSet<u32>,
    inlined_bl_targets: &HashMap<u32, u32>,
    vfp_mode: u8,
) -> bool {
    for &xpc in body {
        if w8_disallowed.contains(&xpc) || inlined_bl_targets.contains_key(&xpc) {
            return false;
        }
        let Some(&xi) = pc_to_idx.get(&xpc) else { return false };
        let blk = &blocks[xi];
        let has_succ_in_body = blk
            .successors
            .iter()
            .filter_map(|e| e.target)
            .any(|t| body.contains(&t));
        if has_succ_in_body && !rcache_terminal_preserves_cache(blk) {
            return false;
        }
        for insn in &blk.insns {
            let safe = if (insn.raw >> 28) == 0xE
                || ((insn.raw & 0x0F00_0000) == 0x0A00_0000 && (insn.raw >> 28) != 0xF)
            {
                loop_safe_insn_gpr_writes(insn.raw, vfp_mode).is_some()
            } else {
                cond_body_preserves_w8(insn.raw, vfp_mode)
            };
            if !safe {
                return false;
            }
        }
    }
    true
}

/// AT1b: Pick the highest-scoring loop-invariant `(rn, anchor_off)` for Case-B loop-header
/// cache carrying (when no preheader seed matched). Choosing the minimum concrete offset of `rn`
/// in the header block (falling back to the minimum in `body` for top-tested `while` loops)
/// guarantees `delta == 0` / `d_min == 0`, so iteration 0 reseeds in `.cold` and iterations 1..N-1
/// hit the cache in hot path with zero extra instructions inside the loop.
fn pick_case_b_loop_anchor(
    blocks: &[IrBlock],
    pc_to_idx: &HashMap<u32, usize>,
    decoded: &[Vec<CacheEvent>],
    header_pc: u32,
    body: &HashSet<u32>,
    is_write: bool,
    vfp_mode: u8,
) -> Option<(u8, i32, usize)> {
    let mut header_min: [Option<i32>; 15] = [None; 15];
    let mut body_min: [Option<i32>; 15] = [None; 15];
    let update_min = |arr: &mut [Option<i32>; 15], evs: &[CacheEvent]| {
        for &ev in evs {
            if let CacheEvent::Access { rn, off, sz, post_shift, clobbers, is_block_op, .. } = ev {
                if rn < 15
                    && !is_block_op
                    && off != i32::MIN
                    && post_shift == 0
                    && (-4095..=4095).contains(&off)
                    && (clobbers & (1u16 << rn)) == 0
                    && (!is_write || sz < 8)
                {
                    let slot = &mut arr[rn as usize];
                    *slot = Some(match *slot {
                        Some(prev) => prev.min(off),
                        None => off,
                    });
                }
            }
        }
    };
    if let Some(&hi) = pc_to_idx.get(&header_pc) {
        update_min(&mut header_min, &decoded[hi]);
    }
    for &xpc in body {
        if let Some(&xi) = pc_to_idx.get(&xpc) {
            update_min(&mut body_min, &decoded[xi]);
        }
    }

    let mut best: Option<((u8, usize, i32, i32), (u8, i32, usize))> = None;
    for rn in 0..15u8 {
        let (in_header, anchor_off) = if let Some(off) = header_min[rn as usize] {
            (1u8, off)
        } else if let Some(off) = body_min[rn as usize] {
            (0u8, off)
        } else {
            continue;
        };
        let (hits, _) = loop_body_preserves_cache_hits(
            blocks, pc_to_idx, decoded, body, rn, anchor_off, vfp_mode,
        );
        if hits == 0 {
            continue;
        }
        let key = (in_header, hits, -anchor_off.abs(), -(rn as i32));
        if best.map_or(true, |(bk, _)| key > bk) {
            best = Some((key, (rn, anchor_off, hits)));
        }
    }
    best.map(|(_, cand)| cand)
}

/// AM1b + AP1 + AS1: Single-slot eviction-aware simulation over `events` (with optional forward-successor
/// `tail` lookahead). Keeps a hot multi-use base register resident across intervening 1-use accesses
/// to another base, tracking all contributing seed PCs across diamond joins and locked loop bodies.
fn run_single_slot_cache_scan(
    events: &[CacheEvent],
    tail: &[CacheEvent],
    can_export: bool,
    locked: bool,
    slot: &mut Option<(u8, i32, Vec<u32>)>,
    seeds: &mut HashSet<u32>,
    mut hit_pcs: Option<&mut HashSet<u32>>,
) {
    for (i, &ev) in events.iter().enumerate() {
        match ev {
            CacheEvent::Access { pc, rn, off, sz, post_shift, clobbers, allow_seed, is_block_op } => {
                let mut hit = false;
                if let Some((cur_rn, cur_off, ref cur_pcs)) = *slot {
                    if cache_event_hits(cur_rn, cur_off, rn, off, sz, is_block_op) {
                        for &cpc in cur_pcs {
                            seeds.insert(cpc);
                        }
                        if let Some(ref mut hp) = hit_pcs {
                            hp.insert(pc);
                        }
                        hit = true;
                    }
                }
                if hit {
                    let (cur_rn, cur_off, cur_pcs) = slot.take().unwrap();
                    let new_off = cur_off - post_shift;
                    if (clobbers & (1u16 << cur_rn)) == 0 && (-4095..=4095).contains(&new_off) {
                        *slot = Some((cur_rn, new_off, cur_pcs));
                    }
                    continue;
                }
                // Apply side effects of a non-hitting access to any currently cached base first.
                if let Some((cur_rn, _, _)) = *slot {
                    if (clobbers & (1u16 << cur_rn)) != 0 || (cur_rn == rn && post_shift != 0) {
                        *slot = None;
                    }
                }
                if allow_seed && !locked {
                    let post_off = off - post_shift;
                    if (-4095..=4095).contains(&post_off) {
                        let cand_rem = count_future_cache_hits(events, i + 1, tail, rn, post_off);
                        let should_evict = match *slot {
                            None => cand_rem >= 1 || can_export,
                            Some((cur_rn, cur_off, _)) => {
                                let cur_rem = count_future_cache_hits(events, i + 1, tail, cur_rn, cur_off);
                                (cand_rem >= 1 && (cur_rem == 0 || cand_rem > cur_rem))
                                    || (cur_rem == 0 && can_export)
                            }
                        };
                        if should_evict {
                            *slot = Some((rn, post_off, vec![pc]));
                        }
                    }
                }
            }
            CacheEvent::Shift { rn, delta } => {
                if let Some((cur_rn, cur_off, _)) = *slot {
                    if cur_rn == rn {
                        let new_off = cur_off - delta;
                        if (-4095..=4095).contains(&new_off) {
                            if let Some((_, ref mut off_ref, _)) = *slot {
                                *off_ref = new_off;
                            }
                        } else {
                            *slot = None;
                        }
                    }
                }
            }
            CacheEvent::SeedOnly { pc, rn, post_off, post_shift } => {
                if let Some((cur_rn, cur_off, _)) = *slot {
                    if cur_rn == rn && post_shift != 0 {
                        let new_off = cur_off - post_shift;
                        if (-4095..=4095).contains(&new_off) {
                            if let Some((_, ref mut off_ref, _)) = *slot {
                                *off_ref = new_off;
                            }
                        } else {
                            *slot = None;
                        }
                    }
                }
                if !locked && (-4095..=4095).contains(&post_off) {
                    let cand_rem = count_future_cache_hits(events, i + 1, tail, rn, post_off);
                    let should_seed = match *slot {
                        None => cand_rem >= 1 || can_export,
                        Some((cur_rn, cur_off, _)) => {
                            let cur_rem = count_future_cache_hits(events, i + 1, tail, cur_rn, cur_off);
                            (cand_rem >= 1 && (cur_rem == 0 || cand_rem > cur_rem))
                                || (cur_rem == 0 && can_export)
                        }
                    };
                    if should_seed {
                        *slot = Some((rn, post_off, vec![pc]));
                    }
                }
            }
            CacheEvent::Clobber(mask) => {
                if let Some((cur_rn, _, _)) = *slot {
                    if (mask & (1u16 << cur_rn)) != 0 {
                        *slot = None;
                    }
                }
            }
            CacheEvent::ClearAll => {
                *slot = None;
            }
        }
    }
}

/// AW3: Transfer function tracking guest GPRs (`r0..r14`) provably in `0..=31` (`u5`).
/// Used by `emit_shifted_register` to emit 1-insn AArch64 `lsl`/`lsr`/`asr` without `tst #0xE0`+`csel`.
/// Note: NEVER marks `CLZ` (since `clz(0) == 32`).
pub(crate) fn step_known_u5(mask: u16, raw: u32) -> u16 {
    let cond = (raw >> 28) & 0xF;
    if cond == 0xF {
        let (_, gw, _, _, may_throw) = crate::program_info::insn_gpr_vfp_rw(raw);
        return if may_throw { 0 } else { mask & !gw };
    }
    let (_, gw, _, _, may_throw) = crate::program_info::insn_gpr_vfp_rw(raw);
    if may_throw
        || (raw & 0x0F00_0000) == 0x0B00_0000
        || (raw & 0x0FFF_FFF0) == 0x012F_FF30
        || (raw & 0x0F00_0000) == 0x0F00_0000
    {
        return 0;
    }
    let mut out = mask & !gw;
    if cond != 0xE {
        return out;
    }
    let top = (raw >> 26) & 3;
    if top == 0 {
        // MOVW / MOVT
        if (raw & 0x0FF0_0000) == 0x0300_0000 {
            let rd = ((raw >> 12) & 0xF) as u8;
            let imm16 = ((raw >> 4) & 0xF000) | (raw & 0xFFF);
            if rd < 15 && imm16 < 32 {
                out |= 1u16 << rd;
            }
            return out;
        }
        if (raw & 0x0FF0_0000) == 0x0340_0000 {
            let rd = ((raw >> 12) & 0xF) as u8;
            let imm16 = ((raw >> 4) & 0xF000) | (raw & 0xFFF);
            if rd < 15 && imm16 == 0 && (mask & (1u16 << rd)) != 0 {
                out |= 1u16 << rd;
            }
            return out;
        }
        if (raw & 0x0200_0000) != 0 {
            if (raw & 0x0190_0000) == 0x0100_0000 {
                return out; // MSR #imm / hints
            }
            let op = (raw >> 21) & 0xF;
            let rn = ((raw >> 16) & 0xF) as u8;
            let rd = ((raw >> 12) & 0xF) as u8;
            if rd < 15 {
                let imm = (raw & 0xFF).rotate_right(((raw >> 8) & 0xF) * 2);
                let rn_u5 = rn < 15 && (mask & (1u16 << rn)) != 0;
                let prod = match op {
                    0xD => imm < 32,                       // MOV #imm
                    0xF => (!imm) < 32,                    // MVN #imm
                    0x0 => imm < 32 || rn_u5,              // AND rn, #imm
                    0xE => (!imm) < 32 || rn_u5,           // BIC rn, #imm
                    0xC | 0x1 => imm < 32 && rn_u5,        // ORR / EOR rn, #imm
                    _ => false,
                };
                if prod {
                    out |= 1u16 << rd;
                }
            }
            return out;
        }
        if (raw & 0x90) != 0x90 && (raw & 0x0190_0000) != 0x0100_0000 {
            let op = (raw >> 21) & 0xF;
            let rn = ((raw >> 16) & 0xF) as u8;
            let rd = ((raw >> 12) & 0xF) as u8;
            let rm = (raw & 0xF) as u8;
            if rd < 15 {
                let reg_shift = (raw & (1 << 4)) != 0;
                let sh_ty = (raw >> 5) & 3;
                let sh_amt = (raw >> 7) & 0x1F;
                let rm_u5 = rm < 15 && (mask & (1u16 << rm)) != 0;
                let op2_u5 = if !reg_shift {
                    match sh_ty {
                        0 => sh_amt == 0 && rm_u5,
                        1 => sh_amt == 0 || sh_amt >= 27 || rm_u5,
                        2 => rm_u5, // bit 31 is 0 when rm < 32
                        _ => false,
                    }
                } else {
                    matches!(sh_ty, 1 | 2) && rm_u5
                };
                let rn_u5 = rn < 15 && (mask & (1u16 << rn)) != 0;
                let prod = match op {
                    0xD => op2_u5,
                    0x0 => op2_u5 || rn_u5,
                    0xE => rn_u5,
                    0xC | 0x1 => op2_u5 && rn_u5,
                    _ => false,
                };
                if prod {
                    out |= 1u16 << rd;
                }
            }
        }
    } else if top == 1 && (raw & 0x0200_0010) == 0x0200_0010 {
        let rd = ((raw >> 12) & 0xF) as u8;
        if rd < 15 {
            // USAT rd, #sat_imm, rn (saturates to 0..=(2^sat_imm - 1) <= 31 when sat_imm <= 5)
            if (raw & 0x0FE0_0030) == 0x06E0_0010 && ((raw >> 16) & 0x1F) <= 5 {
                out |= 1u16 << rd;
            }
        }
    }
    out
}

/// AW3: Forward intersection dataflow over in-function `Branch`/`Fallthrough` edges computing
/// `known_u5_in[bpc]` (bitmask of guest `r0..r14` provably in `0..=31` on entry to block `bpc`).
fn compute_known_u5_in(
    blocks: &[IrBlock],
    block_pcs: &HashSet<u32>,
    fn_entry: u32,
    function_entries: &StdHashSet<u32>,
    external_entries: &StdHashSet<u32>,
    has_pc_switches: bool,
    block_entry_hooks: bool,
) -> HashMap<u32, u16> {
    let mut u5_in: HashMap<u32, u16> = fx_map_cap(blocks.len());
    if block_entry_hooks || has_pc_switches || blocks.is_empty() {
        return u5_in;
    }
    let mut forced_zero: HashSet<u32> = fx_set();
    forced_zero.insert(fn_entry);
    for blk in blocks {
        if function_entries.contains(&blk.pc) || external_entries.contains(&blk.pc) {
            forced_zero.insert(blk.pc);
        }
    }
    let mut preds: HashMap<u32, Vec<u32>> = fx_map_cap(blocks.len());
    for blk in blocks {
        for e in &blk.successors {
            if let Some(ti) = e.target {
                if block_pcs.contains(&ti) {
                    if matches!(e.kind, EdgeKind::Branch | EdgeKind::Fallthrough) {
                        preds.entry(ti).or_default().push(blk.pc);
                    } else {
                        forced_zero.insert(ti);
                    }
                }
            }
        }
    }
    // BFS reachability from entry/dispatch/resume roots so unreachable dead cycles stay 0.
    let mut reachable: HashSet<u32> = fx_set_cap(blocks.len());
    let mut q: Vec<u32> = forced_zero.iter().copied().filter(|p| block_pcs.contains(p)).collect();
    for &p in &q {
        reachable.insert(p);
    }
    let pc_to_idx: HashMap<u32, usize> = blocks.iter().enumerate().map(|(i, b)| (b.pc, i)).collect();
    let mut qi = 0usize;
    while qi < q.len() {
        let p = q[qi];
        qi += 1;
        if let Some(&bi) = pc_to_idx.get(&p) {
            for e in &blocks[bi].successors {
                if let Some(ti) = e.target {
                    if block_pcs.contains(&ti) && reachable.insert(ti) {
                        q.push(ti);
                    }
                }
            }
        }
    }
    for blk in blocks {
        let init = if forced_zero.contains(&blk.pc)
            || !reachable.contains(&blk.pc)
            || preds.get(&blk.pc).map_or(true, |ps| ps.is_empty())
        {
            0u16
        } else {
            0x7FFFu16
        };
        u5_in.insert(blk.pc, init);
    }
    let mut u5_out: HashMap<u32, u16> = fx_map_cap(blocks.len());
    for _ in 0..18 {
        for blk in blocks {
            let mut m = u5_in[&blk.pc];
            for insn in &blk.insns {
                m = step_known_u5(m, insn.raw);
            }
            u5_out.insert(blk.pc, m);
        }
        let mut changed = false;
        for blk in blocks {
            if forced_zero.contains(&blk.pc) || !reachable.contains(&blk.pc) {
                continue;
            }
            let Some(ps) = preds.get(&blk.pc) else { continue };
            if ps.is_empty() {
                continue;
            }
            let mut joined = 0x7FFFu16;
            for &p in ps {
                joined &= u5_out[&p];
            }
            let cur = u5_in[&blk.pc];
            if joined != cur {
                u5_in.insert(blk.pc, joined);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    u5_in
}

pub fn scan_block_rcache_seeds(insns: &[IrInsn]) -> HashSet<u32> {
    scan_block_rcache_seeds_with_excl(insns, None)
}

pub fn scan_block_rcache_seeds_with_excl(
    insns: &[IrInsn],
    wcache_claimed: Option<&HashSet<u32>>,
) -> HashSet<u32> {
    let mut seeds = fx_set();
    if insns.len() < 2 {
        return seeds;
    }
    let events = decode_cache_events(insns, false, wcache_claimed, None);
    let mut slot = None;
    run_single_slot_cache_scan(&events, &[], false, false, &mut slot, &mut seeds, None);
    seeds
}

fn scan_block_rcache_seeds_with_excl_and_aliases(
    insns: &[IrInsn],
    wcache_claimed: Option<&HashSet<u32>>,
    alias_map: &HashMap<u32, (u8, i32)>,
) -> HashSet<u32> {
    let mut seeds = fx_set();
    if insns.len() < 2 {
        return seeds;
    }
    let events = decode_cache_events(insns, false, wcache_claimed, Some(alias_map));
    let mut slot = None;
    run_single_slot_cache_scan(&events, &[], false, false, &mut slot, &mut seeds, None);
    seeds
}

pub fn rcache_terminal_preserves_cache(block: &IrBlock) -> bool {
    let Some(last) = block.insns.last() else { return false };
    let lraw = last.raw;
    if (lraw & 0x0F00_0000) == 0x0A00_0000 && (lraw >> 28) != 0xF {
        return true;
    }
    block.successors.len() == 1
        && block.successors[0].kind == EdgeKind::Fallthrough
        && (lraw & 0x0F00_0000) != 0x0B00_0000
        && (lraw & 0x0F00_0000) != 0x0F00_0000
        && (lraw & 0x0FFF_FFF0) != 0x012F_FF30
        && (lraw & 0xFE00_0000) != 0xFA00_0000
        && (lraw & 0x0E00_0000) != 0x0800_0000
}

fn scan_fn_cache_seeds(
    blocks: &[IrBlock],
    rcache_forward_preds: &HashMap<u32, Vec<u32>>,
    rcache_loop_headers: &HashMap<u32, LoopCarryHeader>,
    is_write: bool,
    vfp_mode: u8,
    wcache_claimed: Option<&HashSet<u32>>,
    block_aliases: Option<&[HashMap<u32, (u8, i32)>]>,
) -> (HashSet<u32>, HashMap<u32, (u8, i32, bool)>, HashSet<u32>) {
    let n = blocks.len();
    let mut seeds = fx_set();
    let mut hit_pcs = fx_set();
    let mut verified_loops: HashMap<u32, (u8, i32, bool)> = fx_map();
    let mut locked_blocks: Vec<Option<(u8, i32, Vec<u32>)>> = vec![None; n];
    let decoded: Vec<Vec<CacheEvent>> = blocks
        .iter()
        .enumerate()
        .map(|(bi, b)| {
            decode_cache_events(
                &b.insns,
                is_write,
                wcache_claimed,
                block_aliases.map(|a| &a[bi]),
            )
        })
        .collect();
    let mut pc_to_idx: HashMap<u32, usize> = fx_map_cap(n);
    for (i, b) in blocks.iter().enumerate() {
        pc_to_idx.insert(b.pc, i);
    }
    let mut out_slot: Vec<Option<(u8, i32, Vec<u32>)>> = vec![None; n];
    let join_preds = |preds: &[u32],
                      pc_to_idx: &HashMap<u32, usize>,
                      out_slot: &[Option<(u8, i32, Vec<u32>)>]|
     -> Option<(u8, i32, Vec<u32>)> {
        let first_idx = *pc_to_idx.get(&preds[0])?;
        let first = out_slot[first_idx].as_ref()?;
        let (rn, off) = (first.0, first.1);
        let mut pcs = first.2.clone();
        for p in &preds[1..] {
            let p_idx = *pc_to_idx.get(p)?;
            let s = out_slot[p_idx].as_ref()?;
            if s.0 != rn || s.1 != off {
                return None;
            }
            for &pc in &s.2 {
                if !pcs.contains(&pc) {
                    pcs.push(pc);
                }
            }
        }
        Some((rn, off, pcs))
    };

    for (bi, blk) in blocks.iter().enumerate() {
        let mut locked = false;
        let mut slot: Option<(u8, i32, Vec<u32>)> = if let Some(ref lk) = locked_blocks[bi] {
            locked = true;
            Some(lk.clone())
        } else if let Some(lh) = rcache_loop_headers.get(&blk.pc) {
            let no_conflict = lh
                .body
                .iter()
                .all(|x| pc_to_idx.get(x).map_or(true, |&xi| locked_blocks[xi].is_none()));
            let case_a = if no_conflict {
                join_preds(&lh.fwd_preds, &pc_to_idx, &out_slot).and_then(|(rn, off, pcs)| {
                    let (hits_a, has_exact) = loop_body_preserves_cache_hits(
                        blocks, &pc_to_idx, &decoded, &lh.body, rn, off, vfp_mode,
                    );
                    if hits_a > 0 {
                        Some((rn, off, pcs, hits_a, has_exact))
                    } else {
                        None
                    }
                })
            } else {
                None
            };
            // BE2a: If Case-A inherits a preheader offset never accessed at delta==0 inside the loop
            // (e.g. `0x001F9A24` inherits `(r0, 64)` while the loop only reads `#68/#72/#76`), a page
            // crossing between `off` and `min_loop_off` misses on EVERY iteration. Re-anchor via Case-B
            // whenever Case-B achieves at least as many hits with an in-loop `delta==0` anchor.
            let case_b_reanchor = if let Some((_, _, _, hits_a, false)) = case_a {
                pick_case_b_loop_anchor(
                    blocks, &pc_to_idx, &decoded, blk.pc, &lh.body, is_write, vfp_mode,
                )
                .filter(|&(_, _, hits_b)| hits_b >= hits_a)
            } else {
                None
            };
            if let Some((rn, off, _)) = case_b_reanchor {
                verified_loops.insert(blk.pc, (rn, off, true));
                for &x in &lh.body {
                    if let Some(&xi) = pc_to_idx.get(&x) {
                        locked_blocks[xi] = Some((rn, off, Vec::new()));
                    }
                }
                locked = true;
                Some((rn, off, Vec::new()))
            } else if let Some((rn, off, pcs, _, _)) = case_a {
                verified_loops.insert(blk.pc, (rn, off, false));
                for &x in &lh.body {
                    if let Some(&xi) = pc_to_idx.get(&x) {
                        locked_blocks[xi] = Some((rn, off, pcs.clone()));
                    }
                }
                locked = true;
                Some((rn, off, pcs))
            } else if no_conflict {
                // AT1b Case B: No matching preheader seed -> lock best loop-invariant anchor
                // and poison w16/w17 on forward entry so iteration 0 reseeds in `.cold` and
                // iterations 1..N-1 hit the cache in `.hot` with zero extra loop insns.
                if let Some((rn, off, _)) = pick_case_b_loop_anchor(
                    blocks, &pc_to_idx, &decoded, blk.pc, &lh.body, is_write, vfp_mode,
                ) {
                    verified_loops.insert(blk.pc, (rn, off, true));
                    for &x in &lh.body {
                        if let Some(&xi) = pc_to_idx.get(&x) {
                            locked_blocks[xi] = Some((rn, off, Vec::new()));
                        }
                    }
                    locked = true;
                    Some((rn, off, Vec::new()))
                } else {
                    None
                }
            } else {
                None
            }
        } else if let Some(preds) = rcache_forward_preds.get(&blk.pc) {
            join_preds(preds, &pc_to_idx, &out_slot)
        } else {
            None
        };
        let preserves = rcache_terminal_preserves_cache(blk);
        let mut can_export = false;
        let mut single_pred_tail: Option<usize> = None;
        let mut any_tail: Option<usize> = None;
        if preserves {
            for e in &blk.successors {
                if !matches!(e.kind, EdgeKind::Fallthrough | EdgeKind::Branch) {
                    continue;
                }
                let Some(t) = e.target else { continue };
                let fwd_ps = rcache_forward_preds.get(&t);
                let is_fwd = fwd_ps.map_or(false, |ps| ps.contains(&blk.pc))
                    || rcache_loop_headers.get(&t).map_or(false, |lh| lh.fwd_preds.contains(&blk.pc));
                if !is_fwd {
                    continue;
                }
                can_export = true;
                if single_pred_tail.is_none() {
                    if let Some(&ti) = pc_to_idx.get(&t) {
                        if !decoded[ti].is_empty() {
                            if fwd_ps.map_or(false, |ps| ps.len() == 1) {
                                single_pred_tail = Some(ti);
                            } else if any_tail.is_none() {
                                any_tail = Some(ti);
                            }
                        }
                    }
                }
            }
        }
        let tail_slice: &[CacheEvent] = single_pred_tail
            .or(any_tail)
            .map_or(&[], |ti| decoded[ti].as_slice());
        run_single_slot_cache_scan(
            &decoded[bi],
            tail_slice,
            can_export,
            locked,
            &mut slot,
            &mut seeds,
            if is_write { Some(&mut hit_pcs) } else { None },
        );
        if let Some(s) = slot {
            if preserves {
                out_slot[bi] = Some(s);
            }
        }
    }
    let mut claimed = hit_pcs;
    if is_write {
        claimed.extend(seeds.iter().copied());
    }
    (seeds, verified_loops, claimed)
}

pub fn scan_fn_rcache_seeds(
    blocks: &[IrBlock],
    rcache_forward_preds: &HashMap<u32, Vec<u32>>,
    rcache_loop_headers: &HashMap<u32, LoopCarryHeader>,
    vfp_mode: u8,
    wcache_claimed: Option<&HashSet<u32>>,
) -> (HashSet<u32>, HashMap<u32, (u8, i32, bool)>) {
    let (seeds, loops, _) = scan_fn_cache_seeds(
        blocks,
        rcache_forward_preds,
        rcache_loop_headers,
        false,
        vfp_mode,
        wcache_claimed,
        None,
    );
    (seeds, loops)
}

pub fn scan_block_wcache_seeds(insns: &[IrInsn]) -> HashSet<u32> {
    scan_block_wcache_seeds_and_claimed(insns).0
}

pub fn scan_block_wcache_seeds_and_claimed(insns: &[IrInsn]) -> (HashSet<u32>, HashSet<u32>) {
    let mut seeds = fx_set();
    let mut claimed = fx_set();
    if insns.len() < 2 {
        return (seeds, claimed);
    }
    let events = decode_cache_events(insns, true, None, None);
    let mut slot = None;
    run_single_slot_cache_scan(&events, &[], false, false, &mut slot, &mut seeds, Some(&mut claimed));
    claimed.extend(seeds.iter().copied());
    (seeds, claimed)
}

fn scan_block_wcache_seeds_and_claimed_with_aliases(
    insns: &[IrInsn],
    alias_map: &HashMap<u32, (u8, i32)>,
) -> (HashSet<u32>, HashSet<u32>) {
    let mut seeds = fx_set();
    let mut claimed = fx_set();
    if insns.len() < 2 {
        return (seeds, claimed);
    }
    let events = decode_cache_events(insns, true, None, Some(alias_map));
    let mut slot = None;
    run_single_slot_cache_scan(&events, &[], false, false, &mut slot, &mut seeds, Some(&mut claimed));
    claimed.extend(seeds.iter().copied());
    (seeds, claimed)
}

pub fn scan_fn_wcache_seeds(
    blocks: &[IrBlock],
    rcache_forward_preds: &HashMap<u32, Vec<u32>>,
    rcache_loop_headers: &HashMap<u32, LoopCarryHeader>,
    vfp_mode: u8,
) -> (HashSet<u32>, HashMap<u32, (u8, i32, bool)>, HashSet<u32>) {
    scan_fn_cache_seeds(blocks, rcache_forward_preds, rcache_loop_headers, true, vfp_mode, None, None)
}

pub fn scan_block_nz_only_hw_pcs<S1: std::hash::BuildHasher, S2: std::hash::BuildHasher>(
    block: &IrBlock,
    block_pcs: &std::collections::HashSet<u32, S1>,
    block_live_in: &std::collections::HashMap<u32, u8, S2>,
    return_flags_dead: bool,
    block_entry_hooks: bool,
) -> HashSet<u32> {
    let mut nz_only = fx_set();
    if block.insns.is_empty() || block_entry_hooks {
        return nz_only;
    }
    let mut cv_live = true;
    let last = block.insns.last().unwrap();
    let lraw = last.raw;
    let lcond = (lraw >> 28) & 0xF;
    const FLAG_CV: u8 = crate::liveness::FLAG_C | crate::liveness::FLAG_V;
    if lcond == 0xE && (lraw & 0x0F00_0000) == 0x0A00_0000 {
        let t = branch_target(last.pc, lraw);
        if block_pcs.contains(&t) {
            cv_live = (block_live_in.get(&t).copied().unwrap_or(0xF) & FLAG_CV) != 0;
        }
    } else if matches!(lcond, 0 | 1 | 4 | 5) && (lraw & 0x0F00_0000) == 0x0A00_0000 {
        let t = branch_target(last.pc, lraw);
        let ft = last.pc.wrapping_add(4);
        if block_pcs.contains(&t) && block_pcs.contains(&ft) {
            let m = block_live_in.get(&t).copied().unwrap_or(0xF)
                | block_live_in.get(&ft).copied().unwrap_or(0xF);
            cv_live = (m & FLAG_CV) != 0;
        }
    } else if (matches!(lraw, 0xE12F_FF1E | 0xE1A0_F00E)
        || (lcond == 0xE && (lraw & 0x0FF0_8000) == 0x08B0_8000 && ((lraw >> 16) & 0xF) == 13))
        && return_flags_dead
    {
        cv_live = false;
    } else if block.successors.len() == 1 && block.successors[0].kind == EdgeKind::Fallthrough {
        if let Some(ft) = block.successors[0].target {
            if block_pcs.contains(&ft) {
                cv_live = (block_live_in.get(&ft).copied().unwrap_or(0xF) & FLAG_CV) != 0;
            }
        }
    }

    for insn in block.insns.iter().rev() {
        let raw = insn.raw;
        let cond = (raw >> 28) & 0xF;
        let top = (raw >> 26) & 3;
        let is_dp = top == 0
            && ((raw & (1 << 25)) != 0 || (raw & 0x90) != 0x90)
            && (raw & 0x0190_0000) != 0x0100_0000;
        let is_rrx = is_dp
            && (raw & (1 << 25)) == 0
            && (raw & (1 << 4)) == 0
            && ((raw >> 5) & 0x7F) == 0x03;
        if !cv_live && cond == 0xE && is_dp && !is_rrx && (raw & (1 << 20)) != 0 {
            let op = (raw >> 21) & 0xF;
            if matches!(op, 0x0 | 0x1 | 0x8 | 0x9 | 0xC | 0xD | 0xE | 0xF)
                && (matches!(op, 0x8 | 0x9) || ((raw >> 12) & 0xF) != 15)
            {
                nz_only.insert(insn.pc);
            }
        } else if !cv_live
            && cond == 0xE
            && (raw & 0x0FD0_00F0) == 0x0010_0090
            && ((raw >> 16) & 0xF) != 15
        {
            // AN4: MULS/MLAS sets only N/Z (preserving C/V).
            nz_only.insert(insn.pc);
        }
        if cond == 0xE && is_dp && !is_rrx && (raw & (1 << 20)) != 0 {
            let op = (raw >> 21) & 0xF;
            if matches!(op, 0x2 | 0x3 | 0x4 | 0xA | 0xB)
                && (matches!(op, 0xA | 0xB) || ((raw >> 12) & 0xF) != 15)
            {
                cv_live = false;
                continue;
            }
        }
        if !matches!(cond, 0xE | 0 | 1 | 4 | 5) {
            cv_live = true;
            continue;
        }
        if is_dp {
            let op = (raw >> 21) & 0xF;
            if is_rrx
                || matches!(op, 0x5 | 0x6 | 0x7)
                || (!matches!(op, 0x8..=0xB) && ((raw >> 12) & 0xF) == 15)
            {
                cv_live = true;
            }
            continue;
        }
        if (matches!(raw & 0x0FF0_0000, 0x0300_0000 | 0x0340_0000) && ((raw >> 12) & 0xF) != 15)
            || (raw & 0x0FFF_0FF0) == 0x016F_0F10
            || ((raw & 0x0FC0_00F0) == 0x0000_0090 && ((raw >> 16) & 0xF) != 15)
            || matches!(raw, 0xE12F_FF1E | 0xE1A0_F00E)
            || (raw & 0x0F00_0000) == 0x0A00_0000
            || (matches!(raw & 0x0FFF_0FF0, 0x06BF_0F30 | 0x06BF_0FB0 | 0x06FF_0FB0)
                && ((raw >> 12) & 0xF) != 15)
            || (matches!(raw & 0x0FF0_0070, 0x0680_0010 | 0x0680_0050) && ((raw >> 12) & 0xF) != 15)
            || (matches!(raw & 0x0FF0_00F0, 0x06A0_0070 | 0x06B0_0070 | 0x06E0_0070 | 0x06F0_0070)
                && ((raw >> 12) & 0xF) != 15)
            || (top == 1
                && ((raw >> 12) & 0xF) != 15
                && !((raw & (1 << 25)) != 0 && (raw & (1 << 4)) != 0))
            || (top == 0
                && (raw & 0x0E00_0090) == 0x0000_0090
                && (raw & 0x60) != 0
                && ((raw >> 12) & 0xF) != 15
                && !((raw & 0x0010_0060) == 0x0000_0040 && ((raw >> 12) & 0xF) == 14))
            || (top == 2
                && (raw & (1 << 25)) == 0
                && (raw & (1 << 22)) == 0
                && (raw & (1 << 15)) == 0)
            || (raw & 0x0F20_0E00) == 0x0D00_0A00
        {
            continue;
        }
        cv_live = true;
    }
    nz_only
}

/// BH1a: Identify unconditional `N/Z`-only flag-setting instructions (`ANDS`/`ORRS`/`EORS`/
/// `TST`/`TEQ`/`MOVS`/`MVNS`/`BICS`/`MULS`/`MLAS`) whose `N`/`Z` outputs are strictly
/// ephemeral: dead on block exit (or killed in-block by a later unconditional `N`/`Z` writer),
/// and consumed exclusively by `EQ/NE/MI/PL` ops that read HW `NZ` directly with zero
/// intervening HW-`NZCV`-clobbering ops or `begin_cond` labels.
pub fn scan_block_nz_ephemeral_hw_pcs(
    block: &IrBlock,
    block_live_out: &HashMap<u32, u8>,
    block_entry_hooks: bool,
) -> HashSet<u32> {
    let mut ephemeral = fx_set();
    if block.insns.is_empty() || block_entry_hooks {
        return ephemeral;
    }
    let live_out = block_live_out.get(&block.pc).copied().unwrap_or(0xF);
    let mut nz_ephemeral_ok = (live_out & crate::liveness::FLAG_NZ) == 0;
    let mut has_nz_consumer = !nz_ephemeral_ok;

    for (idx, insn) in block.insns.iter().enumerate().rev() {
        let raw = insn.raw;
        let cond = (raw >> 28) & 0xF;
        let top = (raw >> 26) & 3;
        let is_dp = top == 0
            && ((raw & (1 << 25)) != 0 || (raw & 0x90) != 0x90)
            && (raw & 0x0190_0000) != 0x0100_0000;
        let is_rrx = is_dp
            && (raw & (1 << 25)) == 0
            && (raw & (1 << 4)) == 0
            && ((raw >> 5) & 0x7F) == 0x03;
        let dp_op = (raw >> 21) & 0xF;
        let rd = (raw >> 12) & 0xF;

        let is_uncond_logical_s = cond == 0xE
            && is_dp
            && !is_rrx
            && (raw & (1 << 20)) != 0
            && matches!(dp_op, 0x0 | 0x1 | 0x8 | 0x9 | 0xC | 0xD | 0xE | 0xF)
            && (matches!(dp_op, 0x8 | 0x9) || rd != 15);
        let is_uncond_muls = cond == 0xE
            && (raw & 0x0FD0_00F0) == 0x0010_0090
            && ((raw >> 16) & 0xF) != 15;
        if (is_uncond_logical_s || is_uncond_muls) && nz_ephemeral_ok {
            ephemeral.insert(insn.pc);
        }

        let is_uncond_arith_s = cond == 0xE
            && is_dp
            && (raw & (1 << 20)) != 0
            && matches!(dp_op, 0x2 | 0x3 | 0x4 | 0x5 | 0x6 | 0x7 | 0xA | 0xB)
            && (matches!(dp_op, 0xA | 0xB) || rd != 15);
        let is_uncond_vmrs_apsr = raw == 0xEEF1_FA10;
        if is_uncond_logical_s || is_uncond_muls || is_uncond_arith_s || is_uncond_vmrs_apsr {
            nz_ephemeral_ok = true;
            has_nz_consumer = false;
            continue;
        }

        let is_pure_dp_no_s = is_dp
            && !is_rrx
            && (raw & (1 << 20)) == 0
            && matches!(dp_op, 0x0 | 0x1 | 0x2 | 0x3 | 0x4 | 0xC | 0xD | 0xE | 0xF)
            && rd != 15
            && ((raw & (1 << 25)) != 0
                || ((raw & (1 << 4)) == 0 && {
                    let st = (raw >> 5) & 3;
                    let amt = (raw >> 7) & 0x1F;
                    let is_logical = matches!(dp_op, 0x0 | 0x1 | 0xC | 0xD | 0xE | 0xF);
                    st == 0 || ((st == 1 || st == 2) && amt != 0) || (st == 3 && amt != 0 && is_logical)
                }));
        let is_pure_uncond_alu = cond == 0xE
            && (is_pure_dp_no_s
                || (matches!(raw & 0x0FF0_0000, 0x0300_0000 | 0x0340_0000) && rd != 15)
                || ((raw & 0x0FFF_0FF0) == 0x016F_0F10 && rd != 15 && (raw & 0xF) != 15)
                || ((raw & 0x0FD0_00F0) == 0x0000_0090 && ((raw >> 16) & 0xF) != 15)
                || (matches!(raw & 0x0FFF_0FF0, 0x06BF_0F30 | 0x06BF_0FB0 | 0x06FF_0FB0) && rd != 15)
                || (matches!(raw & 0x0FF0_00F0, 0x06A0_0070 | 0x06B0_0070 | 0x06E0_0070 | 0x06F0_0070) && rd != 15));
        let is_pure_nz_pred_csel = matches!(cond, 0 | 1 | 4 | 5)
            && (is_pure_dp_no_s
                || (matches!(raw & 0x0FF0_0000, 0x0300_0000 | 0x0340_0000) && rd != 15)
                || ((raw & 0x0FFF_0FF0) == 0x016F_0F10 && rd != 15 && (raw & 0xF) != 15)
                || (matches!(raw & 0x0FFF_0FF0, 0x06BF_0F30 | 0x06BF_0FB0 | 0x06FF_0FB0)
                    && rd != 15
                    && (raw & 0xF) != 15)
                || (matches!(raw & 0x0FF0_00F0, 0x06A0_0070 | 0x06B0_0070 | 0x06E0_0070 | 0x06F0_0070)
                    && rd != 15
                    && (raw & 0xF) != 15));

        if !has_nz_consumer {
            if !nz_ephemeral_ok {
                continue;
            }
            let eff = instruction_effects_raw(raw);
            if (eff.flag_reads & crate::liveness::FLAG_NZ) == 0 {
                continue;
            }
            let is_nz_branch = idx + 1 == block.insns.len()
                && matches!(cond, 0 | 1 | 4 | 5)
                && (raw & 0x0F00_0000) == 0x0A00_0000;
            let is_mrs = (raw & 0x0FBF_0FFF) == 0x010F_0000;
            if is_nz_branch || is_pure_nz_pred_csel || (matches!(cond, 0 | 1 | 4 | 5) && !is_mrs) {
                has_nz_consumer = true;
            } else {
                nz_ephemeral_ok = false;
                has_nz_consumer = true;
            }
        } else if nz_ephemeral_ok {
            if !is_pure_uncond_alu && !is_pure_nz_pred_csel {
                nz_ephemeral_ok = false;
            }
        }
    }
    ephemeral
}

/// BJ1b: Exact unconditional `(may_read_gpr, must_write_gpr, may_read_vfp, must_write_vfp)`
/// for straight-line entry-block prologue dead-load elimination (`def_before_use`).
/// Returns `None` on ANY predicated/control/PC-writing/unrecognized instruction so `must_write`
/// is NEVER over-approximated and `may_read` is NEVER under-approximated.
fn uncond_must_rw(raw: u32) -> Option<(u16, u16, u32, u32)> {
    #[inline]
    const fn gbit(r: u32) -> u16 {
        if r < 15 { 1u16 << r } else { 0 }
    }
    if (raw >> 28) != 0xE {
        return None;
    }
    let top = (raw >> 26) & 3;
    match top {
        0 => {
            if raw == 0xE320_F000 {
                return Some((0, 0, 0, 0));
            }
            if (raw & 0x0FF0_0000) == 0x0300_0000 {
                // MOVW rd, #imm16
                let rd = (raw >> 12) & 0xF;
                if rd == 15 { return None; }
                return Some((0, gbit(rd), 0, 0));
            }
            if (raw & 0x0FF0_0000) == 0x0340_0000 {
                // MOVT rd, #imm16 (preserves low 16 bits, so reads rd!)
                let rd = (raw >> 12) & 0xF;
                if rd == 15 { return None; }
                let b = gbit(rd);
                return Some((b, b, 0, 0));
            }
            if (raw & 0x0FFF_0FF0) == 0x016F_0F10 {
                // CLZ rd, rm
                let rd = (raw >> 12) & 0xF;
                let rm = raw & 0xF;
                if rd == 15 || rm == 15 { return None; }
                return Some((gbit(rm), gbit(rd), 0, 0));
            }
            if (raw & 0x0200_0000) != 0 {
                if (raw & 0x0190_0000) == 0x0100_0000 {
                    return None; // MSR imm / hints
                }
                let op = (raw >> 21) & 0xF;
                let rn = (raw >> 16) & 0xF;
                let rd = (raw >> 12) & 0xF;
                let is_cmp = matches!(op, 0x8..=0xB);
                if !is_cmp && rd == 15 { return None; }
                let gr = if op == 0xD || op == 0xF { 0 } else { gbit(rn) };
                let gw = if is_cmp { 0 } else { gbit(rd) };
                return Some((gr, gw, 0, 0));
            }
            if (raw & 0x90) != 0x90 {
                if (raw & 0x0190_0000) == 0x0100_0000 {
                    return None; // BX/BLX/MRS/MSR/sat/halfword-mul
                }
                let op = (raw >> 21) & 0xF;
                let rn = (raw >> 16) & 0xF;
                let rd = (raw >> 12) & 0xF;
                let rm = raw & 0xF;
                let is_cmp = matches!(op, 0x8..=0xB);
                if !is_cmp && rd == 15 { return None; }
                let mut gr = gbit(rm) | if op == 0xD || op == 0xF { 0 } else { gbit(rn) };
                if (raw & 0x10) != 0 {
                    gr |= gbit((raw >> 8) & 0xF);
                }
                let gw = if is_cmp { 0 } else { gbit(rd) };
                return Some((gr, gw, 0, 0));
            }
            if (raw & 0x0FC0_00F0) == 0x0000_0090 {
                // MUL / MLA
                let rd = (raw >> 16) & 0xF;
                let ra = (raw >> 12) & 0xF;
                let rs = (raw >> 8) & 0xF;
                let rm = raw & 0xF;
                if rd == 15 { return None; }
                let gr = gbit(rm) | gbit(rs) | if (raw & (1 << 21)) != 0 { gbit(ra) } else { 0 };
                return Some((gr, gbit(rd), 0, 0));
            }
            if (raw & 0x0E00_0090) == 0x0000_0090
                && (raw & 0x60) != 0
                && (raw & 0x0180_00F0) != 0x0180_0090
            {
                // LDRH/STRH/LDRSB/LDRSH/LDRD/STRD
                let op = (raw >> 5) & 3;
                let load = (raw & (1 << 20)) != 0;
                let dbl = (op == 2 || op == 3) && !load;
                let rn = (raw >> 16) & 0xF;
                let rt = (raw >> 12) & 0xF;
                let wb = (raw & (1 << 21)) != 0 || (raw & (1 << 24)) == 0;
                if rt == 15 || (wb && rn == 15) || (dbl && (rt >= 14 || (rt & 1) != 0)) {
                    return None;
                }
                let mut gr = gbit(rn);
                if (raw & (1 << 22)) == 0 {
                    gr |= gbit(raw & 0xF);
                }
                let mut gw = if wb { gbit(rn) } else { 0 };
                if dbl {
                    let pair = gbit(rt) | gbit(rt + 1);
                    if op == 2 { gw |= pair; } else { gr |= pair; }
                } else if load {
                    gw |= gbit(rt);
                } else {
                    gr |= gbit(rt);
                }
                return Some((gr, gw, 0, 0));
            }
            None
        }
        1 => {
            if (raw & 0x0200_0010) == 0x0200_0010 {
                let rd = (raw >> 12) & 0xF;
                if rd == 15 { return None; }
                if (raw & 0x0F80_0070) == 0x0680_0070 {
                    // UXT* / SXT*
                    let rn = (raw >> 16) & 0xF;
                    let rm = raw & 0xF;
                    return Some((gbit(rm) | if rn == 15 { 0 } else { gbit(rn) }, gbit(rd), 0, 0));
                }
                if (raw & 0x0FA0_0070) == 0x07A0_0050 {
                    // UBFX / SBFX
                    return Some((gbit(raw & 0xF), gbit(rd), 0, 0));
                }
                if (raw & 0x0FE0_0070) == 0x07C0_0010 {
                    // BFI / BFC (reads rd!)
                    let rn = raw & 0xF;
                    return Some((gbit(rd) | if rn == 15 { 0 } else { gbit(rn) }, gbit(rd), 0, 0));
                }
                if (raw & 0x0FBF_0F30) == 0x06BF_0F30 {
                    // REV / REV16 / REVSH
                    return Some((gbit(raw & 0xF), gbit(rd), 0, 0));
                }
                if matches!(raw & 0x0FF0_0070, 0x0680_0010 | 0x0680_0050) {
                    // PKHBT / PKHTB
                    return Some((gbit((raw >> 16) & 0xF) | gbit(raw & 0xF), gbit(rd), 0, 0));
                }
                return None;
            }
            if (raw & 0x0120_0000) == 0x0020_0000 {
                return None; // LDRT/STRT
            }
            let rn = (raw >> 16) & 0xF;
            let rt = (raw >> 12) & 0xF;
            let wb = (raw & (1 << 21)) != 0 || (raw & (1 << 24)) == 0;
            let load = (raw & (1 << 20)) != 0;
            if (load && rt == 15) || (wb && rn == 15) {
                return None;
            }
            let mut gr = gbit(rn) | if (raw & (1 << 25)) != 0 { gbit(raw & 0xF) } else { 0 };
            let mut gw = if wb { gbit(rn) } else { 0 };
            if load { gw |= gbit(rt); } else { gr |= gbit(rt); }
            Some((gr, gw, 0, 0))
        }
        2 => {
            if (raw & 0x0200_0000) != 0 || (raw & (1 << 22)) != 0 || (raw & (1 << 15)) != 0 {
                return None; // B/BL, user-mode LDM/STM, or PC in reglist
            }
            let rn = (raw >> 16) & 0xF;
            let regs = (raw & 0x7FFF) as u16;
            if rn == 15 || regs == 0 {
                return None;
            }
            let wb = (raw & (1 << 21)) != 0;
            let load = (raw & (1 << 20)) != 0;
            let gr = gbit(rn) | if load { 0 } else { regs };
            let gw = (if wb { gbit(rn) } else { 0 }) | if load { regs } else { 0 };
            Some((gr, gw, 0, 0))
        }
        _ => {
            if (raw & 0x0F00_0000) == 0x0F00_0000 {
                return None; // SVC
            }
            if matches!(raw & 0x0F30_0E00, 0x0D00_0A00 | 0x0D10_0A00) {
                // VLDR / VSTR
                let is_dbl = (raw & (1 << 8)) != 0;
                if is_dbl && (raw & (1 << 22)) != 0 {
                    return None;
                }
                let vbits = if is_dbl {
                    3u32 << (((raw >> 12) & 0xF) * 2)
                } else {
                    1u32 << ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1))
                };
                let load = (raw & (1 << 20)) != 0;
                let rn = (raw >> 16) & 0xF;
                return Some((gbit(rn), 0, if load { 0 } else { vbits }, if load { vbits } else { 0 }));
            }
            let is_vp = matches!(raw & 0x0FBF_0E00, 0x0D2D_0A00 | 0x0CBD_0A00);
            if is_vp || (raw & 0x0E00_0E00) == 0x0C00_0A00 {
                // VLDM / VSTM / VPUSH / VPOP (exclude VMOV pair 0C40/0C50_0B10)
                if matches!(raw & 0x0FF0_0FD0, 0x0C40_0B10 | 0x0C50_0B10) {
                    return None;
                }
                let is_dbl = (raw & (1 << 8)) != 0;
                let hb = (raw & (1 << 22)) != 0;
                let words = raw & 0xFF;
                if (is_dbl && hb) || words == 0 {
                    return None;
                }
                let first = ((raw >> 12) & 0xF) * 2 + if is_dbl { 0 } else if hb { 1 } else { 0 };
                if first + words > 32 {
                    return None;
                }
                let vbits = if words == 32 {
                    0xFFFF_FFFF
                } else {
                    ((1u32 << words) - 1) << first
                };
                let rn = if is_vp { 13 } else { (raw >> 16) & 0xF };
                let wb = is_vp || (raw & (1 << 21)) != 0;
                let load = (raw & (1 << 20)) != 0;
                return Some((
                    gbit(rn),
                    if wb { gbit(rn) } else { 0 },
                    if load { 0 } else { vbits },
                    if load { vbits } else { 0 },
                ));
            }
            if (raw & 0x0FE0_0F7F) == 0x0E00_0A10 {
                // VMOV Sn <-> Rt
                let rt = (raw >> 12) & 0xF;
                if rt == 15 { return None; }
                let lane = (((raw >> 16) & 0xF) * 2) + ((raw >> 7) & 1);
                let vb = 1u32 << lane;
                return if (raw & (1 << 20)) != 0 {
                    Some((0, gbit(rt), vb, 0))
                } else {
                    Some((gbit(rt), 0, 0, vb))
                };
            }
            if (raw & 0x0F00_0E10) == 0x0E00_0A00 {
                // VFP DP (bit 4 == 0, so excludes VMRS/VMSR/VMOV-core)
                let (vr, vw) = crate::program_info::vfp_insn_rw_masks(raw);
                if (vr, vw) == (0xFFFF_FFFF, 0xFFFF_FFFF) {
                    return None;
                }
                return Some((0, 0, vr, vw));
            }
            None
        }
    }
}

pub(crate) fn cond_run_op_ok(r: u32, cond: u32) -> bool {
    if (r >> 28) != cond {
        return false;
    }
    if (r & 0x0E00_0000) == 0x0A00_0000
        || (r & 0x0F00_0000) == 0x0F00_0000
        || (r & 0x0FFF_FFF0) == 0x012F_FF10
        || (r & 0x0FFF_FFF0) == 0x012F_FF30
    {
        return false;
    }
    let op26 = (r >> 26) & 3;
    match op26 {
        0 => {
            if (r & 0x0FB0_F000) == 0x0320_F000
                || (r & 0x0FBF_0FFF) == 0x010F_0000
                || (r & 0x0FB0_FFF0) == 0x0120_F000
                || (r & 0x0F80_0FF0) == 0x0180_0F90
                || (r & 0x0FB0_0FF0) == 0x0100_0090
            {
                return false; // MSR / MRS / hints / LDREX / STREX / SWP
            }
            if matches!(r & 0x0FF0_0000, 0x0300_0000 | 0x0340_0000) {
                return ((r >> 12) & 0xF) != 15;
            }
            if (r & (1 << 25)) == 0 && (r & 0x90) == 0x90 {
                let rd = (r >> 12) & 0xF;
                let rn = (r >> 16) & 0xF;
                if (r & 0x60) == 0 {
                    return rn != 15 && rd != 15; // MUL/MLA/MLS/UMULL/SMULL
                }
                let wb = (r & (1 << 21)) != 0 || (r & (1 << 24)) == 0;
                return rd != 15 && !(wb && rn == 15);
            }
            let op = (r >> 21) & 0xF;
            if !matches!(op, 0x8..=0xB) && ((r >> 12) & 0xF) == 15 {
                return false;
            }
            true
        }
        1 => {
            if (r & 0x0200_0010) == 0x0200_0010 {
                return is_native_media_top1(r) && ((r >> 12) & 0xF) != 15;
            }
            let rd = (r >> 12) & 0xF;
            let rn = (r >> 16) & 0xF;
            let wb = (r & (1 << 21)) != 0 || (r & (1 << 24)) == 0;
            rd != 15 && !(wb && rn == 15)
        }
        2 => (r & 0x0200_0000) == 0 && (r & (1 << 22)) == 0 && (r & (1 << 15)) == 0,
        3 => {
            if !matches!((r >> 8) & 0xF, 10 | 11) {
                return false;
            }
            if (r & 0x0FEF_0FFF) == 0x0EE1_0A10 {
                return false; // VMSR
            }
            true
        }
        _ => false,
    }
}

pub(crate) fn cond_run_writes_flags(r: u32) -> bool {
    if instruction_effects_raw(r).flag_writes != 0 {
        return true;
    }
    if (r & 0x0FFF_FFFF) == 0x0EF1_FA10 {
        return true;
    }
    let op26 = (r >> 26) & 3;
    if op26 == 0
        && (r & (1 << 20)) != 0
        && !matches!(r & 0x0FF0_0000, 0x0300_0000 | 0x0340_0000)
        && !((r & (1 << 25)) == 0 && (r & 0x90) == 0x90 && (r & 0x60) != 0)
    {
        return true;
    }
    false
}

/// BJ2: Rejects instructions that read CPSR flags besides their condition code (`ADC`/`SBC`/`RSC`/`RRX`).
pub(crate) fn cond_run_reads_other_flags(r: u32) -> bool {
    let op26 = (r >> 26) & 3;
    if op26 == 0 && (r & 0x0190_0000) != 0x0100_0000 {
        let is_imm = (r & (1 << 25)) != 0;
        if is_imm || (r & 0x90) != 0x90 {
            let op = (r >> 21) & 0xF;
            if matches!(op, 0x5 | 0x6 | 0x7) {
                return true;
            }
            if !is_imm && (r & (1 << 4)) == 0 && ((r >> 5) & 0x7F) == 0x03 {
                return true; // RRX
            }
        }
    }
    false
}

/// BM4: Pure unconditional non-SP, non-PC, non-flag-setting GPR register/immediate instruction
/// that can safely be emitted after a hoisted `VPUSH` / `SUB sp` in `PUSH + ... + VPUSH [+ SUB sp]`.
fn is_pure_prologue_hoist_ok(raw: u32) -> bool {
    if (raw >> 28) != 0xE {
        return false;
    }
    if ((raw >> 26) & 3) != 0 {
        return false;
    }
    // MOVW / MOVT
    if matches!(raw & 0x0FF0_0000, 0x0300_0000 | 0x0340_0000) {
        let rd = (raw >> 12) & 0xF;
        return rd != 13 && rd != 15;
    }
    // Non-S data processing (immediate or register), excluding MSR/MRS/misc and multiply/extra load-store.
    if (raw & (1 << 20)) != 0 || (raw & 0x0190_0000) == 0x0100_0000 {
        return false;
    }
    let op = (raw >> 21) & 0xF;
    if !matches!(op, 0x0 | 0x1 | 0x2 | 0x3 | 0x4 | 0xC | 0xD | 0xE | 0xF) {
        return false;
    }
    let rd = (raw >> 12) & 0xF;
    if rd == 13 || rd == 15 {
        return false;
    }
    if !matches!(op, 0xD | 0xF) {
        let rn = (raw >> 16) & 0xF;
        if rn == 13 || rn == 15 {
            return false;
        }
    }
    if (raw & (1 << 25)) != 0 {
        return true;
    }
    if (raw & 0x90) == 0x90 {
        return false;
    }
    let rm = raw & 0xF;
    if rm == 13 || rm == 15 {
        return false;
    }
    if (raw & (1 << 4)) != 0 {
        let rs = (raw >> 8) & 0xF;
        if rs == 13 || rs == 15 {
            return false;
        }
    } else if ((raw >> 5) & 0x7F) == 0x03 {
        // RRX reads CPSR.C
        return false;
    }
    true
}

/// BM6: Conservative check for any AArch64 instruction word that reads/writes `SP` or is `BLR`.
#[inline]
fn insn_references_sp(w: u32) -> bool {
    // Load/store instructions: Rn (bits 9:5) == 31 is SP.
    if (w & 0x0A00_0000) == 0x0800_0000 {
        return ((w >> 5) & 31) == 31;
    }
    // Add/sub immediate: Rn == 31 is SP; Rd == 31 is SP when S == 0.
    if (w & 0x1F00_0000) == 0x1100_0000 {
        let rn = (w >> 5) & 31;
        let rd = w & 31;
        let s = (w >> 29) & 1;
        return rn == 31 || (s == 0 && rd == 31);
    }
    // Add/sub extended register: Rn == 31 is SP; Rd == 31 is SP when S == 0.
    if (w & 0x1FE0_0000) == 0x0B20_0000 {
        let rn = (w >> 5) & 31;
        let rd = w & 31;
        let s = (w >> 29) & 1;
        return rn == 31 || (s == 0 && rd == 31);
    }
    // Logical immediate: Rd == 31 is SP when opc != 3 (ANDS).
    if (w & 0x1F80_0000) == 0x1200_0000 {
        let opc = (w >> 29) & 3;
        let rd = w & 31;
        return opc != 3 && rd == 31;
    }
    // BLR (indirect call via register).
    if (w & 0xFFFF_FC1F) == 0xD63F_0000 {
        return true;
    }
    false
}

fn ops_have_calls_or_sp(ops: &[ColdOp]) -> bool {
    ops.iter().any(|&op| match op {
        ColdOp::BlLbl(_) | ColdOp::BlSym(_) => true,
        ColdOp::Word(w) => insn_references_sp(w),
        ColdOp::AddLo12Sym(d, n, _) | ColdOp::AddLo12Lbl(d, n, _) => d == 31 || n == 31,
        ColdOp::AdrLbl(d, _) | ColdOp::AdrpLbl(d, _) | ColdOp::AdrpSym(d, _) => d == 31,
        _ => false,
    })
}

fn ops_use_sp(ops: &[ColdOp]) -> bool {
    ops.iter().any(|&op| match op {
        ColdOp::Word(w) => insn_references_sp(w),
        ColdOp::AddLo12Sym(d, n, _) | ColdOp::AddLo12Lbl(d, n, _) => d == 31 || n == 31,
        ColdOp::AdrLbl(d, _) | ColdOp::AdrpLbl(d, _) | ColdOp::AdrpSym(d, _) => d == 31,
        _ => false,
    })
}

pub(crate) fn is_branchless_pred_op(r: u32) -> bool {
    if (r & 0x0FBF_0FD0) == 0x0EB0_0A40
        || ((r & 0x0FBF_0FD0) == 0x0EB0_0B40 && (r & ((1 << 22) | (1 << 5))) == 0)
        || (r & 0x0FE0_0F7F) == 0x0E00_0A10
        || matches!(r & 0x0FFF_0FF0, 0x06BF_0F30 | 0x06BF_0FB0 | 0x06FF_0FB0)
        || matches!(r & 0x0FF0_00F0, 0x06A0_0070 | 0x06B0_0070 | 0x06E0_0070 | 0x06F0_0070)
        || matches!(r & 0x0FF0_0000, 0x0300_0000 | 0x0340_0000)
        || (r & 0x0FFF_0FF0) == 0x016F_0F10
    {
        return true;
    }
    let op26 = (r >> 26) & 3;
    if op26 == 0
        && (r & (1 << 20)) == 0
        && (r & 0x0190_0000) != 0x0100_0000
        && matches!((r >> 21) & 0xF, 0x0 | 0x1 | 0x2 | 0x3 | 0x4 | 0xC | 0xD | 0xE | 0xF)
    {
        if (r & (1 << 25)) != 0 {
            return true;
        }
        if (r & 0x90) != 0x90 && (r & (1 << 4)) == 0 {
            let st = (r >> 5) & 3;
            let amt = (r >> 7) & 0x1F;
            let is_logical = matches!((r >> 21) & 0xF, 0x0 | 0x1 | 0xC | 0xD | 0xE | 0xF);
            return st == 0 || ((st == 1 || st == 2) && amt != 0) || (st == 3 && amt != 0 && is_logical);
        }
    }
    false
}

// ---------------------------------------------------------------------------
// FnEmitter: per-function direct binary AArch64 emitter
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub(crate) enum SwarReadLoop {
    /// BO1 + BS2: 2-block `strcmp` (`B1: CMP rV, #0; BEQ exit / BNE B2` <->
    /// `B2: LDR(S)B v1, [p1], #1; LDR(S)B v2, [p2], #1; CMP v1, v2; BEQ B1`).
    Strcmp {
        p0_slot: usize,
        r_v1: u8,
        r_v2: u8,
        signed: bool,
        b1_pc: u32,
        zero_pc: u32,
        mismatch_pc: u32,
        cmp_swap: bool,
        exits_need_stream_ptrs: bool,
    },
    /// BO1 + BS2: 1-block `strlen` (`B: LDR(S)B v, [p], #1; CMP v, #0; BNE B`).
    Strlen {
        slot: usize,
        r_v: u8,
        signed: bool,
        exit_pc: u32,
        exits_need_stream_ptrs: bool,
    },
}

#[inline]
fn match_stream_byte_postinc1(raw: u32) -> Option<(u8, u8, bool)> {
    let signed = if (raw & 0xFFF0_0FFF) == 0xE4D0_0001 {
        false
    } else if (raw & 0xFFF0_0FFF) == 0xE0D0_00D1 {
        true
    } else {
        return None;
    };
    let rn = ((raw >> 16) & 0xF) as u8;
    let rd = ((raw >> 12) & 0xF) as u8;
    if rn < 15 && rd < 15 && rd != rn {
        Some((rn, rd, signed))
    } else {
        None
    }
}

struct StreamByte0Plan {
    rt: u32,
    h0: u32,
    h1: u32,
    dst0: u32,
    dst1: u32,
    s0: bool,
    s1: bool,
    slot0: usize,
    slot1: usize,
    cmp_lhs: u32,
    cmp_rhs: u32,
    mismatch_pc: u32,
    match_pc: u32,
    inline_mm: Option<(IrInsn, IrInsn)>,
    inline_b1: Option<(u32, u32, u32)>,
    defer_inc0: bool,
    defer_inc1: bool,
    zero_overwrites_p0: bool,
    zero_overwrites_p1: bool,
}

/// CZ-1: Dispatch mode for terminal `LDR pc, ...` loads (`rd == 15`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LdrPcMode {
    /// Non-control path (`rd == 15` must not occur).
    Disallowed,
    /// Intra-function jump-table switch or conservative fallback (`emit_pc_switch`).
    PcSwitch,
    /// Virtual/function-pointer indirect call with explicit `lr` (`IndirectCall` + `Resume(return_pc)`).
    IndirectCall(u32),
    /// Virtual/function-pointer tail call routed through `tail_ind_label` (`gSm3dlAotFastEntryCache`).
    IndirectTail { flags_tail_ok: bool },
}

/// If `raw` is `ADD{cond} pc, pc, Rm, LSL #shift` (`cond != 0xF`, `Rm != 15`,
/// `shift` in `2..=4`), returns the per-index byte stride `1 << shift` (4, 8, or 16).
#[inline]
pub(crate) fn add_pc_switch_unit_bytes(raw: u32) -> Option<u32> {
    if (raw >> 28) == 0xF || (raw & 0x0FFF_F070) != 0x008F_F000 {
        return None;
    }
    let rm = raw & 0xF;
    let shift = (raw >> 7) & 0x1F;
    if rm == 15 || !(2..=4).contains(&shift) {
        return None;
    }
    Some(1u32 << shift)
}

/// CZ-1: Classify a terminal `LDR pc, ...` block instruction (`op26 == 1`, not media, load, `rd == 15`).
pub fn block_ldr_pc_mode(block: &IrBlock, raw: u32) -> LdrPcMode {
    let rn = ((raw >> 16) & 0xF) as u8;
    let reg_offset = (raw & (1 << 25)) != 0;
    let byte_xfer = (raw & (1 << 22)) != 0;
    let is_switch = block.successors.iter().any(|e| e.kind == EdgeKind::SwitchCase);
    if byte_xfer || is_ldr_pc_stack_pop(raw) || is_switch || rn == 15 || rn == 13 {
        return LdrPcMode::PcSwitch;
    }
    let has_ind_call = block.successors.iter().any(|e| e.kind == EdgeKind::IndirectCall);
    let resume_target = block
        .successors
        .iter()
        .find(|e| e.kind == EdgeKind::Resume)
        .and_then(|e| e.target);
    if has_ind_call {
        if let Some(ret_pc) = resume_target {
            return LdrPcMode::IndirectCall(ret_pc);
        }
    }
    if block.successors.iter().any(|e| e.kind == EdgeKind::Resume) {
        return LdrPcMode::PcSwitch;
    }
    LdrPcMode::IndirectTail {
        flags_tail_ok: !reg_offset,
    }
}

/// CN-2 + CP-2: Loop-carried 1-or-2-slot zero-stamp write-page TLB (`wtlb`) storage assignment.
/// Write-generation stamping runs ONCE per 4 KiB page inside `ShardHelper::WtlbResolveStamp`,
/// so `fp` is never held in a register and both promoted slots stay in GPRs (`x2`/`x1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WtlbSlot {
    /// Slot 0 in `(page_base = x2, vpn = s0)` when `x1`/`x2` are untouched in hot loop body.
    GprX2,
    /// Slot 1 in `(page_base = x1, vpn = s1)` paired with `GprX2` (0 SIMD moves).
    GprX1,
    /// Slot 0 fallback in `(page_base = d0, vpn = s2)` when an unpromoted store could touch `w2`.
    Simd0,
    /// Slot 1 fallback in `(page_base = d1, vpn = s3)` paired with `Simd0`.
    Simd1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WtlbKey {
    Reg { rn: u8, rm: u8, sh: u8, amt: u8 },
    Imm { rn: u8 },
}

pub struct FnEmitter<'a, 'b> {
    pub func: &'a IrFunction,
    pub ctx: &'a ShardContext<'a>,
    pub obj: &'b mut A64ObjectBuilder,
    pub scratch: &'b mut ShardScratch,

    // Derived ABI flags
    pub fast_abi: bool,
    pub fast_indirect: bool,
    /// CG1c: True for compiled fast-ABI functions not statically verified in `returns_entry_lr`:
    /// emits `FlowKind::Branch (1)` instead of `FlowKind::Returned (0)` and disables tail-jumps
    /// so every compiled main entry universally satisfies `w0 == 0 => pc == entry_lr`.
    pub force_branch_returns: bool,
    pub omit_cpp_wrapper: bool,
    pub small_function: bool,
    pub tiny_function: bool,
    pub has_pc_switches: bool,
    pub uses_flags: bool,
    /// BZ3: True when `uses_flags` is true and `w24` was optimistically borrowed as a callee-saved
    /// promoted GPR or `fpscr_bad_reg`; verified to have zero flag touches before emitting to `obj`.
    pub borrowed_w24: bool,
    pub return_flags_dead: bool,
    /// BN2: Whole-program live GPR (`r0..r14`) and VFP (`s0..s31`) masks on normal return (`kind == 0`).
    pub return_live_gprs: u16,
    pub return_live_vfp: u32,
    /// BS1a: Intra-function GPR+VFP live-out mask per block PC (for dead writeback pruning in block copies).
    pub fn_reg_live_in: HashMap<u32, u64>,
    pub fn_reg_live_out: HashMap<u32, u64>,
    pub hoist_x3_gen: bool,
    pub x3_need: HashSet<u32>,

    // Liveness & resource plan
    pub plan: FunctionPlan,
    pub block_pcs: HashSet<u32>,
    pub direct_calls: HashMap<u32, u32>,
    pub required_flags_by_pc: HashMap<u32, u8>,
    pub live_after_by_pc: HashMap<u32, u8>,
    pub block_live_in: HashMap<u32, u8>,
    pub block_live_out: HashMap<u32, u8>,
    /// CD3: `VMRS APSR_nzcv, FPSCR` PCs after which `FPSCR[31:28]` is provably dead.
    pub fpscr_nzcv_dead_after_vmrs: HashSet<u32>,
    pub self_killing_blocks: HashSet<u32>,
    pub hw_backedge_safe: HashSet<u32>,
    pub dirty_in: HashMap<u32, bool>,
    pub clean_passthrough: HashSet<u32>,
    pub entry_flags_dead: bool,
    pub main_entry_flags_dead: bool,
    pub entry_not_reentered: bool,
    pub single_pred_blocks: HashSet<u32>,
    /// BI2: Blocks with exactly one in-function branch/fallthrough predecessor (may still be in
    /// `dispatch_entries`, which enter via cold `blk_lbl` thunk so hot entries preserve HW NZCV).
    pub single_infunc_pred_blocks: HashSet<u32>,
    pub rcache_forward_preds: HashMap<u32, Vec<u32>>,
    pub rcache_loop_headers: HashMap<u32, LoopCarryHeader>,
    pub stream_copy_blocks: HashMap<u32, usize>,
    /// BZ2: Multi-block & single-block streaming-write natural loops (`STR`/`STRB rt, [rn], #+imm`).
    pub stream_write_headers: HashSet<u32>,
    pub stream_write_body_blocks: HashSet<u32>,
    pub stream_write_insns: HashSet<u32>,
    /// CN-2: Loop-carried 1-or-2-slot write-page TLB (`wtlb`) for non-VFP, non-call natural loops.
    pub wtlb_headers: HashMap<u32, u8>,
    pub wtlb_body_masks: HashMap<u32, u8>,
    pub wtlb_insns: HashMap<u32, WtlbSlot>,
    pub fn_wtlb_poison_mask: u8,
    pub cur_wtlb_poison_mask: u8,
    pub(crate) pipelined_copy_blocks: HashMap<u32, crate::emitter::coalesce::PipelinedCopyLoop>,
    pub(crate) swar_read_loops: HashMap<u32, SwarReadLoop>,
    /// BS3: Per-call-site forward dirty promoted GPR/VFP masks (`call_pc -> (dirty_gpr, dirty_vfp)`).
    pub call_dirty_in: HashMap<u32, (u16, u32)>,
    pub stream_copy_entry_poison: bool,
    pub block_order: HashMap<u32, usize>,
    /// CL-1: Blocks that require an entry `cbz w4, blim; sub w4, w4, #1` check (function/dispatch/
    /// resume entries and intra-function backedge targets). Acyclic forward-only interior blocks
    /// elide both hot `cbz/sub` and cold `blim` stubs while preserving strict stack/loop bounds.
    pub blim_checked_blocks: HashSet<u32>,
    pub direct_hw_blim_blocks: HashSet<u32>,
    /// BI2b: Single-infunc-pred physical fallthrough blocks entered directly with live HW NZCV.
    pub hw_ft_in_blocks: HashSet<u32>,
    pub hw_entry_labels: HashMap<u32, LabelId>,
    pub pass_hw_nzcv_to_next_block: bool,

    // Frame layout
    pub needs_memory_reg: bool,
    pub saved_regs: Vec<u8>,
    pub saved_d_regs: Vec<u8>,
    pub frame_spill_off: u32,
    pub x23_save_off: Option<u32>,
    pub spill0_off: u32,
    pub spill1_off: u32,
    pub fpscr_spill_off: i32,
    pub sample_prev_off: i32,
    pub saved_regs_base_off: u32,

    // Promoted GPR / VFP subsets
    pub written_promoted_gprs: u16,
    pub written_promoted_vfp: u32,
    /// BJ1b: Promoted GPRs / VFP lanes unconditionally overwritten before first read in `fn_entry`
    /// (skipped in main-entry prologue; reloaded in `.cold` resume/extra-entry dispatch).
    pub skipped_prologue_gprs: u16,
    pub skipped_prologue_vfp: u32,
    pub csgpr_items: Vec<(u8, u8)>,
    pub csvfp_items: Vec<(u8, u8)>,
    pub has_csgpr: bool,
    pub has_csvfp: bool,
    pub has_cs_flush: bool,
    pub has_cs_reload: bool,

    // Block / function labels
    pub blk_labels: HashMap<u32, LabelId>,
    pub blk_body_labels: HashMap<u32, LabelId>,
    pub loop_fwd_labels: HashMap<u32, LabelId>,
    pub blim_labels: HashMap<u32, LabelId>,
    pub blim_hw_labels: HashMap<u32, LabelId>,
    pub hook_labels: HashMap<u32, LabelId>,
    pub hook_hw_labels: HashMap<u32, LabelId>,
    pub epi_lbl: LabelId,
    pub epi_nf_lbl: LabelId,
    pub epi_ret_lbl: LabelId,
    pub epi_ret_nf_lbl: LabelId,
    pub epi_abn_lbl: LabelId,
    pub epi_raw_lbl: LabelId,
    pub blim_raw_full_lbl: LabelId,
    pub used_blim_raw_full: bool,
    pub vfp_slow_lbl: LabelId,
    pub vfp_slow_raw_lbl: LabelId,
    pub cs_flush_lbl: LabelId,
    pub csgpr_flush_lbl: LabelId,
    pub csvfp_flush_lbl: LabelId,
    pub cs_reload_lbl: LabelId,
    pub csgpr_reload_lbl: LabelId,
    pub csvfp_reload_lbl: LabelId,
    pub tail_labels: BTreeMap<u32, LabelId>,
    pub tail_nf_labels: BTreeMap<u32, LabelId>,
    pub tail_ind_lbl: Option<LabelId>,
    pub tail_ind_nf_lbl: Option<LabelId>,
    pub cs_shard_wrappers: BTreeMap<(ShardHelper, u16), (LabelId, u32)>,

    // Mutable per-block / per-function emission state
    pub hw_nzcv_valid: bool,
    pub hw_nz_valid: bool,
    pub nzcv_in_hw_only: bool,
    pub hw_cond_test: Option<(u32, u32, u32)>,
    pub in_cond_depth: u32,
    pub touched_w24: bool,
    pub epi_reached: bool,
    pub epi_nf_reached: bool,
    pub epi_ret_reached: bool,
    pub epi_ret_nf_reached: bool,
    pub epi_abn_reached: bool,
    pub tail_flag_reached: BTreeSet<u32>,
    pub tail_ind_flag_reached: bool,
    pub cur_block_pc: u32,
    pub next_block_pc: Option<u32>,
    pub rcache: Option<(u8, i32)>,
    pub rcache_seed_pcs: HashSet<u32>,
    pub wcache: Option<(u8, i32)>,
    pub wcache_gen_stamped: bool,
    pub wcache_seed_pcs: HashSet<u32>,
    /// BU2: Bitmask of AArch64 host GPRs currently assigned as promoted guest regs in `plan.reg_map`.
    pub promoted_host_mask: u32,
    /// BR2 + BS4b: Per-block `pc -> (alias_rn, extra_off)` overrides from `MOV`/`ADD`/`SUB #imm`.
    pub cache_alias_base: HashMap<u32, (u8, i32)>,
    /// CP-3: Per-block `pc -> const_ea` for statically known global/constant loads & stores.
    pub block_const_addrs: HashMap<u32, u32>,
    /// CS-1: Per-block VFP producer PCs whose unpromoted result lane is read before `recent_vfp`
    /// is invalidated (so `.cold` only emits a `ldr s*, [x23]` reload when `.hot` actually hits!).
    pub vfp_recent_useful_pcs: HashSet<u32>,
    pub nz_only_hw_pcs: HashSet<u32>,
    pub nz_ephemeral_hw_pcs: HashSet<u32>,
    pub w8_has_fpscr_bad: bool,
    pub cur_in_loop: bool,
    pub skip_vfp_fpscr_guard: bool,
    pub x3_gen_valid: bool,
    /// CK-3: Deferred write-generation hoisting for pure `stream_write` natural loops.
    pub sw_deferred_blk_to_hdr: HashMap<u32, u32>,
    pub sw_exit_thunks: BTreeMap<(u32, u32), LabelId>,
    pub cur_is_sw_block: bool,
    pub cur_sw_deferred_hdr: Option<u32>,
    pub skip_cold_sw_flush: bool,
    /// CK-2: Join blocks whose sole preds are a fused `sign_mul_asr` diamond's deferred arms.
    pub sign_diamond_fused_joins: HashSet<u32>,
    pub pending_sign_diamond_fallthrough_join: Option<u32>,
    pub flags_dirty_in_block: bool,
    pub hw_entry_targets: BTreeSet<u32>,
    pub uses_vfp_slow: bool,
    pub used_cs_flush: bool,
    pub used_csgpr_flush: bool,
    pub used_csvfp_flush: bool,
    pub used_cs_reload: bool,
    pub used_csgpr_reload: bool,
    pub used_csvfp_reload: bool,
    pub in_frameless: bool,
    pub recent_gpr: [u8; 15],
    pub recent_vfp: [u8; 32],
    pub known_u5_regs: u16,
    /// BF2b: Tracks whether each read-only leaf streaming slot has been seeded on `fn_entry`.
    pub stream_seeded: [bool; 2],
}

/// AO1: Branch-displacement mode for `FnEmitter` exact-size auto-retry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RangeMode {
    /// Both `small_function = true` (±1 MB `b.cond`/`cbz`/`cbnz`/`adr`) and
    /// `tiny_function = true` (±32 KB `tbz`/`tbnz` across hot body).
    TinyAndSmall,
    /// `small_function = true`, `tiny_function = false` (disables cross-block `tbz`/`tbnz`).
    SmallOnly,
    /// `small_function = false`, `tiny_function = false` (skip-over `b` trampolines for >960 KB fns).
    Large,
}

/// Internal retry cause for `FnEmitter::emit_function_with_retry`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmitRetry {
    Range(RangeMode),
    NoBorrowW24,
}

impl<'a, 'b> FnEmitter<'a, 'b> {
    pub fn new(
        func: &'a IrFunction,
        ctx: &'a ShardContext<'a>,
        obj: &'b mut A64ObjectBuilder,
        scratch: &'b mut ShardScratch,
    ) -> Self {
        Self::new_with_options(func, ctx, obj, scratch, RangeMode::TinyAndSmall, false)
    }

    pub fn new_with_range(
        func: &'a IrFunction,
        ctx: &'a ShardContext<'a>,
        obj: &'b mut A64ObjectBuilder,
        scratch: &'b mut ShardScratch,
        range_mode: RangeMode,
    ) -> Self {
        Self::new_with_options(func, ctx, obj, scratch, range_mode, false)
    }

    fn new_with_options(
        func: &'a IrFunction,
        ctx: &'a ShardContext<'a>,
        obj: &'b mut A64ObjectBuilder,
        scratch: &'b mut ShardScratch,
        range_mode: RangeMode,
        allow_borrow_w24: bool,
    ) -> Self {
        let cfg = ctx.cfg;
        let fast_abi = !cfg.block_entry_hooks;
        let fast_indirect = cfg.fast_indirect && fast_abi && cfg.lean_stats;
        let omit_cpp_wrapper = cfg.omit_cpp_wrapper && fast_abi;

        let n_blocks = func.blocks.len();
        let mut block_pcs: HashSet<u32> = fx_set_cap(n_blocks);
        let mut block_order: HashMap<u32, usize> = fx_map_cap(n_blocks);
        for (i, b) in func.blocks.iter().enumerate() {
            block_pcs.insert(b.pc);
            block_order.insert(b.pc, i);
        }
        let mut direct_calls: HashMap<u32, u32> = fx_map_cap(func.direct_calls.len());
        for &(k, v) in &func.direct_calls {
            direct_calls.insert(k, v);
        }

        let liveness = analyze_function_liveness(func, ctx.callee_flags, fast_abi);
        let uses_flags = liveness.promoted_flags != 0;
        let self_killing_blocks = if uses_flags {
            find_self_killing_flag_blocks(func, &liveness.required_by_pc)
        } else {
            fx_set()
        };
        let return_flags_dead = fast_abi
            && ctx
                .callee_flags
                .map_or(false, |cf| cf.returns_live.get(&func.entry).copied().unwrap_or(0xF) == 0);
        let (return_live_gprs, return_live_vfp) = if fast_abi && !cfg.block_entry_hooks {
            if let Some(cf) = ctx.callee_flags {
                let g = cf.return_live_gprs.get(&func.entry).copied().unwrap_or(0x7FFF) | (1 << 13);
                let v = cf.return_live_vfp.get(&func.entry).copied().unwrap_or(0xFFFF_FFFF);
                (g, v)
            } else {
                (0x7FFF, 0xFFFF_FFFF)
            }
        } else {
            (0x7FFF, 0xFFFF_FFFF)
        };

        // BZ3: Optimistically offer `w24` as a last-choice callee-saved GPR when `uses_flags` is
        // true but return flags and every block's live-in flags are dead. Verified before emit.
        let can_borrow_w24 = allow_borrow_w24
            && uses_flags
            && fast_abi
            && !cfg.block_entry_hooks
            && return_flags_dead
            && func
                .blocks
                .iter()
                .all(|b| liveness.block_live_in.get(&b.pc).copied().unwrap_or(0xF) == 0);

        let mut plan = plan_function_resources_ex(
            func,
            uses_flags,
            cfg.vfp_mode,
            ctx.program_info,
            cfg.block_entry_hooks,
            ctx.function_entries,
            ctx.external_access,
            fast_abi,
            can_borrow_w24,
            cfg.abi_version,
        );
        let borrowed_w24 = uses_flags
            && (plan.reg_map.iter().any(|&h| h == Some(24)) || plan.fpscr_bad_reg == Some(24));
        if !cfg.enable_wcache {
            plan.wcache_fp_reg = None;
            plan.wcache_ptr_reg = None;
        }

        let fn_entry = func.entry;
        let blocks = &func.blocks;

        // Predecessor & call-block analysis (dense per-block flags)
        let mut pred_non_resume_vec = vec![false; n_blocks];
        let mut uncond_call_vec = vec![false; n_blocks];
        for (bi, blk) in blocks.iter().enumerate() {
            let bpc = blk.pc;
            let mut is_uncond_call = false;
            if let Some(last) = blk.insns.last() {
                if !plan.inlined_bl_targets.contains_key(&bpc) {
                    let lr = last.raw;
                    if ((lr >> 28) & 0xF) == 0xE
                        && ((lr & 0x0F00_0000) == 0x0B00_0000
                            || (lr & 0x0FFF_FFF0) == 0x012F_FF30
                            || ((lr & 0x0C00_0000) == 0
                                && matches!((lr >> 21) & 0xF, 0x4 | 0xD)
                                && ((lr >> 12) & 0xF) == 15
                                && (lr & (1 << 20)) == 0
                                && blk.successors.iter().any(|e| e.kind == EdgeKind::IndirectCall)
                                && blk.successors.iter().any(|e| e.kind == EdgeKind::Resume && e.target.is_some()))
                            || ((lr & 0x0C00_0000) == 0x0400_0000
                                && (lr & 0x0200_0010) != 0x0200_0010
                                && (lr & (1 << 20)) != 0
                                && ((lr >> 12) & 0xF) == 15
                                && matches!(block_ldr_pc_mode(blk, lr), LdrPcMode::IndirectCall(_))))
                    {
                        is_uncond_call = true;
                        uncond_call_vec[bi] = true;
                    }
                }
            }
            for e in &blk.successors {
                let Some(ti) = e.target else { continue };
                if e.kind == EdgeKind::DirectCall {
                    continue;
                }
                let Some(&t_idx) = block_order.get(&ti) else { continue };
                if !(e.kind == EdgeKind::Resume && is_uncond_call) {
                    pred_non_resume_vec[t_idx] = true;
                }
            }
        }
        let entry_not_reentered = block_order
            .get(&fn_entry)
            .map_or(true, |&ei| !pred_non_resume_vec[ei]);

        // AH3 + DA-4c: Keep `hoist_x3_gen` active so `.cold` slow paths and resume switches
        // preserve `x3 = mRangeGeneration`, while replacing speculative backward `x3_need`
        // reloads across calls with forward `blk_out_x3` propagation + `verified_x3_loops`
        // (eliminates wasted `ldur x3, [x22, #-0x20]` after calls in write-free loops such
        // as `#2 0x00338D80:15a688`). Only seed prologue `x3_need` for call-free leaf loops
        // whose header is `fn_entry` itself (filled right after `has_pc_switches`).
        let hoist_x3_gen = plan.needs_mem_writes
            && !cfg.block_entry_hooks
            && (fast_abi || blocks.first().map_or(false, |b| b.pc == fn_entry));
        let mut x3_need: HashSet<u32> = fx_set();

        // Dirty-flags & clean-passthrough analysis (dense CSR indexed by block index)
        let mut dirty_in: HashMap<u32, bool> = fx_map();
        let mut clean_passthrough: HashSet<u32> = fx_set();
        let mut entry_flags_dead = false;
        let mut main_entry_flags_dead = false;
        if uses_flags && !cfg.block_entry_hooks {
            let mut b_reads = vec![false; n_blocks];
            let mut b_writes = vec![false; n_blocks];
            let mut dirty_in_vec = vec![false; n_blocks];
            let mut blk_live_in_nz = vec![true; n_blocks];
            let mut blk_live_out_nz = vec![true; n_blocks];
            let mut succ_pool: Vec<usize> = Vec::with_capacity(n_blocks.saturating_mul(2));
            let mut succ_ranges: Vec<(usize, usize)> = Vec::with_capacity(n_blocks);
            for (bi, blk) in blocks.iter().enumerate() {
                let bpc = blk.pc;
                blk_live_in_nz[bi] = liveness.block_live_in.get(&bpc).copied().unwrap_or(0xF) != 0;
                blk_live_out_nz[bi] = liveness.block_live_out.get(&bpc).copied().unwrap_or(0xF) != 0
                    || plan.inlined_bl_targets.contains_key(&bpc);
                let mut r_any = false;
                let mut w_any = false;
                for insn in &blk.insns {
                    let eff = instruction_effects_raw(insn.raw);
                    if eff.flag_reads != 0 { r_any = true; }
                    if eff.flag_writes != 0 { w_any = true; }
                    if r_any && w_any { break; }
                }
                if let Some(&tgt) = plan.inlined_bl_targets.get(&bpc) {
                    if let Some(leaf) = ctx.program_info.and_then(|p| p.inline_leaves.get(&tgt)) {
                        if leaf.reads_flags { r_any = true; }
                        if leaf.writes_flags { w_any = true; }
                    }
                }
                b_reads[bi] = r_any;
                b_writes[bi] = w_any;
                let is_uc = uncond_call_vec[bi];
                let s_lo = succ_pool.len();
                for e in &blk.successors {
                    let Some(ti) = e.target else { continue };
                    if e.kind == EdgeKind::DirectCall {
                        continue;
                    }
                    let Some(&t_idx) = block_order.get(&ti) else { continue };
                    if e.kind == EdgeKind::Resume && is_uc {
                        continue;
                    }
                    succ_pool.push(t_idx);
                }
                succ_ranges.push((s_lo, succ_pool.len()));
            }
            let mut changed = true;
            while changed {
                changed = false;
                for bi in 0..n_blocks {
                    if (dirty_in_vec[bi] || b_writes[bi]) && blk_live_out_nz[bi] {
                        let (s_lo, s_hi) = succ_ranges[bi];
                        for &s in &succ_pool[s_lo..s_hi] {
                            if !dirty_in_vec[s] && blk_live_in_nz[s] {
                                dirty_in_vec[s] = true;
                                changed = true;
                            }
                        }
                    }
                }
            }
            let mut no_flag_reach: Vec<bool> = (0..n_blocks)
                .map(|bi| !b_reads[bi] && !b_writes[bi] && !dirty_in_vec[bi])
                .collect();
            let mut changed2 = true;
            while changed2 {
                changed2 = false;
                for bi in 0..n_blocks {
                    if !no_flag_reach[bi] {
                        continue;
                    }
                    let (s_lo, s_hi) = succ_ranges[bi];
                    if succ_pool[s_lo..s_hi].iter().any(|&s| !no_flag_reach[s]) {
                        no_flag_reach[bi] = false;
                        changed2 = true;
                    }
                }
            }
            dirty_in = fx_map_cap(n_blocks);
            for (bi, blk) in blocks.iter().enumerate() {
                dirty_in.insert(blk.pc, dirty_in_vec[bi]);
                if no_flag_reach[bi] {
                    clean_passthrough.insert(blk.pc);
                }
            }
            entry_flags_dead = std::iter::once(fn_entry)
                .chain(func.effective_dispatch_entries().iter().copied())
                .all(|e| {
                    liveness.block_live_in.get(&e).copied().unwrap_or(0xF) == 0
                        || clean_passthrough.contains(&e)
                });
            main_entry_flags_dead = entry_flags_dead
                || (!dirty_in.get(&fn_entry).copied().unwrap_or(true)
                    && (liveness.block_live_in.get(&fn_entry).copied().unwrap_or(0xF) == 0
                        || clean_passthrough.contains(&fn_entry)));
        }

        // HW backedge-safe blocks
        let mut hw_backedge_safe = self_killing_blocks.clone();
        if uses_flags && !cfg.block_entry_hooks {
            let reads_map = ctx.callee_flags.map(|cf| &cf.entry_reads);
            for blk in blocks {
                let bpc = blk.pc;
                if hw_backedge_safe.contains(&bpc) || plan.inlined_bl_targets.contains_key(&bpc) {
                    continue;
                }
                if blk.insns.is_empty() {
                    continue;
                }
                let mut saw_nz_write = false;
                let mut killed_all = false;
                for insn in &blk.insns {
                    let r = insn.raw;
                    let c = (r >> 28) & 0xF;
                    let top = (r >> 26) & 3;
                    let is_dp = top == 0
                        && ((r & (1 << 25)) != 0 || (r & 0x90) != 0x90)
                        && (r & 0x0190_0000) != 0x0100_0000;
                    let is_reg_shift = is_dp && (r & (1 << 25)) == 0 && (r & (1 << 4)) != 0;
                    let is_rrx = is_dp && (r & (1 << 25)) == 0 && (r & (1 << 4)) == 0 && ((r >> 5) & 0x7F) == 0x03;
                    if is_rrx || (is_reg_shift && ((r & (1 << 20)) != 0 || c != 0xE)) {
                        break;
                    }
                    if r == 0xE12F_FF1E && return_flags_dead && !saw_nz_write {
                        killed_all = true;
                        break;
                    }
                    if c == 0xE && is_dp && (r & (1 << 20)) != 0 {
                        let op = (r >> 21) & 0xF;
                        if matches!(op, 0x2 | 0x3 | 0x4 | 0xA | 0xB)
                            && (matches!(op, 0xA | 0xB) || ((r >> 12) & 0xF) != 15)
                        {
                            if liveness.required_by_pc.get(&insn.pc).copied().unwrap_or(0xF) != 0 {
                                killed_all = true;
                            }
                            break;
                        }
                        if matches!(op, 0x0 | 0x1 | 0x8 | 0x9 | 0xC | 0xD | 0xE | 0xF)
                            && (matches!(op, 0x8 | 0x9) || ((r >> 12) & 0xF) != 15)
                        {
                            saw_nz_write = true;
                            continue;
                        }
                    }
                    if c != 0xE && !(saw_nz_write && matches!(c, 0 | 1 | 4 | 5)) {
                        break;
                    }
                    if is_dp {
                        let op = (r >> 21) & 0xF;
                        if matches!(op, 0x5 | 0x6 | 0x7)
                            || (!matches!(op, 0x8..=0xB) && ((r >> 12) & 0xF) == 15)
                        {
                            break;
                        }
                        continue;
                    }
                    if (matches!(r & 0x0FF0_0000, 0x0300_0000 | 0x0340_0000) && ((r >> 12) & 0xF) != 15)
                        || (r & 0x0FFF_0FF0) == 0x016F_0F10
                        || ((r & 0x0FC0_00F0) == 0x0000_0090 && ((r >> 16) & 0xF) != 15)
                        || (matches!(r & 0x0FFF_0FF0, 0x06BF_0F30 | 0x06BF_0FB0 | 0x06FF_0FB0) && ((r >> 12) & 0xF) != 15)
                        || (matches!(r & 0x0FF0_0070, 0x0680_0010 | 0x0680_0050) && ((r >> 12) & 0xF) != 15)
                        || (matches!(r & 0x0FF0_00F0, 0x06A0_0070 | 0x06B0_0070 | 0x06E0_0070 | 0x06F0_0070) && ((r >> 12) & 0xF) != 15)
                    {
                        continue;
                    }
                    break;
                }
                if killed_all {
                    hw_backedge_safe.insert(bpc);
                    continue;
                }
                let Some(rm) = reads_map else { continue };
                if liveness.block_live_in.get(&bpc).copied().unwrap_or(0xF) != 0 {
                    continue;
                }
                let last = blk.insns.last().unwrap();
                if ((last.raw >> 28) & 0xF) != 0xE || (last.raw & 0x0F00_0000) != 0x0B00_0000 {
                    continue;
                }
                let target_pc = branch_target(last.pc, last.raw);
                let resume_pc = last.pc.wrapping_add(4);
                if !ctx.function_symbols.contains_key(&target_pc)
                    || rm.get(&target_pc).copied().unwrap_or(0xF) != 0
                    || liveness.block_live_in.get(&resume_pc).copied().unwrap_or(0xF) != 0
                {
                    continue;
                }
                let safe = blk.insns[..blk.insns.len() - 1].iter().all(|insn| {
                    let r = insn.raw;
                    ((r >> 28) & 0xF) == 0xE
                        && (r & 0x0C00_0000) == 0
                        && !((r & 0x0200_0000) == 0 && (r & 0x90) == 0x90)
                        && !((r & 0x0FB0_0000) == 0x0100_0000 && (r & 0x10) == 0)
                });
                if safe {
                    hw_backedge_safe.insert(bpc);
                }
            }
        }

        // Single-predecessor, forward-edge predecessor (AP1/AS1a), and natural loop-header (AS1b) maps.
        // AS1a: `emit_cold_resume_switch`, non-first-entry `emit_pc_switch`, and cold block-entry hooks
        // all poison `w16 = 0x2000` and `w17 = 0x2000`, so every `rcache`/`wcache` bounds check misses
        // safely on any resume/dispatch entry; thus `dispatch_entries` and `resume_entries` do NOT
        // disallow cross-block `rcache`/`wcache` propagation (unlike `disallowed_single`, which guards
        // `direct_hw_blim_blocks` hardware NZCV liveness and MUST keep `dispatch_entries`/`resume_entries`).
        let mut pred_counts = vec![0usize; n_blocks];
        let mut pred_list: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        let mut rcache_disallowed = vec![false; n_blocks];
        let mut non_entry_disallowed = vec![false; n_blocks];
        let mut disallowed_single = vec![false; n_blocks];
        if let Some(&ei) = block_order.get(&fn_entry) {
            rcache_disallowed[ei] = true;
            disallowed_single[ei] = true;
        }
        for &e in &func.dispatch_entries {
            if let Some(&ei) = block_order.get(&e) {
                disallowed_single[ei] = true;
            }
        }
        let mut is_resume = vec![false; n_blocks];
        for &e in &func.resume_entries {
            if let Some(&ei) = block_order.get(&e) {
                disallowed_single[ei] = true;
                is_resume[ei] = true;
            }
        }
        for (bi, blk) in blocks.iter().enumerate() {
            if let Some(last) = blk.insns.last() {
                if let Some(unit_bytes) = add_pc_switch_unit_bytes(last.raw) {
                    let base_pc = last.pc.wrapping_add(8);
                    for k in 0..512u32 {
                        let Some(target) = base_pc.checked_add(k * unit_bytes) else { break };
                        let Some(&t_idx) = block_order.get(&target) else { break };
                        rcache_disallowed[t_idx] = true;
                        non_entry_disallowed[t_idx] = true;
                    }
                }
            }
            for e in &blk.successors {
                if e.kind == EdgeKind::DirectCall { continue; }
                let Some(ti) = e.target else { continue };
                if let Some(&t_idx) = block_order.get(&ti) {
                    pred_counts[t_idx] += 1;
                    if !matches!(e.kind, EdgeKind::Branch | EdgeKind::Fallthrough) {
                        disallowed_single[t_idx] = true;
                        rcache_disallowed[t_idx] = true;
                        non_entry_disallowed[t_idx] = true;
                    } else {
                        let v = &mut pred_list[t_idx];
                        if !v.contains(&bi) {
                            v.push(bi);
                        }
                    }
                }
            }
        }
        let mut single_pred_blocks: HashSet<u32> = fx_set_cap(n_blocks);
        let mut single_infunc_pred_blocks: HashSet<u32> = fx_set_cap(n_blocks);
        for (bi, blk) in blocks.iter().enumerate() {
            if pred_counts[bi] == 1 {
                if !disallowed_single[bi] {
                    single_pred_blocks.insert(blk.pc);
                }
                if blk.pc != fn_entry && !non_entry_disallowed[bi] && !is_resume[bi] {
                    single_infunc_pred_blocks.insert(blk.pc);
                }
            }
        }
        let mut rcache_forward_preds: HashMap<u32, Vec<u32>> = fx_map();
        let mut rcache_loop_headers: HashMap<u32, LoopCarryHeader> = fx_map();
        for (h_ord, ps) in pred_list.iter().enumerate() {
            if ps.is_empty() || rcache_disallowed[h_ord] {
                continue;
            }
            let bpc = blocks[h_ord].pc;
            let mut fwd_preds = Vec::new();
            let mut back_preds_idx = Vec::new();
            for &p_idx in ps {
                if p_idx < h_ord {
                    fwd_preds.push(blocks[p_idx].pc);
                } else {
                    back_preds_idx.push(p_idx);
                }
            }
            if fwd_preds.is_empty() {
                continue;
            }
            if back_preds_idx.is_empty() {
                rcache_forward_preds.insert(bpc, fwd_preds);
                continue;
            }
            // AS1b: Reverse DFS from back-edge predecessors stopping at header `h_ord`.
            // If every node in the loop body has order >= h_ord and is not in `rcache_disallowed`,
            // then `h_ord` is the unique entry into `body` and is always visited first in layout order.
            let mut body_idxs: Vec<usize> = Vec::with_capacity(8);
            body_idxs.push(h_ord);
            let mut stack: Vec<usize> = Vec::new();
            let mut back_preds: Vec<u32> = Vec::with_capacity(back_preds_idx.len());
            for &bp_idx in &back_preds_idx {
                back_preds.push(blocks[bp_idx].pc);
                if !body_idxs.contains(&bp_idx) {
                    body_idxs.push(bp_idx);
                    stack.push(bp_idx);
                }
            }
            let mut valid_natural = true;
            while let Some(cur) = stack.pop() {
                if body_idxs.len() > 32 || rcache_disallowed[cur] || cur < h_ord {
                    valid_natural = false;
                    break;
                }
                let cps = &pred_list[cur];
                if cps.is_empty() {
                    valid_natural = false;
                    break;
                }
                for &cp in cps {
                    if !body_idxs.contains(&cp) {
                        body_idxs.push(cp);
                        stack.push(cp);
                    }
                }
            }
            if valid_natural && body_idxs.len() <= 32 {
                let mut body: HashSet<u32> = fx_set_cap(body_idxs.len());
                for bi in body_idxs {
                    body.insert(blocks[bi].pc);
                }
                rcache_loop_headers.insert(
                    bpc,
                    LoopCarryHeader {
                        fwd_preds,
                        back_preds,
                        body,
                    },
                );
            }
        }

        // Callee-saved register list
        let needs_memory_reg = plan.needs_mem_reads || plan.needs_mem_writes;
        let mut used_w_mask = 0u32;
        for h in plan.reg_map.iter().flatten() {
            used_w_mask |= 1u32 << *h;
        }
        if let Some(r) = plan.fpscr_bad_reg {
            used_w_mask |= 1u32 << r;
        }
        if !fast_abi {
            if let Some(r) = plan.rtab_reg {
                if r != 22 {
                    used_w_mask |= 1u32 << r;
                }
            }
        }
        let abi_v4 = cfg.abi_version >= 4;
        let mut saved_regs = Vec::new();
        for idx in 19u8..=28 {
            if (!fast_abi && (idx == 21 || (!abi_v4 && idx == 20)))
                || (!fast_abi && idx == 22 && needs_memory_reg)
                || (!fast_abi && !abi_v4 && idx == 23 && plan.needs_guest)
                || (idx == 24 && uses_flags)
                || ((used_w_mask & (1u32 << idx)) != 0)
            {
                saved_regs.push(idx);
            }
        }
        let mut saved_d_regs: Vec<u8> = plan
            .vfp_map
            .iter()
            .flatten()
            .copied()
            .filter(|&s| is_callee_saved_vfp(s))
            .collect();
        saved_d_regs.sort_unstable();
        saved_d_regs.dedup();

        let frame_spill_off = 16u32;
        let (spill0_off, spill1_off, mut spill_end) = if fast_abi {
            (16u32, 20u32, 24u32)
        } else {
            (24u32, 28u32, 32u32)
        };
        let mut fpscr_spill_off = -1i32;
        if plan.use_fpscr_cache && plan.fpscr_bad_reg.is_none() {
            fpscr_spill_off = spill_end as i32;
            spill_end += 8;
        }
        let mut sample_prev_off = -1i32;
        if ctx.cfg.sample_profile {
            sample_prev_off = spill_end as i32;
            spill_end += 8;
        }
        let saved_regs_base_off = spill_end;
        // AZ2: In a fast_abi ABI-v3 leaf function, x23 may be borrowed for a promoted GPR (saved in
        // `saved_regs` at a fixed slot before x24, so pruning x24 never changes its offset).
        // In ABI-v4, x21 is the unified RunState and x23 is never needed for GuestState*.
        let x23_save_off = if fast_abi && !abi_v4 {
            saved_regs
                .iter()
                .position(|&r| r == 23)
                .map(|pos| saved_regs_base_off + (pos as u32) * 8)
        } else {
            None
        };

        let mut written_promoted_gprs = 0u16;
        for (r, h) in plan.reg_map.iter().enumerate() {
            if h.is_some() && (plan.fn_written_gprs & (1u16 << r)) != 0 {
                written_promoted_gprs |= 1u16 << r;
            }
        }
        let mut written_promoted_vfp = 0u32;
        for (l, h) in plan.vfp_map.iter().enumerate() {
            if h.is_some() && (plan.fn_written_vfp & (1u32 << l)) != 0 {
                written_promoted_vfp |= 1u32 << l;
            }
        }
        // BJ1b: Compute promoted GPRs & VFP lanes unconditionally defined before first use
        // in `fn_entry` (when `!block_entry_hooks && entry_not_reentered`).
        let (skipped_prologue_gprs, skipped_prologue_vfp) =
            if !cfg.block_entry_hooks && entry_not_reentered {
                if let Some(entry_blk) = blocks.iter().find(|b| b.pc == fn_entry) {
                    let scan_len = if plan.inlined_bl_targets.contains_key(&fn_entry) {
                        entry_blk.insns.len().saturating_sub(1)
                    } else {
                        entry_blk.insns.len()
                    };
                    let mut seen_r_gpr = 0u16;
                    let mut seen_r_vfp = 0u32;
                    let mut def_gpr = 0u16;
                    let mut def_vfp = 0u32;
                    for slot in &plan.stream_read_bases {
                        if let Some(rn) = *slot {
                            seen_r_gpr |= 1u16 << rn;
                        }
                    }
                    for insn in &entry_blk.insns[..scan_len] {
                        let Some((gr, gw, vr, vw)) = uncond_must_rw(insn.raw) else {
                            break;
                        };
                        seen_r_gpr |= gr;
                        seen_r_vfp |= vr;
                        def_gpr |= gw & !seen_r_gpr;
                        def_vfp |= vw & !seen_r_vfp;
                    }
                    let mut prom_g = 0u16;
                    for (r, h) in plan.reg_map.iter().enumerate() {
                        if h.is_some() {
                            prom_g |= 1u16 << r;
                        }
                    }
                    let mut prom_v = 0u32;
                    for (l, h) in plan.vfp_map.iter().enumerate() {
                        if h.is_some() {
                            prom_v |= 1u32 << l;
                        }
                    }
                    (def_gpr & prom_g, def_vfp & prom_v)
                } else {
                    (0u16, 0u32)
                }
            } else {
                (0u16, 0u32)
            };
        let mut csgpr_items = Vec::new();
        for (r, h) in plan.reg_map.iter().enumerate() {
            if let Some(hr) = *h {
                if !is_callee_saved_gpr(hr) {
                    csgpr_items.push((r as u8, hr));
                }
            }
        }
        let mut csvfp_items = Vec::new();
        for (l, h) in plan.vfp_map.iter().enumerate() {
            if let Some(hs) = *h {
                if !is_callee_saved_vfp(hs) {
                    csvfp_items.push((l as u8, hs));
                }
            }
        }
        let has_csgpr = !csgpr_items.is_empty();
        let has_csvfp = !csvfp_items.is_empty();
        let has_csgpr_flush = csgpr_items.iter().any(|&(r, _)| (written_promoted_gprs & (1 << r)) != 0);
        let has_csvfp_flush = csvfp_items.iter().any(|&(l, _)| (written_promoted_vfp & (1 << l)) != 0);
        let has_cs_flush = has_csgpr_flush || has_csvfp_flush;
        let has_cs_reload = has_csgpr || has_csvfp;

        let has_pc_switches = blocks.iter().any(|b| {
            b.insns.last().map_or(false, |ins| {
                (ins.raw >> 28) != 0xF
                    && (ins.raw & 0x0C10_0000) == 0x0410_0000
                    && (ins.raw & 0x0200_0010) != 0x0200_0010
                    && ((ins.raw >> 12) & 0xF) == 15
                    && !is_ldr_pc_stack_pop(ins.raw)
                    && block_ldr_pc_mode(b, ins.raw) == LdrPcMode::PcSwitch
            })
        });
        let small_function = range_mode != RangeMode::Large;
        let tiny_function = range_mode == RangeMode::TinyAndSmall;
        // AH3 + DA-4c: Backward `x3_need` pruned of write-free call-to-call paths/loops (`bad_x3`).
        // Preserves 1-load hoisting across call-free leaves (`memcpy`) and switch functions,
        // while eliminating wasted `ldur x3, [x22, #-0x20]` after calls in write-free loops
        // (such as `#2 0x00338D80:15a688`). Post-loop write blocks load `x3` lazily once and
        // forward-propagate via `blk_out_x3`, and call-free write loops hoist via `verified_x3_loops`.
        if hoist_x3_gen {
            let mut direct_writes = vec![false; n_blocks];
            let mut call_blocks = vec![false; n_blocks];
            let mut resume_targets = vec![false; n_blocks];
            let mut x3_succ_pool: Vec<usize> = Vec::with_capacity(n_blocks.saturating_mul(2));
            let mut x3_succ_ranges: Vec<(usize, usize)> = Vec::with_capacity(n_blocks);
            let mut x3_rev_preds: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
            let mut x3_dis_pre_vec = vec![false; n_blocks];
            for (bi, blk) in blocks.iter().enumerate() {
                let bpc = blk.pc;
                let mut writes = blk.insns.iter().any(|i| is_store_insn(i.raw));
                if !writes {
                    if let Some(&tgt) = plan.inlined_bl_targets.get(&bpc) {
                        if let Some(leaf) = ctx.program_info.and_then(|p| p.inline_leaves.get(&tgt)) {
                            writes = leaf.blocks.iter().any(|lb| {
                                lb.insns.iter().any(|li| is_store_insn(li.raw))
                            });
                        }
                    }
                }
                if !writes {
                    if let Some(last) = blk.insns.last() {
                        let r = last.raw;
                        let is_ldr_pc = (r >> 28) != 0xF
                            && (r & 0x0C10_0000) == 0x0410_0000
                            && ((r >> 12) & 0xF) == 15
                            && !is_ldr_pc_stack_pop(r);
                        let is_add_pc_sw = (r & 0x0C00_0000) == 0
                            && ((r >> 21) & 0xF) == 0x4
                            && ((r >> 12) & 0xF) == 15
                            && !blk.successors.iter().any(|e| e.kind == EdgeKind::IndirectCall);
                        if is_ldr_pc || is_add_pc_sw {
                            writes = true;
                        }
                    }
                }
                direct_writes[bi] = writes;
                let is_call_blk = !plan.inlined_bl_targets.contains_key(&bpc)
                    && (blk.successors.iter().any(|e| {
                        matches!(
                            e.kind,
                            EdgeKind::Call | EdgeKind::DirectCall | EdgeKind::IndirectCall
                        )
                    }) || blk.insns.iter().any(|i| {
                        crate::emitter::alu::has_unpredictable_operands(i.raw)
                            || (i.raw & 0x0F00_0000) == 0x0F00_0000
                    }));
                call_blocks[bi] = is_call_blk;
                let is_uc = uncond_call_vec[bi];
                let s_lo = x3_succ_pool.len();
                for e in &blk.successors {
                    let Some(ti) = e.target else { continue };
                    let Some(&t_idx) = block_order.get(&ti) else { continue };
                    if !matches!(e.kind, EdgeKind::Branch | EdgeKind::Fallthrough) {
                        x3_dis_pre_vec[t_idx] = true;
                    }
                    if e.kind == EdgeKind::DirectCall {
                        continue;
                    }
                    if e.kind == EdgeKind::Resume {
                        resume_targets[t_idx] = true;
                        if is_uc {
                            continue;
                        }
                    }
                    x3_succ_pool.push(t_idx);
                    x3_rev_preds[t_idx].push(bi);
                }
                x3_succ_ranges.push((s_lo, x3_succ_pool.len()));
            }

            // Identify blocks sitting on write-free paths from `(fn_entry ∪ resume_targets)` to a call.
            let mut fwd_no_write = vec![false; n_blocks];
            let mut q: Vec<usize> = Vec::with_capacity(n_blocks);
            if let Some(&ei) = block_order.get(&fn_entry) {
                if !direct_writes[ei] {
                    fwd_no_write[ei] = true;
                    q.push(ei);
                }
            }
            for bi in 0..n_blocks {
                if resume_targets[bi] && !direct_writes[bi] && !fwd_no_write[bi] {
                    fwd_no_write[bi] = true;
                    q.push(bi);
                }
            }
            while let Some(u) = q.pop() {
                let (s_lo, s_hi) = x3_succ_ranges[u];
                for &v in &x3_succ_pool[s_lo..s_hi] {
                    if !direct_writes[v] && !fwd_no_write[v] {
                        fwd_no_write[v] = true;
                        q.push(v);
                    }
                }
            }

            let mut bwd_to_call_no_write = vec![false; n_blocks];
            for bi in 0..n_blocks {
                if call_blocks[bi] && !direct_writes[bi] && !bwd_to_call_no_write[bi] {
                    bwd_to_call_no_write[bi] = true;
                    q.push(bi);
                }
            }
            while let Some(u) = q.pop() {
                for &p in &x3_rev_preds[u] {
                    if !direct_writes[p] && !bwd_to_call_no_write[p] {
                        bwd_to_call_no_write[p] = true;
                        q.push(p);
                    }
                }
            }

            let mut loop_preheader_stops = vec![false; n_blocks];
            if !has_pc_switches && !rcache_loop_headers.is_empty() {
                let mut x3_dis_pre: HashSet<u32> = fx_set();
                for (bi, &d) in x3_dis_pre_vec.iter().enumerate() {
                    if d {
                        x3_dis_pre.insert(blocks[bi].pc);
                    }
                }
                for (&hpc, lh) in &rcache_loop_headers {
                    if let Some(&hi) = block_order.get(&hpc) {
                        if hpc != fn_entry
                            && !x3_dis_pre_vec[hi]
                            && !lh.fwd_preds.is_empty()
                            && lh
                                .body
                                .iter()
                                .any(|x| block_order.get(x).map_or(false, |&xi| direct_writes[xi]))
                            && loop_body_preserves_x3(
                                blocks,
                                &block_order,
                                &lh.body,
                                &x3_dis_pre,
                                &plan.inlined_bl_targets,
                            )
                        {
                            loop_preheader_stops[hi] = true;
                        }
                    }
                }
            }

            let mut forbid_x3 = vec![false; n_blocks];
            for bi in 0..n_blocks {
                if fwd_no_write[bi] && bwd_to_call_no_write[bi] && !loop_preheader_stops[bi] {
                    forbid_x3[bi] = true;
                    q.push(bi);
                }
            }
            while let Some(u) = q.pop() {
                let (s_lo, s_hi) = x3_succ_ranges[u];
                for &v in &x3_succ_pool[s_lo..s_hi] {
                    if !loop_preheader_stops[v] && !forbid_x3[v] {
                        forbid_x3[v] = true;
                        q.push(v);
                    }
                }
            }

            let mut x3_need_vec = vec![false; n_blocks];
            for bi in 0..n_blocks {
                if direct_writes[bi] && !forbid_x3[bi] {
                    x3_need_vec[bi] = true;
                }
            }
            let mut changed_x3 = true;
            while changed_x3 {
                changed_x3 = false;
                for bi in 0..n_blocks {
                    if !forbid_x3[bi] && !x3_need_vec[bi] {
                        let (s_lo, s_hi) = x3_succ_ranges[bi];
                        if x3_succ_pool[s_lo..s_hi].iter().any(|&s| x3_need_vec[s]) {
                            x3_need_vec[bi] = true;
                            changed_x3 = true;
                        }
                    }
                }
            }
            x3_need = fx_set_cap(n_blocks);
            for (bi, &need) in x3_need_vec.iter().enumerate() {
                if need {
                    x3_need.insert(blocks[bi].pc);
                }
            }
        }

        // CL-1: Compute minimal block-budget check set (function/resume entries, intra-function
        // backedge targets, and indirect-call/branch blocks). Acyclic forward-only interior blocks
        // cannot diverge or recurse (every call/tail-call enters a checked `fn_entry`, every cycle
        // crosses a checked backedge target, and indirect jumps are checked), so skipping their
        // `cbz w4, blim; sub w4, w4, #1` + `.cold` blim stub keeps stack depth and loop iterations
        // strictly bounded by `w4` while eliminating ~100k hot checks and ~10-15% of code size.
        let mut blim_checked_blocks: HashSet<u32> = fx_set();
        if cfg.block_entry_hooks || !fast_abi || has_pc_switches {
            for b in blocks {
                blim_checked_blocks.insert(b.pc);
            }
        } else {
            blim_checked_blocks.insert(fn_entry);
            for &e in &func.resume_entries {
                blim_checked_blocks.insert(e);
            }
            for blk in blocks {
                let src_ord = block_order[&blk.pc];
                for edge in &blk.successors {
                    if matches!(edge.kind, EdgeKind::IndirectCall | EdgeKind::IndirectBranch) {
                        blim_checked_blocks.insert(blk.pc);
                        continue;
                    }
                    if matches!(edge.kind, EdgeKind::DirectCall | EdgeKind::Return) {
                        continue;
                    }
                    if let Some(ti) = edge.target {
                        if let Some(&dst_ord) = block_order.get(&ti) {
                            if dst_ord <= src_ord || ti <= blk.pc {
                                blim_checked_blocks.insert(ti);
                            }
                        }
                    }
                }
            }
        }

        // BC1: Identify single-block self-loops containing exactly one coalescable block-copy
        // (`LDMIA+STMIA` / `VLDMIA+VSTMIA`) and only pure zero-memory side instructions that do
        // not clobber `rn` or `rd`. Such loops stream `x15/w16` (rcache) and `fp_c/ptr_c/w17`
        // (wcache) across iterations with `.cold` fast-reseed on 4 KB crossings and poison
        // `w16/w17` once on forward/prologue/resume entry!
        let mut stream_copy_blocks: HashMap<u32, usize> = fx_map();
        let mut pipelined_copy_blocks: HashMap<u32, crate::emitter::coalesce::PipelinedCopyLoop> = fx_map();
        let mut stream_copy_entry_poison = false;
        if !cfg.block_entry_hooks
            && !has_pc_switches
            && plan.needs_mem_reads
            && plan.needs_mem_writes
            && plan.wcache_fp_reg.is_some()
            && plan.wcache_ptr_reg.is_some()
        {
            let is_pure_side = |raw: u32, rn: u8, rd: u8| -> bool {
                if (raw >> 28) != 0xE {
                    return false;
                }
                if ((raw >> 26) & 3) != 0 {
                    return false;
                }
                // Allow MOVW/MOVT or pure imm/reg-imm-shift DP (no 0x90 mul/ldrh, no MSR/MRS/hints, no reg-shift)
                let dst_opt: Option<u8> = if matches!(raw & 0x0FF0_0000, 0x0300_0000 | 0x0340_0000) {
                    Some(((raw >> 12) & 0xF) as u8)
                } else if (raw & 0x0190_0000) == 0x0100_0000 {
                    return false;
                } else if (raw & (1 << 25)) != 0 {
                    let op = (raw >> 21) & 0xF;
                    if matches!(op, 0x8..=0xB) { None } else { Some(((raw >> 12) & 0xF) as u8) }
                } else if (raw & 0x90) != 0x90 && (raw & (1 << 4)) == 0 {
                    let op = (raw >> 21) & 0xF;
                    if matches!(op, 0x8..=0xB) { None } else { Some(((raw >> 12) & 0xF) as u8) }
                } else {
                    return false;
                };
                if let Some(d) = dst_opt {
                    if d == 15 || d == rn || d == rd {
                        return false;
                    }
                }
                true
            };
            for (b_ord, blk) in blocks.iter().enumerate() {
                let bpc = blk.pc;
                if non_entry_disallowed[b_ord] || blk.insns.len() < 3 {
                    continue;
                }
                let ps = &pred_list[b_ord];
                if ps.is_empty() {
                    continue;
                }
                let mut has_self = false;
                let mut bad_pred = false;
                for &p_ord in ps {
                    if p_ord == b_ord {
                        has_self = true;
                    } else if p_ord >= b_ord {
                        bad_pred = true;
                        break;
                    }
                }
                if !has_self || bad_pred {
                    continue;
                }
                let last = blk.insns.last().unwrap();
                let lcond = (last.raw >> 28) & 0xF;
                if lcond >= 0xE
                    || (last.raw & 0x0F00_0000) != 0x0A00_0000
                    || branch_target(last.pc, last.raw) != bpc
                {
                    continue;
                }
                let n_body = blk.insns.len() - 1;
                let mut found: Option<(usize, usize, u8, u8)> = None;
                let mut bi = 0usize;
                while bi < n_body {
                    if let Some((consumed, rn, rd, span, src_adv, dst_adv)) =
                        crate::emitter::coalesce::match_block_copy_meta(&blk.insns, bi, n_body)
                    {
                        if found.is_some()
                            || (src_adv != 0 && src_adv != span)
                            || (dst_adv != 0 && dst_adv != span)
                        {
                            found = None;
                            break;
                        }
                        found = Some((bi, bi + consumed, rn, rd));
                        bi += consumed;
                    } else {
                        bi += 1;
                    }
                }
                if let Some((cstart, cend, rn, rd)) = found {
                    let sides_ok = (0..cstart).all(|i| is_pure_side(blk.insns[i].raw, rn, rd))
                        && (cend..n_body).all(|i| is_pure_side(blk.insns[i].raw, rn, rd));
                    if sides_ok {
                        stream_copy_blocks.insert(bpc, cstart);
                        if bpc == fn_entry {
                            stream_copy_entry_poison = true;
                        }
                        continue;
                    }
                }
                // BG2b: Software-pipelined 16B/32B copy self-loop (`STMIA rd!; SUBS/ADDS;
                // STMIA rd!; LDMIA<cc> rn!; B<cc> self`), e.g. CTR SDK aligned 32 B memcpy.
                if liveness.block_live_in.get(&bpc).copied().unwrap_or(0xF) == 0 {
                    if let Some(pcl) = crate::emitter::coalesce::match_pipelined_copy_loop(&blk.insns, bpc) {
                        pipelined_copy_blocks.insert(bpc, pcl);
                        if bpc == fn_entry {
                            stream_copy_entry_poison = true;
                        }
                    }
                }
            }
        }

        // BS5b + BZ2: Multi-block & single-block natural loops where every memory write is a
        // post-inc `STR`/`STRB rt, [rn], #+imm` sharing the same base `rn` (e.g. `#2 0x0010C474`
        // Yaz0 outer loop covering both match & literal paths, `memset`, buffer fills) stream
        // `(fp_c, ptr_c, w17)` across the entire loop with a single forward-entry `w17` poison!
        let mut stream_write_headers: HashSet<u32> = fx_set();
        let mut stream_write_body_blocks: HashSet<u32> = fx_set();
        let mut stream_write_insns: HashSet<u32> = fx_set();
        if !cfg.block_entry_hooks
            && !has_pc_switches
            && plan.needs_mem_writes
            && plan.wcache_fp_reg.is_some()
            && plan.wcache_ptr_reg.is_some()
        {
            let vfp_mode = cfg.vfp_mode;
            // Pass 1: Outermost-first natural loops from `rcache_loop_headers` (covers both
            // multi-block loops like Yaz0 `0x0010C474` and non-entry single-block self-loops).
            let mut nat_headers: Vec<(usize, u32)> = rcache_loop_headers
                .iter()
                .map(|(&hpc, lh)| (lh.body.len(), hpc))
                .collect();
            nat_headers.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            for (_, hpc) in nat_headers {
                let lh = &rcache_loop_headers[&hpc];
                if lh.body.iter().any(|b| {
                    non_entry_disallowed[block_order[b]]
                        || stream_copy_blocks.contains_key(b)
                        || pipelined_copy_blocks.contains_key(b)
                        || stream_write_body_blocks.contains(b)
                }) {
                    continue;
                }
                let mut base_rn: Option<u8> = None;
                let mut store_pcs: Vec<u32> = Vec::new();
                let mut loop_gw = 0u16;
                let mut ok = true;
                for &bpc in &lh.body {
                    let blk = &blocks[block_order[&bpc]];
                    for ins in &blk.insns {
                        let r = ins.raw;
                        if (r & 0x0F00_0000) == 0x0A00_0000 && (r >> 28) != 0xF {
                            continue;
                        }
                        // Post-inc immediate `STR`/`STRB rt, [rn], #+imm` (`I=0, P=0, U=1, W=0, L=0`)
                        if (r & 0xFFB0_0000) == 0xE480_0000 {
                            let rn = ((r >> 16) & 0xF) as u8;
                            let rt = ((r >> 12) & 0xF) as u8;
                            let imm = r & 0xFFF;
                            if rn >= 15 || rt >= 15 || rt == rn || !(1..=255).contains(&imm) {
                                ok = false;
                                break;
                            }
                            if let Some(prev) = base_rn {
                                if prev != rn {
                                    ok = false;
                                    break;
                                }
                            } else {
                                base_rn = Some(rn);
                            }
                            store_pcs.push(ins.pc);
                            continue;
                        }
                        if is_store_insn(r) {
                            ok = false;
                            break;
                        }
                        let Some(gw) = loop_safe_insn_gpr_writes(r, vfp_mode) else {
                            ok = false;
                            break;
                        };
                        loop_gw |= gw;
                    }
                    if !ok {
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                let Some(s_rn) = base_rn else { continue };
                if store_pcs.is_empty() || (loop_gw & (1u16 << s_rn)) != 0 {
                    continue;
                }
                stream_write_headers.insert(hpc);
                for &bpc in &lh.body {
                    stream_write_body_blocks.insert(bpc);
                }
                for spc in store_pcs {
                    stream_write_insns.insert(spc);
                }
            }

            // Pass 2: Entry-block single-block self-loops (`fn_entry` is excluded from
            // `rcache_loop_headers` because `rcache_disallowed` contains `fn_entry`).
            for (b_ord, blk) in blocks.iter().enumerate() {
                let bpc = blk.pc;
                if non_entry_disallowed[b_ord]
                    || blk.insns.len() < 2
                    || stream_copy_blocks.contains_key(&bpc)
                    || pipelined_copy_blocks.contains_key(&bpc)
                    || stream_write_body_blocks.contains(&bpc)
                {
                    continue;
                }
                let ps = &pred_list[b_ord];
                if ps.is_empty() {
                    continue;
                }
                let mut has_self = false;
                let mut bad_pred = false;
                for &p_ord in ps {
                    if p_ord == b_ord {
                        has_self = true;
                    } else if p_ord >= b_ord {
                        bad_pred = true;
                        break;
                    }
                }
                if !has_self || bad_pred {
                    continue;
                }
                let last = blk.insns.last().unwrap();
                let lcond = (last.raw >> 28) & 0xF;
                if lcond >= 0xE
                    || (last.raw & 0x0F00_0000) != 0x0A00_0000
                    || branch_target(last.pc, last.raw) != bpc
                {
                    continue;
                }
                let n_body = blk.insns.len() - 1;
                let mut found: Option<(usize, u32, u8)> = None;
                let mut ok = true;
                for (i, ins) in blk.insns[..n_body].iter().enumerate() {
                    let r = ins.raw;
                    if (r >> 28) != 0xE {
                        ok = false;
                        break;
                    }
                    if (r & 0xFFB0_0000) == 0xE480_0000 {
                        let rn = ((r >> 16) & 0xF) as u8;
                        let rt = ((r >> 12) & 0xF) as u8;
                        let imm = r & 0xFFF;
                        if found.is_some() || rn >= 15 || rt >= 15 || rt == rn || !(1..=255).contains(&imm) {
                            ok = false;
                            break;
                        }
                        found = Some((i, ins.pc, rn));
                    }
                }
                if !ok {
                    continue;
                }
                let Some((sidx, spc, s_rn)) = found else { continue };
                let others_ok = blk.insns[..n_body].iter().enumerate().all(|(i, ins)| {
                    if i == sidx {
                        return true;
                    }
                    let r = ins.raw;
                    !is_store_insn(r)
                        && loop_safe_insn_gpr_writes(r, vfp_mode)
                            .map_or(false, |gw| (gw & (1u16 << s_rn)) == 0)
                });
                if others_ok {
                    stream_write_headers.insert(bpc);
                    stream_write_body_blocks.insert(bpc);
                    stream_write_insns.insert(spc);
                    if bpc == fn_entry {
                        stream_copy_entry_poison = true;
                    }
                }
            }
        }

        // BS3 + CX-3: Forward dataflow computing exact per-call-site dirty promoted GPR/VFP masks
        // so calls skip flushing promoted regs already clean in `[x21]`/`[x23]` (incl. switch
        // functions like `#3 0x0010AED4`, seeding any in-function jump-table target as dirty).
        let mut switch_jump_targets: HashSet<u32> = fx_set();
        let mut has_opaque_infunc_jump = false;
        for blk in blocks {
            if let Some(last) = blk.insns.last() {
                let r = last.raw;
                if let Some(unit_bytes) = add_pc_switch_unit_bytes(r) {
                    let base_pc = last.pc.wrapping_add(8);
                    for k in 0..512u32 {
                        let Some(target) = base_pc.checked_add(k * unit_bytes) else { break };
                        if !block_pcs.contains(&target) {
                            break;
                        }
                        switch_jump_targets.insert(target);
                    }
                } else if (r >> 28) != 0xF && (r & 0x0FFF_FFF0) == 0x079F_F100 && (r & 0xF) != 15 {
                    if cfg.fold_literals {
                        if let Some(img) = ctx.literal_image {
                            let table_base = last.pc.wrapping_add(8);
                            for k in 0..512u32 {
                                let Some(addr) = table_base.checked_add(k * 4) else { break };
                                let Some(target) = img.read_u32(addr) else { break };
                                if !block_pcs.contains(&target) {
                                    break;
                                }
                                switch_jump_targets.insert(target);
                            }
                        } else {
                            has_opaque_infunc_jump = true;
                        }
                    } else {
                        has_opaque_infunc_jump = true;
                    }
                }
            }
            for e in &blk.successors {
                if e.kind == EdgeKind::SwitchCase {
                    if let Some(t) = e.target {
                        switch_jump_targets.insert(t);
                    }
                }
            }
        }
        let mut call_dirty_in: HashMap<u32, (u16, u32)> = fx_map();
        if fast_abi
            && !cfg.block_entry_hooks
            && !has_opaque_infunc_jump
            && (written_promoted_gprs != 0 || written_promoted_vfp != 0)
        {
            let mut prom_gpr_mask = 0u16;
            for (r, h) in plan.reg_map.iter().enumerate() {
                if h.is_some() {
                    prom_gpr_mask |= 1u16 << r;
                }
            }
            let mut prom_vfp_mask = 0u32;
            for (l, h) in plan.vfp_map.iter().enumerate() {
                if h.is_some() {
                    prom_vfp_mask |= 1u32 << l;
                }
            }
            let mut csgpr_mask = 0u16;
            for &(r, _) in &csgpr_items {
                csgpr_mask |= 1u16 << r;
            }
            let mut csvfp_mask = 0u32;
            for &(l, _) in &csvfp_items {
                csvfp_mask |= 1u32 << l;
            }
            let n_blks = blocks.len();
            let pc_to_bi: HashMap<u32, usize> =
                blocks.iter().enumerate().map(|(i, b)| (b.pc, i)).collect();
            let mut blk_in: Vec<(u16, u32)> = vec![(0u16, 0u32); n_blks];
            if let Some(&ei) = pc_to_bi.get(&fn_entry) {
                blk_in[ei] = (skipped_prologue_gprs, skipped_prologue_vfp);
            }
            for &t in &switch_jump_targets {
                if let Some(&ti) = pc_to_bi.get(&t) {
                    blk_in[ti] = (prom_gpr_mask, prom_vfp_mask);
                }
            }
            let mut changed = true;
            while changed {
                changed = false;
                for (bi, blk) in blocks.iter().enumerate() {
                    let (mut dg, mut dv) = blk_in[bi];
                    let n_ins = blk.insns.len();
                    for (ii, ins) in blk.insns.iter().enumerate() {
                        let raw = ins.raw;
                        let is_last = ii + 1 == n_ins;
                        if is_last {
                            if let Some(&inl_tgt) = plan.inlined_bl_targets.get(&blk.pc) {
                                if let Some(sm) = ctx.program_info.and_then(|p| p.callee_summaries.get(&inl_tgt)) {
                                    dg |= (sm.gpr_writes | (1u16 << 14)) & prom_gpr_mask;
                                    dv |= sm.vfp_writes & prom_vfp_mask;
                                } else {
                                    dg |= prom_gpr_mask;
                                    dv |= prom_vfp_mask;
                                }
                                continue;
                            }
                            let cond = (raw >> 28) & 0xF;
                            if let Some(&target) = direct_calls.get(&ins.pc) {
                                if cond == 0xE {
                                    dg |= (1u16 << 14) & prom_gpr_mask;
                                    let entry = call_dirty_in.entry(ins.pc).or_insert((0, 0));
                                    entry.0 |= dg;
                                    entry.1 |= dv;
                                    if ctx.function_symbols.contains_key(&target) {
                                        if let Some(sm) = ctx.program_info.and_then(|p| p.callee_summaries.get(&target)) {
                                            if !sm.may_throw {
                                                let fg = (prom_gpr_mask & (sm.gpr_reads | sm.gpr_writes | (1u16 << 14))) | csgpr_mask;
                                                let rg = (prom_gpr_mask & (sm.gpr_writes & !sm.preserved_gprs)) | csgpr_mask;
                                                let fv = (prom_vfp_mask & (sm.vfp_reads | sm.vfp_writes)) | csvfp_mask;
                                                let rv = (prom_vfp_mask & (sm.vfp_writes & !sm.preserved_vfp)) | csvfp_mask;
                                                dg &= !(fg | rg);
                                                dv &= !(fv | rv);
                                            } else {
                                                dg = 0;
                                                dv = 0;
                                            }
                                        } else {
                                            dg = 0;
                                            dv = 0;
                                        }
                                    } else if let Some(ext) = ctx.external_access.get(&target) {
                                        let fg = (prom_gpr_mask & (ext.in_gpr_mask | ext.out_gpr_mask | (1u16 << 14))) | csgpr_mask;
                                        let fv = if ext.touches_vfp { prom_vfp_mask } else { csvfp_mask };
                                        dg &= !fg;
                                        dv &= !fv;
                                    } else {
                                        dg = 0;
                                        dv = 0;
                                    }
                                } else {
                                    let entry = call_dirty_in.entry(ins.pc).or_insert((0, 0));
                                    entry.0 |= dg | ((1u16 << 14) & prom_gpr_mask);
                                    entry.1 |= dv;
                                    dg |= (1u16 << 14) & prom_gpr_mask;
                                }
                                continue;
                            }
                            if (raw & 0x0FFF_FFF0) == 0x012F_FF30 {
                                if cond == 0xE {
                                    dg |= (1u16 << 14) & prom_gpr_mask;
                                    let entry = call_dirty_in.entry(ins.pc).or_insert((0, 0));
                                    entry.0 |= dg;
                                    entry.1 |= dv;
                                    dg = 0;
                                    dv = 0;
                                } else {
                                    let entry = call_dirty_in.entry(ins.pc).or_insert((0, 0));
                                    entry.0 |= dg | ((1u16 << 14) & prom_gpr_mask);
                                    entry.1 |= dv;
                                    dg |= (1u16 << 14) & prom_gpr_mask;
                                }
                                continue;
                            }
                            let is_ind_call = blk.successors.iter().any(|e| e.kind == EdgeKind::IndirectCall)
                                && blk.successors.iter().any(|e| e.kind == EdgeKind::Resume && e.target.is_some());
                            if is_ind_call {
                                let (_, gw, _, _, _) = crate::program_info::insn_gpr_vfp_rw(raw);
                                dg |= gw & prom_gpr_mask;
                                let entry = call_dirty_in.entry(ins.pc).or_insert((0, 0));
                                entry.0 |= dg;
                                entry.1 |= dv;
                                if cond == 0xE {
                                    dg = 0;
                                    dv = 0;
                                }
                                continue;
                            }
                        }
                        let (_, gw, _, vw, _) = crate::program_info::insn_gpr_vfp_rw(raw);
                        dg |= gw & prom_gpr_mask;
                        dv |= vw & prom_vfp_mask;
                    }
                    for e in &blk.successors {
                        if matches!(
                            e.kind,
                            EdgeKind::Fallthrough
                                | EdgeKind::Branch
                                | EdgeKind::Resume
                                | EdgeKind::IndirectBranch
                                | EdgeKind::SwitchCase
                        ) {
                            if let Some(t) = e.target {
                                if let Some(&ti) = pc_to_bi.get(&t) {
                                    let old = blk_in[ti];
                                    let ng = old.0 | dg;
                                    let nv = old.1 | dv;
                                    if ng != old.0 || nv != old.1 {
                                        blk_in[ti] = (ng, nv);
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // BO1: Game-agnostic 8-byte SWAR fast path for read-only leaf `strcmp` (2-block) and
        // `strlen` (1-block) streaming byte loops (e.g. `#1 0x00292308` at 2.56% of guest CPU).
        let mut swar_read_loops: HashMap<u32, SwarReadLoop> = fx_map();
        if !cfg.block_entry_hooks
            && !has_pc_switches
            && small_function
            && plan.stream_read_bases[0].is_some()
        {
            for blk in blocks {
                let bpc = blk.pc;
                if (entry_not_reentered && bpc == fn_entry)
                    || liveness.block_live_in.get(&bpc).copied().unwrap_or(0xF) != 0
                {
                    continue;
                }
                let insns = &blk.insns;
                if insns.len() == 4 && plan.stream_read_bases[1].is_some() {
                    if let (Some((r_p1, r_v1, s1)), Some((r_p2, r_v2, s2))) = (
                        match_stream_byte_postinc1(insns[0].raw),
                        match_stream_byte_postinc1(insns[1].raw),
                    ) {
                        if s1 == s2
                            && r_p1 != r_p2
                            && r_v1 != r_v2
                            && r_v1 != r_p1
                            && r_v1 != r_p2
                            && r_v2 != r_p1
                            && r_v2 != r_p2
                        {
                            let p0_slot = if plan.stream_read_bases[0] == Some(r_p1) {
                                Some(0usize)
                            } else if plan.stream_read_bases[1] == Some(r_p1) {
                                Some(1usize)
                            } else {
                                None
                            };
                            let p1_ok = plan.stream_read_bases[0] == Some(r_p2)
                                || plan.stream_read_bases[1] == Some(r_p2);
                            let raw2 = insns[2].raw;
                            let raw3 = insns[3].raw;
                            let cmp_ok = (raw2 & 0xFFF0_FFF0) == 0xE150_0000 && {
                                let rn2 = ((raw2 >> 16) & 0xF) as u8;
                                let rm2 = (raw2 & 0xF) as u8;
                                (rn2 == r_v1 && rm2 == r_v2) || (rn2 == r_v2 && rm2 == r_v1)
                            };
                            if let (Some(p0_slot), true, true) = (p0_slot, p1_ok, cmp_ok) {
                                if (raw3 & 0xFF00_0000) == 0x0A00_0000 {
                                    let b1_pc = branch_target(insns[3].pc, raw3);
                                    if b1_pc != bpc {
                                        if let Some(&b1_idx) = block_order.get(&b1_pc) {
                                            let b1 = &blocks[b1_idx];
                                            if b1.insns.len() == 2 {
                                                let j0 = b1.insns[0].raw;
                                                let j1 = b1.insns[1].raw;
                                                let z_cmp_ok = (j0 & 0xFFF0_FFFF) == 0xE350_0000 && {
                                                    let rn0 = ((j0 >> 16) & 0xF) as u8;
                                                    rn0 == r_v1 || rn0 == r_v2
                                                };
                                                let beq_ft_ok = (j1 & 0xFF00_0000) == 0x0A00_0000
                                                    && b1.insns[1].pc.wrapping_add(4) == bpc
                                                    && b1.successors.iter().any(|e| {
                                                        e.kind == EdgeKind::Fallthrough
                                                            && e.target == Some(bpc)
                                                    });
                                                let bne_br_ok = (j1 & 0xFF00_0000) == 0x1A00_0000
                                                    && branch_target(b1.insns[1].pc, j1) == bpc;
                                                if z_cmp_ok && (beq_ft_ok || bne_br_ok) {
                                                    let mismatch_pc = blk
                                                        .successors
                                                        .iter()
                                                        .find(|e| e.kind == EdgeKind::Fallthrough)
                                                        .and_then(|e| e.target)
                                                        .unwrap_or_else(|| insns[3].pc.wrapping_add(4));
                                                    let zero_pc = if beq_ft_ok {
                                                        branch_target(b1.insns[1].pc, j1)
                                                    } else {
                                                        b1.successors
                                                            .iter()
                                                            .find(|e| e.kind == EdgeKind::Fallthrough)
                                                            .and_then(|e| e.target)
                                                            .unwrap_or_else(|| b1.insns[1].pc.wrapping_add(4))
                                                    };
                                                    if !block_pcs.contains(&mismatch_pc) {
                                                        continue;
                                                    }
                                                    let rn2 = ((raw2 >> 16) & 0xF) as u8;
                                                    let cmp_swap = rn2 == r_v2;
                                                    let mut exits_need_stream_ptrs = !block_pcs.contains(&zero_pc);
                                                    if !exits_need_stream_ptrs {
                                                        let mut vis = fx_set();
                                                        let mut stk = vec![mismatch_pc, zero_pc];
                                                        while let Some(xpc) = stk.pop() {
                                                            if !vis.insert(xpc) {
                                                                continue;
                                                            }
                                                            let Some(&xi) = block_order.get(&xpc) else {
                                                                continue;
                                                            };
                                                            for xi_ins in &blocks[xi].insns {
                                                                if let Some((sr, _, _)) = crate::planner::match_stream_postinc_load(xi_ins.raw) {
                                                                    if plan.stream_read_bases[0] == Some(sr)
                                                                        || plan.stream_read_bases[1] == Some(sr)
                                                                    {
                                                                        exits_need_stream_ptrs = true;
                                                                        break;
                                                                    }
                                                                }
                                                            }
                                                            if exits_need_stream_ptrs {
                                                                break;
                                                            }
                                                            for e in &blocks[xi].successors {
                                                                if let Some(t) = e.target {
                                                                    if block_pcs.contains(&t) {
                                                                        stk.push(t);
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                    swar_read_loops.insert(
                                                        bpc,
                                                        SwarReadLoop::Strcmp {
                                                            p0_slot,
                                                            r_v1,
                                                            r_v2,
                                                            signed: s1,
                                                            b1_pc,
                                                            zero_pc,
                                                            mismatch_pc,
                                                            cmp_swap,
                                                            exits_need_stream_ptrs,
                                                        },
                                                    );
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if insns.len() == 3 {
                    if let Some((r_p, r_v, signed)) = match_stream_byte_postinc1(insns[0].raw) {
                        let slot = if plan.stream_read_bases[0] == Some(r_p) {
                            Some(0usize)
                        } else if plan.stream_read_bases[1] == Some(r_p) {
                            Some(1usize)
                        } else {
                            None
                        };
                        let raw1 = insns[1].raw;
                        let raw2 = insns[2].raw;
                        if let Some(slot) = slot {
                            if (raw1 & 0xFFF0_FFFF) == 0xE350_0000
                                && ((raw1 >> 16) & 0xF) as u8 == r_v
                                && (raw2 & 0xFF00_0000) == 0x1A00_0000
                                && branch_target(insns[2].pc, raw2) == bpc
                            {
                                let exit_pc = blk
                                    .successors
                                    .iter()
                                    .find(|e| e.kind == EdgeKind::Fallthrough)
                                    .and_then(|e| e.target)
                                    .unwrap_or_else(|| insns[2].pc.wrapping_add(4));
                                if !block_pcs.contains(&exit_pc) {
                                    continue;
                                }
                                let mut exits_need_stream_ptrs = false;
                                let mut vis = fx_set();
                                let mut stk = vec![exit_pc];
                                while let Some(xpc) = stk.pop() {
                                    if !vis.insert(xpc) {
                                        continue;
                                    }
                                    let Some(&xi) = block_order.get(&xpc) else {
                                        continue;
                                    };
                                    for xi_ins in &blocks[xi].insns {
                                        if let Some((sr, _, _)) = crate::planner::match_stream_postinc_load(xi_ins.raw) {
                                            if plan.stream_read_bases[0] == Some(sr)
                                                || plan.stream_read_bases[1] == Some(sr)
                                            {
                                                exits_need_stream_ptrs = true;
                                                break;
                                            }
                                        }
                                    }
                                    if exits_need_stream_ptrs {
                                        break;
                                    }
                                    for e in &blocks[xi].successors {
                                        if let Some(t) = e.target {
                                            if block_pcs.contains(&t) {
                                                stk.push(t);
                                            }
                                        }
                                    }
                                }
                                swar_read_loops.insert(
                                    bpc,
                                    SwarReadLoop::Strlen {
                                        slot,
                                        r_v,
                                        signed,
                                        exit_pc,
                                        exits_need_stream_ptrs,
                                    },
                                );
                            }
                        }
                    }
                }
            }
        }

        // Pre-allocate block labels
        let mut blk_labels = fx_map_cap(blocks.len());
        let mut blk_body_labels = fx_map_cap(blocks.len());
        let mut blim_labels = fx_map_cap(blocks.len());
        let blim_hw_labels = fx_map();
        let mut hook_labels = fx_map();
        let hook_hw_labels = fx_map();
        for b in blocks {
            blk_labels.insert(b.pc, obj.new_label());
            blk_body_labels.insert(b.pc, obj.new_label());
            blim_labels.insert(b.pc, obj.new_label());
            if cfg.block_entry_hooks {
                hook_labels.insert(b.pc, obj.new_label());
            }
        }
        let epi_lbl = obj.new_label();
        let epi_nf_lbl = obj.new_label();
        let epi_ret_lbl = obj.new_label();
        let epi_ret_nf_lbl = obj.new_label();
        let epi_abn_lbl = obj.new_label();
        let epi_raw_lbl = obj.new_label();
        let blim_raw_full_lbl = obj.new_label();
        let vfp_slow_lbl = obj.new_label();
        let vfp_slow_raw_lbl = obj.new_label();
        let cs_flush_lbl = obj.new_label();
        let csgpr_flush_lbl = obj.new_label();
        let csvfp_flush_lbl = obj.new_label();
        let cs_reload_lbl = obj.new_label();
        let csgpr_reload_lbl = obj.new_label();
        let csvfp_reload_lbl = obj.new_label();

        // BS1a + BT2: Intra-function 47-bit GPR+VFP backward liveness (`fn_reg_live_in` /
        // `fn_reg_live_out`) using exact interprocedural `return_live_gprs`/`return_live_vfp`
        // on normal returns. Used for per-register dead-writeback pruning on coalesced copies
        // (BS1a/BT1c) and post-call dead promoted GPR/VFP reload pruning (BT2).
        let mut fn_reg_live_in: HashMap<u32, u64> = fx_map();
        let mut fn_reg_live_out: HashMap<u32, u64> = fx_map();
        if !cfg.block_entry_hooks && fast_abi {
            use crate::liveness::{insn_reg_rw_kills, ALL_GPR_VFP_REGS};
            let n_blk = blocks.len();
            let mut rgens = vec![0u64; n_blk];
            let mut rnkills = vec![ALL_GPR_VFP_REGS; n_blk];
            let mut rexits = vec![0u64; n_blk];
            let mut rsuccs: Vec<Vec<usize>> = vec![Vec::new(); n_blk];
            let ret_mask = (return_live_gprs as u64) | ((return_live_vfp as u64) << 16);
            for (bi, blk) in blocks.iter().enumerate() {
                let mut g = 0u64;
                let mut k = 0u64;
                for insn in blk.insns.iter().rev() {
                    let (rr, rk) = insn_reg_rw_kills(insn.raw);
                    g = (g & !rk) | rr;
                    k |= rk;
                }
                rgens[bi] = g;
                rnkills[bi] = ALL_GPR_VFP_REGS & !k;
                let ends_pc_switch = blk.insns.last().map_or(false, |ins| {
                    let r = ins.raw;
                    ((r >> 28) != 0xF
                        && (r & 0x0C10_0000) == 0x0410_0000
                        && ((r >> 12) & 0xF) == 15
                        && !is_ldr_pc_stack_pop(r))
                        || add_pc_switch_unit_bytes(r).is_some()
                });
                if blk.successors.is_empty() || ends_pc_switch {
                    rexits[bi] = ALL_GPR_VFP_REGS;
                } else {
                    let has_internal_resume = blk.successors.iter().any(|e| {
                        e.kind == EdgeKind::Resume
                            && e.target.map_or(false, |t| block_order.contains_key(&t))
                    });
                    for e in &blk.successors {
                        if e.kind == EdgeKind::DirectCall {
                            if has_internal_resume {
                                if let Some(t) = e.target {
                                    if let Some(sm) =
                                        ctx.program_info.and_then(|p| p.callee_summaries.get(&t))
                                    {
                                        if !sm.may_throw {
                                            rexits[bi] |= (sm.gpr_reads as u64)
                                                | ((sm.vfp_reads as u64) << 16);
                                            continue;
                                        }
                                    } else if let Some(ext) = ctx.external_access.get(&t) {
                                        rexits[bi] |= (ext.in_gpr_mask as u64)
                                            | if ext.touches_vfp {
                                                0xFFFF_FFFFu64 << 16
                                            } else {
                                                0
                                            };
                                        continue;
                                    }
                                }
                            }
                            rexits[bi] = ALL_GPR_VFP_REGS;
                        } else if let Some(&si) = e.target.and_then(|t| block_order.get(&t)) {
                            if !rsuccs[bi].contains(&si) {
                                rsuccs[bi].push(si);
                            }
                        } else if e.kind == EdgeKind::Return {
                            rexits[bi] |= ret_mask;
                        } else {
                            rexits[bi] = ALL_GPR_VFP_REGS;
                        }
                    }
                }
            }
            let mut rlive_in = vec![0u64; n_blk];
            let mut rlive_out = vec![0u64; n_blk];
            let mut changed = true;
            while changed {
                changed = false;
                for bi in (0..n_blk).rev() {
                    let mut out = rexits[bi];
                    for &si in &rsuccs[bi] {
                        out |= rlive_in[si];
                    }
                    let lv = (out & rnkills[bi]) | rgens[bi];
                    if lv != rlive_in[bi] || out != rlive_out[bi] {
                        rlive_in[bi] = lv;
                        rlive_out[bi] = out;
                        changed = true;
                    }
                }
            }
            fn_reg_live_in.reserve(n_blk);
            fn_reg_live_out.reserve(n_blk);
            for (bi, blk) in blocks.iter().enumerate() {
                fn_reg_live_in.insert(blk.pc, rlive_in[bi]);
                fn_reg_live_out.insert(blk.pc, rlive_out[bi]);
            }
        }

        let mut promoted_host_mask = 0u32;
        for h in plan.reg_map.iter().flatten() {
            if *h < 29 {
                promoted_host_mask |= 1u32 << *h;
            }
        }

        let fpscr_nzcv_dead_after_vmrs = if ctx.cfg.block_entry_hooks {
            fx_set()
        } else {
            let any_ret_fpscr_live = ctx.callee_flags.map_or(true, |ip| ip.all_returns_live)
                || ctx
                    .program_info
                    .map_or(true, |pi| pi.any_return_fpscr_nzcv_live);
            crate::liveness::compute_dead_fpscr_nzcv_after_vmrs(func, any_ret_fpscr_live)
        };

        let force_branch_returns = fast_abi
            && !ctx.cfg.block_entry_hooks
            && ctx
                .program_info
                .map_or(false, |p| !p.returns_entry_lr.contains(&func.entry));

        Self {
            func,
            ctx,
            obj,
            scratch,
            fast_abi,
            fast_indirect,
            force_branch_returns,
            omit_cpp_wrapper,
            small_function,
            tiny_function,
            has_pc_switches,
            uses_flags,
            borrowed_w24,
            return_flags_dead,
            return_live_gprs,
            return_live_vfp,
            fn_reg_live_in,
            fn_reg_live_out,
            hoist_x3_gen,
            x3_need,
            plan,
            block_pcs,
            direct_calls,
            required_flags_by_pc: liveness.required_by_pc,
            live_after_by_pc: liveness.live_after_by_pc,
            block_live_in: liveness.block_live_in,
            block_live_out: liveness.block_live_out,
            fpscr_nzcv_dead_after_vmrs,
            self_killing_blocks,
            hw_backedge_safe,
            dirty_in,
            clean_passthrough,
            entry_flags_dead,
            main_entry_flags_dead,
            entry_not_reentered,
            single_pred_blocks,
            single_infunc_pred_blocks,
            rcache_forward_preds,
            rcache_loop_headers,
            stream_copy_blocks,
            stream_write_headers,
            stream_write_body_blocks,
            stream_write_insns,
            wtlb_headers: fx_map(),
            wtlb_body_masks: fx_map(),
            wtlb_insns: fx_map(),
            fn_wtlb_poison_mask: 0,
            cur_wtlb_poison_mask: 0,
            pipelined_copy_blocks,
            swar_read_loops,
            call_dirty_in,
            stream_copy_entry_poison,
            block_order,
            blim_checked_blocks,
            direct_hw_blim_blocks: fx_set(),
            hw_ft_in_blocks: fx_set(),
            hw_entry_labels: fx_map(),
            pass_hw_nzcv_to_next_block: false,
            needs_memory_reg,
            saved_regs,
            saved_d_regs,
            frame_spill_off,
            x23_save_off,
            spill0_off,
            spill1_off,
            fpscr_spill_off,
            sample_prev_off,
            saved_regs_base_off,
            written_promoted_gprs,
            written_promoted_vfp,
            skipped_prologue_gprs,
            skipped_prologue_vfp,
            csgpr_items,
            csvfp_items,
            has_csgpr,
            has_csvfp,
            has_cs_flush,
            has_cs_reload,
            blk_labels,
            blk_body_labels,
            loop_fwd_labels: fx_map(),
            blim_labels,
            blim_hw_labels,
            hook_labels,
            hook_hw_labels,
            epi_lbl,
            epi_nf_lbl,
            epi_ret_lbl,
            epi_ret_nf_lbl,
            epi_abn_lbl,
            epi_raw_lbl,
            blim_raw_full_lbl,
            used_blim_raw_full: false,
            vfp_slow_lbl,
            vfp_slow_raw_lbl,
            cs_flush_lbl,
            csgpr_flush_lbl,
            csvfp_flush_lbl,
            cs_reload_lbl,
            csgpr_reload_lbl,
            csvfp_reload_lbl,
            tail_labels: BTreeMap::new(),
            tail_nf_labels: BTreeMap::new(),
            tail_ind_lbl: None,
            tail_ind_nf_lbl: None,
            cs_shard_wrappers: BTreeMap::new(),
            hw_nzcv_valid: false,
            hw_nz_valid: false,
            nzcv_in_hw_only: false,
            hw_cond_test: None,
            in_cond_depth: 0,
            touched_w24: false,
            epi_reached: false,
            epi_nf_reached: false,
            epi_ret_reached: false,
            epi_ret_nf_reached: false,
            epi_abn_reached: false,
            tail_flag_reached: BTreeSet::new(),
            tail_ind_flag_reached: false,
            cur_block_pc: 0,
            next_block_pc: None,
            rcache: None,
            rcache_seed_pcs: fx_set(),
            wcache: None,
            wcache_gen_stamped: false,
            wcache_seed_pcs: fx_set(),
            promoted_host_mask,
            cache_alias_base: fx_map(),
            block_const_addrs: fx_map(),
            vfp_recent_useful_pcs: fx_set(),
            nz_only_hw_pcs: fx_set(),
            nz_ephemeral_hw_pcs: fx_set(),
            w8_has_fpscr_bad: false,
            cur_in_loop: false,
            skip_vfp_fpscr_guard: false,
            x3_gen_valid: false,
            sw_deferred_blk_to_hdr: fx_map(),
            sw_exit_thunks: BTreeMap::new(),
            cur_is_sw_block: false,
            cur_sw_deferred_hdr: None,
            skip_cold_sw_flush: false,
            sign_diamond_fused_joins: fx_set(),
            pending_sign_diamond_fallthrough_join: None,
            flags_dirty_in_block: true,
            hw_entry_targets: BTreeSet::new(),
            uses_vfp_slow: false,
            used_cs_flush: false,
            used_csgpr_flush: false,
            used_csvfp_flush: false,
            used_cs_reload: false,
            used_csgpr_reload: false,
            used_csvfp_reload: false,
            in_frameless: false,
            recent_gpr: [0xFF; 15],
            recent_vfp: [0xFF; 32],
            known_u5_regs: 0,
            stream_seeded: [false; 2],
        }
    }

    /// BF1: Inline Case-B loop-header `rcache` pre-seed at `loop_fwd_lbl` (zero NZCV clobbers,
    /// zero fault risk even on 0-iteration loops with NULL `rn`).
    fn emit_fwd_rcache_preseed(&mut self, rn: u8, off: i32) {
        let addr_w = if let Some(h) = self.plan.reg_map[rn as usize] {
            let h = h as u32;
            if off == 0 {
                h
            } else if off > 0 {
                self.scratch.body.add_w_imm(9, h, off as u32);
                9
            } else {
                self.scratch.body.sub_w_imm(9, h, (-off) as u32);
                9
            }
        } else {
            self.scratch.body.ldr_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
            if off > 0 {
                self.scratch.body.add_w_imm(9, 9, off as u32);
            } else if off < 0 {
                self.scratch.body.sub_w_imm(9, 9, (-off) as u32);
            }
            9
        };
        let cold_poison = self.new_label();
        let done = self.new_label();
        if let Some(rt) = self.plan.rtab_reg {
            self.scratch.body.lsr_w_imm(10, addr_w, 12);
            self.scratch.body.ldr_x_reg_lsl3(11, rt as u32, 10);
        } else {
            self.scratch.body.ldur_x(11, 22, OFF_MEM_REL_FLAT_READ);
            self.scratch.body.lsr_w_imm(10, addr_w, 12);
            self.scratch.body.ldr_x_reg_lsl3(11, 11, 10);
        }
        self.scratch.body.and_w_imm(16, addr_w, 0xFFF);
        self.scratch.body.add_x_uxtw(15, 11, addr_w, 0);
        if self.is_abi_v4() {
            self.scratch.body.and_x_imm(10, 11, 1);
            Self::append_cold_cbnz_to(&mut self.scratch.body, self.obj, self.small_function, 1, 10, cold_poison);
        } else {
            Self::append_cold_cbz_to(&mut self.scratch.body, self.obj, self.small_function, 1, 11, cold_poison);
        }
        self.scratch.body.bind(done);

        self.scratch.cold.bind(cold_poison);
        self.scratch.cold.movz_w(16, 0x2000, 0);
        self.scratch.cold.b_lbl(done);
    }

    /// BF1 + CQ-1: Inline Case-B loop-header `wcache` pre-seed at `loop_fwd_lbl` (zero NZCV clobbers,
    /// zero fault risk even on 0-iteration loops or read-only/NULL `rn`). When `stamp` is true, also
    /// stamps `mRangeGeneration` and `fp_c->write_generation` once before entering the loop so every
    /// in-loop `wcache` write hit skips the 3-insn `add/stur/str` write-generation update.
    fn emit_fwd_wcache_preseed(&mut self, rn: u8, off: i32, stamp: bool) {
        let Some(fp_c_u8) = self.plan.wcache_fp_reg else {
            self.scratch.body.movz_w(17, 0x2000, 0);
            return;
        };
        let fp_c = fp_c_u8 as u32;
        let ptr_c_opt = self.plan.wcache_ptr_reg;
        let addr_w = if let Some(h) = self.plan.reg_map[rn as usize] {
            let h = h as u32;
            if off == 0 {
                h
            } else if off > 0 {
                self.scratch.body.add_w_imm(9, h, off as u32);
                9
            } else {
                self.scratch.body.sub_w_imm(9, h, (-off) as u32);
                9
            }
        } else {
            self.scratch.body.ldr_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
            if off > 0 {
                self.scratch.body.add_w_imm(9, 9, off as u32);
            } else if off < 0 {
                self.scratch.body.sub_w_imm(9, 9, (-off) as u32);
            }
            9
        };
        let cold_poison = self.new_label();
        let done = self.new_label();
        self.scratch.body.lsr_w_imm(11, addr_w, 20);
        self.scratch.body.ldr_x_reg_lsl3(fp_c, 22, 11);
        self.scratch.body.and_w_imm(17, addr_w, 0xFFF);
        Self::append_cold_cbz_to(&mut self.scratch.body, self.obj, self.small_function, 1, fp_c, cold_poison);
        self.scratch.body.ubfx_x(11, addr_w, 12, 8);
        self.scratch.body.add_x_lsl(fp_c, fp_c, 11, 5);
        self.scratch.body.ldr_x(12, fp_c, 8);
        Self::append_cold_cbz_to(&mut self.scratch.body, self.obj, self.small_function, 1, 12, cold_poison);
        if let Some(ptr_c) = ptr_c_opt {
            self.scratch.body.add_x_uxtw(ptr_c as u32, 12, 17, 0);
        }
        if stamp {
            self.scratch.body.ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
            self.scratch.body.add_x_imm(3, 3, 1);
            self.scratch.body.stur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
            self.scratch.body.str_x(3, fp_c, 16);
        }
        self.scratch.body.bind(done);

        self.scratch.cold.bind(cold_poison);
        self.scratch.cold.movz_w(17, 0x2000, 0);
        self.scratch.cold.b_lbl(done);
    }

    /// BF2b: Inline prologue pre-seed for any read-only leaf streaming base that is NOT already
    /// seeded by an unconditional post-inc load in a non-reentered `fn_entry` block.
    fn emit_prologue_stream_seeds(&mut self) {
        let entry_pc = self.func.entry;
        let entry_blk = if self.entry_not_reentered {
            self.block_order.get(&entry_pc).map(|&ei| &self.func.blocks[ei])
        } else {
            None
        };
        for slot in 0..2usize {
            let Some(rn) = self.plan.stream_read_bases[slot] else { continue };
            let Some(h_u8) = self.plan.reg_map[rn as usize] else { continue };
            let entry_will_seed = entry_blk.map_or(false, |blk| {
                blk.insns.iter().any(|i| {
                    crate::planner::match_stream_postinc_load(i.raw)
                        .map_or(false, |(r, _, _)| r == rn)
                })
            });
            if entry_will_seed {
                continue;
            }
            let h = h_u8 as u32;
            let (ptr_reg, off_reg) = if slot == 0 { (15u32, 16u32) } else { (5u32, 17u32) };
            let cold_poison = self.new_label();
            let done = self.new_label();
            if let Some(rt) = self.plan.rtab_reg {
                self.scratch.body.lsr_w_imm(10, h, 12);
                self.scratch.body.ldr_x_reg_lsl3(11, rt as u32, 10);
            } else {
                self.scratch.body.ldur_x(11, 22, OFF_MEM_REL_FLAT_READ);
                self.scratch.body.lsr_w_imm(10, h, 12);
                self.scratch.body.ldr_x_reg_lsl3(11, 11, 10);
            }
            self.scratch.body.and_w_imm(off_reg, h, 0xFFF);
            self.scratch.body.sub_w_imm(off_reg, off_reg, 4096);
            self.scratch.body.add_x_uxtw(ptr_reg, 11, h, 0);
            if self.is_abi_v4() {
                self.scratch.body.and_x_imm(10, 11, 1);
                Self::append_cold_cbnz_to(&mut self.scratch.body, self.obj, self.small_function, 1, 10, cold_poison);
            } else {
                Self::append_cold_cbz_to(&mut self.scratch.body, self.obj, self.small_function, 1, 11, cold_poison);
            }
            self.scratch.body.bind(done);

            self.scratch.cold.bind(cold_poison);
            self.scratch.cold.movz_w(off_reg, 0x2000, 0);
            self.scratch.cold.b_lbl(done);
            self.stream_seeded[slot] = true;
        }
    }

    /// CI2: Match a dual-stream byte-0 compare entry block and detect whether both its
    /// mismatch (`inline_mm`) and match (`inline_b1`) successors can be inlined so the
    /// two sequential block-budget checks fuse into a single entry `subs w4, w4, #2; b.lo`.
    fn plan_stream_byte0_cmp_entry(&self, block: &IrBlock) -> Option<StreamByte0Plan> {
        if block.pc != self.func.entry
            || !self.entry_not_reentered
            || self.ctx.cfg.block_entry_hooks
            || !self.small_function
            || self.in_cond_depth != 0
            || self.w8_has_fpscr_bad
            || self.stream_seeded[0]
            || self.stream_seeded[1]
            || self.plan.stream_read_bases[0].is_none()
            || self.plan.stream_read_bases[1].is_none()
            || self.pipelined_copy_blocks.contains_key(&block.pc)
            || block.insns.len() != 4
        {
            return None;
        }
        let rt_u8 = self.plan.rtab_reg?;
        let insns = &block.insns;
        let (Some((r_p0, r_v0, s0)), Some((r_p1, r_v1, s1))) = (
            match_stream_byte_postinc1(insns[0].raw),
            match_stream_byte_postinc1(insns[1].raw),
        ) else {
            return None;
        };
        if r_p0 == r_p1
            || r_v0 == r_v1
            || r_v0 == r_p0
            || r_v0 == r_p1
            || r_v1 == r_p0
            || r_v1 == r_p1
        {
            return None;
        }
        let slot0 = if self.plan.stream_read_bases[0] == Some(r_p0) {
            0usize
        } else if self.plan.stream_read_bases[1] == Some(r_p0) {
            1usize
        } else {
            return None;
        };
        let slot1 = 1 - slot0;
        if self.plan.stream_read_bases[slot1] != Some(r_p1) {
            return None;
        }
        let (Some(h0_u8), Some(h1_u8), Some(dst0_u8), Some(dst1_u8)) = (
            self.plan.reg_map[r_p0 as usize],
            self.plan.reg_map[r_p1 as usize],
            self.plan.reg_map[r_v0 as usize],
            self.plan.reg_map[r_v1 as usize],
        ) else {
            return None;
        };
        let reserved = |r: u8| matches!(r, 0 | 1 | 3 | 4 | 5 | 9..=17) || r == rt_u8;
        if reserved(h0_u8) || reserved(h1_u8) || reserved(dst0_u8) || reserved(dst1_u8) {
            return None;
        }
        let raw2 = insns[2].raw;
        if (raw2 & 0xFFF0_FFF0) != 0xE150_0000 {
            return None;
        }
        let rn2 = ((raw2 >> 16) & 0xF) as u8;
        let rm2 = (raw2 & 0xF) as u8;
        let (cmp_lhs, cmp_rhs) = if rn2 == r_v0 && rm2 == r_v1 {
            (dst0_u8 as u32, dst1_u8 as u32)
        } else if rn2 == r_v1 && rm2 == r_v0 {
            (dst1_u8 as u32, dst0_u8 as u32)
        } else {
            return None;
        };
        let raw3 = insns[3].raw;
        if (raw3 & 0xFF00_0000) != 0x1A00_0000 {
            return None;
        }
        let mismatch_pc = branch_target(insns[3].pc, raw3);
        let match_pc = block
            .successors
            .iter()
            .find(|e| e.kind == EdgeKind::Fallthrough)
            .and_then(|e| e.target)
            .unwrap_or_else(|| insns[3].pc.wrapping_add(4));
        if mismatch_pc == match_pc
            || !self.block_pcs.contains(&mismatch_pc)
            || !self.block_pcs.contains(&match_pc)
        {
            return None;
        }
        if self.block_live_in.get(&mismatch_pc).copied().unwrap_or(0xF) != 0
            || self.block_live_in.get(&match_pc).copied().unwrap_or(0xF) != 0
        {
            return None;
        }
        // Soundness: `w16`/`w17` remain uninitialized along the fast mismatch exit, so ensure
        // no block reachable from `mismatch_pc` executes a streaming post-inc load.
        let mut vis = fx_set();
        let mut stk = vec![mismatch_pc];
        while let Some(xpc) = stk.pop() {
            if !vis.insert(xpc) {
                continue;
            }
            let &xi = self.block_order.get(&xpc)?;
            for xi_ins in &self.func.blocks[xi].insns {
                if let Some((sr, _, _)) = crate::planner::match_stream_postinc_load(xi_ins.raw) {
                    if sr == r_p0 || sr == r_p1 {
                        return None;
                    }
                }
            }
            for e in &self.func.blocks[xi].successors {
                if let Some(t) = e.target {
                    if self.block_pcs.contains(&t) {
                        stk.push(t);
                    }
                }
            }
        }
        let inline_mm: Option<(IrInsn, IrInsn)> = if !self.flags_dirty_in_block
            && !self.hw_ft_in_blocks.contains(&mismatch_pc)
        {
            self.block_order.get(&mismatch_pc).and_then(|&mi| {
                let mb = &self.func.blocks[mi];
                if mb.insns.len() == 2
                    && mb.successors.len() == 1
                    && mb.successors[0].kind == EdgeKind::Return
                {
                    let m0 = mb.insns[0];
                    let m1 = mb.insns[1];
                    let mov_ok = (m0.raw & 0xFFFF_0000) == 0xE3A0_0000
                        && ((m0.raw >> 12) & 0xF) < 13;
                    let ret_ok = matches!(m1.raw, 0xE12F_FF1E | 0xE1A0_F00E);
                    if mov_ok && ret_ok { Some((m0, m1)) } else { None }
                } else {
                    None
                }
            })
        } else {
            None
        };
        let inline_b1: Option<(u32, u32, u32)> = if !self.hw_ft_in_blocks.contains(&match_pc) {
            self.block_order.get(&match_pc).and_then(|&bi1| {
                let b1 = &self.func.blocks[bi1];
                if b1.insns.len() != 2 {
                    return None;
                }
                let j0 = b1.insns[0].raw;
                let j1 = b1.insns[1].raw;
                if (j0 & 0xFFF0_FFFF) != 0xE350_0000 || (j1 & 0xFF00_0000) != 0x0A00_0000 {
                    return None;
                }
                let rn0 = ((j0 >> 16) & 0xF) as u8;
                let v_reg = if rn0 == r_v0 {
                    dst0_u8 as u32
                } else if rn0 == r_v1 {
                    dst1_u8 as u32
                } else {
                    return None;
                };
                let zero_pc = branch_target(b1.insns[1].pc, j1);
                let b2_pc = b1
                    .successors
                    .iter()
                    .find(|e| e.kind == EdgeKind::Fallthrough)
                    .and_then(|e| e.target)?;
                if zero_pc != b2_pc
                    && self.block_pcs.contains(&zero_pc)
                    && self.block_pcs.contains(&b2_pc)
                    && self.swar_read_loops.contains_key(&b2_pc)
                    && !self.hw_ft_in_blocks.contains(&zero_pc)
                    && !self.hw_ft_in_blocks.contains(&b2_pc)
                    && self.block_live_in.get(&zero_pc).copied().unwrap_or(0xF) == 0
                    && self.block_live_in.get(&b2_pc).copied().unwrap_or(0xF) == 0
                {
                    Some((v_reg, zero_pc, b2_pc))
                } else {
                    None
                }
            })
        } else {
            None
        };
        // DA-7b: When `inline_mm` unconditionally overwrites `r_p0`/`r_p1` (or it is dead on
        // normal return), defer `add h, h, #1` past the ~85% mismatch branch and eliminate the
        // compensating `sub w9/w10, h, #1` during stream seeding on the ~15% match path.
        let mm_rd = inline_mm.map(|(m0, _)| ((m0.raw >> 12) & 0xF) as u8);
        let defer_inc0 = mm_rd.is_some_and(|rd| {
            r_p0 == rd || (self.return_live_gprs & (1u16 << r_p0)) == 0
        });
        let defer_inc1 = mm_rd.is_some_and(|rd| {
            r_p1 == rd || (self.return_live_gprs & (1u16 << r_p1)) == 0
        });
        let zero_rd = inline_b1.and_then(|(_, zpc, _)| {
            if self.blim_checked_blocks.contains(&zpc) {
                return None;
            }
            self.block_order.get(&zpc).and_then(|&zi| {
                let zb = &self.func.blocks[zi];
                if zb.insns.len() == 2
                    && zb.successors.len() == 1
                    && zb.successors[0].kind == EdgeKind::Return
                {
                    let z0 = zb.insns[0];
                    let z1 = zb.insns[1];
                    let mov_ok = (z0.raw & 0xFFFF_0000) == 0xE3A0_0000
                        && ((z0.raw >> 12) & 0xF) < 13;
                    let ret_ok = matches!(z1.raw, 0xE12F_FF1E | 0xE1A0_F00E);
                    if mov_ok && ret_ok {
                        Some(((z0.raw >> 12) & 0xF) as u8)
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
        });
        let zero_overwrites_p0 = defer_inc0
            && zero_rd.is_some_and(|rd| {
                r_p0 == rd || (self.return_live_gprs & (1u16 << r_p0)) == 0
            });
        let zero_overwrites_p1 = defer_inc1
            && zero_rd.is_some_and(|rd| {
                r_p1 == rd || (self.return_live_gprs & (1u16 << r_p1)) == 0
            });
        Some(StreamByte0Plan {
            rt: rt_u8 as u32,
            h0: h0_u8 as u32,
            h1: h1_u8 as u32,
            dst0: dst0_u8 as u32,
            dst1: dst1_u8 as u32,
            s0,
            s1,
            slot0,
            slot1,
            cmp_lhs,
            cmp_rhs,
            mismatch_pc,
            match_pc,
            inline_mm,
            inline_b1,
            defer_inc0,
            defer_inc1,
            zero_overwrites_p0,
            zero_overwrites_p1,
        })
    }

    /// BY3 + CF3a + CI2: Fast entry byte-0 compare for dual-stream string comparisons
    /// (`ldrsb/ldrb [p0], #1; ldrsb/ldrb [p1], #1; cmp v0, v1; bne mismatch`) that defers stream
    /// `(ptr, off)` seeding until byte 0 actually matches (~15% of calls), issues both flat-table
    /// page lookups in parallel on the ~85% mismatch path, and (when `cold_low_w4` is set) fuses
    /// both block-budget checks into a single entry `subs w4, w4, #2; b.lo`.
    fn emit_stream_byte0_cmp_entry(
        &mut self,
        block: &IrBlock,
        plan: StreamByte0Plan,
        blim_lbl: LabelId,
        cold_low_w4: Option<LabelId>,
    ) {
        let insns = &block.insns;
        let _ = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Rd8);
        let StreamByte0Plan {
            rt,
            h0,
            h1,
            dst0,
            dst1,
            s0,
            s1,
            slot0,
            slot1,
            cmp_lhs,
            cmp_rhs,
            mismatch_pc,
            match_pc,
            inline_mm,
            inline_b1,
            defer_inc0,
            defer_inc1,
            zero_overwrites_p0,
            zero_overwrites_p1,
        } = plan;
        let defer_inc0 = defer_inc0 && cold_low_w4.is_some();
        let defer_inc1 = defer_inc1 && cold_low_w4.is_some();
        let (ptr0, off0) = if slot0 == 0 { (15u32, 16u32) } else { (5u32, 17u32) };
        let (ptr1, off1) = if slot1 == 0 { (15u32, 16u32) } else { (5u32, 17u32) };
        let slow0 = self.new_label();
        let slow1 = self.new_label();
        let fault_epi = self.fault_epilogue_label();
        let mismatch_lbl = self.branch_target_label(mismatch_pc);
        let match_lbl = self.branch_target_label(match_pc);

        self.stream_seeded = [true, true];
        self.clear_recent();
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;
        self.nzcv_in_hw_only = false;

        // Hot path: issue both page-table loads in parallel, deferring stream seeding past compare.
        self.hot().lsr_w_imm(9, h0, 12);
        self.hot().lsr_w_imm(10, h1, 12);
        self.hot().ldr_x_reg_lsl3(11, rt, 9);
        self.hot().ldr_x_reg_lsl3(12, rt, 10);
        if self.is_abi_v4() {
            self.hot().and_x_imm(9, 11, 1);
            self.emit_cold_cbnz(1, 9, slow0);
        } else {
            self.emit_cold_cbz(1, 11, slow0);
        }
        if s0 {
            self.hot().ldrsb_w_uxtw(dst0, 11, h0);
        } else {
            self.hot().ldrb_uxtw(dst0, 11, h0);
        }
        if !defer_inc0 {
            self.hot().add_w_imm(h0, h0, 1);
        }
        if self.is_abi_v4() {
            self.hot().and_x_imm(10, 12, 1);
            self.emit_cold_cbnz(1, 10, slow1);
        } else {
            self.emit_cold_cbz(1, 12, slow1);
        }
        if s1 {
            self.hot().ldrsb_w_uxtw(dst1, 12, h1);
        } else {
            self.hot().ldrb_uxtw(dst1, 12, h1);
        }
        if !defer_inc1 {
            self.hot().add_w_imm(h1, h1, 1);
        }
        self.hot().cmp_w(cmp_lhs, cmp_rhs);
        if let Some((mm_mov, mm_ret)) = inline_mm {
            let match_seed_lbl = self.new_label();
            self.hot().b_cond_lbl(CC_EQ, match_seed_lbl);
            // ~85% fast byte-0 mismatch: zero taken branches from entry to `ret`!
            if cold_low_w4.is_none() {
                self.hot().cbz_lbl(0, 4, mismatch_lbl);
                self.hot().sub_w_imm(4, 4, 1);
            }
            self.emit_non_control(mm_mov.raw, mm_mov.pc);
            self.emit_return_lr_fast(mm_ret.pc);
            self.hot().bind(match_seed_lbl);
            self.clear_recent();
        } else {
            self.hot().b_cond_lbl(CC_NE, mismatch_lbl);
        }

        // Byte 0 matched: optionally check `B1` (`v == 0`) BEFORE seeding streams.
        let mut h0_still_pre = defer_inc0;
        let mut h1_still_pre = defer_inc1;
        let post_seed_pc = if let Some((v_reg, zero_pc, b2_pc)) = inline_b1 {
            let zero_lbl = self.branch_target_label(zero_pc);
            let b1_can_exit_to_match =
                cold_low_w4.is_none() && self.blim_checked_blocks.contains(&match_pc);
            if h0_still_pre && (b1_can_exit_to_match || !zero_overwrites_p0) {
                self.hot().add_w_imm(h0, h0, 1);
                h0_still_pre = false;
            }
            if h1_still_pre && (b1_can_exit_to_match || !zero_overwrites_p1) {
                self.hot().add_w_imm(h1, h1, 1);
                h1_still_pre = false;
            }
            if b1_can_exit_to_match {
                self.hot().cbz_lbl(0, 4, match_lbl);
                self.hot().sub_w_imm(4, 4, 1);
            }
            self.hot().cbz_lbl(0, v_reg, zero_lbl);
            b2_pc
        } else {
            match_pc
        };

        // Seed `(ptr0, off0)` and `(ptr1, off1)` from the already-loaded `x11`/`x12`.
        // CA4 + DA-7b: When `h` is still pre-incremented, mask `h & 0xFFF` directly before
        // incrementing once, eliminating `sub w9/w10, h, #1`. On wrap (`h == 0`, pre `0xFFFFFFFF`),
        // `off == 0` forces cold reseed before any dereference of `ptr`.
        if h0_still_pre {
            self.hot().and_w_imm(off0, h0, 0xFFF);
            self.hot().add_w_imm(h0, h0, 1);
        } else {
            self.hot().sub_w_imm(9, h0, 1);
            self.hot().and_w_imm(off0, 9, 0xFFF);
        }
        self.hot().add_x_uxtw(ptr0, 11, h0, 0);
        self.hot().sub_w_imm(off0, off0, 4095);
        if h1_still_pre {
            self.hot().and_w_imm(off1, h1, 0xFFF);
            self.hot().add_w_imm(h1, h1, 1);
        } else {
            self.hot().sub_w_imm(10, h1, 1);
            self.hot().and_w_imm(off1, 10, 0xFFF);
        }
        self.hot().add_x_uxtw(ptr1, 12, h1, 0);
        self.hot().sub_w_imm(off1, off1, 4095);
        self.emit_goto_or_branch(post_seed_pc);

        // Cold slow path: exact fault ordering; `Rd8` poisons `w16 = w17 = 0x2000` so the
        // match target cleanly reseeds streams without touching `x11`/`x12`.
        if let Some(low_w4_lbl) = cold_low_w4 {
            let slow0_body = self.new_label();
            let slow1_body = self.new_label();
            self.scratch.cold.bind(low_w4_lbl);
            self.scratch.cold.add_w_imm(4, 4, 2);
            self.scratch.cold.cbz_lbl(0, 4, blim_lbl);
            self.scratch.cold.sub_w_imm(4, 4, 1);
            self.scratch.cold.b_lbl(slow0_body);

            self.scratch.cold.bind(slow0);
            self.scratch.cold.add_w_imm(4, 4, 1);
            self.scratch.cold.bind(slow0_body);
            self.scratch.cold.mov_w(1, h0);
            self.append_shard_mem_call(ShardHelper::Rd8, insns[0].pc, true);
            self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
            if s0 {
                self.scratch.cold.sxtb_w(dst0, 0);
            } else {
                self.scratch.cold.mov_w(dst0, 0);
            }
            self.scratch.cold.add_w_imm(h0, h0, 1);
            self.scratch.cold.b_lbl(slow1_body);

            self.scratch.cold.bind(slow1);
            self.scratch.cold.add_w_imm(4, 4, 1);
            if defer_inc0 {
                self.scratch.cold.add_w_imm(h0, h0, 1);
            }
            self.scratch.cold.bind(slow1_body);
        } else {
            let slow1_body = self.new_label();
            self.scratch.cold.bind(slow0);
            self.scratch.cold.mov_w(1, h0);
            self.append_shard_mem_call(ShardHelper::Rd8, insns[0].pc, true);
            self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
            if s0 {
                self.scratch.cold.sxtb_w(dst0, 0);
            } else {
                self.scratch.cold.mov_w(dst0, 0);
            }
            self.scratch.cold.add_w_imm(h0, h0, 1);
            if defer_inc0 {
                self.scratch.cold.b_lbl(slow1_body);
            }

            self.scratch.cold.bind(slow1);
            if defer_inc0 {
                self.scratch.cold.add_w_imm(h0, h0, 1);
                self.scratch.cold.bind(slow1_body);
            }
        }
        self.scratch.cold.mov_w(1, h1);
        self.append_shard_mem_call(ShardHelper::Rd8, insns[1].pc, true);
        self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
        if s1 {
            self.scratch.cold.sxtb_w(dst1, 0);
        } else {
            self.scratch.cold.mov_w(dst1, 0);
        }
        self.scratch.cold.add_w_imm(h1, h1, 1);
        self.scratch.cold.cmp_w(cmp_lhs, cmp_rhs);
        self.scratch.cold.b_cond_lbl(CC_NE, mismatch_lbl);
        self.scratch.cold.b_lbl(match_lbl);
    }

    /// BO1: Emit exact `blocks_rem`-preserving and fault-exact 8-byte SWAR fast path at the entry
    /// of a `strcmp` (2-block) or `strlen` (1-block) streaming byte loop before its scalar fallback.
    fn emit_swar_read_fast_path(&mut self, swar: SwarReadLoop) {
        self.clear_recent();
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;
        self.nzcv_in_hw_only = false;
        let swar_loop = self.new_label();
        let swar_found = self.new_label();
        let swar_commit = self.new_label();
        let byte_loop = self.new_label();
        match swar {
            SwarReadLoop::Strcmp {
                p0_slot,
                r_v1,
                r_v2,
                signed,
                b1_pc,
                zero_pc,
                mismatch_pc,
                cmp_swap,
                exits_need_stream_ptrs,
            } => {
                let r_s0 = self.plan.stream_read_bases[0].unwrap();
                let r_s1 = self.plan.stream_read_bases[1].unwrap();
                let h_s0 = self.plan.reg_map[r_s0 as usize].unwrap() as u32;
                let h_s1 = self.plan.reg_map[r_s1 as usize].unwrap() as u32;
                let ptr_p0 = if p0_slot == 0 { 15u32 } else { 5u32 };

                // CF3c: 4-insn entry guard (`w16 <= -8 && w17 <= -8 && w4 >= 16`; handles `0x2000`
                // poison identically since `0x2000 + 8 > 0`) + immediate first 8-byte probe so short
                // identifier strings (<= 9 bytes) skip full loop-bound computation!
                self.hot().cmn_w_imm(16, 8);
                self.hot().ccmn_w_imm(17, 8, 0, CC_LE);
                self.hot().ccmp_w_imm(4, 16, 0, CC_LE);
                self.hot().b_cond_lbl(CC_LO, byte_loop);

                self.hot().orr_x_imm(13, XZR, 0x0101_0101_0101_0101u64);
                self.hot().orr_x_imm(14, XZR, 0x8080_8080_8080_8080u64);
                self.hot().ldr_x(9, 15, 0);
                self.hot().ldr_x(10, 5, 0);
                self.hot().eor_x(11, 9, 10);
                self.hot().sub_x(12, 9, 13);
                self.hot().bic_x(12, 12, 9);
                self.hot().and_x(12, 12, 14);
                self.hot().orr_x(11, 11, 12);
                self.hot().mov_x(1, XZR);
                self.hot().cbnz_lbl(1, 11, swar_found);

                // First 8 bytes matched with no NUL: compute full loop bound `x0` and continue at `x1 = 8`.
                self.hot().cmp_w(16, 17);
                self.hot().csel_w(9, 16, 17, CC_GT);
                self.hot().lsr_w_imm(11, 4, 1);
                self.hot().neg_w(9, 9);
                self.hot().cmp_w(9, 11);
                self.hot().csel_w(9, 9, 11, CC_LT);
                self.hot().and_w_imm(0, 9, !7u32);
                self.hot().movz_x(1, 8, 0);
                self.hot().cmp_x(1, 0);
                self.hot().b_cond_lbl(CC_HS, swar_commit);

                self.hot().bind(swar_loop);
                self.hot().ldr_x_reg(9, 15, 1);
                self.hot().ldr_x_reg(10, 5, 1);
                self.hot().eor_x(11, 9, 10);
                self.hot().sub_x(12, 9, 13);
                self.hot().bic_x(12, 12, 9);
                self.hot().and_x(12, 12, 14);
                self.hot().orr_x(11, 11, 12);
                self.hot().cbnz_lbl(1, 11, swar_found);
                self.hot().add_x_imm(1, 1, 8);
                self.hot().cmp_x(1, 0);
                self.hot().b_cond_lbl(CC_LO, swar_loop);
                self.hot().b_lbl(swar_commit);

                // BS2 + CF3c: Direct exit on mismatch or null byte — extracts the exact byte from
                // x9/x10 without re-loading from memory; when `v1 == v2`, the triggering byte is
                // provably NUL (`0`), jumping straight to `zero_pc` without bouncing through B1's `cbz`.
                self.hot().bind(swar_found);
                self.hot().rbit_x(11, 11);
                self.hot().clz_x(11, 11);
                self.hot().and_x_imm(12, 11, !7u64);
                self.hot().lsr_x_reg(9, 9, 12);
                self.hot().lsr_x_reg(10, 10, 12);
                self.hot().add_x_lsr(1, 1, 11, 3);
                self.hot().sub_w_sh(4, 4, 1, ShiftKind::Lsl, 1);
                self.hot().add_x_imm(1, 1, 1);
                self.hot().add_w(h_s0, h_s0, 1);
                self.hot().add_w(h_s1, h_s1, 1);
                if exits_need_stream_ptrs {
                    self.hot().add_x(15, 15, 1);
                    self.hot().add_x(5, 5, 1);
                    self.hot().add_w(16, 16, 1);
                    self.hot().add_w(17, 17, 1);
                }
                let (raw_v1, raw_v2) = if p0_slot == 0 { (9u32, 10u32) } else { (10u32, 9u32) };
                let dst_v1 = self.dst_reg(11, r_v1);
                let dst_v2 = self.dst_reg(12, r_v2);
                if signed {
                    self.hot().sxtb_w(dst_v1, raw_v1);
                    self.hot().sxtb_w(dst_v2, raw_v2);
                } else {
                    self.hot().and_w_imm(dst_v1, raw_v1, 0xFF);
                    self.hot().and_w_imm(dst_v2, raw_v2, 0xFF);
                }
                self.commit_dst(dst_v1, r_v1);
                self.commit_dst(dst_v2, r_v2);
                if cmp_swap {
                    self.hot().cmp_w(dst_v2, dst_v1);
                } else {
                    self.hot().cmp_w(dst_v1, dst_v2);
                }
                let b1_lbl = self.branch_target_label(b1_pc);
                let mm_lbl = self.branch_target_label(mismatch_pc);
                let mm_needs_flags = self.uses_flags
                    && self.block_live_in.get(&mismatch_pc).copied().unwrap_or(0xF) != 0;
                let direct_zero_ok = self.block_pcs.contains(&zero_pc)
                    && !self.hw_ft_in_blocks.contains(&zero_pc)
                    && (!self.uses_flags
                        || self.block_live_in.get(&zero_pc).copied().unwrap_or(0xF) == 0);
                if direct_zero_ok {
                    let zero_lbl = self.branch_target_label(zero_pc);
                    if mm_needs_flags {
                        let eq_lbl = self.new_label();
                        self.hot().b_cond_lbl(CC_EQ, eq_lbl);
                        self.hot().mrs_nzcv(24);
                        self.touched_w24 = true;
                        self.flags_dirty_in_block = true;
                        self.hot().b_lbl(mm_lbl);
                        self.hot().bind(eq_lbl);
                    } else {
                        self.hot().b_cond_lbl(CC_NE, mm_lbl);
                    }
                    self.hot().cbz_lbl(0, 4, b1_lbl);
                    self.hot().sub_w_imm(4, 4, 1);
                    self.hot().b_lbl(zero_lbl);
                } else {
                    self.hot().b_cond_lbl(CC_EQ, b1_lbl);
                    if mm_needs_flags {
                        self.hot().mrs_nzcv(24);
                        self.touched_w24 = true;
                        self.flags_dirty_in_block = true;
                    }
                    self.hot().b_lbl(mm_lbl);
                }

                self.hot().bind(swar_commit);
                self.hot().add_x(15, 15, 1);
                self.hot().add_x(5, 5, 1);
                self.hot().add_w(16, 16, 1);
                self.hot().add_w(17, 17, 1);
                self.hot().add_w(h_s0, h_s0, 1);
                self.hot().add_w(h_s1, h_s1, 1);
                self.hot().sub_w_sh(4, 4, 1, ShiftKind::Lsl, 1);
                let dst_v1_c = self.dst_reg(9, r_v1);
                if signed {
                    self.hot().ldursb_w(dst_v1_c, ptr_p0, -1);
                } else {
                    self.hot().ldur_b(dst_v1_c, ptr_p0, -1);
                }
                self.commit_dst(dst_v1_c, r_v1);
                if let Some(h_v2) = self.plan.reg_map[r_v2 as usize] {
                    self.hot().mov_w(h_v2 as u32, dst_v1_c);
                } else {
                    self.hot().str_w(dst_v1_c, 21, OFF_STATE_R + (r_v2 as u32) * 4);
                }
            }
            SwarReadLoop::Strlen {
                slot,
                r_v,
                signed,
                exit_pc,
                exits_need_stream_ptrs,
            } => {
                let (ptr_reg, off_reg) = if slot == 0 { (15u32, 16u32) } else { (5u32, 17u32) };
                let r_p = self.plan.stream_read_bases[slot].unwrap();
                let h_p = self.plan.reg_map[r_p as usize].unwrap() as u32;

                self.hot().neg_w(9, off_reg);
                self.hot().movz_w(11, 4096, 0);
                self.hot().cmp_w_imm(4, 4096);
                self.hot().csel_w(11, 4, 11, CC_LO);
                self.hot().cmp_w(9, 11);
                self.hot().csel_w(9, 9, 11, CC_LT);
                self.hot().cmp_w_imm(9, 8);
                self.hot().b_cond_lbl(CC_LT, byte_loop);

                self.hot().and_w_imm(0, 9, !7u32);
                self.hot().orr_x_imm(13, XZR, 0x0101_0101_0101_0101u64);
                self.hot().orr_x_imm(14, XZR, 0x8080_8080_8080_8080u64);
                self.hot().mov_x(1, XZR);

                self.hot().bind(swar_loop);
                self.hot().ldr_x_reg(9, ptr_reg, 1);
                self.hot().sub_x(11, 9, 13);
                self.hot().bic_x(11, 11, 9);
                self.hot().and_x(11, 11, 14);
                self.hot().cbnz_lbl(1, 11, swar_found);
                self.hot().add_x_imm(1, 1, 8);
                self.hot().cmp_x(1, 0);
                self.hot().b_cond_lbl(CC_LO, swar_loop);
                self.hot().b_lbl(swar_commit);

                // BS2: Direct exit on null byte found by SWAR.
                self.hot().bind(swar_found);
                self.hot().rbit_x(11, 11);
                self.hot().clz_x(11, 11);
                self.hot().add_x_lsr(1, 1, 11, 3);
                self.hot().sub_w(4, 4, 1);
                self.hot().add_x_imm(1, 1, 1);
                self.hot().add_w(h_p, h_p, 1);
                if exits_need_stream_ptrs {
                    self.hot().add_x(ptr_reg, ptr_reg, 1);
                    self.hot().add_w(off_reg, off_reg, 1);
                }
                if let Some(h_v) = self.plan.reg_map[r_v as usize] {
                    self.hot().mov_w(h_v as u32, WZR);
                } else {
                    self.hot().str_w(WZR, 21, OFF_STATE_R + (r_v as u32) * 4);
                }
                if self.uses_flags
                    && self.block_live_in.get(&exit_pc).copied().unwrap_or(0xF) != 0
                {
                    self.hot().cmp_w_imm(WZR, 0);
                    self.hot().mrs_nzcv(24);
                    self.touched_w24 = true;
                    self.flags_dirty_in_block = true;
                }
                let ex_lbl = self.branch_target_label(exit_pc);
                self.hot().b_lbl(ex_lbl);

                self.hot().bind(swar_commit);
                self.hot().add_x(ptr_reg, ptr_reg, 1);
                self.hot().add_w(off_reg, off_reg, 1);
                self.hot().add_w(h_p, h_p, 1);
                self.hot().sub_w(4, 4, 1);
                let dst_v = self.dst_reg(9, r_v);
                if signed {
                    self.hot().ldursb_w(dst_v, ptr_reg, -1);
                } else {
                    self.hot().ldur_b(dst_v, ptr_reg, -1);
                }
                self.commit_dst(dst_v, r_v);
            }
        }
        self.hot().bind(byte_loop);
        self.clear_recent();
    }

    /// CK-2: Match a fusible `CMP r_x, #0; BGE/BLT` signed `(a * x) / 2^k` or `x / 2^k` CFG diamond.
    /// Returns `(r_x, neg_pc, pos_pc, join_pc, shared_insn, r_d, opt_rm, shift_k, mul_pc)`.
    fn match_sign_mul_asr_diamond(
        &self,
        block: &IrBlock,
        cmp_insn: IrInsn,
        br_insn: IrInsn,
    ) -> Option<(u8, u32, u32, u32, Option<IrInsn>, u8, Option<u8>, u32, u32)> {
        if (cmp_insn.raw & 0xFFF0_FFFF) != 0xE350_0000 {
            return None;
        }
        let r_x = ((cmp_insn.raw >> 16) & 0xF) as u8;
        if r_x >= 15 {
            return None;
        }
        let br_hi = br_insn.raw >> 24;
        if br_hi != 0xAA && br_hi != 0xBA {
            return None;
        }
        let alt_pc = branch_target(br_insn.pc, br_insn.raw);
        let ft_pc = br_insn.pc.wrapping_add(4);
        let (neg_pc, pos_pc) = if br_hi == 0xAA {
            (ft_pc, alt_pc)
        } else {
            (alt_pc, ft_pc)
        };
        if neg_pc == pos_pc
            || neg_pc == block.pc
            || pos_pc == block.pc
            || self.hw_ft_in_blocks.contains(&neg_pc)
            || self.hw_ft_in_blocks.contains(&pos_pc)
        {
            return None;
        }
        let (Some(&neg_bi), Some(&pos_bi)) =
            (self.block_order.get(&neg_pc), self.block_order.get(&pos_pc))
        else {
            return None;
        };
        let neg_blk = &self.func.blocks[neg_bi];
        let pos_blk = &self.func.blocks[pos_bi];
        let single_exit = |blk: &IrBlock| -> Option<u32> {
            if blk.successors.len() != 1 {
                return None;
            }
            let e = &blk.successors[0];
            if matches!(e.kind, EdgeKind::Branch | EdgeKind::Fallthrough) {
                e.target
            } else {
                None
            }
        };
        let (Some(j_neg), Some(j_pos)) = (single_exit(neg_blk), single_exit(pos_blk)) else {
            return None;
        };
        if j_neg != j_pos
            || !self.block_pcs.contains(&j_neg)
            || self.hw_ft_in_blocks.contains(&j_neg)
            || self.block_live_in.get(&j_neg).copied().unwrap_or(0xF) != 0
        {
            return None;
        }
        let join_pc = j_neg;

        fn strip_uncond_b(insns: &[IrInsn]) -> &[IrInsn] {
            if insns
                .last()
                .map_or(false, |i| (i.raw >> 24) == 0xEA)
            {
                &insns[..insns.len() - 1]
            } else {
                insns
            }
        }
        let mut neg_s = strip_uncond_b(&neg_blk.insns);
        let mut pos_s = strip_uncond_b(&pos_blk.insns);
        let mut shared_insn: Option<IrInsn> = None;
        if let (Some(&ni0), Some(&pi0)) = (neg_s.first(), pos_s.first()) {
            if ni0.raw == pi0.raw && (ni0.raw >> 28) == 0xE {
                let eff = instruction_effects_raw(ni0.raw);
                let (igr, igw, _, _, imt) = crate::program_info::insn_gpr_vfp_rw(ni0.raw);
                if !imt
                    && eff.flag_writes == 0
                    && eff.flag_reads == 0
                    && (igr & (1 << 15)) == 0
                    && (igw & ((1 << 15) | (1 << 13) | (1 << r_x))) == 0
                {
                    shared_insn = Some(ni0);
                    neg_s = &neg_s[1..];
                    pos_s = &pos_s[1..];
                }
            }
        }

        // Match either `(a * x) / 2^k` (4 neg + 2 pos) or `x / 2^k` (3 neg + 1 pos).
        let (r_d, opt_rm, shift_k, mul_pc) = if neg_s.len() == 4 && pos_s.len() == 2 {
            let n0 = neg_s[0].raw;
            let n1 = neg_s[1].raw;
            let n2 = neg_s[2].raw;
            let n3 = neg_s[3].raw;
            let p0 = pos_s[0].raw;
            let p1 = pos_s[1].raw;
            if (n0 & 0xFFFF_0FFF) != (0xE260_0000 | ((r_x as u32) << 16)) {
                return None;
            }
            let rd = ((n0 >> 12) & 0xF) as u8;
            if rd >= 15 || rd == 13 {
                return None;
            }
            if (n1 & 0xFFFF_F0F0) != (0xE000_0090 | ((rd as u32) << 16)) {
                return None;
            }
            let n1_rs = ((n1 >> 8) & 0xF) as u8;
            let n1_rm = (n1 & 0xF) as u8;
            let r_m = if n1_rs == rd {
                n1_rm
            } else if n1_rm == rd {
                n1_rs
            } else {
                return None;
            };
            if r_m >= 15 || r_m == rd || r_m == r_x {
                return None;
            }
            let k = (n2 >> 7) & 31;
            if k == 0
                || n2 != (0xE1A0_0040 | ((rd as u32) << 12) | (k << 7) | (rd as u32))
                || n3 != (0xE260_0000 | ((rd as u32) << 16) | ((rd as u32) << 12))
                || p1 != n2
            {
                return None;
            }
            if (p0 & 0xFFFF_F0F0) != (0xE000_0090 | ((rd as u32) << 16)) {
                return None;
            }
            let p0_rs = ((p0 >> 8) & 0xF) as u8;
            let p0_rm = (p0 & 0xF) as u8;
            if !((p0_rs == r_m && p0_rm == r_x) || (p0_rs == r_x && p0_rm == r_m)) {
                return None;
            }
            (rd, Some(r_m), k, neg_s[1].pc)
        } else if neg_s.len() == 3 && pos_s.len() == 1 {
            let n0 = neg_s[0].raw;
            let n1 = neg_s[1].raw;
            let n2 = neg_s[2].raw;
            let p0 = pos_s[0].raw;
            if (n0 & 0xFFFF_0FFF) != (0xE260_0000 | ((r_x as u32) << 16)) {
                return None;
            }
            let rd = ((n0 >> 12) & 0xF) as u8;
            if rd >= 15 || rd == 13 {
                return None;
            }
            let k = (n1 >> 7) & 31;
            if k == 0
                || n1 != (0xE1A0_0040 | ((rd as u32) << 12) | (k << 7) | (rd as u32))
                || n2 != (0xE260_0000 | ((rd as u32) << 16) | ((rd as u32) << 12))
                || p0 != (0xE1A0_0040 | ((rd as u32) << 12) | (k << 7) | (r_x as u32))
            {
                return None;
            }
            (rd, None, k, neg_s[1].pc)
        } else {
            return None;
        };

        Some((r_x, neg_pc, pos_pc, join_pc, shared_insn, r_d, opt_rm, shift_k, mul_pc))
    }

    /// CF2 + CK-2: Branchless if-conversion of signed `(a * x) / 2^k` and `x / 2^k` CFG diamonds:
    /// `CMP r_x, #0; BGE/BLT` splitting into two single-exit blocks converging at `join_pc`
    /// (`[shared insn]; RSB r_d, r_x, #0; [MUL r_d, r_m, r_d;] ASR r_d, r_d, #k; RSB r_d, r_d, #0`
    /// vs `[shared insn]; [MUL r_d, r_m, r_x;] ASR r_d, r_d, #k`), eliminating 50%-entropy sign
    /// branch mispredicts (e.g. `#2 0x001F9A24` DSP reverb inner loop) while preserving exact
    /// `blocks_rem` (`w4`) parity. When `neg_pc`/`pos_pc` are deferred out-of-line and `join_pc`
    /// immediately follows as sole-diamond fallthrough, fuse `arm + join` budget (`subs w4, w4, #2`)
    /// and fall straight through into `body_lbl(join_pc)` with 0 unconditional jump and 0 dead inline arms!
    fn try_emit_sign_mul_asr_diamond(
        &mut self,
        block: &IrBlock,
        cmp_insn: IrInsn,
        br_insn: IrInsn,
    ) -> bool {
        let Some((r_x, neg_pc, pos_pc, join_pc, shared_insn, r_d, opt_rm, shift_k, mul_pc)) =
            self.match_sign_mul_asr_diamond(block, cmp_insn, br_insn)
        else {
            return false;
        };

        let arm_checked = self.blim_checked_blocks.contains(&neg_pc)
            || self.blim_checked_blocks.contains(&pos_pc);
        let raw_fuse_join = self.sign_diamond_fused_joins.contains(&join_pc)
            && self.next_block_pc == Some(join_pc);
        let join_checked = self.blim_checked_blocks.contains(&join_pc);
        let fuse_join = raw_fuse_join && (arm_checked || !join_checked);

        // Emit `blocks_rem` (`w4`) decrement only when the fused arm (or fused join) is checked.
        if arm_checked {
            let cold_arm_blim = self.new_label();
            let neg_lbl = self.blk_label(neg_pc);
            let pos_lbl = self.blk_label(pos_pc);
            if fuse_join && join_checked {
                self.hot().subs_w_imm(4, 4, 2);
                self.emit_cold_b(CC_LO, cold_arm_blim);
            } else {
                self.emit_cold_cbz(0, 4, cold_arm_blim);
                self.hot().sub_w_imm(4, 4, 1);
            }

            self.scratch.cold.bind(cold_arm_blim);
            if fuse_join && join_checked {
                self.scratch.cold.add_w_imm(4, 4, 2);
            }
            let cold_rx = if let Some(h) = self.plan.reg_map[r_x as usize] {
                h as u32
            } else {
                self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (r_x as u32) * 4);
                9
            };
            self.scratch.cold.tst_w_imm(cold_rx, 0x8000_0000);
            self.emit_cold_b_to_cold(CC_NE, neg_lbl);
            self.scratch.cold.b_lbl(pos_lbl);
        }

        if let Some(sh) = shared_insn {
            self.emit_non_control(sh.raw, sh.pc);
        }

        let x_reg = self.reg_or_load(9, r_x, cmp_insn.pc);
        let dst_reg = self.dst_reg(11, r_d);
        if let Some(r_m) = opt_rm {
            let m_reg = self.reg_or_load(12, r_m, mul_pc);
            self.hot().cmp_w_imm(x_reg, 0);
            self.hot().csneg_w(10, x_reg, x_reg, CC_PL);
            self.hot().mul_w(dst_reg, m_reg, 10);
            self.hot().asr_w_imm(dst_reg, dst_reg, shift_k);
            self.hot().csneg_w(dst_reg, dst_reg, dst_reg, CC_PL);
        } else {
            self.hot().cmp_w_imm(x_reg, 0);
            self.hot().csneg_w(10, x_reg, x_reg, CC_PL);
            self.hot().asr_w_imm(dst_reg, 10, shift_k);
            self.hot().csneg_w(dst_reg, dst_reg, dst_reg, CC_PL);
        }
        self.commit_dst(dst_reg, r_d);
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;
        self.nzcv_in_hw_only = false;
        self.hw_cond_test = None;
        if fuse_join {
            self.pending_sign_diamond_fallthrough_join = Some(join_pc);
        } else {
            self.emit_goto_or_branch(join_pc);
        }
        true
    }

    /// BZ1a: Short-circuit predicated compare/flag-setter + matching/inverse conditional branch
    /// fusion (`[<0..31 predicated non-flag ops cond=pcond>]; <predicated flag-setter cond=pcond>;
    /// B<pcond/!pcond> target`), covering:
    ///   1. Single-op `CMP`/`CMN` with dead outgoing flags -> 2-insn `ccmp`/`ccmn` + `b.<tcond>`
    ///      (e.g. `0x0028AA60` `strcmp`: `ands; cmpeq; bne` -> `ands; ccmp #0, eq; b.ne`).
    ///   2. Predicated self-loop (`target == bpc && tcond == pcond && start == 0`) -> skips entry
    ///      flag re-test and `mrs x24, NZCV` on every back-edge iteration (`#5 0x00292354` memcpy!).
    ///   3. General short-circuit branch-out (`b.<!pcond> early_exit`), then unconditional body
    ///      at `in_cond_depth == 0` + direct HW-flag terminal (`TSTEQ; BNE`, `LDRGT; CMPGT; BLE`).
    fn try_emit_short_circuit_cmp_branch(
        &mut self,
        block: &IrBlock,
        insns: &[IrInsn],
        start: usize,
        n_body: usize,
        u5_stepped_to: &mut usize,
    ) -> bool {
        if self.ctx.cfg.block_entry_hooks || !self.small_function || self.in_cond_depth != 0 {
            return false;
        }
        let count = n_body.saturating_sub(start);
        if count == 0 || count > 32 {
            return false;
        }
        let term = insns[n_body];
        let tcond = (term.raw >> 28) & 0xF;
        if tcond >= 0xE || (term.raw & 0x0F00_0000) != 0x0A00_0000 {
            return false;
        }
        if !block.successors.iter().any(|e| e.kind == EdgeKind::Fallthrough) {
            return false;
        }
        let target = branch_target(term.pc, term.raw);
        let ft_pc_chk = term.pc.wrapping_add(4);
        if !self.block_pcs.contains(&target) || !self.block_pcs.contains(&ft_pc_chk) {
            return false;
        }
        let pcond = (insns[start].raw >> 28) & 0xF;
        // CD2: Check if `!pcond` uniquely determines `tcond` (and pick the exact `ccmp`/`ccmn`
        // failure `nzcv_fail` nibble + whether `!pcond` branches early to `target` or `ft_pc`).
        let prev_is_cmp_or_subs = {
            let mut ok = false;
            for k in (0..start).rev() {
                let rk = insns[k].raw;
                let ek = instruction_effects_raw(rk);
                if ek.flag_writes != 0 {
                    if (rk >> 28) == 0xE
                        && ((rk >> 26) & 3) == 0
                        && (rk & (1 << 20)) != 0
                        && ((rk & (1 << 25)) != 0 || (rk & 0x90) != 0x90)
                        && (rk & 0x0190_0000) != 0x0100_0000
                    {
                        let opk = (rk >> 21) & 0xF;
                        let is_rrx = (rk & (1 << 25)) == 0
                            && (rk & (1 << 4)) == 0
                            && ((rk >> 5) & 0x7F) == 0x03;
                        if !is_rrx && (opk == 0xA || (opk == 0x2 && ((rk >> 12) & 0xF) != 15)) {
                            ok = true;
                        }
                    }
                    break;
                }
                if (rk >> 28) != 0xE {
                    break;
                }
            }
            ok
        };
        let Some((nzcv_fail_for_ccmp, early_is_taken)) = (if pcond == tcond || pcond == invert_cond(tcond) {
            let nz = match pcond {
                0 | 2 | 4 | 6 | 8 | 11 | 13 => 0u32,
                1 | 12 => 4,
                3 | 9 => 2,
                5 | 10 => 8,
                7 => 1,
                _ => unreachable!(),
            };
            Some((nz, tcond != pcond))
        } else if prev_is_cmp_or_subs && pcond == 1 {
            // CE2a: After CMP/SUBS, `!NE == EQ` (`a == b`, `a - b == 0`) fixes `(N,Z,C,V) = (0,1,1,0) = 6`,
            // uniquely determining every `tcond` (`0..=13`), e.g. `CMP; ADDNE; CMPNE; BLT`!
            Some((6u32, matches!(tcond, 0 | 2 | 5 | 7 | 9 | 10 | 13)))
        } else if pcond == 1 && matches!(tcond, 8 | 9 | 12 | 13) {
            // CE2a: For any flag setter, `!NE == EQ` (`Z == 1`) forces HI/GT false and LS/LE true.
            Some((4u32, matches!(tcond, 9 | 13)))
        } else if pcond == 13 && matches!(tcond, 0 | 1) {
            // !LE == GT => Z == 0 (always)
            Some((0u32, tcond == 1))
        } else if pcond == 9 && matches!(tcond, 0 | 1 | 2 | 3 | 8 | 9) {
            // !LS == HI => C == 1, Z == 0 (always)
            Some((2u32, matches!(tcond, 1 | 2 | 8)))
        } else if prev_is_cmp_or_subs && pcond == 2 && matches!(tcond, 0 | 1 | 8 | 9) {
            // After CMP/SUBS: !HS == LO => a <u b => C == 0, Z == 0
            Some((0u32, matches!(tcond, 1 | 9)))
        } else if prev_is_cmp_or_subs && pcond == 10 && matches!(tcond, 0 | 1 | 12 | 13) {
            // After CMP/SUBS: !GE == LT => a <s b => N != V, Z == 0
            Some((8u32, matches!(tcond, 1 | 13)))
        } else {
            None
        }) else {
            return false;
        };

        let mut uncond_insns: Vec<(usize, IrInsn)> = Vec::with_capacity(count);
        for j in start..n_body {
            let r = insns[j].raw;
            if crate::emitter::alu::is_prefetch(r) || (r & 0x0FFF_FFFF) == 0x0320_F000 {
                continue;
            }
            // DA-5a: Allow predicated `VMRS<pcond> APSR_nzcv, FPSCR` (`0x0EF1_FA10`) into the
            // scan so `VCMP(E)<pcond> + VMRS<pcond>` fuses below (standalone VMRS is rejected).
            let is_vmrs_apsr = (r >> 28) == pcond && (r & 0x0FFF_FFFF) == 0x0EF1_FA10;
            if (!is_vmrs_apsr && !cond_run_op_ok(r, pcond)) || cond_run_reads_other_flags(r) {
                return false;
            }
            uncond_insns.push((
                j,
                IrInsn {
                    pc: insns[j].pc,
                    raw: (r & 0x0FFF_FFFF) | 0xE000_0000,
                },
            ));
        }
        let op_count = uncond_insns.len();
        if op_count == 0 {
            return false;
        }

        let ft_pc = term.pc.wrapping_add(4);
        let ft_dead = self.block_live_in.get(&ft_pc).copied().unwrap_or(0xF) == 0;
        let tgt_dead = self.block_live_in.get(&target).copied().unwrap_or(0xF) == 0;

        // Fast Path 1 + CE2a: Single predicated `CMP`/`CMN` (any `pcond` with `nzcv_fail_for_ccmp`,
        // now also supporting `imm > 31` via `movz/movk + reg ccmp`) OR a chain of 2+ `CMPNE`/`CMNNE`
        // (`tcond in EQ/NE/HI/LS/GT/LE`) or `CMPEQ`/`CMNEQ` (`tcond in EQ/NE`) with live HW flags
        // and dead outgoing flags -> AArch64 `ccmp`/`ccmn` chain + single `b.<tcond>` (zero `mrs`!).
        let chain_ok = op_count == 1
            || (pcond == 1 && matches!(tcond, 0 | 1 | 8 | 9 | 12 | 13))
            || (pcond == 0 && matches!(tcond, 0 | 1));
        if chain_ok
            && ft_dead
            && tgt_dead
            && (self.hw_nzcv_valid || (self.hw_nz_valid && matches!(pcond, 0 | 1 | 4 | 5)))
            && uncond_insns.iter().all(|&(orig_j, _)| {
                let r = insns[orig_j].raw;
                if ((r >> 26) & 3) != 0 || (r & (1 << 20)) == 0 || (r & 0x0190_0000) == 0x0100_0000 {
                    return false;
                }
                let op = (r >> 21) & 0xF;
                let rn = ((r >> 16) & 0xF) as u8;
                if !matches!(op, 0xA | 0xB) || rn >= 15 {
                    return false;
                }
                if (r & (1 << 25)) != 0 {
                    true
                } else {
                    ((r >> 4) & 0xFF) == 0 && (r & 0xF) < 15
                }
            })
        {
            let nzcv_fail = if op_count == 1 {
                nzcv_fail_for_ccmp
            } else if pcond == 1 {
                4u32
            } else {
                0u32
            };
            for &(orig_j, uins) in &uncond_insns {
                while *u5_stepped_to < orig_j {
                    self.known_u5_regs = step_known_u5(self.known_u5_regs, insns[*u5_stepped_to].raw);
                    *u5_stepped_to += 1;
                }
                let r = insns[orig_j].raw;
                let op = (r >> 21) & 0xF;
                let rn = ((r >> 16) & 0xF) as u8;
                if (r & (1 << 25)) != 0 {
                    let imm = (r & 0xFF).rotate_right(((r >> 8) & 0xF) * 2);
                    let src_rn = self.reg_or_load_ro_w12(9, rn, uins.pc);
                    if imm <= 31 {
                        if op == 0xA {
                            self.hot_overwrite_nzcv().ccmp_w_imm(src_rn, imm, nzcv_fail, pcond);
                        } else {
                            self.hot_overwrite_nzcv().ccmn_w_imm(src_rn, imm, nzcv_fail, pcond);
                        }
                    } else {
                        let imm_reg = if src_rn == 10 { 11 } else { 10 };
                        self.hot().load_u32(imm_reg, imm);
                        if op == 0xA {
                            self.hot_overwrite_nzcv().ccmp_w_reg(src_rn, imm_reg, nzcv_fail, pcond);
                        } else {
                            self.hot_overwrite_nzcv().ccmn_w_reg(src_rn, imm_reg, nzcv_fail, pcond);
                        }
                    }
                } else {
                    let rm = (r & 0xF) as u8;
                    let (src_rm, src_rn) = self.reg_or_load_ro2(10, rm, 9, rn, true, uins.pc);
                    if op == 0xA {
                        self.hot_overwrite_nzcv().ccmp_w_reg(src_rn, src_rm, nzcv_fail, pcond);
                    } else {
                        self.hot_overwrite_nzcv().ccmn_w_reg(src_rn, src_rm, nzcv_fail, pcond);
                    }
                }
            }
            let tgt_lbl = self.branch_target_label(target);
            self.scratch.body.b_cond_lbl(tcond, tgt_lbl);
            self.nzcv_in_hw_only = false;
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            self.hw_cond_test = None;
            self.clear_recent();
            self.emit_goto_or_branch(ft_pc);
            return true;
        }

        // DA-4a: Scan all predicated flag-writers (including fused `VCMP(E)<pcond> + VMRS<pcond>`
        // pairs) and optional trailing non-flag-writing `<pcond>` ops.
        let can_fuse_vcmp = self.ctx.cfg.vfp_mode != 0 && self.uses_flags;
        let mut fw_indices: Vec<(usize, bool, bool, bool)> = Vec::new();
        {
            let mut scan_i = 0usize;
            while scan_i < op_count {
                let (orig_j, uins) = uncond_insns[scan_i];
                let orig_raw = insns[orig_j].raw;
                if can_fuse_vcmp && scan_i + 1 < op_count {
                    if let Some(is_f64) = is_fusable_vcmp_uncond(uins.raw) {
                        if uncond_insns[scan_i + 1].1.raw == 0xEEF1_FA10 {
                            fw_indices.push((scan_i, true, true, is_f64));
                            scan_i += 2;
                            continue;
                        }
                    }
                }
                if cond_run_writes_flags(orig_raw) {
                    if (orig_raw & 0x0FFF_FFFF) == 0x0EF1_FA10 {
                        return false;
                    }
                    let eff = instruction_effects_raw(uins.raw);
                    let w_all = (eff.flag_writes & 0xF) == 0xF;
                    let w_nz = (eff.flag_writes
                        & (crate::liveness::FLAG_N | crate::liveness::FLAG_Z))
                        == (crate::liveness::FLAG_N | crate::liveness::FLAG_Z);
                    if !w_all && !w_nz {
                        return false;
                    }
                    fw_indices.push((scan_i, w_all, false, false));
                }
                scan_i += 1;
            }
        }
        if fw_indices.is_empty() {
            return false;
        }
        let (last_fw_ui, last_writes_all_nzcv, last_is_vcmp, _) = *fw_indices.last().unwrap();
        let last_fw_end = last_fw_ui + if last_is_vcmp { 2 } else { 1 };
        let has_trailing_ops = last_fw_end < op_count;
        let has_mid_fw = fw_indices.len() > 1;
        if has_trailing_ops && !(pcond == tcond || pcond == invert_cond(tcond)) {
            return false;
        }
        for &(fui, w_all, is_vcmp, _) in &fw_indices {
            let is_short_circuited = fui < last_fw_ui || has_trailing_ops;
            if is_short_circuited {
                if !w_all && !matches!(pcond, 0 | 1 | 4 | 5) {
                    return false;
                }
                let implies_early = pcond == tcond
                    || pcond == invert_cond(tcond)
                    || (pcond == 1 && matches!(tcond, 8 | 9 | 12 | 13))
                    || (pcond == 13 && matches!(tcond, 0 | 1))
                    || (pcond == 9 && matches!(tcond, 0 | 1 | 2 | 3 | 8 | 9))
                    || (!is_vcmp
                        && is_cmp_or_subs_raw(uncond_insns[fui].1.raw)
                        && (pcond == 1
                            || (pcond == 2 && matches!(tcond, 0 | 1 | 8 | 9))
                            || (pcond == 10 && matches!(tcond, 0 | 1 | 12 | 13))));
                if !implies_early {
                    return false;
                }
            } else if !w_all && !matches!(tcond, 0 | 1 | 4 | 5) {
                return false;
            }
        }

        // Fast Path 2 & General Path: Short-circuit `!pcond` directly to `early_pc`, then emit
        // `uncond_insns` at `in_cond_depth == 0` and terminate with fresh HW flags!
        let vfp_mode = self.ctx.cfg.vfp_mode;
        let mut all_preserve_caches = true;
        let mut all_preserve_w8 = true;
        let mut all_gw = 0u16;
        for &(j, _) in &uncond_insns {
            let r = insns[j].raw;
            if !cond_body_preserves_caches(r) {
                all_preserve_caches = false;
            } else {
                all_gw |= crate::program_info::insn_gpr_vfp_rw(r).1;
            }
            if !cond_body_preserves_w8(r, vfp_mode) {
                all_preserve_w8 = false;
            }
        }

        let early_pc = if early_is_taken { target } else { ft_pc };
        let final_pc = if early_is_taken { ft_pc } else { target };
        let early_dead = self.block_live_in.get(&early_pc).copied().unwrap_or(0xF) == 0;
        let final_dead = self.block_live_in.get(&final_pc).copied().unwrap_or(0xF) == 0;
        let early_lbl = self.branch_target_label(early_pc);
        let live_out_cv = (self.block_live_in.get(&target).copied().unwrap_or(0xF)
            | self.block_live_in.get(&ft_pc).copied().unwrap_or(0xF))
            & (crate::liveness::FLAG_C | crate::liveness::FLAG_V);
        let body_needs_old_cv =
            fw_indices.iter().any(|&(_, wa, _, _)| !wa) && live_out_cv != 0;

        let is_self_loop = !has_mid_fw
            && !has_trailing_ops
            && !last_is_vcmp
            && start == 0
            && target == block.pc
            && tcond == pcond
            && last_writes_all_nzcv
            && self.rcache.is_none()
            && self.wcache.is_none()
            && !self.hw_ft_in_blocks.contains(&block.pc)
            && !self.direct_hw_blim_blocks.contains(&block.pc)
            && self.dirty_in.get(&block.pc).copied().unwrap_or(true);

        if self.nzcv_in_hw_only {
            if !early_dead || body_needs_old_cv {
                self.emit_materialize_nzcv();
            }
            self.scratch.body.b_cond_lbl(invert_cond(pcond), early_lbl);
            self.nzcv_in_hw_only = false;
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            self.hw_cond_test = None;
        } else {
            let br_cond = invert_cond(pcond);
            if self.hw_nzcv_valid {
                self.hot().b_cond_lbl(br_cond, early_lbl);
            } else if self.hw_nz_valid && matches!(br_cond, 0 | 1 | 4 | 5) {
                self.hot().b_cond_lbl(br_cond, early_lbl);
            } else if let Some((cached_pair, even_cc, odd_cc)) = self.hw_cond_test {
                if cached_pair == (br_cond >> 1) {
                    let cc = if (br_cond & 1) == 0 { even_cc } else { odd_cc };
                    self.hot().b_cond_lbl(cc, early_lbl);
                } else {
                    self.emit_branch_w24_cond(br_cond, early_lbl, false, false);
                }
            } else {
                self.emit_branch_w24_cond(br_cond, early_lbl, false, false);
            }
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            self.hw_cond_test = None;
        }
        self.clear_recent();

        let pre_rc = self.rcache;
        let pre_wc = self.wcache;
        let pre_wc_stamped = self.wcache_gen_stamped;
        let pre_w8 = self.w8_has_fpscr_bad;
        let pre_x3 = self.x3_gen_valid;

        let loop_taken_lbl = if is_self_loop {
            let lbl = self.new_label();
            self.hot().bind(lbl);
            self.clear_mem_caches();
            Some(lbl)
        } else {
            None
        };

        // Allow unconditionalized logical flag-setters (`TSTEQ`, `ANDSEQ`, etc.) to stay
        // purely in HW NZ when C/V are dead after the block (eliminates `w24` bit-twiddling!).
        if live_out_cv == 0 {
            for &(fui, w_all, is_vcmp, _) in &fw_indices {
                if !w_all && !is_vcmp && is_nz_only_hw_eligible(uncond_insns[fui].1.raw) {
                    self.nz_only_hw_pcs.insert(uncond_insns[fui].1.pc);
                }
            }
        }

        let uncond_only: Vec<IrInsn> = uncond_insns.iter().map(|&(_, ins)| ins).collect();
        let mut ui = 0usize;
        let mut fw_pos = 0usize;
        while ui < uncond_only.len() {
            let orig_j = uncond_insns[ui].0;
            while *u5_stepped_to < orig_j {
                self.known_u5_regs = step_known_u5(self.known_u5_regs, insns[*u5_stepped_to].raw);
                *u5_stepped_to += 1;
            }
            if fw_pos < fw_indices.len() && fw_indices[fw_pos].0 == ui {
                let (_, _, is_vcmp, is_f64) = fw_indices[fw_pos];
                fw_pos += 1;
                if is_vcmp {
                    let orig_j2 = uncond_insns[ui + 1].0;
                    while *u5_stepped_to < orig_j2 {
                        self.known_u5_regs =
                            step_known_u5(self.known_u5_regs, insns[*u5_stepped_to].raw);
                        *u5_stepped_to += 1;
                    }
                    let fpscr_dead =
                        self.fpscr_nzcv_dead_after_vmrs.contains(&uncond_only[ui + 1].pc);
                    if is_f64 {
                        self.emit_fused_vcmp64_vmrs(
                            uncond_only[ui].raw,
                            uncond_only[ui].pc,
                            fpscr_dead,
                        );
                    } else {
                        self.emit_fused_vcmp_vmrs(
                            uncond_only[ui].raw,
                            uncond_only[ui].pc,
                            fpscr_dead,
                        );
                    }
                    ui += 2;
                } else {
                    self.emit_non_control(uncond_only[ui].raw, uncond_only[ui].pc);
                    ui += 1;
                }
                if fw_pos < fw_indices.len() || has_trailing_ops {
                    let is_last_fw = fw_pos == fw_indices.len();
                    let later_needs_old_cv = !is_last_fw
                        && live_out_cv != 0
                        && fw_indices[fw_pos..].iter().any(|&(_, wa, _, _)| !wa);
                    let need_mat = !early_dead || later_needs_old_cv || (is_last_fw && !final_dead);
                    if need_mat {
                        self.emit_materialize_nzcv();
                    }
                    let br_cond = invert_cond(pcond);
                    if self.hw_nzcv_valid || (self.hw_nz_valid && matches!(br_cond, 0 | 1 | 4 | 5)) {
                        self.scratch.body.b_cond_lbl(br_cond, early_lbl);
                    } else {
                        self.emit_materialize_nzcv();
                        self.emit_branch_w24_cond(br_cond, early_lbl, false, false);
                    }
                    self.nzcv_in_hw_only = false;
                    self.hw_nzcv_valid = false;
                    self.hw_nz_valid = false;
                    self.hw_cond_test = None;
                    self.clear_recent();
                }
                continue;
            }
            let uraw = uncond_only[ui].raw;
            let copy_limit = if fw_pos < fw_indices.len() {
                fw_indices[fw_pos].0
            } else {
                uncond_only.len()
            };
            if ui + 1 < copy_limit
                && ((uraw & 0xFFD0_0000) == 0xE890_0000 || (uraw & 0xFF90_0E00) == 0xEC90_0A00)
            {
                let consumed = self.try_emit_coalesced_block_copy(&uncond_only, ui, copy_limit);
                if consumed > 0 {
                    ui += consumed;
                    continue;
                }
            }
            self.emit_non_control(uraw, uncond_only[ui].pc);
            ui += 1;
        }
        while *u5_stepped_to < n_body {
            self.known_u5_regs = step_known_u5(self.known_u5_regs, insns[*u5_stepped_to].raw);
            *u5_stepped_to += 1;
        }
        if self.uses_flags {
            self.flags_dirty_in_block = true;
        }

        if let Some(lt_lbl) = loop_taken_lbl {
            if self.nzcv_in_hw_only {
                self.hw_entry_targets.insert(block.pc);
                let blim_hw = self.blim_hw_label(block.pc);
                let ft_lbl = self.branch_target_label(ft_pc);
                if ft_dead {
                    self.scratch.body.b_cond_lbl(invert_cond(tcond), ft_lbl);
                    self.scratch.body.cbz_lbl(0, 4, blim_hw);
                    self.scratch.body.sub_w_imm(4, 4, 1);
                    self.scratch.body.b_lbl(lt_lbl);
                } else {
                    let ft_mrs = self.new_label();
                    self.scratch.body.b_cond_lbl(invert_cond(tcond), ft_mrs);
                    self.scratch.body.cbz_lbl(0, 4, blim_hw);
                    self.scratch.body.sub_w_imm(4, 4, 1);
                    self.scratch.body.b_lbl(lt_lbl);
                    self.scratch.body.bind(ft_mrs);
                    self.scratch.body.mrs_nzcv(24);
                    self.touched_w24 = true;
                    self.scratch.body.b_lbl(ft_lbl);
                }
                self.nzcv_in_hw_only = false;
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
                self.hw_cond_test = None;
                self.clear_recent();
                self.clear_mem_caches();
                self.w8_has_fpscr_bad = pre_w8 && all_preserve_w8 && self.w8_has_fpscr_bad;
                self.x3_gen_valid = pre_x3 && self.x3_gen_valid;
                return true;
            }
        }

        if has_trailing_ops {
            self.emit_goto_or_branch(final_pc);
        } else {
            self.emit_terminal(block);
        }
        self.clear_recent();
        if !all_preserve_caches {
            self.clear_mem_caches();
        } else {
            if self.rcache != pre_rc {
                self.rcache = None;
            }
            if self.wcache != pre_wc {
                self.wcache = None;
                self.wcache_gen_stamped = false;
            } else {
                self.wcache_gen_stamped = pre_wc_stamped;
            }
            if all_gw != 0 {
                for r in 0..15u8 {
                    if (all_gw & (1u16 << r)) != 0 {
                        self.invalidate_rcache_reg(r);
                    }
                }
            }
        }
        self.w8_has_fpscr_bad = pre_w8 && all_preserve_w8 && self.w8_has_fpscr_bad;
        self.x3_gen_valid = pre_x3 && self.x3_gen_valid;
        true
    }

    /// BJ2 + CB3: Fuse trailing predicated op(s) `insns[bi..n_body]` (1..=6 non-flag-writing,
    /// non-control ops predicated on `tcond` and/or `invert_cond(tcond)`) directly with terminal
    /// conditional in-function `B<tcond> target`, splitting mixed predicates into mutually exclusive
    /// diamond arms under a single branch with zero `mrs x24, NZCV` when flags are dead and full
    /// same-base load/store coalescing inside each arm (e.g. `#4 0x0010AED4` `_printf_core`).
    fn try_emit_fused_pred_branch(
        &mut self,
        block: &IrBlock,
        insns: &[IrInsn],
        start: usize,
        n_body: usize,
        u5_stepped_to: &mut usize,
    ) -> bool {
        if self.ctx.cfg.block_entry_hooks || !self.small_function || self.in_cond_depth != 0 {
            return false;
        }
        let count = n_body.saturating_sub(start);
        if count == 0 || count > 6 {
            return false;
        }
        let term = insns[n_body];
        let tcond = (term.raw >> 28) & 0xF;
        if tcond >= 0xE || (term.raw & 0x0F00_0000) != 0x0A00_0000 {
            return false;
        }
        if !block.successors.iter().any(|e| e.kind == EdgeKind::Fallthrough) {
            return false;
        }
        let target = branch_target(term.pc, term.raw);
        let ft_pc_chk = term.pc.wrapping_add(4);
        if !self.block_pcs.contains(&target) || !self.block_pcs.contains(&ft_pc_chk) {
            return false;
        }
        let inv_cond = invert_cond(tcond);

        let vfp_mode = self.ctx.cfg.vfp_mode;
        let mut has_non_branchless = false;
        let mut taken_insns: Vec<(u32, IrInsn)> = Vec::with_capacity(count);
        let mut ft_insns: Vec<(u32, IrInsn)> = Vec::with_capacity(count);
        let mut ft_preserve_caches = true;
        let mut ft_preserve_w8 = true;
        let mut ft_gw = 0u16;
        for j in start..n_body {
            let r = insns[j].raw;
            if crate::emitter::alu::is_prefetch(r) || (r & 0x0FFF_FFFF) == 0x0320_F000 {
                continue;
            }
            let c = (r >> 28) & 0xF;
            if c != tcond && c != inv_cond {
                return false;
            }
            if !cond_run_op_ok(r, c) || cond_run_writes_flags(r) || cond_run_reads_other_flags(r) {
                return false;
            }
            if !is_branchless_pred_op(r) {
                has_non_branchless = true;
            }
            let uncond = IrInsn {
                pc: insns[j].pc,
                raw: (r & 0x0FFF_FFFF) | 0xE000_0000,
            };
            if c == tcond {
                taken_insns.push((r, uncond));
            } else {
                if !cond_body_preserves_caches(r) {
                    ft_preserve_caches = false;
                } else {
                    ft_gw |= crate::program_info::insn_gpr_vfp_rw(r).1;
                }
                if !cond_body_preserves_w8(r, vfp_mode) {
                    ft_preserve_w8 = false;
                }
                ft_insns.push((r, uncond));
            }
        }
        if taken_insns.is_empty() && ft_insns.is_empty() {
            return false;
        }
        // For a single branchless op with same_cond and valid HW NZCV (e.g. `MOVEQ; BEQ`),
        // `csel + b.eq` is already a single branch with zero `mrs`.
        if ft_insns.is_empty() && taken_insns.len() == 1 && !has_non_branchless && self.hw_nzcv_valid {
            return false;
        }

        while *u5_stepped_to < start {
            self.known_u5_regs = step_known_u5(self.known_u5_regs, insns[*u5_stepped_to].raw);
            *u5_stepped_to += 1;
        }

        let ft_pc = term.pc.wrapping_add(4);
        let ft_dead = self.block_live_in.get(&ft_pc).copied().unwrap_or(0xF) == 0;
        let tgt_dead = self.block_live_in.get(&target).copied().unwrap_or(0xF) == 0;
        let tgt_lbl = self.branch_target_label(target);
        let has_taken = !taken_insns.is_empty();
        let has_ft = !ft_insns.is_empty();

        let ft_arm_lbl = if has_taken { Some(self.new_label()) } else { None };
        let br_cond = if has_taken { inv_cond } else { tcond };
        let br_lbl = if let Some(fl) = ft_arm_lbl { fl } else { tgt_lbl };

        let lazy_mrs_inline = self.nzcv_in_hw_only
            && ((has_taken && ft_dead && !tgt_dead) || (!has_taken && !ft_dead && tgt_dead));
        let lazy_mrs_ft_arm = self.nzcv_in_hw_only && has_taken && has_ft && !ft_dead && tgt_dead;
        if self.nzcv_in_hw_only {
            if !lazy_mrs_inline && !lazy_mrs_ft_arm && (!ft_dead || !tgt_dead) {
                self.emit_materialize_nzcv();
            }
            self.scratch.body.b_cond_lbl(br_cond, br_lbl);
            if lazy_mrs_inline {
                self.scratch.body.mrs_nzcv(24);
                self.touched_w24 = true;
            }
            self.nzcv_in_hw_only = false;
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            self.hw_cond_test = None;
        } else {
            if self.hw_nzcv_valid {
                self.hot().b_cond_lbl(br_cond, br_lbl);
            } else if self.hw_nz_valid && matches!(br_cond, 0 | 1 | 4 | 5) {
                self.hot().b_cond_lbl(br_cond, br_lbl);
            } else if let Some((cached_pair, even_cc, odd_cc)) = self.hw_cond_test {
                if cached_pair == (br_cond >> 1) {
                    let cc = if (br_cond & 1) == 0 { even_cc } else { odd_cc };
                    self.hot().b_cond_lbl(cc, br_lbl);
                } else {
                    self.emit_branch_w24_cond(br_cond, br_lbl, false, false);
                }
            } else {
                self.emit_branch_w24_cond(br_cond, br_lbl, false, false);
            }
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            self.hw_cond_test = None;
        }
        self.clear_recent();

        let pre_rc = self.rcache;
        let pre_wc = self.wcache;
        let pre_wc_stamped = self.wcache_gen_stamped;
        let pre_w8 = self.w8_has_fpscr_bad;
        let pre_x3 = self.x3_gen_valid;
        let pre_u5 = self.known_u5_regs;

        let emit_arm = |this: &mut Self, arm: &[(u32, IrInsn)]| {
            this.in_cond_depth += 1;
            let arm_only: Vec<IrInsn> = arm.iter().map(|&(_, ins)| ins).collect();
            let mut ui = 0usize;
            while ui < arm_only.len() {
                let uraw = arm_only[ui].raw;
                if this.plan.needs_mem_reads
                    && this.plan.needs_mem_writes
                    && ui + 1 < arm_only.len()
                    && ((uraw & 0xFFD0_0000) == 0xE890_0000 || (uraw & 0xFF90_0E00) == 0xEC90_0A00)
                {
                    let consumed = this.try_emit_coalesced_block_copy_in_cond(&arm_only, ui, arm_only.len());
                    if consumed > 0 {
                        for k in ui..ui + consumed {
                            this.known_u5_regs = step_known_u5(this.known_u5_regs, arm[k].0);
                        }
                        ui += consumed;
                        continue;
                    }
                }
                if this.needs_memory_reg && ui + 1 < arm_only.len() {
                    let consumed = this.try_emit_coalesced_mem_run(&arm_only, ui, arm_only.len());
                    if consumed > 0 {
                        for k in ui..ui + consumed {
                            this.known_u5_regs = step_known_u5(this.known_u5_regs, arm[k].0);
                        }
                        ui += consumed;
                        continue;
                    }
                }
                this.emit_non_control(uraw, arm_only[ui].pc);
                this.known_u5_regs = step_known_u5(this.known_u5_regs, arm[ui].0);
                ui += 1;
            }
            this.in_cond_depth -= 1;
        };

        let mut taken_rc = pre_rc;
        let mut taken_wc = pre_wc;
        let mut taken_wc_stamped = pre_wc_stamped;
        let mut taken_w8 = pre_w8;
        let mut taken_x3 = pre_x3;
        if let Some(fl) = ft_arm_lbl {
            emit_arm(self, &taken_insns);
            // Capture the post-taken-arm cache state (`out_rcache`/`out_wcache`/`blk_out_w8` are
            // per-block and shared by BOTH the taken target and fallthrough edges, so any cache
            // clobber or base-register writeback in `taken_insns` must invalidate outgoing caches).
            taken_rc = self.rcache;
            taken_wc = self.wcache;
            taken_wc_stamped = self.wcache_gen_stamped;
            taken_w8 = self.w8_has_fpscr_bad;
            taken_x3 = self.x3_gen_valid;
            self.hot().b_lbl(tgt_lbl);
            self.hot().bind(fl);
            // BS4a + CB3: On `fl` (fallthrough arm), `taken_insns` NEVER executed, so all caches,
            // `w8`, `x3`, and `known_u5_regs` survive identically from pre-branch entry while emitting `ft_insns`.
            self.rcache = pre_rc;
            self.wcache = pre_wc;
            self.wcache_gen_stamped = pre_wc_stamped;
            self.w8_has_fpscr_bad = pre_w8;
            self.x3_gen_valid = pre_x3;
            self.known_u5_regs = pre_u5;
            self.clear_recent();
            if lazy_mrs_ft_arm {
                self.scratch.body.mrs_nzcv(24);
                self.touched_w24 = true;
            }
            if !has_ft {
                self.emit_goto_or_branch(ft_pc);
                if self.rcache != taken_rc {
                    self.rcache = None;
                }
                if self.wcache != taken_wc {
                    self.wcache = None;
                    self.wcache_gen_stamped = false;
                } else {
                    self.wcache_gen_stamped = self.wcache_gen_stamped && taken_wc_stamped;
                }
                self.w8_has_fpscr_bad = self.w8_has_fpscr_bad && taken_w8;
                self.x3_gen_valid = self.x3_gen_valid && taken_x3;
                return true;
            }
        }

        emit_arm(self, &ft_insns);
        self.emit_goto_or_branch(ft_pc);

        self.clear_recent();
        if !ft_preserve_caches {
            self.clear_mem_caches();
        } else {
            if self.rcache != pre_rc {
                self.rcache = None;
            }
            if self.wcache != pre_wc {
                self.wcache = None;
                self.wcache_gen_stamped = false;
            } else {
                self.wcache_gen_stamped = pre_wc_stamped;
            }
            if ft_gw != 0 {
                for r in 0..15u8 {
                    if (ft_gw & (1u16 << r)) != 0 {
                        self.invalidate_rcache_reg(r);
                    }
                }
            }
        }
        if self.rcache != taken_rc {
            self.rcache = None;
        }
        if self.wcache != taken_wc {
            self.wcache = None;
            self.wcache_gen_stamped = false;
        } else {
            self.wcache_gen_stamped = self.wcache_gen_stamped && taken_wc_stamped;
        }
        self.w8_has_fpscr_bad = pre_w8 && ft_preserve_w8 && self.w8_has_fpscr_bad && taken_w8;
        self.x3_gen_valid = pre_x3 && self.x3_gen_valid && taken_x3;
        true
    }

    /// CE2b: Fuse 1+ consecutive predicated `CMPNE`/`CMNNE` (`pcond == 1`) or `CMPEQ`/`CMNEQ`
    /// (`pcond == 0`) with live HW flags into branchless AArch64 `ccmp`/`ccmn` whenever only `Z`
    /// (or no flag) is live after the chain — e.g. `CMP r0, #6; CMPNE r0, #9; MOVEQ r0, #1; MOVNE r0, #0`
    /// -> `cmp w25, #6; ccmp w25, #9, #4, ne; cset w25, eq` with zero `mrs` and zero branches!
    pub(crate) fn try_emit_pred_ccmp_chain(
        &mut self,
        insns: &[IrInsn],
        start: usize,
        limit: usize,
        u5_stepped_to: &mut usize,
    ) -> usize {
        if self.ctx.cfg.block_entry_hooks
            || self.in_cond_depth != 0
            || !(self.hw_nzcv_valid || self.hw_nz_valid)
        {
            return 0;
        }
        let raw0 = insns[start].raw;
        let pcond = (raw0 >> 28) & 0xF;
        if pcond != 0 && pcond != 1 {
            return 0;
        }
        let is_simple_ccmp = |r: u32| -> bool {
            if ((r >> 28) & 0xF) != pcond
                || ((r >> 26) & 3) != 0
                || (r & (1 << 20)) == 0
                || (r & 0x0190_0000) == 0x0100_0000
            {
                return false;
            }
            let op = (r >> 21) & 0xF;
            let rn = ((r >> 16) & 0xF) as u8;
            if !matches!(op, 0xA | 0xB) || rn >= 15 {
                return false;
            }
            if (r & (1 << 25)) != 0 {
                true
            } else {
                ((r >> 4) & 0xFF) == 0 && (r & 0xF) < 15
            }
        };
        if !is_simple_ccmp(raw0) {
            return 0;
        }
        let mut end = start + 1;
        while end < limit && is_simple_ccmp(insns[end].raw) {
            end += 1;
        }
        let live_after = self
            .live_after_by_pc
            .get(&insns[end - 1].pc)
            .copied()
            .unwrap_or(0xF);
        if (live_after & !crate::liveness::FLAG_Z) != 0 {
            return 0;
        }
        if live_after == 0 {
            self.nzcv_in_hw_only = false;
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            self.hw_cond_test = None;
            return end - start;
        }
        let nzcv_fail = if pcond == 1 { 4u32 } else { 0u32 };
        for j in start..end {
            while *u5_stepped_to < j {
                self.known_u5_regs = step_known_u5(self.known_u5_regs, insns[*u5_stepped_to].raw);
                *u5_stepped_to += 1;
            }
            let r = insns[j].raw;
            let pc = insns[j].pc;
            let op = (r >> 21) & 0xF;
            let rn = ((r >> 16) & 0xF) as u8;
            if (r & (1 << 25)) != 0 {
                let imm = (r & 0xFF).rotate_right(((r >> 8) & 0xF) * 2);
                let src_rn = self.reg_or_load_ro_w12(9, rn, pc);
                if imm <= 31 {
                    if op == 0xA {
                        self.hot_overwrite_nzcv().ccmp_w_imm(src_rn, imm, nzcv_fail, pcond);
                    } else {
                        self.hot_overwrite_nzcv().ccmn_w_imm(src_rn, imm, nzcv_fail, pcond);
                    }
                } else {
                    let imm_reg = if src_rn == 10 { 11 } else { 10 };
                    self.hot().load_u32(imm_reg, imm);
                    if op == 0xA {
                        self.hot_overwrite_nzcv().ccmp_w_reg(src_rn, imm_reg, nzcv_fail, pcond);
                    } else {
                        self.hot_overwrite_nzcv().ccmn_w_reg(src_rn, imm_reg, nzcv_fail, pcond);
                    }
                }
            } else {
                let rm = (r & 0xF) as u8;
                let (src_rm, src_rn) = self.reg_or_load_ro2(10, rm, 9, rn, true, pc);
                if op == 0xA {
                    self.hot_overwrite_nzcv().ccmp_w_reg(src_rn, src_rm, nzcv_fail, pcond);
                } else {
                    self.hot_overwrite_nzcv().ccmn_w_reg(src_rn, src_rm, nzcv_fail, pcond);
                }
            }
        }
        self.hw_nzcv_valid = true;
        self.hw_nz_valid = false;
        self.hw_cond_test = None;
        self.nzcv_in_hw_only = true;
        if self.uses_flags {
            self.flags_dirty_in_block = true;
        }
        end - start
    }

    /// BF4: Fuse 2+ consecutive instructions sharing the same ARM32 predicate `cond < 0xE`
    /// (with no flag writes before the last op) under a single `begin_cond` / `end_cond` branch.
    pub(crate) fn try_emit_cond_run(
        &mut self,
        insns: &[IrInsn],
        start: usize,
        limit: usize,
        u5_stepped_to: &mut usize,
    ) -> usize {
        let raw0 = insns[start].raw;
        let cond = (raw0 >> 28) & 0xF;
        if cond >= 0xE || self.in_cond_depth != 0 {
            return 0;
        }
        if !cond_run_op_ok(raw0, cond) {
            return 0;
        }
        let mut end = start;
        let mut op_count = 0usize;
        let mut has_non_branchless = false;
        let mut last_writes_flags = false;
        let can_fuse_vcmp = self.ctx.cfg.vfp_mode != 0 && self.uses_flags;
        // DA-4a: Chained mid-run flag-writers `(orig_j, w_all, is_vcmp_vmrs, is_f64)`.
        let mut mid_cmps: Vec<(usize, bool, bool, bool)> = Vec::new();
        let mut last_vcmp_f64: Option<(usize, bool)> = None;
        while end < limit {
            let r = insns[end].raw;
            if crate::emitter::alu::is_prefetch(r) || (r & 0x0FFF_FFFF) == 0x0320_F000 {
                end += 1;
                continue;
            }
            if !cond_run_op_ok(r, cond) {
                break;
            }
            // DA-4a: Recognize adjacent predicated `VCMP(E)<cond> + VMRS<cond> APSR_nzcv, FPSCR`
            // (e.g. `#2 0x00338D80:15ad78`), eliminating `mrs x12`, FPSCR RMW, and `tbz/tst w24`!
            if can_fuse_vcmp {
                let uncond_r = (r & 0x0FFF_FFFF) | 0xE000_0000;
                if let Some(is_f64) = is_fusable_vcmp_uncond(uncond_r) {
                    let mut nxt = end + 1;
                    while nxt < limit
                        && (crate::emitter::alu::is_prefetch(insns[nxt].raw)
                            || (insns[nxt].raw & 0x0FFF_FFFF) == 0x0320_F000)
                    {
                        nxt += 1;
                    }
                    if nxt < limit
                        && (insns[nxt].raw >> 28) == cond
                        && (insns[nxt].raw & 0x0FFF_FFFF) == 0x0EF1_FA10
                    {
                        let cur_idx = end;
                        op_count += 2;
                        has_non_branchless = true;
                        end = nxt + 1;
                        // Peek for another eligible `<cond>` op after `VMRS<cond>`.
                        let mut after = end;
                        while after < limit
                            && (crate::emitter::alu::is_prefetch(insns[after].raw)
                                || (insns[after].raw & 0x0FFF_FFFF) == 0x0320_F000)
                        {
                            after += 1;
                        }
                        if after < limit
                            && cond_run_op_ok(insns[after].raw, cond)
                            && !cond_run_reads_other_flags(insns[after].raw)
                        {
                            mid_cmps.push((cur_idx, true, true, is_f64));
                            continue;
                        }
                        last_vcmp_f64 = Some((cur_idx, is_f64));
                        last_writes_flags = true;
                        break;
                    }
                }
            }
            if !mid_cmps.is_empty() && cond_run_reads_other_flags(r) {
                break;
            }
            op_count += 1;
            if !is_branchless_pred_op(r) {
                has_non_branchless = true;
            }
            let cur_idx = end;
            end += 1;
            if cond_run_writes_flags(r) {
                // BZ1b + DA-4a: Chained same-predicate compare(s) + predicated body
                // (`LDRGT; CMPGT; STRGT`, `LDREQ; CMPEQ; LDREQ; CMPEQ; STREQ`).
                if !cond_run_reads_other_flags(r) && (r & 0x0FFF_FFFF) != 0x0EF1_FA10 {
                    let uncond_r = (r & 0x0FFF_FFFF) | 0xE000_0000;
                    let eff = instruction_effects_raw(uncond_r);
                    let w_all = (eff.flag_writes & 0xF) == 0xF;
                    let w_nz = (eff.flag_writes
                        & (crate::liveness::FLAG_N | crate::liveness::FLAG_Z))
                        == (crate::liveness::FLAG_N | crate::liveness::FLAG_Z);
                    if w_all || (w_nz && matches!(cond, 0 | 1 | 4 | 5)) {
                        let mut after = end;
                        while after < limit
                            && (crate::emitter::alu::is_prefetch(insns[after].raw)
                                || (insns[after].raw & 0x0FFF_FFFF) == 0x0320_F000)
                        {
                            after += 1;
                        }
                        if after < limit
                            && cond_run_op_ok(insns[after].raw, cond)
                            && !cond_run_reads_other_flags(insns[after].raw)
                        {
                            mid_cmps.push((cur_idx, w_all, false, false));
                            continue;
                        }
                    }
                }
                last_writes_flags = true;
                break;
            }
        }
        // Trim trailing prefetches/NOPs so they don't extend the skipped range unnecessarily.
        while end > start {
            let r = insns[end - 1].raw;
            if crate::emitter::alu::is_prefetch(r) || (r & 0x0FFF_FFFF) == 0x0320_F000 {
                end -= 1;
            } else {
                break;
            }
        }
        if op_count < 2 || !has_non_branchless {
            return 0;
        }

        let vfp_mode = self.ctx.cfg.vfp_mode;
        let mut all_preserve_caches = true;
        let mut all_preserve_w8 = true;
        let mut all_no_other_flag_reads = true;
        let mut all_preserve_nzcv = true;
        let mut all_gw = 0u16;
        for j in start..end {
            let r = insns[j].raw;
            let pc = insns[j].pc;
            if crate::emitter::alu::is_prefetch(r) || (r & 0x0FFF_FFFF) == 0x0320_F000 {
                continue;
            }
            let is_folded_lit = self.is_folded_literal_load(r, pc);
            if cond_run_reads_other_flags(r) {
                all_no_other_flag_reads = false;
            }
            if !crate::abi::cond_body_preserves_nzcv(r)
                && !is_folded_lit
                && !self.cond_mem_preserves_nzcv(r, pc)
            {
                all_preserve_nzcv = false;
            }
            if !cond_body_preserves_caches(r) && !is_folded_lit {
                all_preserve_caches = false;
            } else {
                all_gw |= crate::program_info::insn_gpr_vfp_rw(r).1;
            }
            if !cond_body_preserves_w8(r, vfp_mode) && !is_folded_lit {
                all_preserve_w8 = false;
            }
        }

        // BX6 + BZ1b: If hardware NZCV is live solely for this fused conditional run (flags dead
        // after `end - 1`, no op inside reads other flags, last op doesn't write flags),
        // consume HW NZCV directly in `begin_cond` without materializing `mrs x24, NZCV`.
        let dead_after_end = !last_writes_flags
            && all_no_other_flag_reads
            && !self.ctx.cfg.block_entry_hooks
            && self
                .live_after_by_pc
                .get(&insns[end - 1].pc)
                .copied()
                .unwrap_or(0xF)
                == 0;
        let dead_after_run = dead_after_end
            && self.hw_nzcv_valid
            && self.nzcv_in_hw_only;
        if dead_after_run {
            self.nzcv_in_hw_only = false;
            if !self.dirty_in.get(&self.cur_block_pc).copied().unwrap_or(true) && !self.touched_w24 {
                self.flags_dirty_in_block = false;
            }
        }
        // CD4b: Pure flag-preserving conditional runs (e.g. `MOVWNE + MOVTNE` before `BLNE`)
        // preserve live HW NZCV directly across `begin_cond`/`end_cond` with zero `mrs x24, NZCV`.
        let preserve_nzcv = !dead_after_run
            && all_preserve_nzcv
            && mid_cmps.is_empty()
            && !last_writes_flags
            && all_no_other_flag_reads;

        let pre_rc = self.rcache;
        let pre_wc = self.wcache;
        let pre_wc_stamped = self.wcache_gen_stamped;
        let skip = self.begin_cond(raw0, preserve_nzcv);
        if all_preserve_caches {
            if all_gw != 0 {
                for r in 0..15u8 {
                    if (all_gw & (1u16 << r)) != 0 {
                        self.invalidate_rcache_reg(r);
                    }
                }
            }
        } else {
            // CM-2: Keep live `rcache`/`wcache` active inside the taken body of a `cond_run`
            // so predicated loads/stores hit them (e.g. `#4 0x0010A470`), then clear after `end_cond`.
            self.rcache = pre_rc;
            self.wcache = pre_wc;
            self.wcache_gen_stamped = pre_wc_stamped;
        }
        if !all_preserve_w8 {
            self.w8_has_fpscr_bad = false;
        }

        // BG2a: Build unconditionalized run so adjacent `LDMIA<cc>+STMIA<cc>` / `VLDMIA<cc>+VSTMIA<cc>`
        // pairs inside the single-branch conditional run coalesce into a single block copy!
        let mut uncond_insns: Vec<(usize, IrInsn)> = Vec::with_capacity(end - start);
        for j in start..end {
            let r = insns[j].raw;
            if crate::emitter::alu::is_prefetch(r) || (r & 0x0FFF_FFFF) == 0x0320_F000 {
                continue;
            }
            uncond_insns.push((
                j,
                IrInsn {
                    pc: insns[j].pc,
                    raw: (r & 0x0FFF_FFFF) | 0xE000_0000,
                },
            ));
        }
        let uncond_only: Vec<IrInsn> = uncond_insns.iter().map(|&(_, ins)| ins).collect();
        let mut ui = 0usize;
        let mut mid_pos = 0usize;
        while ui < uncond_only.len() {
            let orig_j = uncond_insns[ui].0;
            while *u5_stepped_to < orig_j {
                self.known_u5_regs = step_known_u5(self.known_u5_regs, insns[*u5_stepped_to].raw);
                *u5_stepped_to += 1;
            }
            if mid_pos < mid_cmps.len() && mid_cmps[mid_pos].0 == orig_j {
                let (_, mid_w_all, is_vcmp, is_f64) = mid_cmps[mid_pos];
                mid_pos += 1;
                let cmp_pc = uncond_only[ui].pc;
                let skip_lbl = skip.as_ref().unwrap().skip;
                if is_vcmp {
                    let orig_j2 = uncond_insns[ui + 1].0;
                    while *u5_stepped_to < orig_j2 {
                        self.known_u5_regs =
                            step_known_u5(self.known_u5_regs, insns[*u5_stepped_to].raw);
                        *u5_stepped_to += 1;
                    }
                    let fpscr_dead =
                        self.fpscr_nzcv_dead_after_vmrs.contains(&uncond_only[ui + 1].pc);
                    let saved_depth = self.in_cond_depth;
                    if dead_after_end {
                        self.in_cond_depth = 0;
                    }
                    if is_f64 {
                        self.emit_fused_vcmp64_vmrs(uncond_only[ui].raw, cmp_pc, fpscr_dead);
                    } else {
                        self.emit_fused_vcmp_vmrs(uncond_only[ui].raw, cmp_pc, fpscr_dead);
                    }
                    self.in_cond_depth = saved_depth;
                    if !dead_after_end {
                        self.emit_materialize_nzcv();
                    }
                    if self.hw_nzcv_valid {
                        Self::append_cold_b_to(
                            &mut self.scratch.body,
                            self.obj,
                            self.small_function,
                            invert_cond(cond),
                            skip_lbl,
                        );
                    } else {
                        self.emit_materialize_nzcv();
                        self.emit_branch_w24_cond(invert_cond(cond), skip_lbl, false, false);
                    }
                    self.nzcv_in_hw_only = false;
                    self.hw_nzcv_valid = false;
                    self.hw_nz_valid = false;
                    self.hw_cond_test = None;
                    self.clear_recent();
                    ui += 2;
                    continue;
                }
                let uraw = uncond_only[ui].raw;
                if dead_after_end {
                    if !mid_w_all {
                        self.nz_only_hw_pcs.insert(cmp_pc);
                    }
                    let saved_depth = self.in_cond_depth;
                    self.in_cond_depth = 0;
                    self.emit_non_control(uraw, cmp_pc);
                    self.in_cond_depth = saved_depth;
                    if self.hw_nzcv_valid || (self.hw_nz_valid && matches!(cond, 0 | 1 | 4 | 5)) {
                        Self::append_cold_b_to(
                            &mut self.scratch.body,
                            self.obj,
                            self.small_function,
                            invert_cond(cond),
                            skip_lbl,
                        );
                    } else {
                        self.emit_materialize_nzcv();
                        self.emit_branch_w24_cond(invert_cond(cond), skip_lbl, false, false);
                    }
                    self.nzcv_in_hw_only = false;
                    self.hw_nzcv_valid = false;
                    self.hw_nz_valid = false;
                    self.hw_cond_test = None;
                    self.clear_recent();
                } else {
                    self.emit_non_control(uraw, cmp_pc);
                    if self.hw_nzcv_valid || (self.hw_nz_valid && matches!(cond, 0 | 1 | 4 | 5)) {
                        Self::append_cold_b_to(
                            &mut self.scratch.body,
                            self.obj,
                            self.small_function,
                            invert_cond(cond),
                            skip_lbl,
                        );
                    } else {
                        self.emit_branch_w24_cond(invert_cond(cond), skip_lbl, false, false);
                    }
                    self.hw_nzcv_valid = false;
                    self.hw_nz_valid = false;
                    self.hw_cond_test = None;
                    self.clear_recent();
                }
                ui += 1;
                continue;
            }
            if let Some((lv_j, is_f64)) = last_vcmp_f64 {
                if orig_j == lv_j {
                    let orig_j2 = uncond_insns[ui + 1].0;
                    while *u5_stepped_to < orig_j2 {
                        self.known_u5_regs =
                            step_known_u5(self.known_u5_regs, insns[*u5_stepped_to].raw);
                        *u5_stepped_to += 1;
                    }
                    let fpscr_dead =
                        self.fpscr_nzcv_dead_after_vmrs.contains(&uncond_only[ui + 1].pc);
                    if is_f64 {
                        self.emit_fused_vcmp64_vmrs(
                            uncond_only[ui].raw,
                            uncond_only[ui].pc,
                            fpscr_dead,
                        );
                    } else {
                        self.emit_fused_vcmp_vmrs(
                            uncond_only[ui].raw,
                            uncond_only[ui].pc,
                            fpscr_dead,
                        );
                    }
                    self.emit_materialize_nzcv();
                    ui += 2;
                    continue;
                }
            }
            let uraw = uncond_only[ui].raw;
            let next_stop = if mid_pos < mid_cmps.len() {
                uncond_insns[ui..]
                    .iter()
                    .position(|&(oj, _)| oj == mid_cmps[mid_pos].0)
                    .map_or(uncond_only.len(), |d| ui + d)
            } else if let Some((lv_j, _)) = last_vcmp_f64 {
                uncond_insns[ui..]
                    .iter()
                    .position(|&(oj, _)| oj == lv_j)
                    .map_or(uncond_only.len(), |d| ui + d)
            } else {
                uncond_only.len()
            };
            if !preserve_nzcv
                && self.plan.needs_mem_reads
                && self.plan.needs_mem_writes
                && ui + 1 < next_stop
                && ((uraw & 0xFFD0_0000) == 0xE890_0000 || (uraw & 0xFF90_0E00) == 0xEC90_0A00)
            {
                let consumed = self.try_emit_coalesced_block_copy_in_cond(&uncond_only, ui, next_stop);
                if consumed > 0 {
                    ui += consumed;
                    continue;
                }
            }
            if !preserve_nzcv && self.needs_memory_reg && ui + 1 < next_stop {
                let consumed = self.try_emit_coalesced_mem_run(&uncond_only, ui, next_stop);
                if consumed > 0 {
                    ui += consumed;
                    continue;
                }
            }
            self.emit_non_control(uraw, uncond_only[ui].pc);
            ui += 1;
        }
        self.end_cond(skip);
        if !all_preserve_caches {
            self.clear_mem_caches();
        } else {
            // Restore pre-cond caches and invalidate any GPR modified inside the run so a
            // taken-only shift (`ADDLO rn, rn, #4`) never leaks past the join with the skip path.
            self.rcache = pre_rc;
            self.wcache = pre_wc;
            self.wcache_gen_stamped = pre_wc_stamped;
            if all_gw != 0 {
                for r in 0..15u8 {
                    if (all_gw & (1u16 << r)) != 0 {
                        self.invalidate_rcache_reg(r);
                    }
                }
            }
        }
        if self.uses_flags && !self.flags_dirty_in_block && (last_writes_flags || !mid_cmps.is_empty()) {
            self.flags_dirty_in_block = true;
        }
        end - start
    }

    /// CD4a: Fuse a non-terminal predicated `if-then-else` diamond (`<cond=C run>` followed
    /// immediately by `<cond=!C run>` with dead outgoing flags and at least one non-branchless op)
    /// into `b.<!C> else_lbl; <then>; b done_lbl; else_lbl: <else>; done_lbl:` with zero `mrs`.
    pub(crate) fn try_emit_pred_if_else(
        &mut self,
        insns: &[IrInsn],
        start: usize,
        limit: usize,
        u5_stepped_to: &mut usize,
    ) -> usize {
        if self.ctx.cfg.block_entry_hooks || self.in_cond_depth != 0 {
            return 0;
        }
        let raw0 = insns[start].raw;
        let cond = (raw0 >> 28) & 0xF;
        if cond >= 0xE || !cond_run_op_ok(raw0, cond) || cond_run_writes_flags(raw0) || cond_run_reads_other_flags(raw0) {
            return 0;
        }
        let inv_cond = invert_cond(cond);

        let mut mid = start;
        let mut then_insns: Vec<(usize, IrInsn)> = Vec::new();
        let mut has_non_branchless = false;
        while mid < limit {
            let r = insns[mid].raw;
            if crate::emitter::alu::is_prefetch(r) || (r & 0x0FFF_FFFF) == 0x0320_F000 {
                mid += 1;
                continue;
            }
            if !cond_run_op_ok(r, cond) || cond_run_writes_flags(r) || cond_run_reads_other_flags(r) {
                break;
            }
            if !is_branchless_pred_op(r) {
                has_non_branchless = true;
            }
            then_insns.push((mid, IrInsn { pc: insns[mid].pc, raw: (r & 0x0FFF_FFFF) | 0xE000_0000 }));
            mid += 1;
        }
        if then_insns.is_empty() || mid >= limit {
            return 0;
        }

        let mut end = mid;
        let mut else_insns: Vec<(usize, IrInsn)> = Vec::new();
        while end < limit {
            let r = insns[end].raw;
            if crate::emitter::alu::is_prefetch(r) || (r & 0x0FFF_FFFF) == 0x0320_F000 {
                end += 1;
                continue;
            }
            if !cond_run_op_ok(r, inv_cond) || cond_run_writes_flags(r) || cond_run_reads_other_flags(r) {
                break;
            }
            if !is_branchless_pred_op(r) {
                has_non_branchless = true;
            }
            else_insns.push((end, IrInsn { pc: insns[end].pc, raw: (r & 0x0FFF_FFFF) | 0xE000_0000 }));
            end += 1;
        }
        while end > mid {
            let r = insns[end - 1].raw;
            if crate::emitter::alu::is_prefetch(r) || (r & 0x0FFF_FFFF) == 0x0320_F000 {
                end -= 1;
            } else {
                break;
            }
        }
        if else_insns.is_empty() || !has_non_branchless {
            return 0;
        }
        if self.live_after_by_pc.get(&insns[end - 1].pc).copied().unwrap_or(0xF) != 0 {
            return 0;
        }

        let vfp_mode = self.ctx.cfg.vfp_mode;
        let mut both_preserve_caches = true;
        let mut both_preserve_w8 = true;
        let mut all_gw = 0u16;
        for &(j, _) in then_insns.iter().chain(else_insns.iter()) {
            let r = insns[j].raw;
            if !cond_body_preserves_caches(r) {
                both_preserve_caches = false;
            } else {
                all_gw |= crate::program_info::insn_gpr_vfp_rw(r).1;
            }
            if !cond_body_preserves_w8(r, vfp_mode) {
                both_preserve_w8 = false;
            }
        }

        while *u5_stepped_to < start {
            self.known_u5_regs = step_known_u5(self.known_u5_regs, insns[*u5_stepped_to].raw);
            *u5_stepped_to += 1;
        }
        let pre_u5 = self.known_u5_regs;
        let pre_rc = self.rcache;
        let pre_wc = self.wcache;
        let pre_wc_stamped = self.wcache_gen_stamped;
        let pre_w8 = self.w8_has_fpscr_bad;
        let pre_x3 = self.x3_gen_valid;

        let else_lbl = self.new_label();
        let done_lbl = self.new_label();

        // Branch to `else_lbl` on `inv_cond` consuming HW flags directly (zero `mrs x24, NZCV`!).
        if self.hw_nzcv_valid || (self.hw_nz_valid && matches!(inv_cond, 0 | 1 | 4 | 5)) {
            if self.nzcv_in_hw_only {
                self.nzcv_in_hw_only = false;
                if !self.dirty_in.get(&self.cur_block_pc).copied().unwrap_or(true) && !self.touched_w24 {
                    self.flags_dirty_in_block = false;
                }
            }
            self.scratch.body.b_cond_lbl(inv_cond, else_lbl);
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            self.hw_cond_test = None;
        } else if let Some((cached_pair, even_cc, odd_cc)) = self.hw_cond_test {
            if cached_pair == (inv_cond >> 1) {
                let cc = if (inv_cond & 1) == 0 { even_cc } else { odd_cc };
                self.scratch.body.b_cond_lbl(cc, else_lbl);
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
                self.hw_cond_test = None;
            } else {
                self.emit_materialize_nzcv();
                self.emit_branch_w24_cond(inv_cond, else_lbl, false, false);
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
                self.hw_cond_test = None;
            }
        } else {
            self.emit_materialize_nzcv();
            self.emit_branch_w24_cond(inv_cond, else_lbl, false, false);
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            self.hw_cond_test = None;
        }
        self.clear_recent();

        let emit_arm = |this: &mut Self, arm: &[(usize, IrInsn)]| {
            let uncond_only: Vec<IrInsn> = arm.iter().map(|&(_, ins)| ins).collect();
            let mut ui = 0usize;
            while ui < uncond_only.len() {
                let uraw = uncond_only[ui].raw;
                if this.plan.needs_mem_reads
                    && this.plan.needs_mem_writes
                    && ui + 1 < uncond_only.len()
                    && ((uraw & 0xFFD0_0000) == 0xE890_0000 || (uraw & 0xFF90_0E00) == 0xEC90_0A00)
                {
                    let consumed = this.try_emit_coalesced_block_copy_in_cond(&uncond_only, ui, uncond_only.len());
                    if consumed > 0 {
                        for k in ui..ui + consumed {
                            this.known_u5_regs = step_known_u5(this.known_u5_regs, uncond_only[k].raw);
                        }
                        ui += consumed;
                        continue;
                    }
                }
                if this.needs_memory_reg && ui + 1 < uncond_only.len() {
                    let consumed = this.try_emit_coalesced_mem_run(&uncond_only, ui, uncond_only.len());
                    if consumed > 0 {
                        for k in ui..ui + consumed {
                            this.known_u5_regs = step_known_u5(this.known_u5_regs, uncond_only[k].raw);
                        }
                        ui += consumed;
                        continue;
                    }
                }
                this.emit_non_control(uraw, uncond_only[ui].pc);
                this.known_u5_regs = step_known_u5(this.known_u5_regs, uraw);
                ui += 1;
            }
        };

        self.in_cond_depth += 1;
        // THEN arm
        emit_arm(self, &then_insns);
        let then_u5 = self.known_u5_regs;
        let then_x3 = self.x3_gen_valid;
        self.hot().b_lbl(done_lbl);

        // ELSE arm (starts from exact pre-diamond cache/u5 state!)
        self.hot().bind(else_lbl);
        self.rcache = pre_rc;
        self.wcache = pre_wc;
        self.wcache_gen_stamped = pre_wc_stamped;
        self.w8_has_fpscr_bad = pre_w8;
        self.x3_gen_valid = pre_x3;
        self.known_u5_regs = pre_u5;
        self.clear_recent();
        emit_arm(self, &else_insns);
        let else_u5 = self.known_u5_regs;

        self.in_cond_depth -= 1;
        self.hot().bind(done_lbl);
        self.clear_recent();
        self.known_u5_regs = then_u5 & else_u5;
        *u5_stepped_to = end;
        if both_preserve_caches {
            self.rcache = pre_rc;
            self.wcache = pre_wc;
            self.wcache_gen_stamped = pre_wc_stamped;
            if all_gw != 0 {
                for r in 0..15u8 {
                    if (all_gw & (1u16 << r)) != 0 {
                        self.invalidate_rcache_reg(r);
                    }
                }
            }
        } else {
            self.clear_mem_caches();
        }
        self.w8_has_fpscr_bad = if both_preserve_w8 { pre_w8 } else { false };
        self.x3_gen_valid = if self.hoist_x3_gen {
            pre_x3 && then_x3 && self.x3_gen_valid
        } else {
            false
        };
        end - start
    }

    // -----------------------------------------------------------------------
    // Stream accessors & label allocation
    // -----------------------------------------------------------------------

    /// AZ2: Materialize a `Sm3dlWholeAotFrame*` into `dst_x` for cold/C++ boundary calls.
    /// Under `fast_abi`, writes `&Guest` (from pinned `x23` or `[sp, #x23_save_off]` in leaves
    /// that borrowed `x23`) into `[sp, #spill0_off]` and sets `dst_x = sp + spill0_off`.
    pub fn emit_load_frame_ptr_raw<E: EmitA64 + ?Sized>(
        out: &mut E,
        fast_abi: bool,
        frame_spill_off: u32,
        spill0_off: u32,
        x23_save_off: Option<u32>,
        dst_x: u32,
    ) {
        if fast_abi {
            if let Some(off) = x23_save_off {
                out.ldr_x(dst_x, SP, off);
                out.str_x(dst_x, SP, spill0_off);
            } else {
                out.str_x(23, SP, spill0_off);
            }
            out.add_x_imm(dst_x, SP, spill0_off);
        } else {
            out.ldr_x(dst_x, SP, frame_spill_off);
        }
    }

    pub fn emit_load_frame_ptr(&mut self, dst_x: u32, to_cold: bool) {
        let fast_abi = self.fast_abi;
        let foff = self.frame_spill_off;
        let soff = self.spill0_off;
        let x23_off = self.x23_save_off;
        if to_cold {
            Self::emit_load_frame_ptr_raw(&mut self.scratch.cold, fast_abi, foff, soff, x23_off, dst_x);
        } else {
            let mut h = self.hot();
            Self::emit_load_frame_ptr_raw(&mut h, fast_abi, foff, soff, x23_off, dst_x);
        }
    }

    #[inline]
    pub fn is_abi_v4(&self) -> bool {
        self.ctx.cfg.abi_version >= 4
    }

    #[inline]
    pub fn guest_base_reg(&self) -> u32 {
        if self.is_abi_v4() { 21 } else { 23 }
    }

    #[inline]
    pub fn flag_n_off(&self) -> u32 {
        if self.is_abi_v4() { OFF_V4_STATE_FLAG_N } else { OFF_STATE_FLAG_N }
    }

    #[inline]
    pub fn preserved_cpsr_off(&self) -> u32 {
        if self.is_abi_v4() { OFF_V4_STATE_PRESERVED_CPSR } else { OFF_STATE_PRESERVED_CPSR }
    }

    #[inline]
    pub fn hot(&mut self) -> HotStream<'_> {
        let abi_v4 = self.ctx.cfg.abi_version >= 4;
        HotStream {
            body: &mut self.scratch.body,
            hw_nzcv_valid: &mut self.hw_nzcv_valid,
            hw_nz_valid: &mut self.hw_nz_valid,
            nzcv_in_hw_only: &mut self.nzcv_in_hw_only,
            hw_cond_test: &mut self.hw_cond_test,
            touched_w24: &mut self.touched_w24,
            recent_gpr: &mut self.recent_gpr,
            recent_vfp: &mut self.recent_vfp,
            overwrite_all_nzcv: false,
            abi_v4,
        }
    }

    #[inline]
    pub fn hot_overwrite_nzcv(&mut self) -> HotStream<'_> {
        let abi_v4 = self.ctx.cfg.abi_version >= 4;
        HotStream {
            body: &mut self.scratch.body,
            hw_nzcv_valid: &mut self.hw_nzcv_valid,
            hw_nz_valid: &mut self.hw_nz_valid,
            nzcv_in_hw_only: &mut self.nzcv_in_hw_only,
            hw_cond_test: &mut self.hw_cond_test,
            touched_w24: &mut self.touched_w24,
            recent_gpr: &mut self.recent_gpr,
            recent_vfp: &mut self.recent_vfp,
            overwrite_all_nzcv: true,
            abi_v4,
        }
    }

    #[inline]
    pub fn clear_recent(&mut self) {
        self.recent_gpr = [0xFF; 15];
        self.recent_vfp = [0xFF; 32];
        self.hw_cond_test = None;
    }

    #[inline]
    pub fn new_label(&mut self) -> LabelId {
        self.obj.new_label()
    }

    #[inline]
    pub fn intern_sym(&mut self, name: &str) -> SymId {
        self.scratch.intern_sym(self.obj, name)
    }

    /// CE3a: True iff `raw` at `pc` folds to a pure register-immediate literal load (`movz/movk`/`fmov`/
    /// guest-state store, zero memory page check, zero HW NZCV clobber, zero cache/`w8` clobber).
    pub(crate) fn is_folded_literal_load(&self, raw: u32, pc: u32) -> bool {
        if !self.ctx.cfg.fold_literals {
            return false;
        }
        let Some(lit_img) = self.ctx.literal_image else {
            return false;
        };
        let op26 = (raw >> 26) & 3;
        if op26 == 1 && (raw & 0x0200_0010) != 0x0200_0010 {
            let reg_offset = (raw & (1 << 25)) != 0;
            let pre_index = (raw & (1 << 24)) != 0;
            let add_offset = (raw & (1 << 23)) != 0;
            let byte_xfer = (raw & (1 << 22)) != 0;
            let writeback = (raw & (1 << 21)) != 0 || !pre_index;
            let load = (raw & (1 << 20)) != 0;
            let rn = ((raw >> 16) & 0xF) as u8;
            let rd = ((raw >> 12) & 0xF) as u8;
            if load && rn == 15 && !reg_offset && pre_index && !writeback && rd != 15 {
                let imm = raw & 0xFFF;
                let addr = if add_offset {
                    pc.wrapping_add(8).wrapping_add(imm)
                } else {
                    pc.wrapping_add(8).wrapping_sub(imm)
                };
                let size = if byte_xfer { 1 } else { 4 };
                return lit_img.word(addr, size).is_some();
            }
        } else if op26 == 0 && (raw & (1 << 25)) == 0 && (raw & 0x90) == 0x90 && (raw & 0x60) != 0 {
            let op = (raw >> 5) & 0x3;
            let encoded_load = (raw & (1 << 20)) != 0;
            let immediate = (raw & (1 << 22)) != 0;
            let pre_index = (raw & (1 << 24)) != 0;
            let add_offset = (raw & (1 << 23)) != 0;
            let writeback = (raw & (1 << 21)) != 0 || !pre_index;
            let rn = ((raw >> 16) & 0xF) as u8;
            let rd = ((raw >> 12) & 0xF) as u8;
            let dbl = matches!(op, 2 | 3) && !encoded_load;
            let load = encoded_load || (op == 2 && dbl);
            if load && rn == 15 && immediate && pre_index && !writeback && rd != 15 && (!dbl || rd < 14) {
                let imm = ((raw >> 4) & 0xF0) | (raw & 0xF);
                let addr = if add_offset {
                    pc.wrapping_add(8).wrapping_add(imm)
                } else {
                    pc.wrapping_add(8).wrapping_sub(imm)
                };
                let size = if dbl { 8 } else if op == 2 { 1 } else { 2 };
                return lit_img.word(addr, size).is_some();
            }
        } else if op26 == 3
            && self.ctx.cfg.vfp_mode != 0
            && (raw & 0x0F30_0E00) == 0x0D10_0A00
        {
            let is_double = (raw & (1 << 8)) != 0;
            let rn = ((raw >> 16) & 0xF) as u8;
            if (!is_double || (raw & (1 << 22)) == 0) && rn == 15 {
                let add_offset = (raw & (1 << 23)) != 0;
                let offset = (raw & 0xFF) * 4;
                let base_pc = pc.wrapping_add(8) & !3;
                let addr = if add_offset {
                    base_pc.wrapping_add(offset)
                } else {
                    base_pc.wrapping_sub(offset)
                };
                let size = if is_double { 8 } else { 4 };
                return lit_img.word(addr, size).is_some();
            }
        }
        false
    }

    #[inline]
    pub fn flags_needed(&self, pc: u32) -> bool {
        self.required_flags_by_pc.get(&pc).copied().unwrap_or(0xF) != 0
    }

    #[inline]
    pub fn blk_label(&self, pc: u32) -> LabelId {
        self.blk_labels[&pc]
    }

    #[inline]
    pub fn raw_branch_target_label_from(&self, from_pc: u32, target: u32) -> LabelId {
        if let Some(&fwd_lbl) = self.loop_fwd_labels.get(&target) {
            let cur_ord = self.block_order.get(&from_pc).copied().unwrap_or(0);
            let tgt_ord = self.block_order.get(&target).copied().unwrap_or(0);
            if cur_ord < tgt_ord {
                return fwd_lbl;
            }
        }
        self.blk_label(target)
    }

    #[inline]
    pub fn branch_target_label(&self, target: u32) -> LabelId {
        if let Some(hpc) = self.cur_sw_deferred_hdr {
            if self.sw_deferred_blk_to_hdr.get(&target) != Some(&hpc) {
                if let Some(&thunk) = self.sw_exit_thunks.get(&(hpc, target)) {
                    return thunk;
                }
            }
        }
        self.raw_branch_target_label_from(self.cur_block_pc, target)
    }

    #[inline]
    pub fn blk_body_label(&self, pc: u32) -> LabelId {
        self.blk_body_labels[&pc]
    }

    #[inline]
    pub fn blim_label(&self, pc: u32) -> LabelId {
        self.blim_labels[&pc]
    }

    pub fn blim_hw_label(&mut self, pc: u32) -> LabelId {
        let obj = &mut *self.obj;
        *self.blim_hw_labels.entry(pc).or_insert_with(|| obj.new_label())
    }

    pub fn hw_entry_label(&mut self, pc: u32) -> LabelId {
        let obj = &mut *self.obj;
        *self.hw_entry_labels.entry(pc).or_insert_with(|| obj.new_label())
    }

    pub fn hook_hw_label(&mut self, pc: u32) -> LabelId {
        let obj = &mut *self.obj;
        *self.hook_hw_labels.entry(pc).or_insert_with(|| obj.new_label())
    }

    pub fn tail_label(&mut self, target: u32, noflags: bool) -> LabelId {
        let obj = &mut *self.obj;
        if noflags {
            // Ensure primary entry exists in tail_labels so epilogue emits this target
            self.tail_labels.entry(target).or_insert_with(|| obj.new_label());
            *self.tail_nf_labels.entry(target).or_insert_with(|| obj.new_label())
        } else {
            self.tail_flag_reached.insert(target);
            *self.tail_labels.entry(target).or_insert_with(|| obj.new_label())
        }
    }

    pub fn tail_ind_label(&mut self, noflags: bool) -> LabelId {
        if self.tail_ind_lbl.is_none() {
            self.tail_ind_lbl = Some(self.obj.new_label());
        }
        if noflags {
            if self.tail_ind_nf_lbl.is_none() {
                self.tail_ind_nf_lbl = Some(self.obj.new_label());
            }
            self.tail_ind_nf_lbl.unwrap()
        } else {
            self.tail_ind_flag_reached = true;
            self.tail_ind_lbl.unwrap()
        }
    }

    // -----------------------------------------------------------------------
    // Cold branch helpers (small vs large function range safety)
    // -----------------------------------------------------------------------

    #[inline]
    pub fn append_cold_b_to<E: EmitA64 + ?Sized>(
        out: &mut E,
        obj: &mut A64ObjectBuilder,
        small: bool,
        cond: u32,
        target: LabelId,
    ) {
        if small {
            out.b_cond_lbl(cond, target);
        } else {
            let skip = obj.new_label();
            out.b_cond_lbl(invert_cond(cond), skip);
            out.b_lbl(target);
            out.bind(skip);
        }
    }

    #[inline]
    pub fn append_cold_cbz_to<E: EmitA64 + ?Sized>(
        out: &mut E,
        obj: &mut A64ObjectBuilder,
        small: bool,
        sf: u32,
        rt: u32,
        target: LabelId,
    ) {
        if small {
            out.cbz_lbl(sf, rt, target);
        } else {
            let skip = obj.new_label();
            out.cbnz_lbl(sf, rt, skip);
            out.b_lbl(target);
            out.bind(skip);
        }
    }

    #[inline]
    pub fn append_cold_cbnz_to<E: EmitA64 + ?Sized>(
        out: &mut E,
        obj: &mut A64ObjectBuilder,
        small: bool,
        sf: u32,
        rt: u32,
        target: LabelId,
    ) {
        if small {
            out.cbnz_lbl(sf, rt, target);
        } else {
            let skip = obj.new_label();
            out.cbz_lbl(sf, rt, skip);
            out.b_lbl(target);
            out.bind(skip);
        }
    }

    /// CV-4: Cold branches only exit to out-of-line slow/fault paths and never merge into
    /// fallthrough, so `recent_gpr` and `recent_vfp` remain valid on the hot fallthrough path
    /// (allowing `emit_vfp_fpscr_mode_guard` and cold checks to preserve `recent_vfp` / `CS-1`).
    pub fn emit_cold_b(&mut self, cond: u32, target: LabelId) {
        self.emit_materialize_nzcv();
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;
        self.hw_cond_test = None;
        Self::append_cold_b_to(&mut self.scratch.body, self.obj, self.small_function, cond, target);
    }

    pub fn emit_cold_cbz(&mut self, sf: u32, rt: u32, target: LabelId) {
        self.emit_materialize_nzcv();
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;
        self.hw_cond_test = None;
        Self::append_cold_cbz_to(&mut self.scratch.body, self.obj, self.small_function, sf, rt, target);
    }

    pub fn emit_cold_cbnz(&mut self, sf: u32, rt: u32, target: LabelId) {
        self.emit_materialize_nzcv();
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;
        self.hw_cond_test = None;
        Self::append_cold_cbnz_to(&mut self.scratch.body, self.obj, self.small_function, sf, rt, target);
    }

    /// DA-4b: Snapshot live HW NZCV state when entering a flag-free fast-path memory/VFP check.
    /// Returns `Some` only when `uses_flags && hw_nzcv_valid` (strictly avoiding `hw_nz_valid`-only
    /// ephemeral states where `w24` still carries older C/V).
    #[inline]
    pub fn snapshot_nzcv_for_cold(&self) -> Option<ColdNzcvSave> {
        if self.uses_flags && self.hw_nzcv_valid {
            Some(ColdNzcvSave {
                nzcv_in_hw_only: self.nzcv_in_hw_only,
            })
        } else {
            None
        }
    }

    #[inline]
    pub fn emit_cold_cbz_preserve_nzcv(&mut self, sf: u32, rt: u32, target: LabelId) {
        Self::append_cold_cbz_to(&mut self.scratch.body, self.obj, self.small_function, sf, rt, target);
    }

    #[inline]
    pub fn emit_cold_cbnz_preserve_nzcv(&mut self, sf: u32, rt: u32, target: LabelId) {
        Self::append_cold_cbnz_to(&mut self.scratch.body, self.obj, self.small_function, sf, rt, target);
    }

    /// DA-4b: Bind `done_lbl` after a flag-free fast path without flushing HW NZCV into `w24`.
    #[inline]
    pub fn bind_cold_done_preserve_nzcv(&mut self, done_lbl: LabelId, saved: ColdNzcvSave) {
        self.scratch.body.bind(done_lbl);
        self.clear_recent();
        self.hw_nzcv_valid = true;
        self.hw_nz_valid = false;
        self.nzcv_in_hw_only = saved.nzcv_in_hw_only;
        self.hw_cond_test = None;
    }

    /// DA-4b: Save live HW NZCV into `w24` at `.cold` entry (only when `nzcv_in_hw_only`).
    #[inline]
    pub fn emit_cold_nzcv_entry(&mut self, saved: Option<ColdNzcvSave>) {
        if let Some(s) = saved {
            if s.nzcv_in_hw_only {
                self.scratch.cold.mrs_nzcv(24);
                self.touched_w24 = true;
            }
        }
    }

    /// DA-4b: Restore HW NZCV from `w24` before `.cold` returns to `done_lbl`.
    #[inline]
    pub fn emit_cold_nzcv_exit(&mut self, saved: Option<ColdNzcvSave>) {
        if saved.is_some() {
            self.scratch.cold.msr_nzcv(24);
            self.touched_w24 = true;
        }
    }

    // -----------------------------------------------------------------------
    // NZCV / w24 condition & flag helpers
    // -----------------------------------------------------------------------

    #[inline]
    pub fn emit_materialize_nzcv(&mut self) {
        if self.nzcv_in_hw_only {
            self.scratch.body.mrs_nzcv(24);
            inv_gpr(&mut self.recent_gpr, 24);
            self.touched_w24 = true;
            self.nzcv_in_hw_only = false;
            self.hw_cond_test = None;
        }
    }

    #[inline]
    pub fn emit_sync_hw_nzcv(&mut self) {
        if !self.hw_nzcv_valid {
            self.scratch.body.msr_nzcv(24);
            self.touched_w24 = true;
            self.hw_nzcv_valid = true;
            self.hw_nz_valid = false;
            self.hw_cond_test = None;
        }
    }

    #[inline]
    pub fn emit_sync_hw_cond(&mut self, cond: u32) {
        if !self.hw_nzcv_valid && !(self.hw_nz_valid && matches!(cond, 0 | 1 | 4 | 5)) {
            self.emit_sync_hw_nzcv();
        }
    }

    #[inline]
    pub fn emit_capture_hw_nzcv(&mut self) {
        debug_assert!(self.uses_flags);
        self.hw_nz_valid = false;
        self.hw_cond_test = None;
        if self.in_cond_depth == 0 {
            self.hw_nzcv_valid = true;
            self.nzcv_in_hw_only = true;
        } else {
            self.scratch.body.mrs_nzcv(24);
            self.touched_w24 = true;
            self.hw_nzcv_valid = true;
            self.nzcv_in_hw_only = false;
        }
    }

    /// Branch directly testing ARM32 `cond` (or inverse) on packed NZCV in `w24`.
    /// Precondition: `w24` is already materialized (`!self.nzcv_in_hw_only`).
    pub fn emit_branch_w24_cond(
        &mut self,
        cond: u32,
        target: LabelId,
        invert: bool,
        local_skip: bool,
    ) {
        self.touched_w24 = true;
        self.clear_recent();
        let eff = if invert { cond ^ 1 } else { cond };
        // Single-flag conditions: EQ(0), NE(1), CS(2), CC(3), MI(4), PL(5), VS(6), VC(7)
        if eff <= 7 {
            let (bit, is_nz) = match eff {
                0 => (30u32, true),  // EQ: Z == 1
                1 => (30, false),    // NE: Z == 0
                2 => (29, true),     // CS: C == 1
                3 => (29, false),    // CC: C == 0
                4 => (31, true),     // MI: N == 1
                5 => (31, false),    // PL: N == 0
                6 => (28, true),     // VS: V == 1
                _ => (28, false),    // VC: V == 0
            };
            if local_skip {
                if is_nz {
                    self.scratch.body.tbnz_lbl(24, bit, target);
                } else {
                    self.scratch.body.tbz_lbl(24, bit, target);
                }
            } else {
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
                self.scratch.body.tst_w_imm(24, 1u32 << bit);
                let cc = if is_nz { CC_NE } else { CC_EQ };
                self.scratch.body.b_cond_lbl(cc, target);
            }
            return;
        }
        if eff == 8 || eff == 9 {
            // HI (C & ~Z == 1) / LS (C & ~Z == 0)
            self.scratch.body.bic_w_lsr(9, 24, 24, 1);
            if local_skip {
                if eff == 8 {
                    self.scratch.body.tbnz_lbl(9, 29, target);
                } else {
                    self.scratch.body.tbz_lbl(9, 29, target);
                }
            } else {
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
                self.scratch.body.tst_w_imm(9, 0x2000_0000);
                self.scratch.body.b_cond_lbl(if eff == 8 { CC_NE } else { CC_EQ }, target);
            }
            return;
        }
        if eff == 10 || eff == 11 {
            // GE (N ^ V == 0) / LT (N ^ V == 1)
            self.scratch.body.eor_w_lsl(9, 24, 24, 3);
            if local_skip {
                if eff == 10 {
                    self.scratch.body.tbz_lbl(9, 31, target);
                } else {
                    self.scratch.body.tbnz_lbl(9, 31, target);
                }
            } else {
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
                self.scratch.body.tst_w_imm(9, 0x8000_0000);
                self.scratch.body.b_cond_lbl(if eff == 10 { CC_EQ } else { CC_NE }, target);
            }
            return;
        }
        // GT (12: (N ^ V) | Z == 0) / LE (13: (N ^ V) | Z == 1)
        self.scratch.body.eor_w_lsl(9, 24, 24, 3);
        self.scratch.body.orr_w_lsl(9, 9, 24, 1);
        if local_skip {
            if eff == 12 {
                self.scratch.body.tbz_lbl(9, 31, target);
            } else {
                self.scratch.body.tbnz_lbl(9, 31, target);
            }
        } else {
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            self.scratch.body.tst_w_imm(9, 0x8000_0000);
            self.scratch.body.b_cond_lbl(if eff == 12 { CC_EQ } else { CC_NE }, target);
        }
    }

    /// Prepare hardware NZCV so `(true_cc, false_cc)` reflects ARM32 `cond` without `msr nzcv, x24`.
    pub fn emit_cond_to_hw_cc(&mut self, cond: u32) -> (u32, u32) {
        if self.hw_nzcv_valid || (self.hw_nz_valid && matches!(cond, 0 | 1 | 4 | 5)) {
            return (cond, invert_cond(cond));
        }
        // BH1b: Deduplicate consecutive `emit_cond_to_hw_cc` calls on the same ARM32 condition
        // pair (e.g. `MOVGE` + `MOVLT` / `VMOVGT` + `VMOVLE`) while HW NZCV and `w24` remain untouched.
        let pair = cond >> 1;
        if let Some((cached_pair, even_cc, odd_cc)) = self.hw_cond_test {
            if cached_pair == pair {
                return if (cond & 1) == 0 {
                    (even_cc, odd_cc)
                } else {
                    (odd_cc, even_cc)
                };
            }
        }
        self.touched_w24 = true;
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;
        self.hw_cond_test = None;
        inv_gpr(&mut self.recent_gpr, 9);
        let (true_cc, false_cc) = if cond <= 7 {
            let (bit, is_nz) = match cond {
                0 => (30u32, true),
                1 => (30, false),
                2 => (29, true),
                3 => (29, false),
                4 => (31, true),
                5 => (31, false),
                6 => (28, true),
                _ => (28, false),
            };
            self.scratch.body.tst_w_imm(24, 1u32 << bit);
            if is_nz { (CC_NE, CC_EQ) } else { (CC_EQ, CC_NE) }
        } else if cond == 8 || cond == 9 {
            self.scratch.body.bic_w_lsr(9, 24, 24, 1);
            self.scratch.body.tst_w_imm(9, 0x2000_0000);
            if cond == 8 { (CC_NE, CC_EQ) } else { (CC_EQ, CC_NE) }
        } else if cond == 10 || cond == 11 {
            self.scratch.body.eor_w_lsl(9, 24, 24, 3);
            self.scratch.body.tst_w_imm(9, 0x8000_0000);
            if cond == 10 { (CC_EQ, CC_NE) } else { (CC_NE, CC_EQ) }
        } else {
            self.scratch.body.eor_w_lsl(9, 24, 24, 3);
            self.scratch.body.orr_w_lsl(9, 9, 24, 1);
            self.scratch.body.tst_w_imm(9, 0x8000_0000);
            if cond == 12 { (CC_EQ, CC_NE) } else { (CC_NE, CC_EQ) }
        };
        if self.in_cond_depth == 0 {
            let (even_cc, odd_cc) = if (cond & 1) == 0 {
                (true_cc, false_cc)
            } else {
                (false_cc, true_cc)
            };
            self.hw_cond_test = Some((pair, even_cc, odd_cc));
        }
        (true_cc, false_cc)
    }

    // -----------------------------------------------------------------------
    // Guest GPR / VFP load, store, promotion, flush, reload
    // -----------------------------------------------------------------------

    #[inline]
    pub fn invalidate_rcache_reg(&mut self, index: u8) {
        if let Some((rn, _)) = self.rcache {
            if rn == index {
                self.rcache = None;
            }
        }
        if let Some((rn, _)) = self.wcache {
            if rn == index {
                self.wcache = None;
                self.wcache_gen_stamped = false;
            }
        }
    }

    pub fn clear_mem_caches(&mut self) {
        self.rcache = None;
        self.wcache = None;
        self.wcache_gen_stamped = false;
    }

    /// Shift both `rcache` and `wcache` across an unconditional `rn += signed_imm`
    /// (`signed_imm` in `-4095..=4095`), invalidating any cache whose new offset leaves `-4095..=4095`.
    pub fn shift_caches_on_rn_delta(&mut self, rn: u8, signed_imm: i32) {
        if let Some((rc_rn, rc_off)) = self.rcache {
            if rc_rn == rn {
                let noff = rc_off - signed_imm;
                self.rcache = if (-4095..=4095).contains(&noff) { Some((rn, noff)) } else { None };
            }
        }
        if let Some((wc_rn, wc_off)) = self.wcache {
            if wc_rn == rn {
                let noff = wc_off - signed_imm;
                if (-4095..=4095).contains(&noff) {
                    self.wcache = Some((rn, noff));
                } else {
                    self.wcache = None;
                    self.wcache_gen_stamped = false;
                }
            }
        }
    }

    #[inline]
    pub fn is_promoted_host_gpr(&self, h: u8) -> bool {
        h < 29 && (self.promoted_host_mask & (1u32 << h)) != 0
    }

    /// CW-1: Snapshot `recent_gpr`/`recent_vfp` entries guaranteed to survive BOTH hot and cold
    /// memory-op paths with zero `.cold` code: `WZR` (31), callee-saved promoted GPRs
    /// (`19 | 25..=28`), and callee-saved VFP registers (`s8..=s15`).
    #[inline]
    pub fn snapshot_callee_saved_recent(&self) -> ([u8; 15], [u8; 32]) {
        let mut g = [0xFFu8; 15];
        let abi_v4 = self.is_abi_v4();
        for (i, &h) in self.recent_gpr.iter().enumerate() {
            let cs = if abi_v4 {
                matches!(h, 19 | 20 | 23 | 25..=28)
            } else {
                matches!(h, 19 | 25..=28)
            };
            if h == 31 || (cs && self.is_promoted_host_gpr(h)) {
                g[i] = h;
            }
        }
        let mut v = [0xFFu8; 32];
        for (i, &s) in self.recent_vfp.iter().enumerate() {
            if (8..=15).contains(&s) {
                v[i] = s;
            }
        }
        (g, v)
    }

    #[inline]
    pub fn restore_callee_saved_recent(&mut self, saved: ([u8; 15], [u8; 32])) {
        if self.in_cond_depth != 0 {
            return;
        }
        for (i, &h) in saved.0.iter().enumerate() {
            if h != 0xFF && self.recent_gpr[i] == 0xFF {
                self.recent_gpr[i] = h;
            }
        }
        for (i, &s) in saved.1.iter().enumerate() {
            if s != 0xFF && self.recent_vfp[i] == 0xFF {
                self.recent_vfp[i] = s;
            }
        }
    }

    /// CW-1: Load/reuse a memory-store value register (`STR`/`STRB`/`STRH` Rt operand).
    /// Unlike `reg_or_load_ro`, returning `WZR` (31) directly is always valid for `STR*`/`mov_w`,
    /// eliminating `mov w2, wzr` before storing zeroed unpromoted guest registers.
    pub fn reg_or_load_store_src(
        &mut self,
        scratch_w: u32,
        index: u8,
        pc: u32,
        allow_w0: bool,
        allow_w12: bool,
        allow_w14: bool,
    ) -> u32 {
        if index < 15 {
            if let Some(h) = self.plan.reg_map[index as usize] {
                return h as u32;
            }
            let prev = self.recent_gpr[index as usize];
            if prev == 31
                || (allow_w0 && prev == 0)
                || (allow_w14 && prev == 14)
                || (allow_w12 && prev == 12)
                || self.is_promoted_host_gpr(prev)
            {
                return prev as u32;
            }
            if prev != 0xFF {
                if prev as u32 != scratch_w {
                    self.hot().mov_w(scratch_w, prev as u32);
                }
                return scratch_w;
            }
        }
        self.emit_load_guest_reg(scratch_w, index, pc);
        scratch_w
    }

    pub fn emit_load_guest_reg(&mut self, wreg: u32, index: u8, pc: u32) {
        if index == 15 {
            self.hot().load_u32(wreg, pc.wrapping_add(8));
        } else if let Some(h) = self.plan.reg_map[index as usize] {
            if wreg != h as u32 {
                self.hot().mov_w(wreg, h as u32);
            }
        } else {
            self.hot().ldr_w(wreg, 21, OFF_STATE_R + (index as u32) * 4);
        }
    }

    pub fn emit_store_guest_reg(&mut self, wreg: u32, index: u8) {
        self.invalidate_rcache_reg(index);
        if let Some(h) = self.plan.reg_map[index as usize] {
            if wreg != h as u32 {
                self.hot().mov_w(h as u32, wreg);
            }
        } else {
            self.hot().str_w(wreg, 21, OFF_STATE_R + (index as u32) * 4);
        }
    }

    pub fn reg_or_load(&mut self, scratch_w: u32, index: u8, pc: u32) -> u32 {
        if index < 15 {
            if let Some(h) = self.plan.reg_map[index as usize] {
                return h as u32;
            }
            let prev = self.recent_gpr[index as usize];
            if prev != 0xFF {
                if prev as u32 != scratch_w {
                    self.hot().mov_w(scratch_w, prev as u32);
                }
                return scratch_w;
            }
        }
        self.emit_load_guest_reg(scratch_w, index, pc);
        scratch_w
    }

    /// AV3 + BC2: Like `reg_or_load`, but returns `w0` or `w14` directly without `mov` when
    /// `recent_gpr[index]` is `0` or `14`. Safe for callers that consume operands before writing `w0`/`w14`.
    pub fn reg_or_load_ro(&mut self, scratch_w: u32, index: u8, pc: u32) -> u32 {
        if index < 15 {
            if let Some(h) = self.plan.reg_map[index as usize] {
                return h as u32;
            }
            let prev = self.recent_gpr[index as usize];
            if prev == 0 || prev == 14 || self.is_promoted_host_gpr(prev) {
                return prev as u32;
            }
            if prev != 0xFF {
                if prev as u32 != scratch_w {
                    self.hot().mov_w(scratch_w, prev as u32);
                }
                return scratch_w;
            }
        }
        self.emit_load_guest_reg(scratch_w, index, pc);
        scratch_w
    }

    /// BD1: Like `reg_or_load_ro`, returning `w14` directly without `mov` (never `w0`, for
    /// uncached writes where `emit_write_page_resolve` uses `x0` as `fp_scratch`).
    pub fn reg_or_load_ro_w14(&mut self, scratch_w: u32, index: u8, pc: u32) -> u32 {
        if index < 15 {
            if let Some(h) = self.plan.reg_map[index as usize] {
                return h as u32;
            }
            let prev = self.recent_gpr[index as usize];
            if prev == 14 || self.is_promoted_host_gpr(prev) {
                return prev as u32;
            }
            if prev != 0xFF {
                if prev as u32 != scratch_w {
                    self.hot().mov_w(scratch_w, prev as u32);
                }
                return scratch_w;
            }
        }
        self.emit_load_guest_reg(scratch_w, index, pc);
        scratch_w
    }

    /// BC2: Like `reg_or_load_ro`, also returning `w12` directly without `mov` for single-op
    /// consumers that read all operands before writing `w12` (eliminating `mov w9, w12` on
    /// chained unpromoted ALU ops).
    pub fn reg_or_load_ro_w12(&mut self, scratch_w: u32, index: u8, pc: u32) -> u32 {
        if index < 15 {
            if let Some(h) = self.plan.reg_map[index as usize] {
                return h as u32;
            }
            let prev = self.recent_gpr[index as usize];
            if prev == 0 || prev == 14 || prev == 12 || self.is_promoted_host_gpr(prev) {
                return prev as u32;
            }
            if prev != 0xFF {
                if prev as u32 != scratch_w {
                    self.hot().mov_w(scratch_w, prev as u32);
                }
                return scratch_w;
            }
        }
        self.emit_load_guest_reg(scratch_w, index, pc);
        scratch_w
    }

    /// BC2: Load two read-only guest GPRs into `(s0, s1)` without letting loading the first
    /// operand clobber the second operand's `recent_gpr` slot (optionally returning `w12` directly
    /// when `allow_w12` is true and the consumer reads both operands before writing `w12`).
    pub fn reg_or_load_ro2(
        &mut self,
        s0: u32,
        r0: u8,
        s1: u32,
        r1: u8,
        allow_w12: bool,
        pc: u32,
    ) -> (u32, u32) {
        let r1_in_s0 = r1 < 15
            && self.plan.reg_map[r1 as usize].is_none()
            && self.recent_gpr[r1 as usize] as u32 == s0;
        let r0_in_s1 = r0 < 15
            && self.plan.reg_map[r0 as usize].is_none()
            && self.recent_gpr[r0 as usize] as u32 == s1;
        if r1_in_s0 && !r0_in_s1 {
            let v1 = if allow_w12 {
                self.reg_or_load_ro_w12(s1, r1, pc)
            } else {
                self.reg_or_load_ro(s1, r1, pc)
            };
            let v0 = if allow_w12 {
                self.reg_or_load_ro_w12(s0, r0, pc)
            } else {
                self.reg_or_load_ro(s0, r0, pc)
            };
            (v0, v1)
        } else {
            let v0 = if allow_w12 {
                self.reg_or_load_ro_w12(s0, r0, pc)
            } else {
                self.reg_or_load_ro(s0, r0, pc)
            };
            let v1 = if allow_w12 {
                self.reg_or_load_ro_w12(s1, r1, pc)
            } else {
                self.reg_or_load_ro(s1, r1, pc)
            };
            (v0, v1)
        }
    }

    /// BC2: Load three read-only guest GPRs `(r0, r1, r2)` into distinct scratches `(s0, s1, s2)`
    /// (typically `9, 10, 11`), preserving `recent_gpr` across the three loads and letting `r2`
    /// (`ra`) stay directly in `w12` when `allow_r2_w12` is true (e.g. `SMLAxy`/`SMLAWy`/`MLA`/`MLS`).
    pub fn reg_or_load_ro3(
        &mut self,
        s0: u32,
        r0: u8,
        s1: u32,
        r1: u8,
        s2: u32,
        r2: u8,
        allow_r2_w12: bool,
        pc: u32,
    ) -> (u32, u32, u32) {
        let r2_direct_12 = allow_r2_w12
            && r2 < 15
            && self.plan.reg_map[r2 as usize].is_none()
            && self.recent_gpr[r2 as usize] == 12;
        if r2_direct_12 {
            let (v0, v1) = self.reg_or_load_ro2(s0, r0, s1, r1, false, pc);
            return (v0, v1, 12);
        }
        let r2_in_s01 = r2 < 15
            && self.plan.reg_map[r2 as usize].is_none()
            && (self.recent_gpr[r2 as usize] as u32 == s0 || self.recent_gpr[r2 as usize] as u32 == s1);
        let r01_in_s2 = (r0 < 15 && self.plan.reg_map[r0 as usize].is_none() && self.recent_gpr[r0 as usize] as u32 == s2)
            || (r1 < 15 && self.plan.reg_map[r1 as usize].is_none() && self.recent_gpr[r1 as usize] as u32 == s2);
        if r2_in_s01 && !r01_in_s2 {
            let v2 = self.reg_or_load_ro(s2, r2, pc);
            let (v0, v1) = self.reg_or_load_ro2(s0, r0, s1, r1, false, pc);
            (v0, v1, v2)
        } else {
            let (v0, v1) = self.reg_or_load_ro2(s0, r0, s1, r1, false, pc);
            let v2 = self.reg_or_load_ro(s2, r2, pc);
            (v0, v1, v2)
        }
    }

    /// BC2: Pick `w14` or `w0` for an unpromoted non-writeback load destination so two back-to-back
    /// unpromoted loads stay live simultaneously in `(w14, w0)` across `try_emit_cached_read` /
    /// `emit_fast_read` (`RcRd*`, `Rd*`, and `cs_shard_wrappers` all preserve `w14`).
    #[inline]
    pub fn pick_load_dst_scratch(&self, rd: u8) -> u32 {
        if rd < 15 {
            if let Some(h) = self.plan.reg_map[rd as usize] {
                return h as u32;
            }
        }
        let w14_busy = self
            .recent_gpr
            .iter()
            .enumerate()
            .any(|(r, &h)| r != rd as usize && h == 14);
        if w14_busy { 0 } else { 14 }
    }

    #[inline]
    pub fn dst_reg(&self, scratch_w: u32, index: u8) -> u32 {
        if index < 15 {
            if let Some(h) = self.plan.reg_map[index as usize] {
                return h as u32;
            }
        }
        scratch_w
    }

    #[inline]
    pub fn commit_dst(&mut self, dst_w: u32, index: u8) {
        self.invalidate_rcache_reg(index);
        if index < 15 && self.plan.reg_map[index as usize].is_none() {
            self.hot().str_w(dst_w, 21, OFF_STATE_R + (index as u32) * 4);
        }
    }

    /// CS-2: Like `vfp_or_load`, returning any live `recent_vfp` register directly without `fmov`
    /// for read-only consumers that do not clobber the returned register before reading it.
    pub fn vfp_or_load_ro(&mut self, scratch_s: u32, lane: u8) -> u32 {
        if let Some(p) = self.plan.vfp_map[lane as usize] {
            return p as u32;
        }
        let prev = self.recent_vfp[lane as usize];
        if prev != 0xFF {
            return prev as u32;
        }
        let greg = self.guest_base_reg();
        self.hot().ldr_s(scratch_s, greg, OFF_GUEST_VFP + (lane as u32) * 4);
        scratch_s
    }

    pub fn vfp_or_load(&mut self, scratch_s: u32, lane: u8) -> u32 {
        if let Some(p) = self.plan.vfp_map[lane as usize] {
            return p as u32;
        }
        let prev = self.recent_vfp[lane as usize];
        if prev != 0xFF {
            if prev as u32 != scratch_s {
                self.hot().fmov_s(scratch_s, prev as u32);
            }
            return scratch_s;
        }
        let greg = self.guest_base_reg();
        self.hot().ldr_s(scratch_s, greg, OFF_GUEST_VFP + (lane as u32) * 4);
        scratch_s
    }

    pub fn vfp_load_pair(&mut self, left: u8, right: u8) -> (u32, u32) {
        let lp = self.plan.vfp_map[left as usize];
        let rp = self.plan.vfp_map[right as usize];
        if let (Some(l), Some(r)) = (lp, rp) {
            return (l as u32, r as u32);
        }
        if let Some(l) = lp {
            return (l as u32, self.vfp_or_load(1, right));
        }
        if let Some(r) = rp {
            return (self.vfp_or_load(0, left), r as u32);
        }
        if left == right {
            let s = self.vfp_or_load(0, left);
            return (s, s);
        }
        let greg = self.guest_base_reg();
        let l_prev = self.recent_vfp[left as usize];
        let r_prev = self.recent_vfp[right as usize];
        if l_prev != 0xFF || r_prev != 0xFF {
            if l_prev == 1 && r_prev == 0 {
                return (1, 0);
            }
            if r_prev == 0 {
                if l_prev != 0xFF {
                    if l_prev == 1 {
                        return (1, 0);
                    }
                    self.hot().fmov_s(1, l_prev as u32);
                    return (1, 0);
                }
                self.hot().ldr_s(1, greg, OFF_GUEST_VFP + (left as u32) * 4);
                return (1, 0);
            }
            let ls = if l_prev != 0xFF {
                if l_prev == 0 || l_prev == 1 || l_prev >= 5 {
                    l_prev as u32
                } else {
                    self.hot().fmov_s(0, l_prev as u32);
                    0
                }
            } else {
                self.hot().ldr_s(0, greg, OFF_GUEST_VFP + (left as u32) * 4);
                0
            };
            let rs = if r_prev != 0xFF {
                if (r_prev == 0 || r_prev == 1 || r_prev >= 5) && r_prev as u32 != ls {
                    r_prev as u32
                } else {
                    let dst = if ls == 1 { 0 } else { 1 };
                    self.hot().fmov_s(dst, r_prev as u32);
                    dst
                }
            } else {
                let dst = if ls == 1 { 0 } else { 1 };
                self.hot().ldr_s(dst, greg, OFF_GUEST_VFP + (right as u32) * 4);
                dst
            };
            return (ls, rs);
        }
        if right == left + 1 {
            self.hot().ldp_s(0, 1, greg, (OFF_GUEST_VFP + (left as u32) * 4) as i32);
        } else if left == right + 1 {
            self.hot().ldp_s(1, 0, greg, (OFF_GUEST_VFP + (right as u32) * 4) as i32);
        } else {
            self.hot().ldr_s(0, greg, OFF_GUEST_VFP + (left as u32) * 4);
            self.hot().ldr_s(1, greg, OFF_GUEST_VFP + (right as u32) * 4);
        }
        (0, 1)
    }

    pub fn emit_paired_gpr_ops<E: EmitA64 + ?Sized>(out: &mut E, items: &[(u8, u8)], is_load: bool) {
        let mut i = 0;
        let n = items.len();
        while i < n {
            let (r0, h0) = items[i];
            let off = (OFF_STATE_R + (r0 as u32) * 4) as i32;
            if i + 1 < n && items[i + 1].0 == r0 + 1 {
                let h1 = items[i + 1].1;
                if is_load { out.ldp_w(h0 as u32, h1 as u32, 21, off); }
                else { out.stp_w(h0 as u32, h1 as u32, 21, off); }
                i += 2;
            } else {
                if is_load { out.ldr_w(h0 as u32, 21, off as u32); }
                else { out.str_w(h0 as u32, 21, off as u32); }
                i += 1;
            }
        }
    }

    pub fn emit_paired_vfp_ops<E: EmitA64 + ?Sized>(
        out: &mut E,
        items: &[(u8, u8)],
        is_load: bool,
        guest_reg: u32,
    ) {
        let mut i = 0;
        let n = items.len();
        while i < n {
            let (l0, s0) = items[i];
            let off = (OFF_GUEST_VFP + (l0 as u32) * 4) as i32;
            if i + 1 < n && items[i + 1].0 == l0 + 1 {
                let s1 = items[i + 1].1;
                if is_load { out.ldp_s(s0 as u32, s1 as u32, guest_reg, off); }
                else { out.stp_s(s0 as u32, s1 as u32, guest_reg, off); }
                i += 2;
            } else {
                if is_load { out.ldr_s(s0 as u32, guest_reg, off as u32); }
                else { out.str_s(s0 as u32, guest_reg, off as u32); }
                i += 1;
            }
        }
    }

    pub fn flush_promoted_gpr_items(&self, mask: u16) -> Vec<(u8, u8)> {
        let mut v = Vec::new();
        for r in 0..15u8 {
            if (mask & (1u16 << r)) != 0 {
                if let Some(h) = self.plan.reg_map[r as usize] {
                    v.push((r, h));
                }
            }
        }
        v
    }

    pub fn reload_promoted_gpr_items(&self, mask: u16) -> Vec<(u8, u8)> {
        self.flush_promoted_gpr_items(mask)
    }

    pub fn flush_promoted_vfp_items(&self, mask: u32) -> Vec<(u8, u8)> {
        let mut v = Vec::new();
        for l in 0..32u8 {
            if (mask & (1u32 << l)) != 0 {
                if let Some(s) = self.plan.vfp_map[l as usize] {
                    v.push((l, s));
                }
            }
        }
        v
    }

    pub fn emit_flush_promoted_regs_to<E: EmitA64 + ?Sized>(&self, out: &mut E) {
        let items = self.flush_promoted_gpr_items(self.written_promoted_gprs);
        Self::emit_paired_gpr_ops(out, &items, false);
    }

    pub fn emit_reload_promoted_regs_to<E: EmitA64 + ?Sized>(&self, out: &mut E) {
        let items = self.reload_promoted_gpr_items(0x7FFF);
        Self::emit_paired_gpr_ops(out, &items, true);
    }

    pub fn emit_flush_promoted_vfp_to<E: EmitA64 + ?Sized>(&self, out: &mut E) {
        let items = self.flush_promoted_vfp_items(self.written_promoted_vfp);
        Self::emit_paired_vfp_ops(out, &items, false, self.guest_base_reg());
    }

    pub fn emit_reload_promoted_vfp_to<E: EmitA64 + ?Sized>(&self, out: &mut E) {
        let items = self.flush_promoted_vfp_items(0xFFFF_FFFF);
        Self::emit_paired_vfp_ops(out, &items, true, self.guest_base_reg());
    }

    pub fn emit_flush_gpr_subset_to(&mut self, mask: u16, include_cs: bool, to_cold: bool) {
        let mut eff = mask & self.written_promoted_gprs;
        if include_cs {
            for &(r, _) in &self.csgpr_items {
                if (self.written_promoted_gprs & (1 << r)) != 0 {
                    eff |= 1 << r;
                }
            }
        }
        let items = self.flush_promoted_gpr_items(eff);
        if to_cold {
            Self::emit_paired_gpr_ops(&mut self.scratch.cold, &items, false);
        } else {
            Self::emit_paired_gpr_ops(&mut self.scratch.body, &items, false);
        }
    }

    pub fn emit_flush_gpr_subset(&mut self, mask: u16, include_cs: bool) {
        self.emit_flush_gpr_subset_to(mask, include_cs, false);
    }

    pub fn emit_reload_gpr_subset(&mut self, mask: u16, include_cs: bool) {
        let mut eff = mask;
        if include_cs {
            for &(r, _) in &self.csgpr_items {
                eff |= 1 << r;
            }
        }
        let items = self.reload_promoted_gpr_items(eff);
        Self::emit_paired_gpr_ops(&mut self.scratch.body, &items, true);
    }

    pub fn emit_flush_vfp_subset_to(&mut self, mask: u32, include_cs: bool, to_cold: bool) {
        let mut eff = mask & self.written_promoted_vfp;
        if include_cs {
            for &(l, _) in &self.csvfp_items {
                if (self.written_promoted_vfp & (1 << l)) != 0 {
                    eff |= 1 << l;
                }
            }
        }
        let items = self.flush_promoted_vfp_items(eff);
        let greg = self.guest_base_reg();
        if to_cold {
            Self::emit_paired_vfp_ops(&mut self.scratch.cold, &items, false, greg);
        } else {
            Self::emit_paired_vfp_ops(&mut self.scratch.body, &items, false, greg);
        }
    }

    pub fn emit_flush_vfp_subset(&mut self, mask: u32, include_cs: bool) {
        self.emit_flush_vfp_subset_to(mask, include_cs, false);
    }

    pub fn emit_reload_vfp_subset(&mut self, mask: u32, include_cs: bool) {
        let mut eff = mask;
        if include_cs {
            for &(l, _) in &self.csvfp_items {
                eff |= 1 << l;
            }
        }
        let items = self.flush_promoted_vfp_items(eff);
        let greg = self.guest_base_reg();
        Self::emit_paired_vfp_ops(&mut self.scratch.body, &items, true, greg);
    }

    pub fn emit_cold_b_to_cold(&mut self, cond: u32, target: LabelId) {
        Self::append_cold_b_to(&mut self.scratch.cold, self.obj, self.small_function, cond, target);
    }

    pub fn emit_cold_cbz_to_cold(&mut self, sf: u32, rt: u32, target: LabelId) {
        Self::append_cold_cbz_to(&mut self.scratch.cold, self.obj, self.small_function, sf, rt, target);
    }

    pub fn emit_cold_cbnz_to_cold(&mut self, sf: u32, rt: u32, target: LabelId) {
        Self::append_cold_cbnz_to(&mut self.scratch.cold, self.obj, self.small_function, sf, rt, target);
    }

    #[inline]
    pub fn paired_ops_len(items: &[(u8, u8)]) -> usize {
        let mut i = 0;
        let mut c = 0;
        while i < items.len() {
            if i + 1 < items.len() && items[i + 1].0 == items[i].0 + 1 {
                i += 2;
            } else {
                i += 1;
            }
            c += 1;
        }
        c
    }

    pub fn emit_cs_flush_call_to(&mut self, to_cold: bool) {
        if self.in_frameless {
            return;
        }
        let v_items: Vec<(u8, u8)> = self
            .csvfp_items
            .iter()
            .copied()
            .filter(|&(l, _)| (self.written_promoted_vfp & (1 << l)) != 0)
            .collect();
        let g_items: Vec<(u8, u8)> = self
            .csgpr_items
            .iter()
            .copied()
            .filter(|&(r, _)| (self.written_promoted_gprs & (1 << r)) != 0)
            .collect();
        let total_ops = Self::paired_ops_len(&v_items) + Self::paired_ops_len(&g_items);
        if total_ops == 0 {
            return;
        }
        let max_inline = if to_cold { 1 } else { 2 };
        let greg = self.guest_base_reg();
        if total_ops <= max_inline {
            if to_cold {
                Self::emit_paired_vfp_ops(&mut self.scratch.cold, &v_items, false, greg);
                Self::emit_paired_gpr_ops(&mut self.scratch.cold, &g_items, false);
            } else {
                Self::emit_paired_vfp_ops(&mut self.scratch.body, &v_items, false, greg);
                Self::emit_paired_gpr_ops(&mut self.scratch.body, &g_items, false);
                self.clear_recent();
            }
            return;
        }
        let has_v = !v_items.is_empty();
        let has_g = !g_items.is_empty();
        let lbl = if has_v && has_g {
            self.used_cs_flush = true;
            self.used_csgpr_flush = true;
            self.cs_flush_lbl
        } else if has_v {
            self.used_csvfp_flush = true;
            self.csvfp_flush_lbl
        } else {
            self.used_csgpr_flush = true;
            self.csgpr_flush_lbl
        };
        if to_cold {
            self.scratch.cold.bl_lbl(lbl);
        } else {
            self.scratch.body.bl_lbl(lbl);
            self.clear_recent();
        }
    }

    pub fn emit_cs_reload_call_to(&mut self, to_cold: bool) {
        if self.in_frameless {
            return;
        }
        let total_ops = Self::paired_ops_len(&self.csvfp_items) + Self::paired_ops_len(&self.csgpr_items);
        if total_ops == 0 {
            return;
        }
        let max_inline = if to_cold { 1 } else { 2 };
        let greg = self.guest_base_reg();
        if total_ops <= max_inline {
            if to_cold {
                Self::emit_paired_vfp_ops(&mut self.scratch.cold, &self.csvfp_items, true, greg);
                Self::emit_paired_gpr_ops(&mut self.scratch.cold, &self.csgpr_items, true);
            } else {
                Self::emit_paired_vfp_ops(&mut self.scratch.body, &self.csvfp_items, true, greg);
                Self::emit_paired_gpr_ops(&mut self.scratch.body, &self.csgpr_items, true);
                self.clear_recent();
            }
            return;
        }
        let lbl = if self.has_csvfp && self.has_csgpr {
            self.used_cs_reload = true;
            self.used_csgpr_reload = true;
            self.cs_reload_lbl
        } else if self.has_csvfp {
            self.used_csvfp_reload = true;
            self.csvfp_reload_lbl
        } else {
            self.used_csgpr_reload = true;
            self.csgpr_reload_lbl
        };
        if to_cold {
            self.scratch.cold.bl_lbl(lbl);
        } else {
            self.scratch.body.bl_lbl(lbl);
            self.clear_recent();
        }
    }

    pub fn emit_csgpr_flush_call_to(&mut self, to_cold: bool) {
        if self.in_frameless { return; }
        let g_items: Vec<(u8, u8)> = self
            .csgpr_items
            .iter()
            .copied()
            .filter(|&(r, _)| (self.written_promoted_gprs & (1 << r)) != 0)
            .collect();
        let ops = Self::paired_ops_len(&g_items);
        if ops == 0 { return; }
        let max_inline = if to_cold { 1 } else { 2 };
        if ops <= max_inline {
            if to_cold {
                Self::emit_paired_gpr_ops(&mut self.scratch.cold, &g_items, false);
            } else {
                Self::emit_paired_gpr_ops(&mut self.scratch.body, &g_items, false);
                self.clear_recent();
            }
            return;
        }
        self.used_csgpr_flush = true;
        if to_cold { self.scratch.cold.bl_lbl(self.csgpr_flush_lbl); }
        else { self.scratch.body.bl_lbl(self.csgpr_flush_lbl); self.clear_recent(); }
    }

    pub fn emit_csgpr_reload_call_to(&mut self, to_cold: bool) {
        if self.in_frameless || !self.has_csgpr { return; }
        let ops = Self::paired_ops_len(&self.csgpr_items);
        let max_inline = if to_cold { 1 } else { 2 };
        if ops <= max_inline {
            if to_cold {
                Self::emit_paired_gpr_ops(&mut self.scratch.cold, &self.csgpr_items, true);
            } else {
                Self::emit_paired_gpr_ops(&mut self.scratch.body, &self.csgpr_items, true);
                self.clear_recent();
            }
            return;
        }
        self.used_csgpr_reload = true;
        if to_cold { self.scratch.cold.bl_lbl(self.csgpr_reload_lbl); }
        else { self.scratch.body.bl_lbl(self.csgpr_reload_lbl); self.clear_recent(); }
    }

    pub fn emit_csvfp_flush_call_to(&mut self, to_cold: bool) {
        if self.in_frameless { return; }
        let v_items: Vec<(u8, u8)> = self
            .csvfp_items
            .iter()
            .copied()
            .filter(|&(l, _)| (self.written_promoted_vfp & (1 << l)) != 0)
            .collect();
        let ops = Self::paired_ops_len(&v_items);
        if ops == 0 { return; }
        let max_inline = if to_cold { 1 } else { 2 };
        let greg = self.guest_base_reg();
        if ops <= max_inline {
            if to_cold {
                Self::emit_paired_vfp_ops(&mut self.scratch.cold, &v_items, false, greg);
            } else {
                Self::emit_paired_vfp_ops(&mut self.scratch.body, &v_items, false, greg);
                self.clear_recent();
            }
            return;
        }
        self.used_csvfp_flush = true;
        if to_cold { self.scratch.cold.bl_lbl(self.csvfp_flush_lbl); }
        else { self.scratch.body.bl_lbl(self.csvfp_flush_lbl); self.clear_recent(); }
    }

    pub fn emit_csvfp_reload_call_to(&mut self, to_cold: bool) {
        if self.in_frameless || !self.has_csvfp { return; }
        let ops = Self::paired_ops_len(&self.csvfp_items);
        let max_inline = if to_cold { 1 } else { 2 };
        let greg = self.guest_base_reg();
        if ops <= max_inline {
            if to_cold {
                Self::emit_paired_vfp_ops(&mut self.scratch.cold, &self.csvfp_items, true, greg);
            } else {
                Self::emit_paired_vfp_ops(&mut self.scratch.body, &self.csvfp_items, true, greg);
                self.clear_recent();
            }
            return;
        }
        self.used_csvfp_reload = true;
        if to_cold { self.scratch.cold.bl_lbl(self.csvfp_reload_lbl); }
        else { self.scratch.body.bl_lbl(self.csvfp_reload_lbl); self.clear_recent(); }
    }

    pub fn emit_flush_flags_raw<E: EmitA64 + ?Sized>(out: &mut E, flag_off: u32) {
        out.rbit_w(11, 24);
        out.movz_w(13, 0x4081, 0);
        out.movk_w(13, 0x20, 16);
        out.mul_w(11, 11, 13);
        out.and_w_imm(11, 11, 0x0101_0101);
        out.str_w(11, 21, flag_off);
    }

    pub fn emit_reload_flags_raw<E: EmitA64 + ?Sized>(out: &mut E, flag_off: u32) {
        out.ldr_w(11, 21, flag_off);
        out.movz_w(13, 0x2010, 0);
        out.movk_w(13, 0x8040, 16);
        out.mul_w(24, 11, 13);
        out.and_w_imm(24, 24, 0xF000_0000);
    }

    pub fn emit_flush_flags(&mut self, to_cold: bool) {
        if !self.uses_flags {
            return;
        }
        self.touched_w24 = true;
        let flag_off = self.flag_n_off();
        if to_cold {
            Self::emit_flush_flags_raw(&mut self.scratch.cold, flag_off);
        } else {
            self.emit_materialize_nzcv();
            self.clear_mem_caches();
            Self::emit_flush_flags_raw(&mut self.scratch.body, flag_off);
            inv_gpr(&mut self.recent_gpr, 11);
            inv_gpr(&mut self.recent_gpr, 13);
        }
    }

    pub fn emit_reload_flags(&mut self, to_cold: bool) {
        if !self.uses_flags {
            return;
        }
        self.touched_w24 = true;
        let flag_off = self.flag_n_off();
        if to_cold {
            Self::emit_reload_flags_raw(&mut self.scratch.cold, flag_off);
        } else {
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            self.nzcv_in_hw_only = false;
            self.hw_cond_test = None;
            self.clear_mem_caches();
            Self::emit_reload_flags_raw(&mut self.scratch.body, flag_off);
            inv_gpr(&mut self.recent_gpr, 11);
            inv_gpr(&mut self.recent_gpr, 13);
        }
    }

    pub fn callee_needs_flags(&self, target: u32) -> bool {
        if !self.uses_flags {
            return false;
        }
        if self.ctx.cfg.block_entry_hooks {
            return true;
        }
        self.ctx
            .callee_flags
            .map_or(true, |cf| cf.entry_live.get(&target).copied().unwrap_or(0xF) != 0)
    }

    pub fn callee_reads_flags(&self, target: u32) -> bool {
        if !self.uses_flags {
            return false;
        }
        if self.ctx.cfg.block_entry_hooks {
            return true;
        }
        self.ctx
            .callee_flags
            .map_or(true, |cf| cf.entry_reads.get(&target).copied().unwrap_or(0xF) != 0)
    }

    pub fn fault_epilogue_label(&mut self) -> LabelId {
        let w24_clean_untouched = self.entry_flags_dead
            && !self.touched_w24
            && !self.nzcv_in_hw_only
            && !self.dirty_in.get(&self.cur_block_pc).copied().unwrap_or(true);
        if self.uses_flags
            && !self.ctx.cfg.block_entry_hooks
            && (!self.flags_dirty_in_block || w24_clean_untouched)
        {
            self.epi_nf_reached = true;
            self.epi_nf_lbl
        } else {
            self.epi_reached = true;
            self.epi_lbl
        }
    }

    #[inline]
    pub fn is_nf_epilogue(&self, lbl: LabelId) -> bool {
        lbl == self.epi_nf_lbl || lbl == self.epi_ret_nf_lbl
    }

    pub fn return_epilogue_label(&mut self, kind: u32) -> LabelId {
        let kind = if kind == 0 && self.force_branch_returns { 1 } else { kind };
        let use_ret = kind == 0
            && self.fast_abi
            && !self.ctx.cfg.block_entry_hooks
            && (self.return_live_gprs != 0x7FFF || self.return_live_vfp != 0xFFFF_FFFF);
        let nf = self.uses_flags
            && !self.ctx.cfg.block_entry_hooks
            && (!self.flags_dirty_in_block || (kind == 0 && self.return_flags_dead));
        if use_ret {
            if nf {
                self.epi_ret_nf_reached = true;
                self.epi_ret_nf_lbl
            } else {
                self.epi_ret_reached = true;
                self.epi_ret_lbl
            }
        } else if nf {
            self.epi_nf_reached = true;
            self.epi_nf_lbl
        } else {
            self.epi_reached = true;
            self.epi_lbl
        }
    }

    #[inline]
    pub fn can_emit_fast_zero_lr_ret(&self) -> bool {
        self.fast_abi
            && self.omit_cpp_wrapper
            && !self.force_branch_returns
            && !self.ctx.cfg.block_entry_hooks
            && (self.plan.reg_map[14].is_none() || (self.written_promoted_gprs & (1 << 14)) == 0)
    }

    #[inline]
    pub fn emit_return_lr_fast(&mut self, pc: u32) {
        if self.can_emit_fast_zero_lr_ret() {
            let epi = self.return_epilogue_label(0);
            if self.is_nf_epilogue(epi) && self.in_cond_depth == 0 {
                self.nzcv_in_hw_only = false;
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
            }
            self.hot().mov_x(0, XZR);
            self.hot().b_lbl(epi);
        } else {
            let lr_w = self.reg_or_load(9, 14, pc);
            self.emit_return_flow_reg(0, lr_w);
        }
    }

    pub fn emit_return_flow_imm(&mut self, kind: u32, pc_val: u32, detail: u32) {
        let kind = if kind == 0 && self.force_branch_returns { 1 } else { kind };
        let epi = self.return_epilogue_label(kind);
        if self.is_nf_epilogue(epi) && self.in_cond_depth == 0 {
            self.nzcv_in_hw_only = false;
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
        }
        self.hot().load_u32(9, pc_val);
        if kind == 0 {
            self.hot().lsl_x_imm(0, 9, 32);
        } else {
            self.hot().movz_x(0, kind, 0);
            self.hot().orr_x_lsl(0, 0, 9, 32);
        }
        if detail == 0 {
            if !(kind <= 1 && self.fast_abi && self.omit_cpp_wrapper) {
                self.hot().mov_x(1, XZR);
            }
        } else {
            self.hot().load_u32(1, detail);
        }
        self.hot().b_lbl(epi);
    }

    pub fn emit_return_flow_reg(&mut self, kind: u32, wpc_reg: u32) {
        let kind = if kind == 0 && self.force_branch_returns { 1 } else { kind };
        let epi = self.return_epilogue_label(kind);
        if self.is_nf_epilogue(epi) && self.in_cond_depth == 0 {
            self.nzcv_in_hw_only = false;
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
        }
        let xpc = if wpc_reg == 3 || (kind != 0 && wpc_reg == 0) {
            self.hot().mov_w(9, wpc_reg);
            9
        } else {
            wpc_reg
        };
        if kind == 0 {
            self.hot().lsl_x_imm(0, xpc, 32);
        } else {
            self.hot().movz_x(0, kind, 0);
            self.hot().orr_x_lsl(0, 0, xpc, 32);
        }
        if !(kind <= 1 && self.fast_abi && self.omit_cpp_wrapper) {
            self.hot().mov_x(1, XZR);
        }
        self.hot().b_lbl(epi);
    }

    pub fn emit_resume_or_branch(&mut self, target: u32) {
        if self.block_pcs.contains(&target) {
            let need_sw_exit = self.cur_sw_deferred_hdr.map_or(false, |hpc| {
                self.sw_deferred_blk_to_hdr.get(&target) != Some(&hpc)
            });
            if self.in_cond_depth == 0 && self.next_block_pc == Some(target) {
                if need_sw_exit {
                    let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
                    self.emit_hot_sw_deferred_flush(fp_c);
                }
                return;
            }
            let lbl = self.branch_target_label(target);
            self.hot().b_lbl(lbl);
        } else {
            self.emit_return_flow_imm(1, target, 0);
        }
    }

    pub fn emit_goto_or_branch(&mut self, target: u32) {
        if self.block_pcs.contains(&target) {
            let need_sw_exit = self.cur_sw_deferred_hdr.map_or(false, |hpc| {
                self.sw_deferred_blk_to_hdr.get(&target) != Some(&hpc)
            });
            if self.in_cond_depth == 0 && self.next_block_pc == Some(target) {
                if need_sw_exit {
                    let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
                    self.emit_hot_sw_deferred_flush(fp_c);
                }
                return;
            }
            let lbl = self.branch_target_label(target);
            self.hot().b_lbl(lbl);
        } else if !self.force_branch_returns && self.ctx.function_symbols.contains_key(&target) {
            if self.cur_sw_deferred_hdr.is_some() {
                let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
                self.emit_hot_sw_deferred_flush(fp_c);
            }
            let nf = self.uses_flags
                && !self.ctx.cfg.block_entry_hooks
                && (!self.flags_dirty_in_block
                    || !self.callee_needs_flags(target)
                    || (self.return_flags_dead && !self.callee_reads_flags(target)));
            let tlbl = self.tail_label(target, nf);
            if nf {
                if self.in_cond_depth == 0 {
                    self.nzcv_in_hw_only = false;
                    self.hw_nzcv_valid = false;
                    self.hw_nz_valid = false;
                }
                self.hot().b_lbl(tlbl);
            } else {
                self.emit_materialize_nzcv();
                self.hot().b_lbl(tlbl);
            }
        } else {
            self.emit_return_flow_imm(1, target, 0);
        }
    }

    pub fn compute_block_flags_live_before(&self, block: &IrBlock) -> (Vec<u8>, u8) {
        let live_out: u8 = if block.successors.is_empty() {
            0xF
        } else {
            let mut lo = 0u8;
            let reads_map = self.ctx.callee_flags.map(|cf| &cf.entry_reads);
            let ret_flags = if self.return_flags_dead { 0u8 } else { 0xFu8 };
            let use_ind_flags = self.fast_abi && !self.ctx.cfg.block_entry_hooks;
            let has_internal_resume = block
                .successors
                .iter()
                .any(|e| e.kind == EdgeKind::Resume && e.target.map_or(false, |t| self.block_pcs.contains(&t)));
            let is_bx_reg = block.insns.last().map_or(false, |i| {
                let r = i.raw;
                (r >> 28) != 0xF && (r & 0x0FFF_FFF0) == 0x012F_FF10
            });
            for e in &block.successors {
                if let Some(t) = e.target {
                    if self.block_pcs.contains(&t) {
                        lo |= self.block_live_in.get(&t).copied().unwrap_or(0xF);
                        continue;
                    }
                }
                match e.kind {
                    EdgeKind::Return => lo |= ret_flags,
                    EdgeKind::Call | EdgeKind::DirectCall => {
                        if let (Some(t), Some(rm)) = (e.target, reads_map) {
                            if let Some(&cf) = rm.get(&t) {
                                lo |= cf;
                                continue;
                            }
                        }
                        lo = 0xF;
                        break;
                    }
                    EdgeKind::IndirectCall if use_ind_flags && has_internal_resume => {
                        if let Some(cf) = self.ctx.callee_flags {
                            lo |= cf.indirect_call_flags;
                            continue;
                        }
                        lo = 0xF;
                        break;
                    }
                    EdgeKind::Branch | EdgeKind::Fallthrough => {
                        if let (Some(t), Some(rm)) = (e.target, reads_map) {
                            if let Some(&cf) = rm.get(&t) {
                                lo |= cf | ret_flags;
                                continue;
                            }
                        }
                        lo = 0xF;
                        break;
                    }
                    EdgeKind::IndirectBranch if use_ind_flags && is_bx_reg => {
                        if let Some(cf) = self.ctx.callee_flags {
                            lo |= cf.indirect_tail_flags | ret_flags;
                            continue;
                        }
                        lo = 0xF;
                        break;
                    }
                    _ => {
                        lo = 0xF;
                        break;
                    }
                }
            }
            lo
        };
        let n = block.insns.len();
        let mut live_before = vec![0u8; n];
        let mut live = live_out;
        let inlined_leaf = self
            .plan
            .inlined_bl_targets
            .get(&block.pc)
            .and_then(|t| self.ctx.program_info.and_then(|p| p.inline_leaves.get(t)));
        for i in (0..n).rev() {
            if i == n - 1 {
                if let Some(leaf) = inlined_leaf {
                    if leaf.reads_flags {
                        live = 0xF;
                    } else if leaf.writes_flags {
                        live = 0;
                    }
                    live_before[i] = live;
                    continue;
                }
            }
            let eff = instruction_effects_raw(block.insns[i].raw);
            if eff.predicated {
                live |= eff.flag_reads;
            } else {
                live = (live & !eff.flag_kills) | eff.flag_reads;
            }
            live_before[i] = live;
        }
        (live_before, live_out)
    }

    pub fn emit_set_q_flag_cold(&mut self, inv_cond: u32) {
        let set_q = self.new_label();
        let done = self.new_label();
        let cpsr_off = self.preserved_cpsr_off();
        self.emit_cold_b(inv_cond ^ 1, set_q);
        self.hot().bind(done);
        inv_gpr(&mut self.recent_gpr, 14);
        self.scratch.cold.bind(set_q);
        self.scratch.cold.ldr_w(14, 21, cpsr_off);
        self.scratch.cold.orr_w_imm(14, 14, 0x0800_0000);
        self.scratch.cold.str_w(14, 21, cpsr_off);
        self.scratch.cold.b_lbl(done);
    }

    /// AO1: Emit `func` optimistically starting in `RangeMode::TinyAndSmall`, retrying
    /// with `SmallOnly` (>28 KB hot body) or `Large` (>960 KB total) only if exact upper-bound
    /// code sizes exceed branch-displacement limits before any bytes reach `obj`.
    pub fn emit_function_with_retry(
        func: &'a IrFunction,
        ctx: &'a ShardContext<'a>,
        obj: &'b mut A64ObjectBuilder,
        scratch: &'b mut ShardScratch,
    ) {
        let mut mode = RangeMode::TinyAndSmall;
        let mut allow_borrow_w24 = true;
        loop {
            let emitter = FnEmitter::new_with_options(func, ctx, obj, scratch, mode, allow_borrow_w24);
            match emitter.emit_function_checked() {
                None => return,
                Some(EmitRetry::Range(next_mode)) => {
                    debug_assert_ne!(next_mode, mode);
                    mode = next_mode;
                }
                Some(EmitRetry::NoBorrowW24) => {
                    debug_assert!(allow_borrow_w24);
                    allow_borrow_w24 = false;
                }
            }
        }
    }

    /// Emit `func` directly into `self.obj` (trying frameless leaf fast path first).
    pub fn emit_function(self) {
        let next = self.emit_function_checked();
        debug_assert!(next.is_none(), "FnEmitter::emit_function overflowed range mode; use emit_function_with_retry");
    }

    fn emit_function_checked(mut self) -> Option<EmitRetry> {
        self.scratch.body.clear();
        self.scratch.cold.clear();

        if !self.ctx.cfg.sample_profile {
            self.in_frameless = true;
            let did_frameless = self.try_emit_frameless_leaf();
            self.in_frameless = false;
            if did_frameless {
                return None;
            }
        }
        self.emit_framed_function()
    }

    /// Increment `gSm3dlAotHelperCounts[slot]` and tag `gSm3dlAotSamplePc = 0xF000_0000 | (slot + 1)`
    /// in the hot stream (clobbers `x9, x10` only; no-op when `!sample_profile`).
    pub fn emit_sample_helper_enter(&mut self, slot: u32) {
        if !self.ctx.cfg.sample_profile {
            return;
        }
        let sym_counts = self.intern_sym("gSm3dlAotHelperCounts");
        let sym_pc = self.intern_sym("gSm3dlAotSamplePc");
        self.hot().adrp_sym(9, sym_counts);
        self.hot().add_lo12_sym(9, 9, sym_counts);
        self.hot().ldr_x(10, 9, slot * 8);
        self.hot().add_x_imm(10, 10, 1);
        self.hot().str_x(10, 9, slot * 8);
        self.hot().adrp_sym(9, sym_pc);
        self.hot().add_lo12_sym(9, 9, sym_pc);
        self.hot().load_u32(10, 0xF000_0000 | (slot + 1));
        self.hot().str_w(10, 9, 0);
    }

    /// Restore `gSm3dlAotSamplePc = self.func.entry` after an inline C++ helper call
    /// (clobbers `x9, x10` only; no-op when `!sample_profile`).
    pub fn emit_sample_helper_leave(&mut self) {
        if !self.ctx.cfg.sample_profile {
            return;
        }
        let sym_pc = self.intern_sym("gSm3dlAotSamplePc");
        let entry = self.func.entry;
        self.hot().adrp_sym(9, sym_pc);
        self.hot().add_lo12_sym(9, 9, sym_pc);
        self.hot().load_u32(10, entry);
        self.hot().str_w(10, 9, 0);
    }

    fn emit_sample_restore_raw(obj: &mut A64ObjectBuilder, sym_pc: SymId, sample_prev_off: u32) {
        obj.adrp_sym(9, sym_pc);
        obj.add_lo12_sym(9, 9, sym_pc);
        obj.ldr_w(10, SP, sample_prev_off);
        obj.str_w(10, 9, 0);
    }

    fn emit_framed_function(mut self) -> Option<EmitRetry> {
        let fn_entry = self.func.entry;
        let extra_entries: Vec<u32> = self
            .func
            .effective_dispatch_entries()
            .iter()
            .copied()
            .filter(|&e| e != fn_entry)
            .collect();
        let fast_sym_name = fast_execute_symbol(fn_entry);
        let mangled_name = mangle_execute_symbol(&self.func.symbol);

        // Emit body prologue (after frame push, which we emit into `obj` once uses_w24 is known).
        let abi_v4 = self.is_abi_v4();
        let greg = self.guest_base_reg();
        let flag_off = self.flag_n_off();
        if !self.fast_abi {
            if abi_v4 {
                self.scratch.body.mov_x(21, 2);
                self.scratch.body.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                self.scratch.body.ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
            } else {
                self.scratch.body.str_x(0, SP, self.frame_spill_off);
                self.scratch.body.mov_x(20, 1);
                self.scratch.body.mov_x(21, 2);
                self.scratch.body.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
            }
        }

        if self.ctx.cfg.sample_profile {
            let sym_pc = self.scratch.intern_sym(self.obj, "gSm3dlAotSamplePc");
            let prev_off = self.sample_prev_off as u32;
            self.scratch.body.adrp_sym(9, sym_pc);
            self.scratch.body.add_lo12_sym(9, 9, sym_pc);
            self.scratch.body.ldr_w(10, 9, 0);
            self.scratch.body.str_w(10, SP, prev_off);
            self.scratch.body.load_u32(10, fn_entry);
            self.scratch.body.str_w(10, 9, 0);
        }

        if !self.fast_abi && self.needs_memory_reg {
            if abi_v4 {
                self.scratch.body.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                self.scratch.body.ldr_x(10, 9, OFF_CTX_MEMORY);
                if self.plan.needs_mem_writes {
                    if let Some(rt) = self.plan.rtab_reg {
                        self.scratch.body.ldr_x(rt as u32, 10, OFF_MEM_FLAT_READ as u32);
                    }
                    self.scratch.body.ldr_x(22, 21, OFF_V4_RUNSTATE_WRITE_TABLE);
                } else {
                    self.scratch.body.ldr_x(22, 10, OFF_MEM_FLAT_READ as u32);
                }
            } else {
                self.scratch.body.ldr_x(22, 20, OFF_CTX_MEMORY);
                if self.plan.needs_mem_writes {
                    if let Some(rt) = self.plan.rtab_reg {
                        self.scratch.body.ldr_x(rt as u32, 22, OFF_MEM_FLAT_READ as u32);
                    }
                    self.scratch.body.add_x_imm(22, 22, OFF_MEM_FAST_GROUPS as u32);
                } else {
                    self.scratch.body.ldr_x(22, 22, OFF_MEM_FLAT_READ as u32);
                }
            }
        }
        if self.plan.needs_guest {
            if !self.fast_abi && !abi_v4 {
                self.scratch.body.ldr_x(23, 0, 0);
            }
            self.emit_refresh_fpscr_cache(false);
            let vfp_items = self.flush_promoted_vfp_items(0xFFFF_FFFF & !self.skipped_prologue_vfp);
            Self::emit_paired_vfp_ops(&mut self.scratch.body, &vfp_items, true, greg);
        }
        if !self.main_entry_flags_dead {
            self.emit_reload_flags(false);
        }
        let gpr_items = self.reload_promoted_gpr_items(0x7FFF & !self.skipped_prologue_gprs);
        Self::emit_paired_gpr_ops(&mut self.scratch.body, &gpr_items, true);
        self.clear_recent();

        // Entry dispatch
        let blocks = &self.func.blocks;
        // Precompute per-block cache aliases once and reuse across wcache scan, rcache scan, and
        // block codegen instead of computing them 3x per block.
        let mut block_aliases: Vec<HashMap<u32, (u8, i32)>> = blocks
            .iter()
            .map(|b| compute_block_cache_aliases(&b.insns))
            .collect();
        let use_fn_wcache = self.plan.wcache_fp_reg.is_some() && !self.has_pc_switches;
        let (fn_wcache_seeds, verified_wc_loops, fn_wcache_claimed) = if use_fn_wcache {
            scan_fn_cache_seeds(
                blocks,
                &self.rcache_forward_preds,
                &self.rcache_loop_headers,
                true,
                self.ctx.cfg.vfp_mode,
                None,
                Some(&block_aliases),
            )
        } else {
            (fx_set(), fx_map(), fx_set())
        };
        let use_fn_rcache = self.plan.needs_mem_reads
            && !self.has_pc_switches
            && self.plan.stream_read_bases[0].is_none()
            && self.plan.stream_read_bases[1].is_none();
        let (fn_rcache_seeds, verified_rc_loops) = if use_fn_rcache {
            let (s, l, _) = scan_fn_cache_seeds(
                blocks,
                &self.rcache_forward_preds,
                &self.rcache_loop_headers,
                false,
                self.ctx.cfg.vfp_mode,
                if use_fn_wcache { Some(&fn_wcache_claimed) } else { None },
                Some(&block_aliases),
            );
            (s, l)
        } else {
            (fx_set(), fx_map())
        };

        // CP-1 (v2): Reclaim unused `x15` as `wcache_ptr_reg` ONLY in `wcache`-active functions
        // that have zero `rcache` seeds/loops, zero streaming copy/read-base uses, and zero
        // coalesced block-copy pairs (which use `x15`/`w16` for `seed_src_rc` in PICA/matrix copies).
        if self.plan.wcache_fp_reg.is_some()
            && self.plan.wcache_ptr_reg.is_none()
            && !self.plan.reg_map.iter().flatten().any(|&h| h == 15)
            && !self.has_pc_switches
            && (!fn_wcache_seeds.is_empty() || !verified_wc_loops.is_empty())
            && fn_rcache_seeds.is_empty()
            && verified_rc_loops.is_empty()
            && self.plan.stream_read_bases[0].is_none()
            && self.plan.stream_read_bases[1].is_none()
            && self.stream_copy_blocks.is_empty()
            && self.pipelined_copy_blocks.is_empty()
            && self.swar_read_loops.is_empty()
            && !blocks.iter().any(|b| {
                has_block_copy_pair(&b.insns)
                    || (0..b.insns.len().saturating_sub(1)).any(|i| {
                        let r = b.insns[i].raw;
                        ((r & 0xFFD0_0000) == 0xE890_0000 || (r & 0xFF90_0E00) == 0xEC90_0A00)
                            && crate::emitter::coalesce::match_block_copy_meta(
                                &b.insns,
                                i,
                                b.insns.len(),
                            )
                            .is_some()
                    })
            })
        {
            self.plan.wcache_ptr_reg = Some(15);
        }

        // CN-2: Detect non-call, non-VFP natural loops eligible for 1-or-2-slot write-page TLB (`wtlb`),
        // eliminating per-iteration page-table walks on uncached `STR`/`STRB`/`STRH` and paired indexed
        // `LDR`/`LDRB` (e.g. `#1 0x001F9A24` and `#13 0x00377FD0`). Computed before resume-switch emission
        // so `fn_wtlb_poison_mask` poisons active VPNs on mid-loop resume.
        self.wtlb_headers.clear();
        self.wtlb_body_masks.clear();
        self.wtlb_insns.clear();
        self.fn_wtlb_poison_mask = 0;
        self.cur_wtlb_poison_mask = 0;
        if !self.ctx.cfg.block_entry_hooks
            && !self.has_pc_switches
            && self.plan.needs_mem_writes
            && !self.plan.reg_map.iter().flatten().any(|&h| h == 1 || h == 2)
        {
            let vfp_mode = self.ctx.cfg.vfp_mode;
            let mut cand_hdrs: Vec<(usize, u32)> = self
                .rcache_loop_headers
                .iter()
                .map(|(&hpc, lh)| (lh.body.len(), hpc))
                .collect();
            // Innermost-first so hot inner loops (e.g. `#1 0x001F9A24` 160-iter reverb loop) take priority.
            cand_hdrs.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
            for (_, hpc) in cand_hdrs {
                if hpc == fn_entry {
                    continue;
                }
                let lh = &self.rcache_loop_headers[&hpc];
                let hpc_ord = self.block_order[&hpc];
                if lh.fwd_preds.is_empty()
                    || !lh.fwd_preds.iter().all(|p| self.block_order[p] < hpc_ord)
                    || !lh.body.iter().all(|b| self.block_order[b] >= hpc_ord)
                {
                    continue;
                }
                if lh.body.iter().any(|b| {
                    *b == fn_entry
                        || self.stream_copy_blocks.contains_key(b)
                        || self.pipelined_copy_blocks.contains_key(b)
                        || self.stream_write_body_blocks.contains(b)
                        || self.wtlb_body_masks.contains_key(b)
                }) {
                    continue;
                }
                let wc_loop_rn = verified_wc_loops.get(&hpc).map(|&(rn, _, _)| rn);
                let mut ok = true;
                let mut all_stores_promoted = true;
                let mut reg_keys: Vec<WtlbKey> = Vec::new();
                let mut imm_keys: Vec<WtlbKey> = Vec::new();
                let mut loop_stores: Vec<(u32, WtlbKey)> = Vec::new();
                let mut loop_reg_loads: Vec<(u32, WtlbKey)> = Vec::new();
                let mut body_sorted: Vec<u32> = lh.body.iter().copied().collect();
                body_sorted.sort_by_key(|b| self.block_order[b]);
                for bpc in &body_sorted {
                    let blk = &blocks[self.block_order[bpc]];
                    if has_block_copy_pair(&blk.insns) {
                        ok = false;
                        break;
                    }
                    for ins in &blk.insns {
                        if self.plan.inlined_bl_targets.contains_key(&ins.pc) {
                            ok = false;
                            break;
                        }
                        let r = ins.raw;
                        if (r & 0x0F00_0000) == 0x0A00_0000 && (r >> 28) != 0xF {
                            continue;
                        }
                        if (r >> 28) != 0xE {
                            ok = false;
                            break;
                        }
                        let top = (r >> 26) & 3;
                        if top == 2 || top == 3 {
                            ok = false;
                            break;
                        }
                        // Reject STRD (uses x2 in hot path) and any call/SVC/SWP/excl/PC-write.
                        if top == 0 && (r & 0x0E10_00F0) == 0x0000_00F0 {
                            ok = false;
                            break;
                        }
                        if loop_safe_insn_gpr_writes(r, vfp_mode).is_none() {
                            ok = false;
                            break;
                        }
                        // Check if this instruction is a store (track `all_stores_promoted` + collect uncached keys).
                        let is_str_top1 = top == 1 && (r & 0x0200_0010) != 0x0200_0010 && (r & (1 << 20)) == 0;
                        let is_strh = top == 0 && (r & 0x0E10_00F0) == 0x0000_00B0;
                        if is_str_top1 || is_strh {
                            let rt = ((r >> 12) & 0xF) as usize;
                            if rt >= 15 || self.plan.reg_map[rt].is_none() {
                                all_stores_promoted = false;
                            }
                            if fn_wcache_claimed.contains(&ins.pc) {
                                continue;
                            }
                            if is_str_top1 && (r & 0x0FB0_0010) == 0x0780_0000 {
                                // Pre-index, U=1, W=0, L=0, reg offset (`STR`/`STRB rt, [rn, +rm{, sh #amt}]`)
                                let rn = ((r >> 16) & 0xF) as u8;
                                let rm = (r & 0xF) as u8;
                                let sh = ((r >> 5) & 3) as u8;
                                let amt = ((r >> 7) & 31) as u8;
                                let can_sh = sh == 0 || ((sh == 1 || sh == 2) && amt != 0);
                                if rn < 15 && rt < 15 && rm < 15 && can_sh {
                                    let key = WtlbKey::Reg { rn, rm, sh, amt };
                                    if !reg_keys.contains(&key) {
                                        reg_keys.push(key);
                                    }
                                    loop_stores.push((ins.pc, key));
                                }
                            } else if (is_str_top1 && (r & 0x0F30_0000) == 0x0500_0000)
                                || (is_strh && (r & 0x0F70_00F0) == 0x0140_00B0)
                            {
                                // Pre-index, W=0 immediate `STR`/`STRB`/`STRH`
                                let rn = ((r >> 16) & 0xF) as u8;
                                if rn < 15 && rt < 15 && wc_loop_rn != Some(rn) {
                                    let key = WtlbKey::Imm { rn };
                                    if !imm_keys.contains(&key) {
                                        imm_keys.push(key);
                                    }
                                    loop_stores.push((ins.pc, key));
                                }
                            }
                        } else if top == 1 && (r & 0x0FB0_0010) == 0x0790_0000 {
                            // Pre-index, U=1, W=0, L=1, reg offset (`LDR`/`LDRB rd, [rn, +rm{, sh #amt}]`)
                            let rn = ((r >> 16) & 0xF) as u8;
                            let rd = ((r >> 12) & 0xF) as u8;
                            let rm = (r & 0xF) as u8;
                            let sh = ((r >> 5) & 3) as u8;
                            let amt = ((r >> 7) & 31) as u8;
                            let can_sh = sh == 0 || ((sh == 1 || sh == 2) && amt != 0);
                            if rn < 15 && rd < 15 && rm < 15 && rd != rn && rd != rm && can_sh {
                                loop_reg_loads.push((ins.pc, WtlbKey::Reg { rn, rm, sh, amt }));
                            }
                        }
                    }
                    if !ok {
                        break;
                    }
                }
                if !ok || loop_stores.is_empty() {
                    continue;
                }
                let max_slots = 2usize;
                let mut assigned: Vec<(WtlbKey, WtlbSlot)> = Vec::new();
                for key in reg_keys.into_iter().chain(imm_keys.into_iter()) {
                    if assigned.len() >= max_slots {
                        break;
                    }
                    let slot = if assigned.is_empty() {
                        if all_stores_promoted { WtlbSlot::GprX2 } else { WtlbSlot::Simd0 }
                    } else if all_stores_promoted {
                        WtlbSlot::GprX1
                    } else {
                        WtlbSlot::Simd1
                    };
                    assigned.push((key, slot));
                }
                if assigned.is_empty() {
                    continue;
                }
                let mut mask = 0u8;
                for &(_, slot) in &assigned {
                    match slot {
                        WtlbSlot::GprX2 => mask |= 1,
                        WtlbSlot::GprX1 => mask |= 2,
                        WtlbSlot::Simd0 => mask |= 4,
                        WtlbSlot::Simd1 => mask |= 8,
                    }
                }
                for (spc, skey) in loop_stores {
                    if let Some(&(_, slot)) = assigned.iter().find(|&&(k, _)| k == skey) {
                        self.wtlb_insns.insert(spc, slot);
                    }
                }
                for (lpc, lkey) in loop_reg_loads {
                    if !fn_rcache_seeds.contains(&lpc) {
                        if let Some(&(_, slot)) = assigned.iter().find(|&&(k, _)| k == lkey) {
                            self.wtlb_insns.insert(lpc, slot);
                        }
                    }
                }
                self.wtlb_headers.insert(hpc, mask);
                for bpc in body_sorted {
                    self.wtlb_body_masks.insert(bpc, mask);
                }
                self.fn_wtlb_poison_mask |= mask;
            }
        }

        if self.fast_abi {
            let indirect_rejected = self
                .ctx
                .program_info
                .map_or(false, |p| p.indirect_reject_entries.contains(&fn_entry));
            let main_entry_resume_lbl = if indirect_rejected && !extra_entries.is_empty() {
                Some(self.new_label())
            } else {
                None
            };
            if !extra_entries.is_empty() {
                let resume_lbl = self.new_label();
                if self.small_function {
                    // AZ2 + Rank 1: 1-insn hot resume check (w0 == 0 on normal calls, 1 on resume)
                    // with +-1 MiB imm19 reach across chunked hot/cold blocks.
                    self.scratch.body.cbnz_lbl(0, 0, resume_lbl);
                } else {
                    let cont = self.new_label();
                    self.scratch.body.cbz_lbl(0, 0, cont);
                    self.scratch.body.b_lbl(resume_lbl);
                    self.scratch.body.bind(cont);
                }
                self.emit_cold_resume_switch(
                    resume_lbl,
                    fn_entry,
                    &extra_entries,
                    true,
                    main_entry_resume_lbl,
                );
            }
            if let Some(main_lbl) = main_entry_resume_lbl {
                self.scratch.body.bind(main_lbl);
            }
            if self.hoist_x3_gen && self.x3_need.contains(&fn_entry) {
                self.scratch.body.ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
            }
            if self.stream_copy_entry_poison {
                self.scratch.body.movz_w(16, 0x2000, 0);
                self.scratch.body.movz_w(17, 0x2000, 0);
            }
            self.emit_prologue_stream_seeds();
            if !(blocks.first().map_or(false, |b| b.pc == fn_entry)) {
                let lbl = self.blk_label(fn_entry);
                self.scratch.body.b_lbl(lbl);
            }
        } else if blocks.first().map_or(false, |b| b.pc == fn_entry) {
            if extra_entries.is_empty() {
                let err_lbl = self.new_label();
                self.scratch.body.load_u32(9, fn_entry);
                self.scratch.body.cmp_w(3, 9);
                Self::append_cold_b_to(&mut self.scratch.body, self.obj, self.small_function, CC_NE, err_lbl);
                self.scratch.cold.bind(err_lbl);
                self.scratch.cold.mov_w(9, 3);
                self.scratch.cold.movz_x(0, 5, 0);
                self.scratch.cold.orr_x_lsl(0, 0, 9, 32);
                self.scratch.cold.mov_x(1, XZR);
                self.scratch.cold.b_lbl(self.epi_raw_lbl);
            } else {
                let resume_lbl = self.new_label();
                self.scratch.body.load_u32(9, fn_entry);
                self.scratch.body.cmp_w(3, 9);
                Self::append_cold_b_to(&mut self.scratch.body, self.obj, self.small_function, CC_NE, resume_lbl);
                self.emit_cold_resume_switch(resume_lbl, fn_entry, &extra_entries, false, None);
            }
            if self.hoist_x3_gen && self.x3_need.contains(&fn_entry) {
                self.scratch.body.ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
            }
            if self.stream_copy_entry_poison {
                self.scratch.body.movz_w(16, 0x2000, 0);
                self.scratch.body.movz_w(17, 0x2000, 0);
            }
            self.emit_prologue_stream_seeds();
        } else {
            let skip = self.new_label();
            let entry_lbl = self.blk_label(fn_entry);
            self.scratch.body.load_u32(9, fn_entry);
            self.scratch.body.cmp_w(3, 9);
            self.scratch.body.b_cond_lbl(CC_NE, skip);
            if self.stream_copy_entry_poison {
                self.scratch.body.movz_w(16, 0x2000, 0);
                self.scratch.body.movz_w(17, 0x2000, 0);
            }
            self.emit_prologue_stream_seeds();
            self.scratch.body.b_lbl(entry_lbl);
            self.scratch.body.bind(skip);
            if self.skipped_prologue_gprs != 0 {
                let g_items = self.reload_promoted_gpr_items(self.skipped_prologue_gprs);
                Self::emit_paired_gpr_ops(&mut self.scratch.body, &g_items, true);
            }
            if self.plan.needs_guest && self.skipped_prologue_vfp != 0 {
                let v_items = self.flush_promoted_vfp_items(self.skipped_prologue_vfp);
                Self::emit_paired_vfp_ops(&mut self.scratch.body, &v_items, true, greg);
            }
            if self.main_entry_flags_dead && !self.entry_flags_dead {
                self.emit_reload_flags(false);
            }
            if self.plan.needs_mem_reads {
                self.scratch.body.movz_w(16, 0x2000, 0);
            }
            if self.plan.wcache_fp_reg.is_some() || self.plan.stream_read_bases[1].is_some() {
                self.scratch.body.movz_w(17, 0x2000, 0);
            }
            if self.fn_wtlb_poison_mask != 0 {
                let mask = self.fn_wtlb_poison_mask;
                self.scratch.body.movn_w(9, 0, 0);
                if (mask & 1) != 0 {
                    self.scratch.body.fmov_s_w(0, 9);
                }
                if (mask & 2) != 0 {
                    self.scratch.body.fmov_s_w(2, 9);
                }
                if (mask & 4) != 0 {
                    self.scratch.body.fmov_s_w(3, 9);
                }
            }
            self.emit_pc_switch(3, &extra_entries, false);
        }

        // Basic blocks loop
        let n_blocks = blocks.len();
        let fn_hi16 = ((fn_entry >> 16) & 0xFFFF) as u32;
        let blim_raw_lbl = self.new_label();
        let blim_tail_lbl = self.new_label();
        let blim_tail_raw_lbl = self.new_label();
        let blim_tail_nf_lbl = self.new_label();
        let blim_tail_nf_raw_lbl = self.new_label();
        let mut used_blim_raw = false;
        let mut used_blim_tail = false;
        let mut used_blim_tail_nf = false;

        let check_vcmp = self.ctx.cfg.vfp_mode != 0 && self.uses_flags;
        let mut out_rcache: HashMap<u32, (u8, i32)> = fx_map();
        let mut active_rc_locked: HashMap<u32, (u8, i32)> = fx_map();
        let mut active_rc_headers: Vec<(u32, (u8, i32))> = Vec::new();
        let mut out_wcache: HashMap<u32, (u8, i32)> = fx_map();
        let mut out_wcache_stamped: HashMap<u32, bool> = fx_map();
        let mut active_wc_locked: HashMap<u32, (u8, i32)> = fx_map();
        let mut active_wc_stamped_locked: HashSet<u32> = fx_set();
        let mut active_wc_headers: Vec<(u32, (u8, i32))> = Vec::new();
        let mut active_wc_stamped_headers: Vec<u32> = Vec::new();
        // AT1b: Allocate forward-entry poison labels for every Case-B loop header before emitting
        // any predecessor block so forward edges (`cur_ord < tgt_ord`) route through `fwd_lbl`.
        self.loop_fwd_labels.clear();
        for (&hpc, &(_, _, needs_fwd_poison)) in &verified_rc_loops {
            if needs_fwd_poison {
                let lbl = self.new_label();
                self.loop_fwd_labels.insert(hpc, lbl);
            }
        }
        for (&hpc, &(_, _, needs_fwd_poison)) in &verified_wc_loops {
            if needs_fwd_poison && !self.loop_fwd_labels.contains_key(&hpc) {
                let lbl = self.new_label();
                self.loop_fwd_labels.insert(hpc, lbl);
            }
        }
        // BC1 + BG2b + BS5b + BZ2: Allocate forward-entry poison labels for non-entry streaming/pipelined loops.
        let sc_pcs: Vec<u32> = self
            .stream_copy_blocks
            .keys()
            .chain(self.pipelined_copy_blocks.keys())
            .chain(self.stream_write_headers.iter())
            .chain(self.wtlb_headers.keys())
            .copied()
            .collect();
        for hpc in sc_pcs {
            if hpc != fn_entry && !self.loop_fwd_labels.contains_key(&hpc) {
                let lbl = self.new_label();
                self.loop_fwd_labels.insert(hpc, lbl);
            }
        }
        let can_prop_w8 = !self.ctx.cfg.block_entry_hooks
            && self.plan.use_fpscr_cache
            && self.plan.fpscr_bad_reg.is_none()
            && !self.has_pc_switches;
        let mut w8_preds: HashMap<u32, Vec<u32>> = fx_map();
        let mut w8_disallowed: HashSet<u32> = fx_set();
        if can_prop_w8 {
            for blk in blocks {
                for e in &blk.successors {
                    if let Some(ti) = e.target {
                        if self.block_pcs.contains(&ti) {
                            w8_preds.entry(ti).or_default().push(blk.pc);
                            if !matches!(e.kind, EdgeKind::Branch | EdgeKind::Fallthrough) {
                                w8_disallowed.insert(ti);
                            }
                        }
                    }
                }
            }
        }
        // AU1a: Pre-verify natural loops that preserve `w8_has_fpscr_bad` and contain at least
        // one guarded VFP op; allocate a forward-entry label when the loop has forward predecessors
        // so even loops preceded by a `BL` call or helper reload `w8` once before the loop.
        let mut verified_w8_loops: HashSet<u32> = fx_set();
        if can_prop_w8 {
            let vfp_mode = self.ctx.cfg.vfp_mode;
            for blk in blocks {
                let hpc = blk.pc;
                if w8_disallowed.contains(&hpc) {
                    continue;
                }
                let Some(lh) = self.rcache_loop_headers.get(&hpc) else { continue };
                if lh.fwd_preds.is_empty() && hpc != fn_entry {
                    continue;
                }
                let body_has_guarded_vfp = lh.body.iter().any(|xpc| {
                    self.block_order.get(xpc).map_or(false, |&xi| {
                        blocks[xi].insns.iter().any(|ins| is_guarded_vfp_op(ins.raw, vfp_mode))
                    })
                });
                if body_has_guarded_vfp
                    && loop_body_preserves_w8(
                        blocks,
                        &self.block_order,
                        &lh.body,
                        &w8_disallowed,
                        &self.plan.inlined_bl_targets,
                        vfp_mode,
                    )
                {
                    verified_w8_loops.insert(hpc);
                    if !lh.fwd_preds.is_empty() && !self.loop_fwd_labels.contains_key(&hpc) {
                        let lbl = self.new_label();
                        self.loop_fwd_labels.insert(hpc, lbl);
                    }
                }
            }
        }
        let mut blk_out_w8: HashMap<u32, bool> = fx_map();
        let mut active_w8_locked: HashSet<u32> = fx_set();
        let mut active_w8_headers: Vec<u32> = Vec::new();
        // DA-4c: Forward `x3 = mRangeGeneration` propagation + call-free write-loop hoisting
        // (mirrors `verified_w8_loops`, loading `x3` once on `loop_fwd_labels[hpc]` instead of
        // speculatively reloading `x3` after every call in write-free loops).
        let can_prop_x3 = self.hoist_x3_gen && !self.has_pc_switches;
        let mut x3_preds: HashMap<u32, Vec<u32>> = fx_map();
        let mut x3_disallowed: HashSet<u32> = fx_set();
        if can_prop_x3 {
            for blk in blocks {
                for e in &blk.successors {
                    if let Some(ti) = e.target {
                        if self.block_pcs.contains(&ti) {
                            x3_preds.entry(ti).or_default().push(blk.pc);
                            if !matches!(e.kind, EdgeKind::Branch | EdgeKind::Fallthrough) {
                                x3_disallowed.insert(ti);
                            }
                        }
                    }
                }
            }
        }
        let mut verified_x3_loops: HashSet<u32> = fx_set();
        if can_prop_x3 {
            for blk in blocks {
                let hpc = blk.pc;
                if hpc == fn_entry || x3_disallowed.contains(&hpc) {
                    continue;
                }
                let Some(lh) = self.rcache_loop_headers.get(&hpc) else { continue };
                if lh.fwd_preds.is_empty() {
                    continue;
                }
                let body_has_write = self.stream_write_headers.contains(&hpc)
                    || lh.body.iter().any(|xpc| {
                        self.block_order.get(xpc).map_or(false, |&xi| {
                            blocks[xi].insns.iter().any(|ins| is_store_insn(ins.raw))
                        })
                    });
                if body_has_write
                    && loop_body_preserves_x3(
                        blocks,
                        &self.block_order,
                        &lh.body,
                        &x3_disallowed,
                        &self.plan.inlined_bl_targets,
                    )
                {
                    verified_x3_loops.insert(hpc);
                    if !self.loop_fwd_labels.contains_key(&hpc) {
                        let lbl = self.new_label();
                        self.loop_fwd_labels.insert(hpc, lbl);
                    }
                }
            }
        }
        let mut blk_out_x3: HashMap<u32, bool> = fx_map();
        let mut active_x3_locked: HashSet<u32> = fx_set();
        let mut active_x3_headers: Vec<u32> = Vec::new();
        let known_u5_in = compute_known_u5_in(
            blocks,
            &self.block_pcs,
            fn_entry,
            self.ctx.function_entries,
            self.ctx.external_entries,
            self.has_pc_switches,
            self.ctx.cfg.block_entry_hooks,
        );

        // CK-3: Identify pure Pass-1 `stream_write` natural loops eligible for deferred write-gen
        // hoisting (removes `add/stur/str/cbz` from the hot byte/word loop; stamps `[fp_c, #0x10]`
        // and `[x22, #-0x20]` once per 4 KiB page crossing in `.cold`, on cold read/blim/fault,
        // and once on loop exit — e.g. `#11 0x0010C474` Yaz0, `memset`, buffer fills!).
        self.sw_deferred_blk_to_hdr.clear();
        self.sw_exit_thunks.clear();
        self.cur_sw_deferred_hdr = None;
        self.skip_cold_sw_flush = false;
        if self.hoist_x3_gen
            && self.small_function
            && !self.ctx.cfg.block_entry_hooks
            && self.plan.wcache_fp_reg.is_some()
            && self.plan.wcache_ptr_reg.is_some()
        {
            let mut wc_loop_blocks: HashSet<u32> = fx_set();
            for &whpc in verified_wc_loops.keys() {
                if let Some(lh) = self.rcache_loop_headers.get(&whpc) {
                    wc_loop_blocks.extend(lh.body.iter().copied());
                }
            }
            let sw_hdrs: Vec<u32> = self.stream_write_headers.iter().copied().collect();
            for hpc in sw_hdrs {
                if hpc == fn_entry || !self.loop_fwd_labels.contains_key(&hpc) {
                    continue;
                }
                let Some(lh) = self.rcache_loop_headers.get(&hpc) else { continue };
                let hpc_ord = self.block_order[&hpc];
                let max_body_ord = lh
                    .body
                    .iter()
                    .map(|b| self.block_order[b])
                    .max()
                    .unwrap_or(hpc_ord);
                let mut ok = true;
                let mut exit_tgts: BTreeSet<u32> = BTreeSet::new();
                for &bpc in &lh.body {
                    if bpc == fn_entry
                        || wc_loop_blocks.contains(&bpc)
                        || (!self.x3_need.contains(&bpc) && !verified_x3_loops.contains(&hpc))
                        || self.hw_ft_in_blocks.contains(&bpc)
                        || self.direct_hw_blim_blocks.contains(&bpc)
                    {
                        ok = false;
                        break;
                    }
                    let blk = &blocks[self.block_order[&bpc]];
                    for e in &blk.successors {
                        if !matches!(e.kind, EdgeKind::Branch | EdgeKind::Fallthrough) {
                            ok = false;
                            break;
                        }
                        let Some(t) = e.target else {
                            ok = false;
                            break;
                        };
                        if !self.block_pcs.contains(&t) {
                            ok = false;
                            break;
                        }
                        if !lh.body.contains(&t) {
                            if self.loop_fwd_labels.contains_key(&t) {
                                let t_ord = self.block_order[&t];
                                if t_ord > hpc_ord && t_ord <= max_body_ord {
                                    ok = false;
                                    break;
                                }
                            }
                            exit_tgts.insert(t);
                        }
                    }
                    if !ok {
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                for &bpc in &lh.body {
                    self.sw_deferred_blk_to_hdr.insert(bpc, hpc);
                }
                for t in exit_tgts {
                    let lbl = self.new_label();
                    self.sw_exit_thunks.insert((hpc, t), lbl);
                }
            }
        }

        // CK-2: Pre-detect fusible `sign_mul_asr` diamonds whose sole-pred arms can be moved
        // out-of-line to the end of `.body` (eliminating `b join_pc` and 64 B of dead arms
        // from hot loop I-cache, plus fusing `arm + join` budget `subs w4, w4, #2` when `join_pc`
        // has sole preds `{neg_pc, pos_pc}` and directly follows `hdr_pc` in `emit_order`).
        self.sign_diamond_fused_joins.clear();
        self.pending_sign_diamond_fallthrough_join = None;
        let mut sign_diamond_deferred_arms: Vec<usize> = Vec::new();
        let mut sign_diamond_deferred_set: HashSet<u32> = fx_set();
        if !self.ctx.cfg.block_entry_hooks && self.small_function {
            let mut in_preds: HashMap<u32, Vec<u32>> = fx_map();
            for blk in blocks {
                for e in &blk.successors {
                    if let Some(t) = e.target {
                        if self.block_pcs.contains(&t) {
                            in_preds.entry(t).or_default().push(blk.pc);
                        }
                    }
                }
            }
            for blk in blocks {
                let n = blk.insns.len();
                if n < 2 {
                    continue;
                }
                if blk.successors.len() == 1 && blk.successors[0].kind == EdgeKind::Fallthrough {
                    continue;
                }
                let cmp_insn = blk.insns[n - 2];
                let br_insn = blk.insns[n - 1];
                let Some((_, neg_pc, pos_pc, join_pc, _, _, _, _, _)) =
                    self.match_sign_mul_asr_diamond(blk, cmp_insn, br_insn)
                else {
                    continue;
                };
                if neg_pc == fn_entry
                    || pos_pc == fn_entry
                    || sign_diamond_deferred_set.contains(&neg_pc)
                    || sign_diamond_deferred_set.contains(&pos_pc)
                    || sign_diamond_deferred_set.contains(&blk.pc)
                    || self.loop_fwd_labels.contains_key(&neg_pc)
                    || self.loop_fwd_labels.contains_key(&pos_pc)
                    || self.direct_hw_blim_blocks.contains(&neg_pc)
                    || self.direct_hw_blim_blocks.contains(&pos_pc)
                    || self.sw_deferred_blk_to_hdr.contains_key(&neg_pc)
                    || self.sw_deferred_blk_to_hdr.contains_key(&pos_pc)
                {
                    continue;
                }
                let neg_sole = in_preds
                    .get(&neg_pc)
                    .map_or(false, |ps| ps.len() == 1 && ps[0] == blk.pc);
                let pos_sole = in_preds
                    .get(&pos_pc)
                    .map_or(false, |ps| ps.len() == 1 && ps[0] == blk.pc);
                if !neg_sole || !pos_sole {
                    continue;
                }
                sign_diamond_deferred_set.insert(neg_pc);
                sign_diamond_deferred_set.insert(pos_pc);
                sign_diamond_deferred_arms.push(self.block_order[&neg_pc]);
                sign_diamond_deferred_arms.push(self.block_order[&pos_pc]);
                if join_pc != fn_entry
                    && !self.loop_fwd_labels.contains_key(&join_pc)
                    && !self.hw_ft_in_blocks.contains(&join_pc)
                    && !self.direct_hw_blim_blocks.contains(&join_pc)
                    && !self.sw_deferred_blk_to_hdr.contains_key(&join_pc)
                    && !sign_diamond_deferred_set.contains(&join_pc)
                {
                    let join_sole = in_preds.get(&join_pc).map_or(false, |ps| {
                        ps.len() == 2
                            && ((ps[0] == neg_pc && ps[1] == pos_pc)
                                || (ps[0] == pos_pc && ps[1] == neg_pc))
                    });
                    if join_sole {
                        self.sign_diamond_fused_joins.insert(join_pc);
                    }
                }
            }
        }
        // CQ-2: When `blocks[0]` is a dual-stream byte-0 compare entry that inlines `B1` (`match_pc`)
        // and branches straight to the SWAR loop `B2` (`b2_pc`), defer `B1` (`blocks[1]`) to the end
        // of `emit_order` so `B0` falls straight through into `B2` with zero taken branches!
        let mut deferred_b1_idx: Option<usize> = None;
        if !self.ctx.cfg.block_entry_hooks
            && self.small_function
            && blocks.len() >= 3
            && blocks[0].pc == fn_entry
            && self.blim_checked_blocks.contains(&fn_entry)
        {
            if let Some(sb0) = self.plan_stream_byte0_cmp_entry(&blocks[0]) {
                if let Some((_, _, b2_pc)) = sb0.inline_b1 {
                    if blocks[1].pc == sb0.match_pc
                        && blocks[2].pc == b2_pc
                        && !sign_diamond_deferred_set.contains(&sb0.match_pc)
                        && !sign_diamond_deferred_set.contains(&b2_pc)
                        && !self.hw_ft_in_blocks.contains(&sb0.match_pc)
                        && !self.hw_ft_in_blocks.contains(&b2_pc)
                        && !self.loop_fwd_labels.contains_key(&sb0.match_pc)
                        && !self.loop_fwd_labels.contains_key(&b2_pc)
                    {
                        deferred_b1_idx = Some(1);
                    }
                }
            }
        }
        let mut emit_order: Vec<usize> = Vec::with_capacity(n_blocks);
        for idx in 0..n_blocks {
            if Some(idx) != deferred_b1_idx && !sign_diamond_deferred_set.contains(&blocks[idx].pc) {
                emit_order.push(idx);
            }
        }
        if let Some(b1_idx) = deferred_b1_idx {
            emit_order.push(b1_idx);
        }
        emit_order.extend_from_slice(&sign_diamond_deferred_arms);
        debug_assert_eq!(emit_order.len(), n_blocks);

        let mut fn_wcache_holder = Some(fn_wcache_seeds);
        let mut fn_rcache_holder = Some(fn_rcache_seeds);
        for emit_pos in 0..n_blocks {
            if fn_wcache_holder.is_none() {
                fn_wcache_holder = Some(std::mem::take(&mut self.wcache_seed_pcs));
            }
            if fn_rcache_holder.is_none() {
                fn_rcache_holder = Some(std::mem::take(&mut self.rcache_seed_pcs));
            }
            let idx = emit_order[emit_pos];
            let block = &blocks[idx];
            let bpc = block.pc;
            let blk_body_start = self.scratch.body.ops.len();
            let blk_cold_start = self.scratch.cold.ops.len();
            self.cur_block_pc = bpc;
            self.next_block_pc = emit_order.get(emit_pos + 1).map(|&ni| blocks[ni].pc);
            self.cur_is_sw_block = false;
            self.cur_sw_deferred_hdr = None;
            self.known_u5_regs = known_u5_in.get(&bpc).copied().unwrap_or(0);
            let mut rc_locked = false;
            let mut rc_needs_fwd_poison = false;
            self.rcache = if use_fn_rcache {
                if let Some(&lk) = active_rc_locked.get(&bpc) {
                    rc_locked = true;
                    Some(lk)
                } else if let Some(&(rn, off, needs_fwd_poison)) = verified_rc_loops.get(&bpc) {
                    let expected = (rn, off);
                    let lh = &self.rcache_loop_headers[&bpc];
                    let preds_match = needs_fwd_poison
                        || (!lh.fwd_preds.is_empty()
                            && lh.fwd_preds.iter().all(|p| out_rcache.get(p) == Some(&expected)));
                    let no_conflict = lh.body.iter().all(|x| {
                        !active_rc_locked.contains_key(x)
                            && !self.stream_copy_blocks.contains_key(x)
                            && !self.pipelined_copy_blocks.contains_key(x)
                    });
                    if preds_match && no_conflict {
                        for &x in &lh.body {
                            active_rc_locked.insert(x, expected);
                        }
                        active_rc_headers.push((bpc, expected));
                        rc_locked = true;
                        rc_needs_fwd_poison = needs_fwd_poison;
                        Some(expected)
                    } else {
                        None
                    }
                } else {
                    self.rcache_forward_preds.get(&bpc).and_then(|preds| {
                        let first = *out_rcache.get(&preds[0])?;
                        if preds[1..].iter().all(|p| out_rcache.get(p) == Some(&first)) {
                            Some(first)
                        } else {
                            None
                        }
                    })
                }
            } else {
                None
            };
            let mut wc_locked = false;
            let mut wc_needs_fwd_poison = false;
            let mut wc_fwd_stamp = false;
            self.wcache_gen_stamped = false;
            self.wcache = if use_fn_wcache {
                if let Some(&lk) = active_wc_locked.get(&bpc) {
                    wc_locked = true;
                    self.wcache_gen_stamped = active_wc_stamped_locked.contains(&bpc);
                    Some(lk)
                } else if let Some(&(rn, off, needs_fwd_poison)) = verified_wc_loops.get(&bpc) {
                    let expected = (rn, off);
                    let lh = &self.rcache_loop_headers[&bpc];
                    let preds_match = needs_fwd_poison
                        || (!lh.fwd_preds.is_empty()
                            && lh.fwd_preds.iter().all(|p| out_wcache.get(p) == Some(&expected)));
                    let no_conflict = lh.body.iter().all(|x| {
                        !active_wc_locked.contains_key(x)
                            && !self.stream_copy_blocks.contains_key(x)
                            && !self.pipelined_copy_blocks.contains_key(x)
                    });
                    if preds_match && no_conflict {
                        for &x in &lh.body {
                            active_wc_locked.insert(x, expected);
                        }
                        active_wc_headers.push((bpc, expected));
                        wc_locked = true;
                        wc_needs_fwd_poison = needs_fwd_poison;
                        // CQ-1: Carry `wcache_gen_stamped` across the loop when either forward
                        // entry pre-stamps `fp_c` (Case B) or every forward pred already stamped it (Case A).
                        let stamp_loop = if needs_fwd_poison {
                            bpc != fn_entry && self.loop_fwd_labels.contains_key(&bpc)
                        } else {
                            !lh.fwd_preds.is_empty()
                                && lh.fwd_preds.iter().all(|p| out_wcache_stamped.get(p) == Some(&true))
                        };
                        if stamp_loop {
                            for &x in &lh.body {
                                active_wc_stamped_locked.insert(x);
                            }
                            active_wc_stamped_headers.push(bpc);
                            wc_fwd_stamp = needs_fwd_poison;
                            self.wcache_gen_stamped = true;
                        }
                        Some(expected)
                    } else {
                        None
                    }
                } else {
                    self.rcache_forward_preds.get(&bpc).and_then(|preds| {
                        let first = *out_wcache.get(&preds[0])?;
                        if preds[1..].iter().all(|p| out_wcache.get(p) == Some(&first)) {
                            self.wcache_gen_stamped = preds
                                .iter()
                                .all(|p| out_wcache_stamped.get(p) == Some(&true));
                            Some(first)
                        } else {
                            None
                        }
                    })
                }
            } else {
                None
            };
            // Every entry path into a framed function (main entry, cold-resume switch, and
            // extra dispatch entries) executes the single prologue's emit_refresh_fpscr_cache
            // (which computes fresh fpscr_bad into w8), and neither emit_paired_vfp_ops,
            // emit_reload_flags, emit_paired_gpr_ops (w8 excluded from csgpr_pool when
            // use_fpscr_cache), emit_cold_resume_switch, nor emit_pc_switch modifies w8.
            // Thus any block whose in-function predecessors all leave w8 valid also has valid
            // w8 when entered via resume/dispatch (extended across safe natural loops in AT1c/AU1a).
            let mut w8_needs_fwd_reload = false;
            self.w8_has_fpscr_bad = if can_prop_w8 && !w8_disallowed.contains(&bpc) {
                if active_w8_locked.contains(&bpc) {
                    true
                } else if verified_w8_loops.contains(&bpc) {
                    let lh = &self.rcache_loop_headers[&bpc];
                    let fwd_ok = if lh.fwd_preds.is_empty() {
                        bpc == fn_entry
                    } else {
                        lh.fwd_preds.iter().all(|p| blk_out_w8.get(p) == Some(&true))
                    };
                    if !fwd_ok {
                        w8_needs_fwd_reload = true;
                    }
                    for &x in &lh.body {
                        active_w8_locked.insert(x);
                    }
                    active_w8_headers.push(bpc);
                    true
                } else {
                    match w8_preds.get(&bpc) {
                        None => bpc == fn_entry,
                        Some(ps) if ps.is_empty() => bpc == fn_entry,
                        Some(ps) => ps.iter().all(|p| blk_out_w8.get(p) == Some(&true)),
                    }
                }
            } else {
                false
            };
            let mut x3_needs_fwd_reload = false;
            self.x3_gen_valid = if self.hoist_x3_gen {
                if self.x3_need.contains(&bpc) {
                    if verified_x3_loops.contains(&bpc) {
                        let lh = &self.rcache_loop_headers[&bpc];
                        let fwd_ok = !x3_disallowed.contains(&bpc)
                            && lh.fwd_preds.iter().all(|p| {
                                self.x3_need.contains(p) || blk_out_x3.get(p) == Some(&true)
                            });
                        if !fwd_ok {
                            x3_needs_fwd_reload = true;
                        }
                        for &x in &lh.body {
                            active_x3_locked.insert(x);
                        }
                        active_x3_headers.push(bpc);
                    }
                    true
                } else if active_x3_locked.contains(&bpc) {
                    true
                } else if verified_x3_loops.contains(&bpc) {
                    let lh = &self.rcache_loop_headers[&bpc];
                    let fwd_ok = !x3_disallowed.contains(&bpc)
                        && lh.fwd_preds.iter().all(|p| {
                            self.x3_need.contains(p) || blk_out_x3.get(p) == Some(&true)
                        });
                    if !fwd_ok {
                        x3_needs_fwd_reload = true;
                    }
                    for &x in &lh.body {
                        active_x3_locked.insert(x);
                    }
                    active_x3_headers.push(bpc);
                    true
                } else if can_prop_x3 && !x3_disallowed.contains(&bpc) {
                    match x3_preds.get(&bpc) {
                        Some(ps) if !ps.is_empty() => {
                            ps.iter().all(|p| blk_out_x3.get(p) == Some(&true))
                        }
                        _ => false,
                    }
                } else {
                    false
                }
            } else {
                false
            };
            self.cur_in_loop = self.plan.loop_pcs.contains(&bpc)
                || self.rcache_loop_headers.values().any(|lh| lh.body.contains(&bpc));
            self.cur_wtlb_poison_mask = self.wtlb_body_masks.get(&bpc).copied().unwrap_or(0);
            self.flags_dirty_in_block = if self.ctx.cfg.block_entry_hooks || !self.uses_flags {
                true
            } else {
                self.dirty_in.get(&bpc).copied().unwrap_or(true)
            };
            let is_sw_block = !wc_locked && self.stream_write_body_blocks.contains(&bpc);
            self.cur_is_sw_block = is_sw_block;
            self.cur_sw_deferred_hdr = if is_sw_block {
                self.sw_deferred_blk_to_hdr.get(&bpc).copied()
            } else {
                None
            };
            if is_sw_block {
                self.wcache = None;
                self.wcache_gen_stamped = false;
            }
            self.cache_alias_base = std::mem::take(&mut block_aliases[idx]);
            let (wc_seeds, wc_claimed) = if wc_locked || is_sw_block {
                (fx_set(), None)
            } else if use_fn_wcache {
                (fn_wcache_holder.take().unwrap(), None)
            } else if self.plan.wcache_fp_reg.is_some() {
                let (s, c) = scan_block_wcache_seeds_and_claimed_with_aliases(
                    &block.insns,
                    &self.cache_alias_base,
                );
                (s, Some(c))
            } else {
                (fx_set(), None)
            };
            self.wcache_seed_pcs = wc_seeds;
            self.rcache_seed_pcs = if rc_locked {
                fx_set()
            } else if use_fn_rcache {
                fn_rcache_holder.take().unwrap()
            } else if self.plan.needs_mem_reads
                && self.plan.stream_read_bases[0].is_none()
                && self.plan.stream_read_bases[1].is_none()
            {
                scan_block_rcache_seeds_with_excl_and_aliases(
                    &block.insns,
                    wc_claimed.as_ref(),
                    &self.cache_alias_base,
                )
            } else {
                fx_set()
            };
            let cp3_lit_img = if self.ctx.cfg.fold_literals { self.ctx.literal_image } else { None };
            self.block_const_addrs = compute_block_const_addrs(&block.insns, cp3_lit_img);
            self.vfp_recent_useful_pcs = if self.plan.needs_guest && self.ctx.cfg.vfp_mode != 0 {
                compute_vfp_recent_useful_pcs(&block.insns, &self.plan.vfp_map)
            } else {
                fx_set()
            };
            self.nz_only_hw_pcs = if self.uses_flags && !self.ctx.cfg.block_entry_hooks {
                // BH1a: Exact CFG+interprocedural C/V deadness from `live_after_by_pc` (passes
                // through LDR/STR/LDM/STM/VLDR/VSTR/POP/BL transparently).
                const FLAG_CV: u8 = crate::liveness::FLAG_C | crate::liveness::FLAG_V;
                let mut set = fx_set();
                for insn in &block.insns {
                    if (self.live_after_by_pc.get(&insn.pc).copied().unwrap_or(0xF) & FLAG_CV) != 0 {
                        continue;
                    }
                    let raw = insn.raw;
                    let cond = (raw >> 28) & 0xF;
                    if cond != 0xE {
                        continue;
                    }
                    let top = (raw >> 26) & 3;
                    let is_dp = top == 0
                        && ((raw & (1 << 25)) != 0 || (raw & 0x90) != 0x90)
                        && (raw & 0x0190_0000) != 0x0100_0000;
                    let is_rrx = is_dp
                        && (raw & (1 << 25)) == 0
                        && (raw & (1 << 4)) == 0
                        && ((raw >> 5) & 0x7F) == 0x03;
                    if is_dp && !is_rrx && (raw & (1 << 20)) != 0 {
                        let op = (raw >> 21) & 0xF;
                        if matches!(op, 0x0 | 0x1 | 0x8 | 0x9 | 0xC | 0xD | 0xE | 0xF)
                            && (matches!(op, 0x8 | 0x9) || ((raw >> 12) & 0xF) != 15)
                        {
                            set.insert(insn.pc);
                        }
                    } else if (raw & 0x0FD0_00F0) == 0x0010_0090 && ((raw >> 16) & 0xF) != 15 {
                        set.insert(insn.pc);
                    }
                }
                set
            } else {
                fx_set()
            };
            self.nz_ephemeral_hw_pcs = if self.uses_flags {
                scan_block_nz_ephemeral_hw_pcs(
                    block,
                    &self.block_live_out,
                    self.ctx.cfg.block_entry_hooks,
                )
            } else {
                fx_set()
            };
            if self.hw_nzcv_valid {
                if self.nzcv_in_hw_only {
                    self.scratch.body.mrs_nzcv(24);
                    self.touched_w24 = true;
                    self.nzcv_in_hw_only = false;
                }
                self.hw_nzcv_valid = false;
            }
            self.hw_nz_valid = false;
            self.clear_recent();

            let blk_lbl = self.blk_label(bpc);
            let body_lbl = self.blk_body_label(bpc);
            let blim_lbl = self.blim_label(bpc);
            let sc_needs_fwd_poison = bpc != fn_entry
                && (self.stream_copy_blocks.contains_key(&bpc)
                    || self.pipelined_copy_blocks.contains_key(&bpc));
            let sw_needs_fwd_poison = bpc != fn_entry && !wc_locked && self.stream_write_headers.contains(&bpc);
            if let Some(&fwd_lbl) = self.loop_fwd_labels.get(&bpc) {
                self.scratch.body.bind(fwd_lbl);
                if x3_needs_fwd_reload {
                    self.scratch.body.ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
                }
                if let Some(pcl) = self.pipelined_copy_blocks.get(&bpc).cloned() {
                    // CQ-3: Inline forward pre-seed of `rcache (rn, 0)` and stamped `wcache (rd, 0)`
                    // for pipelined copy self-loops (e.g. `__aeabi_memcpy`), eliminating both `.cold`
                    // page-table round-trips on iteration 0.
                    self.emit_fwd_rcache_preseed(pcl.rn, 0);
                    self.emit_fwd_wcache_preseed(pcl.rd, 0, true);
                } else if sc_needs_fwd_poison {
                    self.scratch.body.movz_w(16, 0x2000, 0);
                    self.scratch.body.movz_w(17, 0x2000, 0);
                } else {
                    if rc_needs_fwd_poison {
                        if let Some((rc_rn, rc_off)) = self.rcache {
                            self.emit_fwd_rcache_preseed(rc_rn, rc_off);
                        } else {
                            self.scratch.body.movz_w(16, 0x2000, 0);
                        }
                    }
                    if sw_needs_fwd_poison {
                        self.scratch.body.movz_w(17, 0x2000, 0);
                    } else if wc_needs_fwd_poison {
                        if let Some((wc_rn, wc_off)) = self.wcache {
                            self.emit_fwd_wcache_preseed(wc_rn, wc_off, wc_fwd_stamp);
                        } else {
                            self.scratch.body.movz_w(17, 0x2000, 0);
                        }
                    }
                }
                if w8_needs_fwd_reload {
                    self.scratch.body.ldr_w(8, SP, self.fpscr_spill_off as u32);
                }
                if let Some(&wtlb_mask) = self.wtlb_headers.get(&bpc) {
                    self.scratch.body.movn_w(9, 0, 0);
                    if (wtlb_mask & 1) != 0 {
                        self.scratch.body.fmov_s_w(0, 9);
                    }
                    if (wtlb_mask & 2) != 0 {
                        self.scratch.body.fmov_s_w(1, 9);
                    }
                    if (wtlb_mask & 4) != 0 {
                        self.scratch.body.fmov_s_w(2, 9);
                    }
                    if (wtlb_mask & 8) != 0 {
                        self.scratch.body.fmov_s_w(3, 9);
                    }
                }
            }
            let mut stream_byte0_plan: Option<StreamByte0Plan> = None;
            let mut stream_byte0_low_w4: Option<LabelId> = None;
            let needs_blim = self.ctx.cfg.block_entry_hooks || self.blim_checked_blocks.contains(&bpc);
            if self.ctx.cfg.block_entry_hooks {
                let hook_lbl = self.hook_labels[&bpc];
                let hook_done = self.new_label();
                let (word_off, bit_pos) = bit_index_for_pc(bpc);
                self.scratch.body.bind(blk_lbl);
                if self.small_function {
                    self.scratch.body.cbz_lbl(0, 4, blim_lbl);
                } else {
                    let ok = self.new_label();
                    self.scratch.body.cbnz_lbl(0, 4, ok);
                    self.scratch.body.b_lbl(blim_lbl);
                    self.scratch.body.bind(ok);
                }
                self.scratch.body.sub_w_imm(4, 4, 1);
                if abi_v4 {
                    self.scratch.body.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    self.scratch.body.ldr_x(9, 9, OFF_CTX_BLOCK_GATE);
                } else {
                    self.scratch.body.ldr_x(9, 20, OFF_CTX_BLOCK_GATE);
                }
                self.scratch.body.cbz_lbl(1, 9, hook_done);
                self.scratch.body.ldr_x(10, 9, word_off);
                self.scratch.body.tbz_lbl(10, bit_pos as u32, hook_done);
                self.scratch.body.b_lbl(hook_lbl);
                self.scratch.body.bind(hook_done);
                self.scratch.body.bind(body_lbl);

                // Cold hook stub
                let run_hook_sym = self.intern_sym(if abi_v4 {
                    "sm3dl_asm_v4_run_block_hook"
                } else {
                    "sm3dl_asm_run_block_hook"
                });
                self.scratch.cold.bind(hook_lbl);
                let gpr_f = self.flush_promoted_gpr_items(self.written_promoted_gprs);
                Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_f, false);
                let vfp_f = self.flush_promoted_vfp_items(self.written_promoted_vfp);
                Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_f, false, greg);
                self.emit_flush_flags(true);
                if abi_v4 {
                    self.scratch.cold.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    self.scratch.cold.str_w(4, 9, OFF_CTX_BLOCKS_REM);
                    self.scratch.cold.mov_x(0, 21);
                    self.scratch.cold.load_u32(1, bpc);
                    self.scratch.cold.bl_sym(run_hook_sym);
                    self.scratch.cold.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    self.scratch.cold.ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
                } else {
                    self.scratch.cold.str_w(4, 20, OFF_CTX_BLOCKS_REM);
                    self.scratch.cold.mov_x(0, 20);
                    self.emit_load_frame_ptr(1, true);
                    self.scratch.cold.mov_x(2, 21);
                    self.scratch.cold.load_u32(3, bpc);
                    self.scratch.cold.bl_sym(run_hook_sym);
                    self.scratch.cold.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
                }
                if self.plan.needs_mem_reads {
                    self.scratch.cold.movz_w(16, 0x2000, 0);
                }
                if self.plan.wcache_fp_reg.is_some() {
                    self.scratch.cold.movz_w(17, 0x2000, 0);
                }
                let gpr_r = self.reload_promoted_gpr_items(0x7FFF);
                Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_r, true);
                let vfp_r = self.flush_promoted_vfp_items(0xFFFF_FFFF);
                Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_r, true, greg);
                self.emit_reload_flags(true);
                self.emit_refresh_fpscr_cache(true);
                self.scratch.cold.b_lbl(hook_done);
            } else {
                let is_hw_ft_in = self.small_function && self.hw_ft_in_blocks.contains(&bpc);
                let is_direct_hw = self.small_function && self.direct_hw_blim_blocks.contains(&bpc);
                let is_diamond_ft_join = self.pending_sign_diamond_fallthrough_join.take() == Some(bpc);
                if is_hw_ft_in {
                    debug_assert!(self.pass_hw_nzcv_to_next_block);
                    self.pass_hw_nzcv_to_next_block = false;
                    let hw_lbl = self.hw_entry_label(bpc);
                    self.scratch.body.bind(hw_lbl);
                    if needs_blim {
                        let blim_hw = self.blim_hw_label(bpc);
                        self.scratch.body.cbz_lbl(0, 4, blim_hw);
                        self.scratch.body.sub_w_imm(4, 4, 1);
                    }
                    self.scratch.body.bind(body_lbl);
                    // Cold resume enters `blk_lbl` with valid `w24`, restores HW NZCV, and joins `.hot`.
                    self.scratch.cold.bind(blk_lbl);
                    self.scratch.cold.msr_nzcv(24);
                    self.touched_w24 = true;
                    self.scratch.cold.b_lbl(hw_lbl);
                    self.hw_nzcv_valid = true;
                    self.nzcv_in_hw_only = true;
                    self.hw_nz_valid = false;
                    self.hw_cond_test = None;
                    self.flags_dirty_in_block = true;
                } else if is_direct_hw {
                    let hw_lbl = self.hw_entry_label(bpc);
                    self.scratch.body.bind(hw_lbl);
                    if needs_blim {
                        let blim_hw = self.blim_hw_label(bpc);
                        self.scratch.body.cbz_lbl(0, 4, blim_hw);
                        self.scratch.body.sub_w_imm(4, 4, 1);
                        self.scratch.body.bind(body_lbl);
                        // Cold resume enters `blk_lbl` with valid `w24` and uses plain `blim_lbl` (never `mrs`).
                        self.scratch.cold.bind(blk_lbl);
                        self.scratch.cold.cbz_lbl(0, 4, blim_lbl);
                        self.scratch.cold.sub_w_imm(4, 4, 1);
                        self.scratch.cold.b_lbl(body_lbl);
                    } else {
                        self.scratch.body.bind(blk_lbl);
                        self.scratch.body.bind(body_lbl);
                    }
                } else if is_diamond_ft_join {
                    // CK-2: Straight-line fallthrough from fused `sign_mul_asr` diamond.
                    if needs_blim {
                        self.scratch.body.bind(body_lbl);
                        self.scratch.cold.bind(blk_lbl);
                        self.scratch.cold.cbz_lbl(0, 4, blim_lbl);
                        self.scratch.cold.sub_w_imm(4, 4, 1);
                        self.scratch.cold.b_lbl(body_lbl);
                    } else {
                        self.scratch.body.bind(blk_lbl);
                        self.scratch.body.bind(body_lbl);
                    }
                } else {
                    if needs_blim {
                        stream_byte0_plan = self.plan_stream_byte0_cmp_entry(block);
                    }
                    let fuse_w4_2 = stream_byte0_plan
                        .as_ref()
                        .map_or(false, |p| {
                            p.inline_mm.is_some()
                                && p.inline_b1.is_some()
                                && self.blim_checked_blocks.contains(&p.match_pc)
                        });
                    self.scratch.body.bind(blk_lbl);
                    if needs_blim {
                        if fuse_w4_2 {
                            let low_w4_lbl = self.new_label();
                            self.scratch.body.subs_w_imm(4, 4, 2);
                            self.scratch.body.b_cond_lbl(CC_LO, low_w4_lbl);
                            stream_byte0_low_w4 = Some(low_w4_lbl);
                        } else {
                            if self.small_function {
                                self.scratch.body.cbz_lbl(0, 4, blim_lbl);
                            } else {
                                let ok = self.new_label();
                                self.scratch.body.cbnz_lbl(0, 4, ok);
                                self.scratch.body.b_lbl(blim_lbl);
                                self.scratch.body.bind(ok);
                            }
                            self.scratch.body.sub_w_imm(4, 4, 1);
                        }
                    }
                    self.scratch.body.bind(body_lbl);
                }
            }

            // Cold block-limit stub (elided for unchecked acyclic interior blocks)
            if needs_blim {
            let blim_nf = self.uses_flags
                && !self.ctx.cfg.block_entry_hooks
                && !self.hw_ft_in_blocks.contains(&bpc)
                && !self.direct_hw_blim_blocks.contains(&bpc)
                && !self.dirty_in.get(&bpc).copied().unwrap_or(true);
            if bpc == fn_entry && self.entry_not_reentered {
                used_blim_raw = true;
                self.scratch.cold.bind(blim_lbl);
                self.scratch.cold.movz_w(3, bpc & 0xFFFF, 0);
                self.scratch.cold.b_lbl(blim_raw_lbl);
            } else {
                let (bt_lbl, bt_raw) = if blim_nf {
                    used_blim_tail_nf = true;
                    self.epi_nf_reached = true;
                    (blim_tail_nf_lbl, blim_tail_nf_raw_lbl)
                } else {
                    used_blim_tail = true;
                    self.epi_reached = true;
                    (blim_tail_lbl, blim_tail_raw_lbl)
                };
                self.scratch.cold.bind(blim_lbl);
                if self.cur_sw_deferred_hdr.is_some() {
                    let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
                    self.emit_cold_sw_deferred_flush(fp_c);
                }
                if ((bpc >> 16) & 0xFFFF) == fn_hi16 {
                    self.scratch.cold.movz_w(3, bpc & 0xFFFF, 0);
                    self.scratch.cold.b_lbl(bt_lbl);
                } else {
                    self.scratch.cold.load_u32(3, bpc);
                    self.scratch.cold.b_lbl(bt_raw);
                }
            }
            }

            // Emit block body instructions
            let insns = &block.insns;
            let n_insns = insns.len();
            let n_body = n_insns.saturating_sub(1);
            let (flags_live_before, live_out_flags) = if self.uses_flags && !self.ctx.cfg.block_entry_hooks {
                let (lb, lo) = self.compute_block_flags_live_before(block);
                (Some(lb), lo)
            } else {
                (None, 0xFu8)
            };
            let fallthrough_target = if n_insns >= 2
                && block.successors.len() == 1
                && block.successors[0].kind == EdgeKind::Fallthrough
            {
                block.successors[0].target
            } else {
                None
            };
            let base_coal_limit = if fallthrough_target.is_some() { n_insns } else { n_body };
            let can_coal_vfp = self.ctx.cfg.vfp_mode != 0;

            // BS5a + BV2: Flag-setting ALU (`SUBS/ADDS/ANDS/ORRS/EORS/BICS/MOVS/MVNS/RSBS/MULS/MLAS`)
            // + zero-or-more non-flag-touching/non-clobbering ops + `BEQ`/`BNE` with dead outgoing flags ->
            // strip S-bit (`raw & !(1<<20)`) and fuse `BEQ`/`BNE` into `cbz`/`cbnz reg(r_z), target`!
            // For adjacent (`j + 1 == n_body`), only fuse ops lacking a 1-insn flag-setting AArch64 form
            // (`EORS`, `ORRS`, `MOVS` shifted/imm, `MVNS`, `MULS`, `MLAS`), saving `cmp #0` (e.g. Yaz0 `LSRS; BNE`).
            let deferred_cbz: Option<(usize, u8, u32, u32, u32)> = if self.uses_flags
                && !self.ctx.cfg.block_entry_hooks
                && self.small_function
                && n_insns >= 2
                && fallthrough_target.is_none()
                && !self.pipelined_copy_blocks.contains_key(&bpc)
                && !self.swar_read_loops.contains_key(&bpc)
            {
                let term = insns[n_body];
                let tcond = (term.raw >> 28) & 0xF;
                let target = branch_target(term.pc, term.raw);
                let ft_pc = term.pc.wrapping_add(4);
                if (tcond == 0 || tcond == 1)
                    && (term.raw & 0x0F00_0000) == 0x0A00_0000
                    && self.block_pcs.contains(&target)
                    && block.successors.iter().any(|e| e.kind == EdgeKind::Fallthrough)
                    && self.block_live_in.get(&target).copied().unwrap_or(0xF) == 0
                    && self.block_live_in.get(&ft_pc).copied().unwrap_or(0xF) == 0
                {
                    let mut found_z: Option<(usize, u8)> = None;
                    for j in (0..n_body).rev() {
                        let rj = insns[j].raw;
                        if (rj >> 28) != 0xE {
                            break;
                        }
                        let eff = instruction_effects_raw(rj);
                        if eff.flag_writes != 0 {
                            let is_adj = j + 1 == n_body;
                            if eff.flag_reads == 0
                                && ((rj >> 26) & 3) == 0
                                && (rj & (1 << 20)) != 0
                            {
                                let is_mul = (rj & 0x0FC0_00F0) == 0x0000_0090;
                                let is_dp = ((rj & (1 << 25)) != 0 || (rj & 0x90) != 0x90)
                                    && (rj & 0x0190_0000) != 0x0100_0000;
                                let cand_rz: Option<u8> = if is_mul {
                                    // MULS / MLAS: Rd is bits 19..16; no 1-insn flag-setting AArch64 form!
                                    let rd = ((rj >> 16) & 0xF) as u8;
                                    let acc = (rj & (1 << 21)) != 0;
                                    let ok_mul = !acc || ((rj >> 12) & 0xF) != 15;
                                    if ok_mul && rd < 15 && (rj & 0xF) != 15 && ((rj >> 8) & 0xF) != 15 {
                                        Some(rd)
                                    } else {
                                        None
                                    }
                                } else if is_dp {
                                    let op = (rj >> 21) & 0xF;
                                    let is_rrx = (rj & (1 << 25)) == 0
                                        && (rj & (1 << 4)) == 0
                                        && ((rj >> 5) & 0x7F) == 0x03;
                                    let r_z = ((rj >> 12) & 0xF) as u8;
                                    let adj_ok = !is_adj
                                        || matches!(op, 0x1 | 0xC | 0xF)
                                        || (op == 0xD
                                            && ((rj & (1 << 25)) != 0
                                                || ((rj >> 4) & 0xFF) != 0));
                                    if !is_rrx && adj_ok && matches!(op, 0x0..=0x4 | 0xC..=0xF) && r_z < 15 {
                                        Some(r_z)
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                if let Some(r_z) = cand_rz {
                                    if insns[j + 1..n_body].iter().all(|mid| {
                                        (crate::program_info::insn_gpr_vfp_rw(mid.raw).1 & (1u16 << r_z)) == 0
                                    }) {
                                        found_z = Some((j, r_z));
                                    }
                                }
                            }
                            break;
                        }
                        if eff.flag_reads != 0 {
                            break;
                        }
                    }
                    found_z.map(|(zi, rz)| (zi, rz, tcond, target, ft_pc))
                } else {
                    None
                }
            } else {
                None
            };

            // CD1 + CE4a: Sink pure unconditional `CMP`/`CMN`/`TST`/`TEQ` past non-interfering
            // unconditional non-flag-touching ops (especially `STR`/`LDR`, which clobber HW NZCV
            // and would otherwise force `mrs x24, NZCV` + `bic`/`tst`/`msr`) directly to a
            // trailing flag-reading terminal (`B<cc>`, `BX<cc>`, `BL<cc>`, `ADD/LDR<cc> pc`,
            // `POP<cc>`, or a predicated fallthrough op)!
            let deferred_cmp_branch: Option<(usize, IrInsn)> = if deferred_cbz.is_none()
                && !self.ctx.cfg.block_entry_hooks
                && self.small_function
                && n_body < n_insns
                && n_body >= 2
                && !self.pipelined_copy_blocks.contains_key(&bpc)
                && !self.swar_read_loops.contains_key(&bpc)
            {
                let term = insns[n_body];
                let tcond = (term.raw >> 28) & 0xF;
                let ft_pc = term.pc.wrapping_add(4);
                let is_br = tcond < 0xE && (term.raw & 0x0F00_0000) == 0x0A00_0000;
                let is_ret_lr = tcond < 0xE
                    && matches!(term.raw & 0x0FFF_FFFF, 0x012F_FF1E | 0x01A0_F00E);
                let term_dead_br_ok = fallthrough_target.is_none()
                    && block.successors.iter().any(|e| e.kind == EdgeKind::Fallthrough)
                    && self.block_live_in.get(&ft_pc).copied().unwrap_or(0xF) == 0
                    && if is_br {
                        let target = branch_target(term.pc, term.raw);
                        self.block_pcs.contains(&target)
                            && self.block_live_in.get(&target).copied().unwrap_or(0xF) == 0
                    } else if is_ret_lr {
                        self.return_flags_dead
                    } else {
                        false
                    };
                let term_reads_flags = instruction_effects_raw(term.raw).flag_reads != 0;
                if term_dead_br_ok || term_reads_flags {
                    let mut found: Option<(usize, IrInsn)> = None;
                    for j in (0..n_body).rev() {
                        let rj = insns[j].raw;
                        if (rj >> 28) != 0xE {
                            break;
                        }
                        let eff = instruction_effects_raw(rj);
                        if eff.flag_writes != 0 {
                            let pre_dead = flags_live_before
                                .as_ref()
                                .map_or(false, |lb| lb[j] == 0);
                            if j + 1 < n_body
                                && eff.flag_reads == 0
                                && ((rj >> 26) & 3) == 0
                                && (rj & (1 << 20)) != 0
                                && ((rj & (1 << 25)) != 0 || (rj & 0x90) != 0x90)
                                && (rj & 0x0190_0000) != 0x0100_0000
                            {
                                let op = (rj >> 21) & 0xF;
                                let is_imm = (rj & (1 << 25)) != 0;
                                let is_rrx = !is_imm
                                    && (rj & (1 << 4)) == 0
                                    && ((rj >> 5) & 0x7F) == 0x03;
                                let op_ok = matches!(op, 0xA | 0xB)
                                    || (matches!(op, 0x8 | 0x9)
                                        && (pre_dead
                                            || (term_dead_br_ok && matches!(tcond, 0 | 1 | 4 | 5))));
                                if op_ok && !is_rrx && (term_dead_br_ok || pre_dead) {
                                    let rn = (rj >> 16) & 0xF;
                                    let rm = rj & 0xF;
                                    let rs = (rj >> 8) & 0xF;
                                    let reg_shift = !is_imm && (rj & (1 << 4)) != 0;
                                    let regs_ok = rn < 15
                                        && (is_imm || rm < 15)
                                        && (!reg_shift || rs < 15);
                                    if regs_ok {
                                        let mut rmask = 1u16 << rn;
                                        if !is_imm {
                                            rmask |= 1u16 << rm;
                                        }
                                        if reg_shift {
                                            rmask |= 1u16 << rs;
                                        }
                                        let mut crossed_clobber = false;
                                        let mids_ok = insns[j + 1..n_body].iter().all(|mid| {
                                            let mr = mid.raw;
                                            let (_, gw, _, _, may_throw) =
                                                crate::program_info::insn_gpr_vfp_rw(mr);
                                            if !crate::abi::cond_body_preserves_nzcv(mr)
                                                && !self.is_folded_literal_load(mr, mid.pc)
                                            {
                                                crossed_clobber = true;
                                            }
                                            !may_throw
                                                && (mr & 0x0F00_0000) != 0x0F00_0000
                                                && (gw & rmask) == 0
                                        });
                                        if mids_ok && (term_dead_br_ok || crossed_clobber) {
                                            found = Some((j, insns[j]));
                                        }
                                    }
                                }
                            }
                            break;
                        }
                        if eff.flag_reads != 0 {
                            break;
                        }
                    }
                    found
                } else {
                    None
                }
            } else {
                None
            };

            // CE4b: Mid-block deferred `CMP`/`CMN`/`TST`/`TEQ` sinking across non-interfering
            // HW-NZCV-clobbering ops (e.g. `CMP r5, #1; STR r0, [r4, #0x2c]; LDRNE ...`) right
            // before the next flag consumer `k < n_body` — eliminating `mrs x24, NZCV` + `tst/tbnz`!
            let mut deferred_mid_cmps: Vec<(usize, usize)> = Vec::new();
            if !self.ctx.cfg.block_entry_hooks
                && self.small_function
                && n_body >= 3
                && !self.pipelined_copy_blocks.contains_key(&bpc)
                && !self.swar_read_loops.contains_key(&bpc)
            {
                if let Some(ref lb) = flags_live_before {
                    let skip_z = deferred_cbz.map(|t| t.0);
                    let skip_term = deferred_cmp_branch.map(|t| t.0);
                    let mut j = 0usize;
                    while j + 2 <= n_body {
                        if Some(j) == skip_z || Some(j) == skip_term || lb[j] != 0 {
                            j += 1;
                            continue;
                        }
                        let rj = insns[j].raw;
                        if (rj >> 28) != 0xE
                            || ((rj >> 26) & 3) != 0
                            || (rj & (1 << 20)) == 0
                            || ((rj & (1 << 25)) == 0 && (rj & 0x90) == 0x90)
                            || (rj & 0x0190_0000) == 0x0100_0000
                        {
                            j += 1;
                            continue;
                        }
                        let op = (rj >> 21) & 0xF;
                        let is_imm = (rj & (1 << 25)) != 0;
                        let is_rrx = !is_imm
                            && (rj & (1 << 4)) == 0
                            && ((rj >> 5) & 0x7F) == 0x03;
                        if !matches!(op, 0x8 | 0x9 | 0xA | 0xB) || is_rrx {
                            j += 1;
                            continue;
                        }
                        let rn = (rj >> 16) & 0xF;
                        let rm = rj & 0xF;
                        let rs = (rj >> 8) & 0xF;
                        let reg_shift = !is_imm && (rj & (1 << 4)) != 0;
                        if rn >= 15 || (!is_imm && rm >= 15) || (reg_shift && rs >= 15) {
                            j += 1;
                            continue;
                        }
                        let mut rmask = 1u16 << rn;
                        if !is_imm {
                            rmask |= 1u16 << rm;
                        }
                        if reg_shift {
                            rmask |= 1u16 << rs;
                        }
                        let mut crossed_clobber = false;
                        let mut matched_k: Option<usize> = None;
                        for k in (j + 1)..n_body {
                            let rk = insns[k].raw;
                            let ek = instruction_effects_raw(rk);
                            if (rk >> 28) != 0xE || ek.flag_reads != 0 {
                                if k > j + 1 && crossed_clobber {
                                    matched_k = Some(k);
                                }
                                break;
                            }
                            if ek.flag_writes != 0 {
                                break;
                            }
                            let (_, gw, _, _, may_throw) =
                                crate::program_info::insn_gpr_vfp_rw(rk);
                            if may_throw
                                || (rk & 0x0F00_0000) == 0x0F00_0000
                                || (gw & rmask) != 0
                            {
                                break;
                            }
                            if !crate::abi::cond_body_preserves_nzcv(rk)
                                && !self.is_folded_literal_load(rk, insns[k].pc)
                            {
                                crossed_clobber = true;
                            }
                        }
                        if let Some(k) = matched_k {
                            deferred_mid_cmps.push((j, k));
                            j = k;
                        } else {
                            j += 1;
                        }
                    }
                }
            }
            let base_coal_limit = if deferred_cmp_branch.is_some() {
                base_coal_limit.min(n_body)
            } else {
                base_coal_limit
            };
            let mut mid_cmp_cursor = 0usize;
            let mut pending_mid_cmp: Option<(usize, IrInsn)> = None;

            let mut bi = 0usize;
            let mut u5_stepped_to = 0usize;
            if let Some(pcl) = self.pipelined_copy_blocks.get(&bpc).cloned() {
                self.emit_pipelined_copy_body(block, &pcl, blk_lbl, blim_lbl, live_out_flags);
                bi = n_insns + 1;
            } else if let Some(sb0) = stream_byte0_plan.take() {
                self.emit_stream_byte0_cmp_entry(block, sb0, blim_lbl, stream_byte0_low_w4);
                bi = n_insns + 1;
            } else if let Some(&swar) = self.swar_read_loops.get(&bpc) {
                if !self.hw_ft_in_blocks.contains(&bpc) && self.in_cond_depth == 0 {
                    self.emit_swar_read_fast_path(swar);
                }
            }
            while bi < n_body {
                while u5_stepped_to < bi {
                    self.known_u5_regs = step_known_u5(self.known_u5_regs, insns[u5_stepped_to].raw);
                    u5_stepped_to += 1;
                }
                if self.nzcv_in_hw_only {
                    if let Some(ref lb) = flags_live_before {
                        if lb[bi] == 0 {
                            self.nzcv_in_hw_only = false;
                            self.hw_nzcv_valid = false;
                            self.hw_nz_valid = false;
                        }
                    }
                }
                if let Some((emit_at, cmp_insn)) = pending_mid_cmp {
                    if bi == emit_at {
                        self.emit_non_control(cmp_insn.raw, cmp_insn.pc);
                        if self.uses_flags && !self.flags_dirty_in_block {
                            self.flags_dirty_in_block = true;
                        }
                        pending_mid_cmp = None;
                    }
                }
                while mid_cmp_cursor < deferred_mid_cmps.len()
                    && deferred_mid_cmps[mid_cmp_cursor].0 < bi
                {
                    mid_cmp_cursor += 1;
                }
                if mid_cmp_cursor < deferred_mid_cmps.len()
                    && deferred_mid_cmps[mid_cmp_cursor].0 == bi
                {
                    let (_, emit_at) = deferred_mid_cmps[mid_cmp_cursor];
                    mid_cmp_cursor += 1;
                    self.nzcv_in_hw_only = false;
                    self.hw_nzcv_valid = false;
                    self.hw_nz_valid = false;
                    self.hw_cond_test = None;
                    pending_mid_cmp = Some((emit_at, insns[bi]));
                    bi += 1;
                    continue;
                }
                let coal_limit = if let Some((emit_at, _)) = pending_mid_cmp {
                    base_coal_limit.min(emit_at)
                } else {
                    base_coal_limit
                };
                let insn = insns[bi];
                let raw = insn.raw;
                if let Some((z_idx, _, _, _, _)) = deferred_cbz {
                    if bi == z_idx {
                        self.emit_non_control(raw & !(1 << 20), insn.pc);
                        bi += 1;
                        continue;
                    }
                }
                if let Some((cmp_idx, _)) = deferred_cmp_branch {
                    if bi == cmp_idx {
                        if self.nzcv_in_hw_only {
                            self.nzcv_in_hw_only = false;
                            self.hw_nzcv_valid = false;
                            self.hw_nz_valid = false;
                        }
                        bi += 1;
                        continue;
                    }
                }
                // Fused VCMP(E).F32/F64 + VMRS APSR_nzcv, FPSCR
                if check_vcmp
                    && bi + 1 < coal_limit
                    && insns[bi + 1].raw == 0xEEF1_FA10
                    && self.flags_needed(insns[bi + 1].pc)
                {
                    let fpscr_dead = self.fpscr_nzcv_dead_after_vmrs.contains(&insns[bi + 1].pc);
                    if (raw & 0xFFBF_0F50) == 0xEEB4_0A40 {
                        self.emit_fused_vcmp_vmrs(raw, insn.pc, fpscr_dead);
                        if self.uses_flags {
                            self.flags_dirty_in_block = true;
                        }
                        bi += 2;
                        continue;
                    }
                    if (raw & 0xFFBF_0F50) == 0xEEB4_0B40 && (raw & ((1 << 22) | (1 << 5))) == 0 {
                        self.emit_fused_vcmp64_vmrs(raw, insn.pc, fpscr_dead);
                        if self.uses_flags {
                            self.flags_dirty_in_block = true;
                        }
                        bi += 2;
                        continue;
                    }
                }
                // AG1 + AI3 + BM4 + CI3: Coalesced PUSH {gpr} [+ 0..4 pure non-SP GPR ops]
                // [+ VPUSH {vfp}] [+ 0..3 pure non-SP GPR ops] [+ SUB sp, sp, #imm1]
                // [+ 0..3 pure non-SP GPR ops + SUB sp, sp, #imm2] prologue.
                if self.plan.needs_mem_writes && (raw & 0xFFFF_0000) == 0xE92D_0000 {
                    let mut k = bi + 1;
                    let k_cap = (bi + 5).min(coal_limit);
                    while k < k_cap && is_pure_prologue_hoist_ok(insns[k].raw) {
                        k += 1;
                    }
                    if self.plan.needs_guest
                        && k < coal_limit
                        && (insns[k].raw & 0xFFBF_0E00) == 0xED2D_0A00
                    {
                        let mut m = k + 1;
                        let m_cap = (k + 4).min(coal_limit);
                        while m < m_cap && is_pure_prologue_hoist_ok(insns[m].raw) {
                            m += 1;
                        }
                        let sub_imm = if m < coal_limit && (insns[m].raw & 0xFFFF_F000) == 0xE24D_D000 {
                            let rm = insns[m].raw;
                            let imm = (rm & 0xFF).rotate_right(((rm >> 8) & 0xF) * 2);
                            if imm > 0 && imm <= 0xFFF { imm } else { 0 }
                        } else {
                            0
                        };
                        if sub_imm > 0 {
                            let mut m2 = m + 1;
                            let m2_cap = (m + 4).min(coal_limit);
                            while m2 < m2_cap && is_pure_prologue_hoist_ok(insns[m2].raw) {
                                m2 += 1;
                            }
                            let sub_imm2 = if m2 < coal_limit && (insns[m2].raw & 0xFFFF_F000) == 0xE24D_D000 {
                                let rm2 = insns[m2].raw;
                                let imm2 = (rm2 & 0xFF).rotate_right(((rm2 >> 8) & 0xF) * 2);
                                if imm2 > 0 && sub_imm + imm2 <= 0xFFF { imm2 } else { 0 }
                            } else {
                                0
                            };
                            if sub_imm2 > 0 && self.try_emit_coalesced_push_vpush(insns[bi], insns[k], sub_imm + sub_imm2) {
                                for mid in &insns[bi + 1..k] {
                                    self.emit_non_control(mid.raw, mid.pc);
                                }
                                for mid in &insns[k + 1..m] {
                                    self.emit_non_control(mid.raw, mid.pc);
                                }
                                for mid in &insns[m + 1..m2] {
                                    self.emit_non_control(mid.raw, mid.pc);
                                }
                                bi = m2 + 1;
                                continue;
                            }
                            if self.try_emit_coalesced_push_vpush(insns[bi], insns[k], sub_imm) {
                                for mid in &insns[bi + 1..k] {
                                    self.emit_non_control(mid.raw, mid.pc);
                                }
                                for mid in &insns[k + 1..m] {
                                    self.emit_non_control(mid.raw, mid.pc);
                                }
                                bi = m + 1;
                                continue;
                            }
                        }
                        if self.try_emit_coalesced_push_vpush(insns[bi], insns[k], 0) {
                            for mid in &insns[bi + 1..k] {
                                self.emit_non_control(mid.raw, mid.pc);
                            }
                            bi = k + 1;
                            continue;
                        }
                    } else if k < coal_limit && (insns[k].raw & 0xFFFF_F000) == 0xE24D_D000 {
                        let rk = insns[k].raw;
                        let sub_imm = (rk & 0xFF).rotate_right(((rk >> 8) & 0xF) * 2);
                        let gpr_mask = raw & 0xFFFF;
                        let gpr_bytes = gpr_mask.count_ones() * 4;
                        if sub_imm > 0
                            && gpr_mask != 0
                            && (gpr_mask & ((1 << 13) | (1 << 15))) == 0
                            && gpr_bytes + sub_imm <= 0xFFF
                        {
                            let mut k2 = k + 1;
                            let k2_cap = (k + 4).min(coal_limit);
                            while k2 < k2_cap && is_pure_prologue_hoist_ok(insns[k2].raw) {
                                k2 += 1;
                            }
                            let sub_imm2 = if k2 < coal_limit && (insns[k2].raw & 0xFFFF_F000) == 0xE24D_D000 {
                                let rk2 = insns[k2].raw;
                                let imm2 = (rk2 & 0xFF).rotate_right(((rk2 >> 8) & 0xF) * 2);
                                if imm2 > 0 && gpr_bytes + sub_imm + imm2 <= 0xFFF { imm2 } else { 0 }
                            } else {
                                0
                            };
                            if sub_imm2 > 0 {
                                self.emit_block_transfer_with_sp_adj(raw, insn.pc, 0, sub_imm + sub_imm2);
                                for mid in &insns[bi + 1..k] {
                                    self.emit_non_control(mid.raw, mid.pc);
                                }
                                for mid in &insns[k + 1..k2] {
                                    self.emit_non_control(mid.raw, mid.pc);
                                }
                                bi = k2 + 1;
                                continue;
                            }
                            self.emit_block_transfer_with_sp_adj(raw, insn.pc, 0, sub_imm);
                            for mid in &insns[bi + 1..k] {
                                self.emit_non_control(mid.raw, mid.pc);
                            }
                            bi = k + 1;
                            continue;
                        }
                    }
                }
                // AI3 + CI3: Coalesced ADD sp, sp, #imm1 [+ ADD sp, sp, #imm2] + [VPOP {vfp}] + POP {gpr[, pc]} epilogue
                if self.plan.needs_mem_reads && (raw & 0xFFFF_F000) == 0xE28D_D000 {
                    let add_imm1 = (raw & 0xFF).rotate_right(((raw >> 8) & 0xF) * 2);
                    if add_imm1 > 0 && add_imm1 <= 0xFFF {
                        let (sp_end, add_imm) = if bi + 1 < coal_limit
                            && (insns[bi + 1].raw & 0xFFFF_F000) == 0xE28D_D000
                        {
                            let r2 = insns[bi + 1].raw;
                            let add_imm2 = (r2 & 0xFF).rotate_right(((r2 >> 8) & 0xF) * 2);
                            if add_imm2 > 0 && add_imm1 + add_imm2 <= 0xFFF {
                                (bi + 2, add_imm1 + add_imm2)
                            } else {
                                (bi + 1, add_imm1)
                            }
                        } else {
                            (bi + 1, add_imm1)
                        };
                        if self.plan.needs_guest
                            && sp_end + 1 == n_body
                            && (insns[sp_end].raw & 0xFFBF_0E00) == 0xECBD_0A00
                            && (insns[n_body].raw & 0xFFFF_8000) == 0xE8BD_8000
                            && self.try_emit_coalesced_vpop_pop(insns[sp_end], insns[n_body], true, add_imm)
                        {
                            bi = n_insns + 1;
                            break;
                        }
                        if self.plan.needs_guest
                            && sp_end + 1 < coal_limit
                            && (insns[sp_end].raw & 0xFFBF_0E00) == 0xECBD_0A00
                            && (insns[sp_end + 1].raw & 0xFFFF_8000) == 0xE8BD_0000
                            && self.try_emit_coalesced_vpop_pop(insns[sp_end], insns[sp_end + 1], false, add_imm)
                        {
                            bi = sp_end + 2;
                            continue;
                        }
                        if sp_end == n_body && (insns[n_body].raw & 0xFFFF_8000) == 0xE8BD_8000 {
                            let gpr_mask = insns[n_body].raw & 0xFFFF;
                            let gpr_bytes = gpr_mask.count_ones() * 4;
                            if gpr_mask != 0 && (gpr_mask & (1 << 13)) == 0 && add_imm + gpr_bytes <= 0xFFF {
                                self.emit_block_transfer_with_sp_adj(insns[n_body].raw, insns[n_body].pc, add_imm, 0);
                                bi = n_insns + 1;
                                break;
                            }
                        }
                        if sp_end < coal_limit && (insns[sp_end].raw & 0xFFFF_8000) == 0xE8BD_0000 {
                            let gpr_mask = insns[sp_end].raw & 0xFFFF;
                            let gpr_bytes = gpr_mask.count_ones() * 4;
                            if gpr_mask != 0 && (gpr_mask & (1 << 13)) == 0 && add_imm + gpr_bytes <= 0xFFF {
                                self.emit_block_transfer_with_sp_adj(insns[sp_end].raw, insns[sp_end].pc, add_imm, 0);
                                bi = sp_end + 1;
                                continue;
                            }
                        }
                    }
                }
                // AG1: Coalesced VPOP {vfp} + POP {gpr[, pc]} epilogue
                if self.plan.needs_mem_reads
                    && self.plan.needs_guest
                    && (raw & 0xFFBF_0E00) == 0xECBD_0A00
                {
                    if bi + 1 == n_body
                        && (insns[n_body].raw & 0xFFFF_8000) == 0xE8BD_8000
                        && self.try_emit_coalesced_vpop_pop(insns[bi], insns[n_body], true, 0)
                    {
                        bi = n_insns + 1;
                        break;
                    }
                    if bi + 1 < coal_limit
                        && (insns[bi + 1].raw & 0xFFFF_8000) == 0xE8BD_0000
                        && self.try_emit_coalesced_vpop_pop(insns[bi], insns[bi + 1], false, 0)
                    {
                        bi += 2;
                        continue;
                    }
                }
                // Coalesced LDM/STM / VLDM/VSTM block copy
                if bi + 1 < coal_limit
                    && ((raw & 0xFFD0_0000) == 0xE890_0000 || (raw & 0xFF90_0E00) == 0xEC90_0A00)
                {
                    let consumed = self.try_emit_coalesced_block_copy(insns, bi, coal_limit);
                    if consumed > 0 {
                        bi += consumed;
                        continue;
                    }
                }
                // Coalesced LDR/STR / VLDR/VSTR (F32 & F64) copy run
                if bi + 3 < coal_limit
                    && self.plan.stream_read_bases[0].is_none()
                    && self.plan.stream_read_bases[1].is_none()
                    && ((raw & 0xFFF0_0000) == 0xE590_0000
                        || (raw & 0xFFB0_0F00) == 0xED90_0A00
                        || (raw & 0xFFF0_0F00) == 0xED90_0B00
                        || (raw & 0xFFF0_0FFF) == 0xE490_0004)
                {
                    let consumed = self.try_emit_coalesced_copy_run(insns, bi, coal_limit);
                    if consumed > 0 {
                        bi += consumed;
                        continue;
                    }
                }
                // Coalesced init stores / Batch AE generalized RW/RMW + AG2 post-inc STR coalescing
                if self.plan.needs_mem_writes
                    && !self.stream_write_insns.contains(&insn.pc)
                    && self.plan.stream_read_bases[0].is_none()
                    && self.plan.stream_read_bases[1].is_none()
                    && bi + 1 < coal_limit
                    && ((raw & 0xFF20_0000) == 0xE500_0000
                        || (raw & 0xFF60_0090) == 0xE140_0090
                        || (raw & 0xFF20_0F00) == 0xED00_0A00
                        || (raw & 0xFF60_0F00) == 0xED00_0B00
                        || (raw & 0xFFF0_0FFF) == 0xE480_0004)
                {
                    let consumed = self.try_emit_coalesced_init_stores(insns, bi, coal_limit);
                    if consumed > 0 {
                        bi += consumed;
                        continue;
                    }
                }
                // Coalesced same-base load/store run (skip for BF2b streaming bases so
                // post-inc loads go through `try_emit_stream_read`).
                if bi + 1 < coal_limit
                    && !self.stream_write_insns.contains(&insn.pc)
                    && self.plan.stream_read_bases[0].is_none()
                    && self.plan.stream_read_bases[1].is_none()
                    && ((raw & 0xFF60_0000) == 0xE500_0000
                        || (raw & 0xFF20_0F00) == 0xED00_0A00
                        || (raw & 0xFF60_0F00) == 0xED00_0B00
                        || (raw & 0xFFE0_0FFF) == 0xE480_0004)
                {
                    let consumed = self.try_emit_coalesced_mem_run(insns, bi, coal_limit);
                    if consumed > 0 {
                        bi += consumed;
                        continue;
                    }
                }
                // Coalesced VFP run (single FPSCR check for entire run; F32 + F64 + bridging VMOVs)
                if can_coal_vfp
                    && bi + 1 < coal_limit
                    && ((raw & 0xFF00_0E10) == 0xEE00_0A00 || (raw & 0xFFF0_0F7F) == 0xEE00_0A10)
                {
                    let consumed = self.try_emit_coalesced_vfp_run(insns, bi, coal_limit);
                    if consumed > 0 {
                        bi += consumed;
                        continue;
                    }
                }
                // CO-1: Standalone fused `VMOV <-> VCVT.F32` direct GPR<->FP conversion
                if self.ctx.cfg.vfp_mode != 0
                    && bi + 1 < coal_limit
                    && ((raw & 0xFFF0_0F7F) == 0xEE00_0A10
                        || matches!(raw & 0xFFBF_0FD0, 0xEEBC_0AC0 | 0xEEBD_0AC0))
                {
                    let consumed = self.try_emit_fused_vmov_vcvt(insns, bi, coal_limit);
                    if consumed > 0 {
                        bi += consumed;
                        continue;
                    }
                }
                // AG3: Paired consecutive plain MOVs touching [x21] -> ldp/stp
                if bi + 1 < coal_limit
                    && ((raw & 0xFFFF_0FF0) == 0xE1A0_0000 || (raw & 0xFFFF_0FFF) == 0xE3A0_0000)
                    && self.try_emit_paired_movs(insns[bi], insns[bi + 1])
                {
                    bi += 2;
                    continue;
                }
                // AV2: Complementary predicated DP pair (`op<cc> rd, ...; op<!cc> rd, ...`) -> single csel/cset
                if bi + 1 < coal_limit
                    && (raw >> 28) < 0xE
                    && ((raw >> 26) & 3) == 0
                    && self.try_emit_complementary_pred_dp_pair(raw, insn.pc, insns[bi + 1].raw, insns[bi + 1].pc)
                {
                    bi += 2;
                    continue;
                }
                // BZ1a: Short-circuit predicated compare/flag-setter + matching/inverse branch fusion
                if (raw >> 28) < 0xE
                    && self.try_emit_short_circuit_cmp_branch(block, insns, bi, n_body, &mut u5_stepped_to)
                {
                    bi = n_insns + 1;
                    break;
                }
                // CE2b: Predicated `CMPNE`/`CMNNE`/`CMPEQ`/`CMNEQ` chain -> branchless `ccmp`/`ccmn`
                // whenever only `Z` (or no flag) is live after the chain (zero `mrs`, zero branches).
                if (raw >> 28) <= 1 {
                    let consumed =
                        self.try_emit_pred_ccmp_chain(insns, bi, coal_limit, &mut u5_stepped_to);
                    if consumed > 0 {
                        bi += consumed;
                        continue;
                    }
                }
                // BJ2: Trailing predicated op(s) + same/inverse-cond branch fusion
                if (raw >> 28) < 0xE
                    && self.try_emit_fused_pred_branch(block, insns, bi, n_body, &mut u5_stepped_to)
                {
                    bi = n_insns + 1;
                    break;
                }
                // CD4a: Non-terminal predicated if-then-else diamond fusion (zero `mrs`)
                if (raw >> 28) < 0xE && bi + 1 < coal_limit {
                    let consumed = self.try_emit_pred_if_else(insns, bi, coal_limit, &mut u5_stepped_to);
                    if consumed > 0 {
                        bi += consumed;
                        continue;
                    }
                }
                // BF4: Consecutive same-predicate instruction run fusion -> single branch
                if (raw >> 28) < 0xE && bi + 1 < coal_limit {
                    let consumed = self.try_emit_cond_run(insns, bi, coal_limit, &mut u5_stepped_to);
                    if consumed > 0 {
                        bi += consumed;
                        continue;
                    }
                }
                // CF2 + CK-2: Branchless if-conversion of signed `(a * x) / 2^k` / `x / 2^k` CFG diamonds
                // (`CMP r_x, #0; BGE/BLT` -> `[shared insn]; RSB #0; [MUL;] ASR #k; RSB #0` vs
                // `[shared insn]; [MUL;] ASR #k`), eliminating 50%-entropy PCM sign branch mispredicts.
                if n_body < n_insns
                    && bi + 1 == n_body
                    && !self.ctx.cfg.block_entry_hooks
                    && self.small_function
                    && self.in_cond_depth == 0
                    && self.try_emit_sign_mul_asr_diamond(block, insn, insns[n_body])
                {
                    bi = n_insns + 1;
                    break;
                }
                // AF3 + BK + BL3: Compare/test [+ ARM32 NOP(s)] + conditional branch/return fusion
                if n_body < n_insns
                    && (bi + 1 == n_body
                        || (bi + 1 < n_body
                            && insns[bi + 1..n_body]
                                .iter()
                                .all(|i| matches!(i.raw, 0xE320_F000 | 0xE1A0_0000))))
                    && !self.ctx.cfg.block_entry_hooks
                    && self.small_function
                    && self.try_emit_fused_cmp_branch(block, insn, insns[n_body])
                {
                    bi = n_insns + 1;
                    break;
                }
                // CC2: Single predicated non-branchless op whose outgoing flags are dead
                // (mirrors BX6+BZ1b in `try_emit_cond_run`): consume HW NZCV directly in
                // `begin_cond` without materializing `mrs x24, NZCV`.
                let cond = (raw >> 28) & 0xF;
                if cond < 0xE
                    && self.uses_flags
                    && !self.ctx.cfg.block_entry_hooks
                    && self.in_cond_depth == 0
                    && self.hw_nzcv_valid
                    && self.nzcv_in_hw_only
                    && cond_run_op_ok(raw, cond)
                    && !cond_run_writes_flags(raw)
                    && !cond_run_reads_other_flags(raw)
                    && !is_branchless_pred_op(raw)
                    && self
                        .live_after_by_pc
                        .get(&insn.pc)
                        .copied()
                        .unwrap_or(0xF)
                        == 0
                {
                    self.nzcv_in_hw_only = false;
                    if !self.dirty_in.get(&self.cur_block_pc).copied().unwrap_or(true)
                        && !self.touched_w24
                    {
                        self.flags_dirty_in_block = false;
                    }
                }
                self.emit_non_control(raw, insn.pc);
                if self.uses_flags && !self.flags_dirty_in_block && instruction_effects_raw(raw).flag_writes != 0 {
                    self.flags_dirty_in_block = true;
                }
                bi += 1;
            }

            if bi == n_insns + 1 {
                // Terminal already emitted by AF3 compare-and-branch or AG1 VPOP+POP{pc} fusion.
            } else if bi == n_insns {
                let ft = fallthrough_target.unwrap();
                if self.nzcv_in_hw_only && !self.ctx.cfg.block_entry_hooks && live_out_flags == 0 {
                    self.nzcv_in_hw_only = false;
                    self.hw_nzcv_valid = false;
                    self.hw_nz_valid = false;
                }
                self.emit_goto_or_branch(ft);
            } else if let Some((_, r_z, tcond, target, ft_pc)) = deferred_cbz {
                while u5_stepped_to < bi {
                    self.known_u5_regs = step_known_u5(self.known_u5_regs, insns[u5_stepped_to].raw);
                    u5_stepped_to += 1;
                }
                self.nzcv_in_hw_only = false;
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
                self.hw_cond_test = None;
                let z_w = self.reg_or_load(9, r_z, insns[n_body].pc);
                let tgt_lbl = self.branch_target_label(target);
                if tcond == 0 {
                    self.hot().cbz_lbl(0, z_w, tgt_lbl);
                } else {
                    self.hot().cbnz_lbl(0, z_w, tgt_lbl);
                }
                self.emit_goto_or_branch(ft_pc);
            } else if let Some((_, cmp_insn)) = deferred_cmp_branch {
                while u5_stepped_to < bi {
                    self.known_u5_regs = step_known_u5(self.known_u5_regs, insns[u5_stepped_to].raw);
                    u5_stepped_to += 1;
                }
                self.nzcv_in_hw_only = false;
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
                self.hw_cond_test = None;
                if !self.try_emit_fused_cmp_branch(block, cmp_insn, insns[n_body]) {
                    self.emit_non_control(cmp_insn.raw, cmp_insn.pc);
                    if self.uses_flags && !self.flags_dirty_in_block {
                        self.flags_dirty_in_block = true;
                    }
                    self.emit_terminal(block);
                }
            } else if n_insns > 0 {
                while u5_stepped_to < bi {
                    self.known_u5_regs = step_known_u5(self.known_u5_regs, insns[u5_stepped_to].raw);
                    u5_stepped_to += 1;
                }
                if self.nzcv_in_hw_only {
                    if let Some(ref lb) = flags_live_before {
                        if lb[bi] == 0 {
                            self.nzcv_in_hw_only = false;
                            self.hw_nzcv_valid = false;
                            self.hw_nz_valid = false;
                        }
                    }
                }
                self.emit_terminal(block);
            }

            if self.nzcv_in_hw_only {
                if self.ctx.cfg.block_entry_hooks || live_out_flags != 0 {
                    self.scratch.body.mrs_nzcv(24);
                    self.touched_w24 = true;
                }
                self.nzcv_in_hw_only = false;
            }
            if use_fn_rcache && (bi == n_insns || rcache_terminal_preserves_cache(block)) {
                if let Some(rc) = self.rcache {
                    out_rcache.insert(bpc, rc);
                }
            }
            if use_fn_wcache && (bi == n_insns || rcache_terminal_preserves_cache(block)) {
                if let Some(wc) = self.wcache {
                    out_wcache.insert(bpc, wc);
                    if self.wcache_gen_stamped {
                        out_wcache_stamped.insert(bpc, true);
                    }
                }
            }
            if can_prop_w8 {
                blk_out_w8.insert(
                    bpc,
                    self.w8_has_fpscr_bad && (bi == n_insns || rcache_terminal_preserves_cache(block)),
                );
            }
            if can_prop_x3 {
                blk_out_x3.insert(
                    bpc,
                    self.x3_gen_valid && (bi == n_insns || rcache_terminal_preserves_cache(block)),
                );
            }
            if self.plan.needs_mem_writes && self.cur_sw_deferred_hdr.is_none() {
                sink_block_range_gen_flushes(
                    &mut self.scratch.body.ops,
                    blk_body_start,
                    &mut self.scratch.cold.ops,
                    blk_cold_start,
                );
            }
        }
        self.next_block_pc = None;
        for (hpc, expected) in &active_rc_headers {
            for &bp in &self.rcache_loop_headers[hpc].back_preds {
                debug_assert_eq!(
                    out_rcache.get(&bp),
                    Some(expected),
                    "AS1b rcache back-edge mismatch: header=0x{hpc:08x} back_pred=0x{bp:08x} expected={expected:?} got={:?}",
                    out_rcache.get(&bp)
                );
            }
        }
        for (hpc, expected) in &active_wc_headers {
            for &bp in &self.rcache_loop_headers[hpc].back_preds {
                debug_assert_eq!(
                    out_wcache.get(&bp),
                    Some(expected),
                    "AS1b wcache back-edge mismatch: header=0x{hpc:08x} back_pred=0x{bp:08x} expected={expected:?} got={:?}",
                    out_wcache.get(&bp)
                );
            }
        }
        for &hpc in &active_wc_stamped_headers {
            for &bp in &self.rcache_loop_headers[&hpc].back_preds {
                debug_assert_eq!(
                    out_wcache_stamped.get(&bp),
                    Some(&true),
                    "CQ-1 wcache_gen_stamped back-edge mismatch: header=0x{hpc:08x} back_pred=0x{bp:08x} got={:?}",
                    out_wcache_stamped.get(&bp)
                );
            }
        }
        for hpc in &active_w8_headers {
            for &bp in &self.rcache_loop_headers[hpc].back_preds {
                debug_assert_eq!(
                    blk_out_w8.get(&bp),
                    Some(&true),
                    "AT1c w8 back-edge mismatch: header=0x{hpc:08x} back_pred=0x{bp:08x} got={:?}",
                    blk_out_w8.get(&bp)
                );
            }
        }
        for hpc in &active_x3_headers {
            for &bp in &self.rcache_loop_headers[hpc].back_preds {
                debug_assert_eq!(
                    blk_out_x3.get(&bp),
                    Some(&true),
                    "DA-4c x3 back-edge mismatch: header=0x{hpc:08x} back_pred=0x{bp:08x} got={:?}",
                    blk_out_x3.get(&bp)
                );
            }
        }

        // Shared blim_tail stubs are emitted directly to `self.obj` after `omit_fp_lr` /
        // `zero_frame_leaf` are finalised (via `ShardHelper::Blim`).

        // CK-3: Cold exit-flush thunks for deferred `stream_write` natural loops.
        self.cur_sw_deferred_hdr = None;
        let sw_thunks: Vec<((u32, u32), LabelId)> =
            self.sw_exit_thunks.iter().map(|(&k, &v)| (k, v)).collect();
        if !sw_thunks.is_empty() {
            let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
            for ((hpc, tgt), thunk_lbl) in sw_thunks {
                self.scratch.cold.bind(thunk_lbl);
                self.emit_cold_sw_deferred_flush(fp_c);
                let real_tgt = self.raw_branch_target_label_from(hpc, tgt);
                self.scratch.cold.b_lbl(real_tgt);
            }
        }

        // HW entry target cold materializers
        let hw_tgts: Vec<u32> = self.hw_entry_targets.iter().copied().collect();
        for tpc in hw_tgts {
            if let Some(&hw_blim) = self.blim_hw_labels.get(&tpc) {
                let blim = self.blim_label(tpc);
                self.scratch.cold.bind(hw_blim);
                self.scratch.cold.mrs_nzcv(24);
                self.touched_w24 = true;
                self.scratch.cold.b_lbl(blim);
            }
            if self.ctx.cfg.block_entry_hooks {
                let hw_hook = self.hook_hw_label(tpc);
                let hook = self.hook_labels[&tpc];
                self.scratch.cold.bind(hw_hook);
                self.scratch.cold.mrs_nzcv(24);
                self.scratch.cold.b_lbl(hook);
            }
        }

        // Caller-saved flush/reload mini-helpers in cold stream
        let csgpr_flush_items: Vec<(u8, u8)> = self
            .csgpr_items
            .iter()
            .copied()
            .filter(|&(r, _)| (self.written_promoted_gprs & (1 << r)) != 0)
            .collect();
        let csvfp_flush_items: Vec<(u8, u8)> = self
            .csvfp_items
            .iter()
            .copied()
            .filter(|&(l, _)| (self.written_promoted_vfp & (1 << l)) != 0)
            .collect();

        // BN1: Allocate shared VFP slow shard helper & mark dependencies BEFORE `zero_frame_leaf`
        // so `vfp_slow_raw_lbl` can be emitted directly to `self.obj` after `.cold` without
        // forcing a stack frame in hot VFP math leaves (`#7 0x0027CB64` `Vec3::sub`, etc.).
        let vfp_slow_sh_lbl = if self.uses_vfp_slow {
            let vfp_h = match self.ctx.cfg.vfp_mode {
                0 => ShardHelper::Vfp0,
                1 => ShardHelper::Vfp1,
                _ => ShardHelper::Vfp2,
            };
            self.epi_reached = true;
            if Self::paired_ops_len(&csgpr_flush_items) > 1 {
                self.used_csgpr_flush = true;
            }
            if Self::paired_ops_len(&self.csgpr_items) > 1 {
                self.used_csgpr_reload = true;
            }
            Some(self.scratch.helpers.get_or_alloc(self.obj, vfp_h))
        } else {
            None
        };

        let paired_ops_count = |items: &[(u8, u8)]| -> usize {
            let mut i = 0;
            let mut c = 0;
            while i < items.len() {
                if i + 1 < items.len() && items[i + 1].0 == items[i].0 + 1 {
                    i += 2;
                } else {
                    i += 1;
                }
                c += 1;
            }
            c
        };
        let flush_paired = paired_ops_count(&csvfp_flush_items) + paired_ops_count(&csgpr_flush_items);
        let reload_paired = paired_ops_count(&self.csvfp_items) + paired_ops_count(&self.csgpr_items);
        let csw_inline_flush = flush_paired <= 2;
        let csw_inline_reload = reload_paired <= 2;
        let flush_insns = if flush_paired == 0 {
            0
        } else if csw_inline_flush {
            flush_paired
        } else {
            1
        };
        let reload_insns = if reload_paired == 0 {
            0
        } else if csw_inline_reload {
            reload_paired
        } else {
            1
        };
        let csw_extra_per_site = flush_insns + reload_insns;
        let csw_wrapper_insns = 4 + csw_extra_per_site; // stp + flush + bl + reload + ldp + ret

        // Rank 1: Break-even gate `sm3dl_csw_*` wrappers (inline low-use sites directly into
        // `.cold`, and emit surviving wrappers without FDEs since all ShardHelpers are noexcept).
        let mut kept_cs_wraps: Vec<((ShardHelper, u16), LabelId, LabelId)> = Vec::new();
        let mut inline_csw_map: HashMap<LabelId, LabelId> = fx_map();
        let mut inline_csw_extra_bytes: usize = 0;
        for (&(sh, hi16), &(wlbl, uses)) in &self.cs_shard_wrappers {
            let target_lbl = if hi16 == 0 {
                self.scratch.helpers.get_or_alloc(self.obj, sh)
            } else {
                self.scratch.helpers.get_or_alloc_hi16(self.obj, sh, hi16)
            };
            if (uses as usize) * csw_extra_per_site > csw_wrapper_insns {
                kept_cs_wraps.push(((sh, hi16), wlbl, target_lbl));
            } else {
                inline_csw_map.insert(wlbl, target_lbl);
                inline_csw_extra_bytes += (uses as usize) * csw_extra_per_site * 4;
            }
        }

        // If any cs_shard_wrappers (kept or inlined) need > 2 flush/reload ops, ensure the mini-helpers are emitted.
        if !self.cs_shard_wrappers.is_empty() {
            if !csw_inline_flush {
                let has_v = !csvfp_flush_items.is_empty();
                let has_g = !csgpr_flush_items.is_empty();
                if has_v && has_g {
                    self.used_cs_flush = true;
                } else if has_v {
                    self.used_csvfp_flush = true;
                } else if has_g {
                    self.used_csgpr_flush = true;
                }
            }
            if !csw_inline_reload {
                if self.has_csvfp && self.has_csgpr {
                    self.used_cs_reload = true;
                } else if self.has_csvfp {
                    self.used_csvfp_reload = true;
                } else if self.has_csgpr {
                    self.used_csgpr_reload = true;
                }
            }
        }

        let mut csw_flush_buf = ColdBuf::with_capacity(4);
        let mut csw_reload_buf = ColdBuf::with_capacity(4);
        if !self.cs_shard_wrappers.is_empty() {
            if csw_inline_flush {
                Self::emit_paired_vfp_ops(&mut csw_flush_buf, &csvfp_flush_items, false, greg);
                Self::emit_paired_gpr_ops(&mut csw_flush_buf, &csgpr_flush_items, false);
            } else {
                let has_v = !csvfp_flush_items.is_empty();
                let has_g = !csgpr_flush_items.is_empty();
                if has_v && has_g {
                    csw_flush_buf.bl_lbl(self.cs_flush_lbl);
                } else if has_v {
                    csw_flush_buf.bl_lbl(self.csvfp_flush_lbl);
                } else if has_g {
                    csw_flush_buf.bl_lbl(self.csgpr_flush_lbl);
                }
            }
            if csw_inline_reload {
                Self::emit_paired_vfp_ops(&mut csw_reload_buf, &self.csvfp_items, true, greg);
                Self::emit_paired_gpr_ops(&mut csw_reload_buf, &self.csgpr_items, true);
            } else if self.has_csvfp && self.has_csgpr {
                csw_reload_buf.bl_lbl(self.cs_reload_lbl);
            } else if self.has_csvfp {
                csw_reload_buf.bl_lbl(self.csvfp_reload_lbl);
            } else if self.has_csgpr {
                csw_reload_buf.bl_lbl(self.csgpr_reload_lbl);
            }
        }

        // Determine final saved_regs (pruning x24 if never touched, or aborting BZ3 borrow if touched!)
        let uses_w24_for_flags = !self.entry_flags_dead
            || self.epi_reached
            || self.epi_ret_reached
            || !self.tail_flag_reached.is_empty()
            || self.tail_ind_flag_reached
            || self.touched_w24;
        if self.borrowed_w24 && uses_w24_for_flags {
            return Some(EmitRetry::NoBorrowW24);
        }
        #[cfg(debug_assertions)]
        if self.borrowed_w24 {
            for op in self.scratch.body.ops.iter().chain(self.scratch.cold.ops.iter()) {
                if let ColdOp::Word(w) = *op {
                    debug_assert!(
                        w != 0xD53B_4218 && w != 0xD51B_4218,
                        "BZ3 borrowed_w24 emitted NZCV sysreg op 0x{w:08x} in fn 0x{fn_entry:08x}"
                    );
                }
            }
        }
        let uses_w24 = !self.uses_flags || uses_w24_for_flags;
        let final_saved_regs: Vec<u8> = if self.uses_flags && !uses_w24 && !self.borrowed_w24 {
            self.saved_regs.iter().copied().filter(|&r| r != 24).collect()
        } else {
            self.saved_regs.clone()
        };
        debug_assert_eq!(
            self.x23_save_off,
            if self.fast_abi && !abi_v4 {
                final_saved_regs
                    .iter()
                    .position(|&r| r == 23)
                    .map(|pos| self.saved_regs_base_off + (pos as u32) * 8)
            } else {
                None
            }
        );
        let final_saved_d = self.saved_d_regs.clone();
        // BM6 + BN1 + BQ2: Omit `x29`/`x30` (FP/LR) from hot prologue/epilogue on ALL `.cold`-only
        // leaves (no hot calls or SP accesses in `body`, no SP accesses in `cold`, `.cold` helper
        // calls and `vfp_slow_raw_lbl` wrap `x29, x30` locally around each `bl`).
        // - When `final_saved_regs` & `final_saved_d` are empty -> `zero_frame_leaf` (`fs = 0`).
        // - Otherwise -> lean-leaf frame saving ONLY callee-saved regs (`stp x24, x25, [sp, #-16]!`
        //   on `#1 0x00292308`, saving 3 hot insns + 16-32 B stack traffic per leaf call!).
        let omit_fp_lr = self.fast_abi
            && !self.ctx.cfg.sample_profile
            && !self.ctx.cfg.block_entry_hooks
            && self.fpscr_spill_off < 0
            && !self.tail_labels.keys().any(|tpc| {
                !self.ctx.program_info.map_or(false, |p| p.asm_entries.contains(tpc))
            })
            && !(self.tail_ind_lbl.is_some() && !self.fast_indirect)
            && !ops_have_calls_or_sp(&self.scratch.body.ops)
            && !ops_use_sp(&self.scratch.cold.ops);
        let zero_frame_leaf = omit_fp_lr && final_saved_regs.is_empty() && final_saved_d.is_empty();
        let fs: u32 = if zero_frame_leaf {
            0
        } else if omit_fp_lr {
            (((final_saved_regs.len() + final_saved_d.len()) as u32) * 8 + 15) & !15
        } else {
            (self.saved_regs_base_off + ((final_saved_regs.len() + final_saved_d.len()) as u32) * 8 + 15) & !15
        };

        let gpr_flush_all = self.flush_promoted_gpr_items(self.written_promoted_gprs);
        let vfp_flush_all = self.flush_promoted_vfp_items(self.written_promoted_vfp);
        let gpr_flush_ret = self.flush_promoted_gpr_items(self.written_promoted_gprs & self.return_live_gprs);
        let vfp_flush_ret = self.flush_promoted_vfp_items(self.written_promoted_vfp & self.return_live_vfp);
        let has_split_ret = (self.epi_ret_reached || self.epi_ret_nf_reached)
            && (gpr_flush_ret.len() < gpr_flush_all.len() || vfp_flush_ret.len() < vfp_flush_all.len());

        // CF3b: On zero-frame leaf functions with tiny return flush (`<= 2` store/stp ops + `ret`),
        // inline `b epi_ret_nf` directly in `body` (0 bytes larger for bare `ret`, eliminates extra
        // unconditional branch on multi-exit leaves like `#1 0x00292308`).
        if zero_frame_leaf && !self.ctx.cfg.sample_profile && self.fast_abi {
            let mut inl_ret = ColdBuf::with_capacity(4);
            Self::emit_paired_gpr_ops(
                &mut inl_ret,
                if has_split_ret { &gpr_flush_ret } else { &gpr_flush_all },
                false,
            );
            Self::emit_paired_vfp_ops(
                &mut inl_ret,
                if has_split_ret { &vfp_flush_ret } else { &vfp_flush_all },
                false,
                greg,
            );
            inl_ret.ret();
            if inl_ret.ops.len() <= 3 {
                let ret_nf_only = !self.uses_flags
                    || (!self.epi_ret_reached && (has_split_ret || !self.epi_reached));
                let is_inlineable_ret = |op: ColdOp| -> bool {
                    matches!(
                        op,
                        ColdOp::BLbl(l)
                            if l == self.epi_ret_nf_lbl
                                || (ret_nf_only && l == self.epi_ret_lbl)
                                || (!has_split_ret
                                    && (l == self.epi_nf_lbl
                                        || (ret_nf_only && l == self.epi_lbl)))
                    )
                };
                let last_idx = self.scratch.body.ops.len().saturating_sub(1);
                let count = self
                    .scratch
                    .body
                    .ops
                    .iter()
                    .enumerate()
                    .filter(|&(idx, &op)| idx < last_idx && is_inlineable_ret(op))
                    .count();
                if count > 0 && (inl_ret.ops.len() == 1 || count <= 4) {
                    let mut new_ops = Vec::with_capacity(
                        self.scratch.body.ops.len() + count * (inl_ret.ops.len() - 1),
                    );
                    for (idx, &op) in self.scratch.body.ops.iter().enumerate() {
                        if idx < last_idx && is_inlineable_ret(op) {
                            // CI2b: If preceded by `mov wR, wzr` (with optional `mov x0, xzr` right
                            // after) on a dead caller-saved GPR `R`, substitute `wzr` directly into
                            // `[x21]` `stp`/`str` flush ops and drop `mov wR, wzr`.
                            let mut folded_zero_reg: Option<u32> = None;
                            let nlen = new_ops.len();
                            if nlen >= 2
                                && matches!(new_ops[nlen - 1], ColdOp::Word(0xAA1F_03E0))
                            {
                                if let ColdOp::Word(mw) = new_ops[nlen - 2] {
                                    if (mw & !0x1F) == 0x2A1F_03E0 {
                                        let r = mw & 0x1F;
                                        if r >= 2 && r < 19 && r != 4 {
                                            folded_zero_reg = Some(r);
                                            let mov_x0 = new_ops.pop().unwrap();
                                            new_ops.pop();
                                            new_ops.push(mov_x0);
                                        }
                                    }
                                }
                            } else if nlen >= 1 {
                                if let ColdOp::Word(mw) = new_ops[nlen - 1] {
                                    if (mw & !0x1F) == 0x2A1F_03E0 {
                                        let r = mw & 0x1F;
                                        if r >= 2 && r < 19 && r != 4 {
                                            folded_zero_reg = Some(r);
                                            new_ops.pop();
                                        }
                                    }
                                }
                            }
                            if let Some(zr) = folded_zero_reg {
                                for &rop in &inl_ret.ops {
                                    if let ColdOp::Word(mut rw) = rop {
                                        // 32-bit `stp wRt, wRt2, [x21, #imm7]`
                                        if (rw & 0xFFC0_0000) == 0x2900_0000
                                            && ((rw >> 5) & 0x1F) == 21
                                        {
                                            if (rw & 0x1F) == zr {
                                                rw = (rw & !0x1F) | WZR;
                                            }
                                            if ((rw >> 10) & 0x1F) == zr {
                                                rw = (rw & !(0x1F << 10)) | (WZR << 10);
                                            }
                                        // 32-bit `str wRt, [x21, #imm12]`
                                        } else if (rw & 0xFFC0_0000) == 0xB900_0000
                                            && ((rw >> 5) & 0x1F) == 21
                                            && (rw & 0x1F) == zr
                                        {
                                            rw = (rw & !0x1F) | WZR;
                                        }
                                        new_ops.push(ColdOp::Word(rw));
                                    } else {
                                        new_ops.push(rop);
                                    }
                                }
                            } else {
                                new_ops.extend_from_slice(&inl_ret.ops);
                            }
                        } else {
                            new_ops.push(op);
                        }
                    }
                    self.scratch.body.ops = new_ops;
                }
            }
        }

        // AO1 + Rank 1: Check exact upper-bound displacements BEFORE writing a single byte to `self.obj`.
        // `tiny_function` (`tbz`/`tbnz`, +-32 KB) only branches within `body`.
        // `small_function` (`b.cond`/`cbz`/`cbnz`/`adr`, +-1 MB) only branches within the active
        // hot/cold chunk (`hot_bytes + cold_bytes + 4 KB align <= CHUNK_TOTAL_CAP + 4 KB < 1 MB`).
        let body_bytes = self.scratch.body.byte_len_upper_bound();
        let cold_extra = if omit_fp_lr {
            self.scratch.cold.count_bl_ops() * 8
        } else {
            0
        };
        let vfp_slow_bytes = if self.uses_vfp_slow { 256 } else { 0 };
        let blim_bytes = if used_blim_raw || self.used_blim_raw_full || used_blim_tail || used_blim_tail_nf {
            160
        } else {
            0
        };
        let tail_bytes = (self.tail_labels.len() + usize::from(self.tail_ind_lbl.is_some())) * 256;
        let hot_est = body_bytes + 512 + tail_bytes;
        let cold_est = self.scratch.cold.byte_len_upper_bound()
            + cold_extra
            + inline_csw_extra_bytes
            + vfp_slow_bytes
            + blim_bytes
            + kept_cs_wraps.len() * 48
            + 384;
        if self.small_function && hot_est + cold_est > CHUNK_TOTAL_CAP {
            return Some(EmitRetry::Range(RangeMode::Large));
        }
        if self.tiny_function
            && (body_bytes > 28_000
                || (!self.scratch.hot_cold.enabled && abi_v4 && body_bytes + cold_est > 28_000))
        {
            return Some(EmitRetry::Range(RangeMode::SmallOnly));
        }

        // Flush the active hot/cold chunk before starting this function if adding it would
        // exceed the chunk span budget (or if this is a giant `!small_function` function).
        if self.scratch.hot_cold.enabled {
            let fits_cur = self.small_function
                && self.scratch.hot_cold.hot_bytes + hot_est <= CHUNK_HOT_CAP
                && self.scratch.hot_cold.cold_bytes + cold_est <= CHUNK_COLD_CAP
                && self.scratch.hot_cold.hot_bytes
                    + self.scratch.hot_cold.cold_bytes
                    + hot_est
                    + cold_est
                    <= CHUNK_TOTAL_CAP;
            if self.scratch.hot_cold.hot_bytes > 0 && !fits_cur {
                self.scratch.flush_cold_chunk(self.obj);
            }
            if self.scratch.hot_cold.hot_bytes == 0 {
                self.obj.align(4096);
            }
        }
        let hot_start = self.obj.cur_offset();

        // -------------------------------------------------------------------
        // Now emit final hot machine code directly into `self.obj`!
        // -------------------------------------------------------------------
        self.obj.align(4);

        // Optional C++ wrapper thunk when fast_abi && !omit_cpp_wrapper
        if self.fast_abi && !self.omit_cpp_wrapper {
            let wrap_sym = self.obj.define_func_sym(&mangled_name, true);
            self.obj.cfi_startproc();
            let fast_sym_ref = self.scratch.intern_sym(self.obj, &fast_sym_name);
            if extra_entries.is_empty() {
                let err_lbl = self.obj.new_label();
                self.obj.load_u32(9, fn_entry);
                self.obj.cmp_w(3, 9);
                self.obj.b_cond_lbl(CC_NE, err_lbl);
                self.obj.cfi_remember_state();
                if abi_v4 {
                    self.obj.stp_x_pre(FP, LR, SP, -48);
                    self.obj.cfi_def_cfa_offset(48);
                    self.obj.cfi_offset(29, -48);
                    self.obj.cfi_offset(30, -40);
                    self.obj.mov_sp(FP, SP);
                    self.obj.stp_x(19, 21, SP, 16);
                    self.obj.cfi_offset(19, -32);
                    self.obj.cfi_offset(21, -24);
                    self.obj.str_x(22, SP, 32);
                    self.obj.cfi_offset(22, -16);
                    self.obj.mov_x(21, 2);
                    self.obj.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    self.obj.ldr_x(10, 9, OFF_CTX_MEMORY);
                    self.obj.ldr_x(19, 10, OFF_MEM_FLAT_READ as u32);
                    self.obj.ldr_x(22, 21, OFF_V4_RUNSTATE_WRITE_TABLE);
                    self.obj.ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
                    self.obj.bl_sym(fast_sym_ref);
                    self.obj.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    self.obj.str_w(4, 9, OFF_CTX_BLOCKS_REM);
                    self.obj.ldr_x(22, SP, 32);
                    self.obj.ldp_x(19, 21, SP, 16);
                    self.obj.ldp_x_post(FP, LR, SP, 48);
                } else {
                    self.obj.stp_x_pre(FP, LR, SP, -64);
                    self.obj.cfi_def_cfa_offset(64);
                    self.obj.cfi_offset(29, -64);
                    self.obj.cfi_offset(30, -56);
                    self.obj.mov_sp(FP, SP);
                    self.obj.stp_x(19, 20, SP, 16);
                    self.obj.cfi_offset(19, -48);
                    self.obj.cfi_offset(20, -40);
                    self.obj.stp_x(21, 22, SP, 32);
                    self.obj.cfi_offset(21, -32);
                    self.obj.cfi_offset(22, -24);
                    self.obj.str_x(23, SP, 48);
                    self.obj.cfi_offset(23, -16);
                    self.obj.mov_x(20, 1);
                    self.obj.mov_x(21, 2);
                    self.obj.ldr_x(23, 0, 0);
                    self.obj.ldr_x(9, 20, OFF_CTX_MEMORY);
                    self.obj.ldr_x(19, 9, OFF_MEM_FLAT_READ as u32);
                    self.obj.add_x_imm(22, 9, OFF_MEM_FAST_GROUPS as u32);
                    self.obj.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
                    self.obj.bl_sym(fast_sym_ref);
                    self.obj.str_w(4, 20, OFF_CTX_BLOCKS_REM);
                    self.obj.ldr_x(23, SP, 48);
                    self.obj.ldp_x(21, 22, SP, 32);
                    self.obj.ldp_x(19, 20, SP, 16);
                    self.obj.ldp_x_post(FP, LR, SP, 64);
                }
                self.obj.cfi_def_cfa_offset(0);
                self.obj.ret();
                self.obj.bind(err_lbl);
                self.obj.cfi_restore_state();
                self.obj.mov_w(9, 3);
                self.obj.movz_x(0, 5, 0);
                self.obj.orr_x_lsl(0, 0, 9, 32);
                self.obj.mov_x(1, XZR);
                self.obj.ret();
            } else {
                if abi_v4 {
                    self.obj.stp_x_pre(FP, LR, SP, -48);
                    self.obj.cfi_def_cfa_offset(48);
                    self.obj.cfi_offset(29, -48);
                    self.obj.cfi_offset(30, -40);
                    self.obj.mov_sp(FP, SP);
                    self.obj.stp_x(19, 21, SP, 16);
                    self.obj.cfi_offset(19, -32);
                    self.obj.cfi_offset(21, -24);
                    self.obj.str_x(22, SP, 32);
                    self.obj.cfi_offset(22, -16);
                    self.obj.mov_x(21, 2);
                    self.obj.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    self.obj.ldr_x(10, 9, OFF_CTX_MEMORY);
                    self.obj.ldr_x(19, 10, OFF_MEM_FLAT_READ as u32);
                    self.obj.ldr_x(22, 21, OFF_V4_RUNSTATE_WRITE_TABLE);
                    self.obj.ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
                    self.obj.load_u32(9, fn_entry);
                    self.obj.cmp_w(3, 9);
                    self.obj.cset_w(0, CC_NE);
                    self.obj.bl_sym(fast_sym_ref);
                    self.obj.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    self.obj.str_w(4, 9, OFF_CTX_BLOCKS_REM);
                    self.obj.ldr_x(22, SP, 32);
                    self.obj.ldp_x(19, 21, SP, 16);
                    self.obj.ldp_x_post(FP, LR, SP, 48);
                } else {
                    self.obj.stp_x_pre(FP, LR, SP, -64);
                    self.obj.cfi_def_cfa_offset(64);
                    self.obj.cfi_offset(29, -64);
                    self.obj.cfi_offset(30, -56);
                    self.obj.mov_sp(FP, SP);
                    self.obj.stp_x(19, 20, SP, 16);
                    self.obj.cfi_offset(19, -48);
                    self.obj.cfi_offset(20, -40);
                    self.obj.stp_x(21, 22, SP, 32);
                    self.obj.cfi_offset(21, -32);
                    self.obj.cfi_offset(22, -24);
                    self.obj.str_x(23, SP, 48);
                    self.obj.cfi_offset(23, -16);
                    self.obj.mov_x(20, 1);
                    self.obj.mov_x(21, 2);
                    self.obj.ldr_x(23, 0, 0);
                    self.obj.ldr_x(9, 20, OFF_CTX_MEMORY);
                    self.obj.ldr_x(19, 9, OFF_MEM_FLAT_READ as u32);
                    self.obj.add_x_imm(22, 9, OFF_MEM_FAST_GROUPS as u32);
                    self.obj.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
                    self.obj.load_u32(9, fn_entry);
                    self.obj.cmp_w(3, 9);
                    self.obj.cset_w(0, CC_NE);
                    self.obj.bl_sym(fast_sym_ref);
                    self.obj.str_w(4, 20, OFF_CTX_BLOCKS_REM);
                    self.obj.ldr_x(23, SP, 48);
                    self.obj.ldp_x(21, 22, SP, 32);
                    self.obj.ldp_x(19, 20, SP, 16);
                    self.obj.ldp_x_post(FP, LR, SP, 64);
                }
                self.obj.cfi_def_cfa_offset(0);
                self.obj.ret();
            }
            self.obj.cfi_endproc();
            self.obj.end_sym_size(wrap_sym);
            self.obj.align(4);
        }

        let body_sym_name = if self.fast_abi { &fast_sym_name } else { &mangled_name };
        let body_sym = self.obj.define_func_sym(body_sym_name, true);
        self.obj.cfi_startproc();

        // Emit frame push + DWARF CFI (skipped entirely for zero-frame leaves; omits FP/LR on lean leaves!)
        let mut save_pairs: Vec<(u32, bool, u8, Option<u8>)> = Vec::new();
        if !zero_frame_leaf {
            let mut off = if omit_fp_lr { 0u32 } else { self.saved_regs_base_off };
            let mut si = 0;
            let mut di = 0;
            if omit_fp_lr {
                if final_saved_regs.len() >= 2 {
                    let (r0, r1) = (final_saved_regs[0], final_saved_regs[1]);
                    self.obj.stp_x_pre(r0 as u32, r1 as u32, SP, -(fs as i32));
                    self.obj.cfi_def_cfa_offset(fs);
                    self.obj.cfi_offset(r0 as u32, -(fs as i32));
                    self.obj.cfi_offset(r1 as u32, -((fs - 8) as i32));
                    save_pairs.push((0, false, r0, Some(r1)));
                    off = 16;
                    si = 2;
                } else if final_saved_regs.len() == 1 {
                    let r0 = final_saved_regs[0];
                    self.obj.str_x_pre(r0 as u32, SP, -(fs as i32));
                    self.obj.cfi_def_cfa_offset(fs);
                    self.obj.cfi_offset(r0 as u32, -(fs as i32));
                    save_pairs.push((0, false, r0, None));
                    off = 8;
                    si = 1;
                } else if final_saved_d.len() >= 2 {
                    let (d0, d1) = (final_saved_d[0], final_saved_d[1]);
                    self.obj.stp_d_pre(d0 as u32, d1 as u32, SP, -(fs as i32));
                    self.obj.cfi_def_cfa_offset(fs);
                    self.obj.cfi_offset(64 + d0 as u32, -(fs as i32));
                    self.obj.cfi_offset(64 + d1 as u32, -((fs - 8) as i32));
                    save_pairs.push((0, true, d0, Some(d1)));
                    off = 16;
                    di = 2;
                } else if final_saved_d.len() == 1 {
                    let d0 = final_saved_d[0];
                    self.obj.str_d_pre(d0 as u32, SP, -(fs as i32));
                    self.obj.cfi_def_cfa_offset(fs);
                    self.obj.cfi_offset(64 + d0 as u32, -(fs as i32));
                    save_pairs.push((0, true, d0, None));
                    off = 8;
                    di = 1;
                } else {
                    self.obj.sub_x_imm(SP, SP, fs);
                    self.obj.cfi_def_cfa_offset(fs);
                }
            } else {
                self.obj.stp_x_pre(FP, LR, SP, -(fs as i32));
                self.obj.cfi_def_cfa_offset(fs);
                self.obj.cfi_offset(29, -(fs as i32));
                self.obj.cfi_offset(30, -((fs - 8) as i32));
                self.obj.mov_sp(FP, SP);
            }

            while si + 1 < final_saved_regs.len() {
                let (r0, r1) = (final_saved_regs[si], final_saved_regs[si + 1]);
                self.obj.stp_x(r0 as u32, r1 as u32, SP, off as i32);
                self.obj.cfi_offset(r0 as u32, -((fs - off) as i32));
                self.obj.cfi_offset(r1 as u32, -((fs - (off + 8)) as i32));
                save_pairs.push((off, false, r0, Some(r1)));
                off += 16;
                si += 2;
            }
            if si < final_saved_regs.len() {
                let r0 = final_saved_regs[si];
                self.obj.str_x(r0 as u32, SP, off);
                self.obj.cfi_offset(r0 as u32, -((fs - off) as i32));
                save_pairs.push((off, false, r0, None));
                off += 8;
            }
            while di + 1 < final_saved_d.len() {
                let (d0, d1) = (final_saved_d[di], final_saved_d[di + 1]);
                self.obj.stp_d(d0 as u32, d1 as u32, SP, off as i32);
                self.obj.cfi_offset(64 + d0 as u32, -((fs - off) as i32));
                self.obj.cfi_offset(64 + d1 as u32, -((fs - (off + 8)) as i32));
                save_pairs.push((off, true, d0, Some(d1)));
                off += 16;
                di += 2;
            }
            if di < final_saved_d.len() {
                let d0 = final_saved_d[di];
                self.obj.str_d(d0 as u32, SP, off);
                self.obj.cfi_offset(64 + d0 as u32, -((fs - off) as i32));
                save_pairs.push((off, true, d0, None));
            }
        }

        // Flush hot body (popping redundant trailing `b epi` if it falls right into epilogue!)
        if let Some(&ColdOp::BLbl(last_lbl)) = self.scratch.body.ops.last() {
            let pop_ok = if has_split_ret {
                let fall_lbl = if self.uses_flags && !self.epi_ret_reached {
                    self.epi_ret_nf_lbl
                } else {
                    self.epi_ret_lbl
                };
                last_lbl == fall_lbl
            } else if self.uses_flags && !(self.epi_reached || self.epi_ret_reached) {
                last_lbl == self.epi_nf_lbl || last_lbl == self.epi_ret_nf_lbl
            } else {
                last_lbl == self.epi_lbl || last_lbl == self.epi_ret_lbl
            };
            if pop_ok {
                self.scratch.body.ops.pop();
            }
        }
        self.scratch.body.flush_into(self.obj);

        let sample_sym_pc = if self.ctx.cfg.sample_profile {
            Some((
                self.scratch.intern_sym(self.obj, "gSm3dlAotSamplePc"),
                self.sample_prev_off as u32,
            ))
        } else {
            None
        };

        // Shared HOT epilogue (BN2: when dead-return pruning trims at least one flush, place
        // the pruned hot normal-return epilogue immediately after `body`, while the cold
        // full-flush epilogue for Fault/SVC/BlockLimit exits goes to `.cold`).
        if has_split_ret {
            if self.uses_flags && self.epi_ret_reached {
                self.obj.bind(self.epi_ret_lbl);
                Self::emit_flush_flags_raw(self.obj, flag_off);
                self.obj.bind(self.epi_ret_nf_lbl);
            } else {
                self.obj.bind(self.epi_ret_lbl);
                self.obj.bind(self.epi_ret_nf_lbl);
            }
            if !self.fast_abi {
                if abi_v4 {
                    self.obj.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    self.obj.str_w(4, 9, OFF_CTX_BLOCKS_REM);
                } else {
                    self.obj.str_w(4, 20, OFF_CTX_BLOCKS_REM);
                }
            }
            Self::emit_paired_gpr_ops(self.obj, &gpr_flush_ret, false);
            Self::emit_paired_vfp_ops(self.obj, &vfp_flush_ret, false, greg);

            self.obj.bind(self.epi_raw_lbl);
            if let Some((sym_pc, prev_off)) = sample_sym_pc {
                Self::emit_sample_restore_raw(self.obj, sym_pc, prev_off);
            }
            if !zero_frame_leaf {
                Self::emit_restore_frame(self.obj, &save_pairs, fs, omit_fp_lr);
            }
            self.obj.ret();
        } else {
            let any_flag_epi = self.epi_reached || self.epi_ret_reached;
            if self.uses_flags {
                if any_flag_epi {
                    self.obj.bind(self.epi_lbl);
                    self.obj.bind(self.epi_ret_lbl);
                    Self::emit_flush_flags_raw(self.obj, flag_off);
                    self.obj.bind(self.epi_nf_lbl);
                    self.obj.bind(self.epi_ret_nf_lbl);
                } else {
                    self.obj.bind(self.epi_lbl);
                    self.obj.bind(self.epi_ret_lbl);
                    self.obj.bind(self.epi_nf_lbl);
                    self.obj.bind(self.epi_ret_nf_lbl);
                }
            } else {
                self.obj.bind(self.epi_lbl);
                self.obj.bind(self.epi_ret_lbl);
                self.obj.bind(self.epi_nf_lbl);
                self.obj.bind(self.epi_ret_nf_lbl);
            }
            if !self.fast_abi {
                if abi_v4 {
                    self.obj.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    self.obj.str_w(4, 9, OFF_CTX_BLOCKS_REM);
                } else {
                    self.obj.str_w(4, 20, OFF_CTX_BLOCKS_REM);
                }
            }
            Self::emit_paired_gpr_ops(self.obj, &gpr_flush_all, false);
            Self::emit_paired_vfp_ops(self.obj, &vfp_flush_all, false, greg);

            self.obj.bind(self.epi_raw_lbl);
            if let Some((sym_pc, prev_off)) = sample_sym_pc {
                Self::emit_sample_restore_raw(self.obj, sym_pc, prev_off);
            }
            if !zero_frame_leaf {
                Self::emit_restore_frame(self.obj, &save_pairs, fs, omit_fp_lr);
            }
            self.obj.ret();
        }

        // Direct tail call epilogues (kept HOT inside `body_sym` so tail-calling functions
        // and fallthrough veneers never touch a `.cold` page on normal gameplay paths).
        let tail_entries: Vec<(u32, LabelId)> = self.tail_labels.iter().map(|(&k, &v)| (k, v)).collect();
        for (tpc, t_lbl) in tail_entries {
            let is_fast_tail = self.fast_abi
                && self.ctx.program_info.map_or(false, |p| p.asm_entries.contains(&tpc));
            if self.uses_flags {
                if self.tail_flag_reached.contains(&tpc) {
                    self.obj.bind(t_lbl);
                    Self::emit_flush_flags_raw(self.obj, flag_off);
                }
                if let Some(&nf_lbl) = self.tail_nf_labels.get(&tpc) {
                    self.obj.bind(nf_lbl);
                }
            } else {
                self.obj.bind(t_lbl);
            }
            if !is_fast_tail {
                if abi_v4 {
                    self.obj.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    self.obj.str_w(4, 9, OFF_CTX_BLOCKS_REM);
                } else {
                    self.obj.str_w(4, 20, OFF_CTX_BLOCKS_REM);
                }
            }
            if !self.ctx.cfg.lean_stats {
                if abi_v4 {
                    self.obj.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    self.obj.ldr_x(9, 9, OFF_CTX_STATS);
                } else {
                    self.obj.ldr_x(9, 20, OFF_CTX_STATS);
                }
                self.obj.ldr_x(10, 9, OFF_STATS_DIRECT_CALLS);
                self.obj.add_x_imm(10, 10, 1);
                self.obj.str_x(10, 9, OFF_STATS_DIRECT_CALLS);
            }
            Self::emit_paired_gpr_ops(self.obj, &gpr_flush_all, false);
            Self::emit_paired_vfp_ops(self.obj, &vfp_flush_all, false, greg);

            if is_fast_tail {
                let fast_tgt_name = fast_execute_symbol(tpc);
                let tgt_sym = self.scratch.intern_sym(self.obj, &fast_tgt_name);
                if self.ctx.program_info.map_or(true, |p| p.has_resume_entries.contains(&tpc)) {
                    self.obj.mov_w(0, WZR);
                }
                if let Some((sym_pc, prev_off)) = sample_sym_pc {
                    Self::emit_sample_restore_raw(self.obj, sym_pc, prev_off);
                }
                if zero_frame_leaf {
                    self.obj.b_sym(tgt_sym);
                } else {
                    self.obj.cfi_remember_state();
                    Self::emit_restore_frame(self.obj, &save_pairs, fs, omit_fp_lr);
                    self.obj.cfi_def_cfa_offset(0);
                    // Direct `b tgt_sym` resolves to 0 relocations when intra-shard, or R_AARCH64_JUMP26 cross-shard!
                    self.obj.b_sym(tgt_sym);
                    self.obj.cfi_restore_state();
                }
            } else if self.fast_abi {
                let callee_name = mangle_execute_symbol(&self.ctx.function_symbols[&tpc]);
                let callee_sym = self.scratch.intern_sym(self.obj, &callee_name);
                if abi_v4 {
                    self.obj.mov_x(0, XZR);
                    self.obj.ldr_x(1, 21, OFF_V4_RUNSTATE_CTX);
                } else {
                    Self::emit_load_frame_ptr_raw(
                        self.obj,
                        true,
                        self.frame_spill_off,
                        self.spill0_off,
                        self.x23_save_off,
                        0,
                    );
                    self.obj.mov_x(1, 20);
                }
                self.obj.mov_x(2, 21);
                self.obj.load_u32(3, tpc);
                self.obj.bl_sym(callee_sym);
                self.obj.and_x_imm(0, 0, 0xFFFF_FFFF_0000_00FF);
                if abi_v4 {
                    self.obj.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    self.obj.ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
                } else {
                    self.obj.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
                }
                self.obj.b_lbl(self.epi_raw_lbl);
            } else {
                let callee_name = mangle_execute_symbol(&self.ctx.function_symbols[&tpc]);
                let callee_sym = self.scratch.intern_sym(self.obj, &callee_name);
                if abi_v4 {
                    self.obj.mov_x(0, XZR);
                    self.obj.ldr_x(1, 21, OFF_V4_RUNSTATE_CTX);
                } else {
                    self.obj.ldr_x(0, SP, self.frame_spill_off);
                    self.obj.mov_x(1, 20);
                }
                self.obj.mov_x(2, 21);
                self.obj.load_u32(3, tpc);
                if let Some((sym_pc, prev_off)) = sample_sym_pc {
                    Self::emit_sample_restore_raw(self.obj, sym_pc, prev_off);
                }
                self.obj.cfi_remember_state();
                Self::emit_restore_frame(self.obj, &save_pairs, fs, false);
                self.obj.cfi_def_cfa_offset(0);
                self.obj.b_sym(callee_sym);
                self.obj.cfi_restore_state();
            }
        }

        // Tail indirect epilogue (kept HOT inside `body_sym`)
        if let Some(ti_lbl) = self.tail_ind_lbl {
            if self.uses_flags {
                if self.tail_ind_flag_reached {
                    self.obj.bind(ti_lbl);
                    Self::emit_flush_flags_raw(self.obj, flag_off);
                }
                if let Some(nf_lbl) = self.tail_ind_nf_lbl {
                    self.obj.bind(nf_lbl);
                }
            } else {
                self.obj.bind(ti_lbl);
            }
            if !self.fast_indirect {
                if abi_v4 {
                    // w9 holds the live target PC here! Use x10 to load Context*.
                    self.obj.ldr_x(10, 21, OFF_V4_RUNSTATE_CTX);
                    self.obj.str_w(4, 10, OFF_CTX_BLOCKS_REM);
                } else {
                    self.obj.str_w(4, 20, OFF_CTX_BLOCKS_REM);
                }
            }
            Self::emit_paired_gpr_ops(self.obj, &gpr_flush_all, false);
            Self::emit_paired_vfp_ops(self.obj, &vfp_flush_all, false, greg);
            if self.fast_indirect {
                let tgt_sym = self.scratch.intern_sym(self.obj, "sm3dl_afast_tail_indirect");
                let sym_fcache = self.scratch.intern_sym(self.obj, "gSm3dlAotFastEntryCache");
                self.obj.mov_w(3, 9);
                if let Some((sym_pc, prev_off)) = sample_sym_pc {
                    Self::emit_sample_restore_raw(self.obj, sym_pc, prev_off);
                }
                if !zero_frame_leaf {
                    self.obj.cfi_remember_state();
                    Self::emit_restore_frame(self.obj, &save_pairs, fs, omit_fp_lr);
                    self.obj.cfi_def_cfa_offset(0);
                }
                // BP1: Per-site inlined 2-way `gSm3dlAotFastEntryCache` probe + `br x16` tail jump.
                let ti_miss = self.obj.new_label();
                if self.ctx.cfg.sample_profile {
                    let sym_hc = self.scratch.intern_sym(self.obj, "gSm3dlAotHelperCounts");
                    self.obj.adrp_sym(9, sym_hc);
                    self.obj.add_lo12_sym(9, 9, sym_hc);
                    self.obj.ldr_x(10, 9, 8 * 8);
                    self.obj.add_x_imm(10, 10, 1);
                    self.obj.str_x(10, 9, 8 * 8);
                }
                self.obj.eor_w_sh(9, 3, 3, ShiftKind::Lsr, 11);
                self.obj.ubfx_w(9, 9, 2, 11);
                self.obj.adrp_sym(10, sym_fcache);
                self.obj.add_x_lsl(13, 10, 9, 4);
                self.obj.ldp_x(11, 12, 13, 0);
                self.obj.cmp_x_sh(3, 11, ShiftKind::Lsr, 32);
                self.obj.csel_x(11, 11, 12, CC_EQ);
                // CX-2: Main-entry-only FastEntryCache (BY4) guarantees bit 0 == 0.
                self.obj.cmp_x_sh(3, 11, ShiftKind::Lsr, 32);
                self.obj.ccmp_w_imm(11, 0, 4, CC_EQ);
                self.obj.b_cond_lbl(CC_EQ, ti_miss);
                self.obj.mov_w(0, WZR);
                self.obj.add_x_sxtw(16, 10, 11, 0);
                self.obj.br(16);
                self.obj.bind(ti_miss);
                self.obj.b_sym(tgt_sym);
                if !zero_frame_leaf {
                    self.obj.cfi_restore_state();
                }
            } else if self.fast_abi {
                let tgt_sym = self.scratch.intern_sym(self.obj, MANGLED_TAIL_INDIRECT);
                self.obj.mov_w(0, 9);
                if abi_v4 {
                    self.obj.mov_x(1, XZR);
                    self.obj.ldr_x(2, 21, OFF_V4_RUNSTATE_CTX);
                } else {
                    Self::emit_load_frame_ptr_raw(
                        self.obj,
                        true,
                        self.frame_spill_off,
                        self.spill0_off,
                        self.x23_save_off,
                        1,
                    );
                    self.obj.mov_x(2, 20);
                }
                self.obj.mov_x(3, 21);
                self.obj.bl_sym(tgt_sym);
                self.obj.and_x_imm(0, 0, 0xFFFF_FFFF_0000_00FF);
                if abi_v4 {
                    self.obj.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    self.obj.ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
                } else {
                    self.obj.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
                }
                self.obj.b_lbl(self.epi_raw_lbl);
            } else {
                let tgt_sym = self.scratch.intern_sym(self.obj, MANGLED_TAIL_INDIRECT);
                self.obj.mov_w(0, 9);
                if abi_v4 {
                    self.obj.mov_x(1, XZR);
                    self.obj.ldr_x(2, 21, OFF_V4_RUNSTATE_CTX);
                } else {
                    self.obj.ldr_x(1, SP, self.frame_spill_off);
                    self.obj.mov_x(2, 20);
                }
                self.obj.mov_x(3, 21);
                if let Some((sym_pc, prev_off)) = sample_sym_pc {
                    Self::emit_sample_restore_raw(self.obj, sym_pc, prev_off);
                }
                if zero_frame_leaf {
                    self.obj.b_sym(tgt_sym);
                } else {
                    self.obj.cfi_remember_state();
                    Self::emit_restore_frame(self.obj, &save_pairs, fs, omit_fp_lr);
                    self.obj.cfi_def_cfa_offset(0);
                    self.obj.b_sym(tgt_sym);
                    self.obj.cfi_restore_state();
                }
            }
        }

        self.obj.cfi_endproc();
        self.obj.end_sym_size(body_sym);
        let hot_written = self.obj.cur_offset().saturating_sub(hot_start);

        // -------------------------------------------------------------------
        // Build COLD stream (deferred to chunk cold block when `hot_cold.enabled`).
        // Only emit a cold DWARF FDE if `.cold` contains a potentially-throwing `bl_sym`
        // (`sm3dl_afast_indirect` or `sm3dl_asm_run_block_hook`).
        // -------------------------------------------------------------------
        let emit_cold_fde = self.scratch.cold.has_bl_sym();
        let mut cold_out = ColdBuf::with_capacity(self.scratch.cold.ops.len() + 32);

        // CF1: Cold abnormal call-return normalizer (`Returned(0)` -> `Branch(1)`).
        if self.epi_abn_reached {
            cold_out.bind(self.epi_abn_lbl);
            if self.small_function {
                cold_out.cbnz_lbl(0, 0, self.epi_raw_lbl);
                cold_out.orr_x_imm(0, 0, 1);
                cold_out.b_lbl(self.epi_raw_lbl);
            } else {
                let norm = self.obj.new_label();
                cold_out.cbz_lbl(0, 0, norm);
                cold_out.b_lbl(self.epi_raw_lbl);
                cold_out.bind(norm);
                cold_out.orr_x_imm(0, 0, 1);
                cold_out.b_lbl(self.epi_raw_lbl);
            }
        }

        // Cold full-flush epilogue for Fault / SVC / BlockLimit / non-return exits (when split).
        if has_split_ret {
            if self.uses_flags && self.epi_reached {
                cold_out.bind(self.epi_lbl);
                Self::emit_flush_flags_raw(&mut cold_out, flag_off);
                cold_out.bind(self.epi_nf_lbl);
            } else {
                cold_out.bind(self.epi_lbl);
                cold_out.bind(self.epi_nf_lbl);
            }
            if !self.fast_abi {
                if abi_v4 {
                    cold_out.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    cold_out.str_w(4, 9, OFF_CTX_BLOCKS_REM);
                } else {
                    cold_out.str_w(4, 20, OFF_CTX_BLOCKS_REM);
                }
            }
            Self::emit_paired_gpr_ops(&mut cold_out, &gpr_flush_all, false);
            Self::emit_paired_vfp_ops(&mut cold_out, &vfp_flush_all, false, greg);
            cold_out.b_lbl(self.epi_raw_lbl);
        }

        // Expand cold stubs (inlining low-use `csw` sites and bracketing `omit_fp_lr` calls).
        self.scratch.cold.expand_cold_into(
            &mut cold_out,
            omit_fp_lr,
            fs,
            emit_cold_fde,
            &inline_csw_map,
            &csw_flush_buf,
            &csw_reload_buf,
        );

        // CL-1b: Shared per-shard `ShardHelper::Blim` tails (noexcept).
        if used_blim_raw || self.used_blim_raw_full || used_blim_tail || used_blim_tail_nf {
            let blim_sh_lbl = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Blim);
            if used_blim_raw {
                cold_out.bind(blim_raw_lbl);
                if fn_hi16 != 0 {
                    cold_out.movk_w(3, fn_hi16, 16);
                }
            }
            if used_blim_raw || self.used_blim_raw_full {
                cold_out.bind(self.blim_raw_full_lbl);
                if zero_frame_leaf && !self.ctx.cfg.sample_profile && self.fast_abi {
                    cold_out.b_lbl(blim_sh_lbl);
                } else if !omit_fp_lr {
                    cold_out.bl_lbl(blim_sh_lbl);
                    cold_out.b_lbl(self.epi_raw_lbl);
                } else {
                    if emit_cold_fde {
                        cold_out.cfi_remember_state();
                    }
                    Self::emit_restore_frame(&mut cold_out, &save_pairs, fs, true);
                    if emit_cold_fde {
                        cold_out.cfi_def_cfa_offset(0);
                    }
                    cold_out.b_lbl(blim_sh_lbl);
                    if emit_cold_fde {
                        cold_out.cfi_restore_state();
                    }
                }
            }
            if used_blim_tail {
                cold_out.bind(blim_tail_lbl);
                if fn_hi16 != 0 {
                    cold_out.movk_w(3, fn_hi16, 16);
                }
                cold_out.bind(blim_tail_raw_lbl);
                if omit_fp_lr {
                    if emit_cold_fde {
                        cold_out.cfi_remember_state();
                    }
                    cold_out.stp_x_pre(29, 30, SP, -16);
                    if emit_cold_fde {
                        cold_out.cfi_def_cfa_offset(fs + 16);
                    }
                    cold_out.bl_lbl(blim_sh_lbl);
                    cold_out.ldp_x_post(29, 30, SP, 16);
                    if emit_cold_fde {
                        cold_out.cfi_restore_state();
                    }
                } else {
                    cold_out.bl_lbl(blim_sh_lbl);
                }
                cold_out.b_lbl(self.epi_lbl);
            }
            if used_blim_tail_nf {
                cold_out.bind(blim_tail_nf_lbl);
                if fn_hi16 != 0 {
                    cold_out.movk_w(3, fn_hi16, 16);
                }
                cold_out.bind(blim_tail_nf_raw_lbl);
                if omit_fp_lr {
                    if emit_cold_fde {
                        cold_out.cfi_remember_state();
                    }
                    cold_out.stp_x_pre(29, 30, SP, -16);
                    if emit_cold_fde {
                        cold_out.cfi_def_cfa_offset(fs + 16);
                    }
                    cold_out.bl_lbl(blim_sh_lbl);
                    cold_out.ldp_x_post(29, 30, SP, 16);
                    if emit_cold_fde {
                        cold_out.cfi_restore_state();
                    }
                } else {
                    cold_out.bl_lbl(blim_sh_lbl);
                }
                cold_out.b_lbl(self.epi_nf_lbl);
            }
        }

        // BN1 + BQ2: Shared VFP slow helper stub (noexcept).
        if let Some(sh_lbl) = vfp_slow_sh_lbl {
            cold_out.bind(self.vfp_slow_lbl);
            if fn_hi16 != 0 {
                cold_out.movk_w(1, fn_hi16, 16);
            }
            cold_out.bind(self.vfp_slow_raw_lbl);
            let vfp_r = self.flush_promoted_vfp_items(0xFFFF_FFFF);
            if omit_fp_lr {
                if emit_cold_fde {
                    cold_out.cfi_remember_state();
                }
                cold_out.stp_x_pre(FP, LR, SP, -16);
                if emit_cold_fde {
                    cold_out.cfi_def_cfa_offset(fs + 32);
                    cold_out.cfi_offset(29, -((fs + 32) as i32));
                    cold_out.cfi_offset(30, -((fs + 24) as i32));
                }
                Self::emit_paired_vfp_ops(&mut cold_out, &vfp_flush_all, false, greg);
                if Self::paired_ops_len(&csgpr_flush_items) <= 1 {
                    Self::emit_paired_gpr_ops(&mut cold_out, &csgpr_flush_items, false);
                } else {
                    cold_out.bl_lbl(self.csgpr_flush_lbl);
                }
                cold_out.bl_lbl(sh_lbl);
                if abi_v4 {
                    cold_out.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    cold_out.ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
                } else {
                    cold_out.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
                }
                if Self::paired_ops_len(&self.csgpr_items) <= 1 {
                    Self::emit_paired_gpr_ops(&mut cold_out, &self.csgpr_items, true);
                } else {
                    cold_out.bl_lbl(self.csgpr_reload_lbl);
                }
                Self::emit_paired_vfp_ops(&mut cold_out, &vfp_r, true, greg);
                cold_out.ldp_x_post(FP, LR, SP, 16);
                if emit_cold_fde {
                    cold_out.cfi_def_cfa_offset(fs + 16);
                }
                cold_out.tst_w_imm(0, 0xFF);
                let vfp_fault_pop = self.obj.new_label();
                cold_out.b_cond_lbl(CC_NE, vfp_fault_pop);
                cold_out.ret();
                cold_out.bind(vfp_fault_pop);
                cold_out.ldp_x_post(FP, LR, SP, 16);
                if emit_cold_fde {
                    cold_out.cfi_def_cfa_offset(fs);
                }
                cold_out.b_lbl(self.epi_lbl);
                if emit_cold_fde {
                    cold_out.cfi_restore_state();
                }
            } else {
                cold_out.str_x(LR, SP, self.spill0_off);
                Self::emit_paired_vfp_ops(&mut cold_out, &vfp_flush_all, false, greg);
                if Self::paired_ops_len(&csgpr_flush_items) <= 1 {
                    Self::emit_paired_gpr_ops(&mut cold_out, &csgpr_flush_items, false);
                } else {
                    cold_out.bl_lbl(self.csgpr_flush_lbl);
                }
                cold_out.bl_lbl(sh_lbl);
                if abi_v4 {
                    cold_out.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    cold_out.ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
                } else {
                    cold_out.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
                }
                if self.plan.use_fpscr_cache && self.plan.fpscr_bad_reg.is_none() {
                    cold_out.ldr_w(8, SP, self.fpscr_spill_off as u32);
                }
                if Self::paired_ops_len(&self.csgpr_items) <= 1 {
                    Self::emit_paired_gpr_ops(&mut cold_out, &self.csgpr_items, true);
                } else {
                    cold_out.bl_lbl(self.csgpr_reload_lbl);
                }
                Self::emit_paired_vfp_ops(&mut cold_out, &vfp_r, true, greg);
                cold_out.tst_w_imm(0, 0xFF);
                if self.small_function {
                    cold_out.b_cond_lbl(CC_NE, self.epi_lbl);
                } else {
                    let ok = self.obj.new_label();
                    cold_out.b_cond_lbl(CC_EQ, ok);
                    cold_out.b_lbl(self.epi_lbl);
                    cold_out.bind(ok);
                }
                cold_out.ldr_x(LR, SP, self.spill0_off);
                cold_out.ret();
            }
        }

        // AQ1 + Rank 1: Per-function caller-saved flush/reload mini-helpers and surviving
        // break-even `sm3dl_csw_*` wrappers (all 100% noexcept, emitted without FDEs!).
        let mut extra_helpers: Vec<DeferredLocalHelper> = Vec::new();
        if self.used_cs_flush {
            let mut fbuf = ColdBuf::with_capacity(8);
            fbuf.bind(self.cs_flush_lbl);
            Self::emit_paired_vfp_ops(&mut fbuf, &csvfp_flush_items, false, greg);
            if self.used_csgpr_flush {
                extra_helpers.push(DeferredLocalHelper {
                    name: format!("sm3dl_csf_{fn_entry:08x}"),
                    buf: fbuf,
                });
                let mut gbuf = ColdBuf::with_capacity(8);
                gbuf.bind(self.csgpr_flush_lbl);
                Self::emit_paired_gpr_ops(&mut gbuf, &csgpr_flush_items, false);
                gbuf.ret();
                extra_helpers.push(DeferredLocalHelper {
                    name: format!("sm3dl_csgf_{fn_entry:08x}"),
                    buf: gbuf,
                });
            } else {
                fbuf.bind(self.csgpr_flush_lbl);
                Self::emit_paired_gpr_ops(&mut fbuf, &csgpr_flush_items, false);
                fbuf.ret();
                extra_helpers.push(DeferredLocalHelper {
                    name: format!("sm3dl_csf_{fn_entry:08x}"),
                    buf: fbuf,
                });
            }
        } else if self.used_csgpr_flush {
            let mut gbuf = ColdBuf::with_capacity(8);
            gbuf.bind(self.csgpr_flush_lbl);
            Self::emit_paired_gpr_ops(&mut gbuf, &csgpr_flush_items, false);
            gbuf.ret();
            extra_helpers.push(DeferredLocalHelper {
                name: format!("sm3dl_csgf_{fn_entry:08x}"),
                buf: gbuf,
            });
        }
        if self.used_csvfp_flush {
            let mut vbuf = ColdBuf::with_capacity(8);
            vbuf.bind(self.csvfp_flush_lbl);
            Self::emit_paired_vfp_ops(&mut vbuf, &csvfp_flush_items, false, greg);
            vbuf.ret();
            extra_helpers.push(DeferredLocalHelper {
                name: format!("sm3dl_csvf_{fn_entry:08x}"),
                buf: vbuf,
            });
        }
        if self.used_cs_reload {
            let mut rbuf = ColdBuf::with_capacity(8);
            rbuf.bind(self.cs_reload_lbl);
            Self::emit_paired_vfp_ops(&mut rbuf, &self.csvfp_items, true, greg);
            if self.used_csgpr_reload {
                extra_helpers.push(DeferredLocalHelper {
                    name: format!("sm3dl_csr_{fn_entry:08x}"),
                    buf: rbuf,
                });
                let mut gbuf = ColdBuf::with_capacity(8);
                gbuf.bind(self.csgpr_reload_lbl);
                Self::emit_paired_gpr_ops(&mut gbuf, &self.csgpr_items, true);
                gbuf.ret();
                extra_helpers.push(DeferredLocalHelper {
                    name: format!("sm3dl_csgr_{fn_entry:08x}"),
                    buf: gbuf,
                });
            } else {
                rbuf.bind(self.csgpr_reload_lbl);
                Self::emit_paired_gpr_ops(&mut rbuf, &self.csgpr_items, true);
                rbuf.ret();
                extra_helpers.push(DeferredLocalHelper {
                    name: format!("sm3dl_csr_{fn_entry:08x}"),
                    buf: rbuf,
                });
            }
        } else if self.used_csgpr_reload {
            let mut gbuf = ColdBuf::with_capacity(8);
            gbuf.bind(self.csgpr_reload_lbl);
            Self::emit_paired_gpr_ops(&mut gbuf, &self.csgpr_items, true);
            gbuf.ret();
            extra_helpers.push(DeferredLocalHelper {
                name: format!("sm3dl_csgr_{fn_entry:08x}"),
                buf: gbuf,
            });
        }
        if self.used_csvfp_reload {
            let mut vbuf = ColdBuf::with_capacity(8);
            vbuf.bind(self.csvfp_reload_lbl);
            Self::emit_paired_vfp_ops(&mut vbuf, &self.csvfp_items, true, greg);
            vbuf.ret();
            extra_helpers.push(DeferredLocalHelper {
                name: format!("sm3dl_csvr_{fn_entry:08x}"),
                buf: vbuf,
            });
        }

        // Surviving break-even `sm3dl_csw_*` wrappers (100% noexcept -> no FDE!).
        for ((sh, hi16), wlbl, target_lbl) in kept_cs_wraps {
            let wname = if hi16 == 0 {
                format!("sm3dl_csw_{fn_entry:08x}_{}", sh.short_name())
            } else {
                format!("sm3dl_csw_{fn_entry:08x}_{}_hi{hi16:04x}", sh.short_name())
            };
            let mut wbuf = ColdBuf::with_capacity(8);
            wbuf.bind(wlbl);
            wbuf.stp_x_pre(FP, LR, SP, -16);
            wbuf.ops.extend_from_slice(&csw_flush_buf.ops);
            wbuf.bl_lbl(target_lbl);
            wbuf.ops.extend_from_slice(&csw_reload_buf.ops);
            wbuf.ldp_x_post(FP, LR, SP, 16);
            wbuf.ret();
            extra_helpers.push(DeferredLocalHelper { name: wname, buf: wbuf });
        }

        let cold_entry = DeferredColdEntry {
            cold_sym_name: Some(format!("sm3dl_cold_{fn_entry:08x}")),
            cold_fde: if emit_cold_fde {
                Some(ColdFdeInfo {
                    fs,
                    omit_fp_lr,
                    save_pairs,
                })
            } else {
                None
            },
            buf: cold_out,
            extra_helpers,
        };
        if self.scratch.hot_cold.enabled {
            self.scratch.hot_cold.hot_bytes += hot_written;
            if !cold_entry.buf.ops.is_empty() || !cold_entry.extra_helpers.is_empty() {
                self.scratch.hot_cold.cold_bytes += cold_entry.byte_len_upper_bound();
                self.scratch.hot_cold.entries.push(cold_entry);
            }
            if !self.small_function {
                self.scratch.flush_cold_chunk(self.obj);
            }
        } else {
            cold_entry.emit_into(self.obj);
        }
        None
    }

    fn emit_restore_frame<E: EmitA64 + ?Sized>(
        obj: &mut E,
        save_pairs: &[(u32, bool, u8, Option<u8>)],
        fs: u32,
        omit_fp_lr: bool,
    ) {
        if omit_fp_lr {
            if let Some(&(0, is_d0, r0, r1_opt)) = save_pairs.first() {
                for &(off, is_d, a, b_opt) in save_pairs[1..].iter().rev() {
                    match (is_d, b_opt) {
                        (false, Some(b)) => obj.ldp_x(a as u32, b as u32, SP, off as i32),
                        (false, None) => obj.ldr_x(a as u32, SP, off),
                        (true, Some(b)) => obj.ldp_d(a as u32, b as u32, SP, off as i32),
                        (true, None) => obj.ldr_d(a as u32, SP, off),
                    }
                }
                match (is_d0, r1_opt) {
                    (false, Some(r1)) => obj.ldp_x_post(r0 as u32, r1 as u32, SP, fs as i32),
                    (false, None) => obj.ldr_x_post(r0 as u32, SP, fs as i32),
                    (true, Some(d1)) => obj.ldp_d_post(r0 as u32, d1 as u32, SP, fs as i32),
                    (true, None) => obj.ldr_d_post(r0 as u32, SP, fs as i32),
                }
            } else {
                for &(off, is_d, a, b_opt) in save_pairs.iter().rev() {
                    match (is_d, b_opt) {
                        (false, Some(b)) => obj.ldp_x(a as u32, b as u32, SP, off as i32),
                        (false, None) => obj.ldr_x(a as u32, SP, off),
                        (true, Some(b)) => obj.ldp_d(a as u32, b as u32, SP, off as i32),
                        (true, None) => obj.ldr_d(a as u32, SP, off),
                    }
                }
                obj.add_x_imm(SP, SP, fs);
            }
            return;
        }
        for &(off, is_d, r0, r1_opt) in save_pairs.iter().rev() {
            match (is_d, r1_opt) {
                (false, Some(r1)) => obj.ldp_x(r0 as u32, r1 as u32, SP, off as i32),
                (false, None) => obj.ldr_x(r0 as u32, SP, off),
                (true, Some(d1)) => obj.ldp_d(r0 as u32, d1 as u32, SP, off as i32),
                (true, None) => obj.ldr_d(r0 as u32, SP, off),
            }
        }
        obj.ldp_x_post(FP, LR, SP, fs as i32);
    }
}
