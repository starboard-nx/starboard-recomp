//! Per-function register promotion, memory/guest/FPSCR cache planning, and
//! inline-leaf BL selection.
//!
//! Exact port of `_plan_function_resources` in `whole_aot_aarch64_asm.py` (Batch AE).

use std::collections::{HashMap, HashSet};

use starboard_a64_elf::fxhash::{fx_map, fx_set, FxHashMap, FxHashSet};

use crate::abi::{
    branch_target, is_callee_saved_vfp, is_guarded_vfp_op, is_prefetch, is_vfp_binary64_supported,
    ExternalAccess, VFP_CALLER_SAVED_POOL, VFP_PROMO_POOL,
};
use crate::ir::{EdgeKind, IrFunction};
use crate::program_info::{insn_gpr_vfp_rw, AsmProgramInfo, InlineLeafInfo};

pub struct FunctionPlan {
    pub needs_guest: bool,
    pub needs_mem_reads: bool,
    pub needs_mem_writes: bool,
    pub rtab_reg: Option<u8>,       // AArch64 x-reg index (e.g. 22, 19, 25..28)
    pub use_fpscr_cache: bool,
    pub fpscr_bad_reg: Option<u8>,  // AArch64 w-reg index (callee-saved pool)
    pub loop_pcs: FxHashSet<u32>,
    /// guest r0..r14 -> AArch64 w-reg number (callee-saved 19/22..28 or caller-saved 5..8,15..17)
    pub reg_map: [Option<u8>; 15],
    /// guest s0..s31 -> AArch64 s-reg number (callee-saved 8..15 or caller-saved 16..31, 5..7)
    pub vfp_map: [Option<u8>; 32],
    /// block_pc -> target entry PC of inlined leaf
    pub inlined_bl_targets: FxHashMap<u32, u32>,
    pub fn_written_gprs: u16,
    pub fn_written_vfp: u32,
    /// AK: Zero-register-pressure write-page cache registers chosen strictly from unused
    /// caller-saved GPRs in `{5, 7, 6, 8}` (when `w17` is also unused in `reg_map`).
    /// `w17` holds `base_addr & 0xFFF` (poisoned to `0x2000` by all C++ slow helpers),
    /// `wcache_fp_reg` holds `FastPageEntry*`, and optional `wcache_ptr_reg` holds
    /// `host_write_ptr + (base_addr & 0xFFF)`.
    pub wcache_fp_reg: Option<u8>,
    pub wcache_ptr_reg: Option<u8>,
    /// BF2b: Up to 2 read-only leaf streaming post-inc load base GPRs.
    /// Slot 0 uses `(x15, w16)` (disabling normal `rcache` in that function);
    /// Slot 1 reserves `(x5, w17)` (only when `!needs_mem_writes`, so `wcache` is unused).
    pub stream_read_bases: [Option<u8>; 2],
}

/// BF2b: Match an unconditional positive post-index load (`LDR`/`LDRB`/`LDRH`/`LDRSB`/`LDRSH`)
/// with `rd != rn`, `rn < 15`, `rd < 15`, and `1 <= imm <= 255`. Returns `Some((rn, rd, imm))`.
#[inline]
pub fn match_stream_postinc_load(raw: u32) -> Option<(u8, u8, u32)> {
    if (raw >> 28) != 0xE {
        return None;
    }
    let op26 = (raw >> 26) & 3;
    if op26 == 1 {
        // I=0 (bit25=0), P=0 (bit24=0), U=1 (bit23=1), W=0 (bit21=0), L=1 (bit20=1)
        if (raw & 0x0FB0_0000) == 0x0490_0000 {
            let rn = ((raw >> 16) & 0xF) as u8;
            let rd = ((raw >> 12) & 0xF) as u8;
            let imm = raw & 0xFFF;
            if rn < 15 && rd < 15 && rd != rn && (1..=255).contains(&imm) {
                return Some((rn, rd, imm));
            }
        }
        return None;
    }
    if op26 == 0 {
        // Extra load imm post-index U=1: P=0, U=1, I=1, W=0, L=1, bits[7,4]=1,1, op in 1..=3
        if (raw & 0x0FF0_0090) == 0x00D0_0090 && matches!((raw >> 5) & 3, 1 | 2 | 3) {
            let rn = ((raw >> 16) & 0xF) as u8;
            let rd = ((raw >> 12) & 0xF) as u8;
            let imm = ((raw >> 4) & 0xF0) | (raw & 0xF);
            if rn < 15 && rd < 15 && rd != rn && (1..=255).contains(&imm) {
                return Some((rn, rd, imm));
            }
        }
    }
    None
}

fn detect_ro_stream_read_bases(
    func: &IrFunction,
    loop_pcs: &FxHashSet<u32>,
) -> [Option<u8>; 2] {
    if loop_pcs.is_empty() {
        return [None, None];
    }
    let n_blks = func.blocks.len();
    let pc_to_bi: FxHashMap<u32, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.pc, i))
        .collect();
    let mut blk_stream_rn = vec![0u16; n_blks];
    let mut loop_loads = [0u32; 15];
    let mut total_loads = [0u32; 15];

    for (bi, blk) in func.blocks.iter().enumerate() {
        let in_loop = loop_pcs.contains(&blk.pc);
        for insn in &blk.insns {
            let raw = insn.raw;
            if is_prefetch(raw) || (raw & 0x0FFF_FFFF) == 0x0320_F000 {
                continue;
            }
            let cond = (raw >> 28) & 0xF;
            let op26 = (raw >> 26) & 3;
            // Disqualify functions with non-stack LDM/STM (or in-loop LDM/STM), VLDM/VSTM,
            // PC switches, SWI, or exec helpers (so no slow helper can clobber x5/w17 unexpectedly).
            // CC5: Allow out-of-loop stack PUSH/POP (`rn == sp`, non-user-mode): `emit_ldm`/`emit_stm`
            // preserve `(x5, w17)` on their 2-page fast paths and poison `w16`/`w17` on C++ slow paths.
            if op26 == 2 && (raw & 0x0200_0000) == 0 {
                let rn = (raw >> 16) & 0xF;
                if rn != 13 || (raw & (1 << 22)) != 0 || in_loop {
                    return [None, None]; // LDM/STM
                }
            }
            if op26 == 3 && (raw & 0x0E00_0E00) == 0x0C00_0A00 {
                return [None, None]; // VLDM/VSTM/VMOV_drr
            }
            if cond == 0xF {
                return [None, None];
            }
            if (raw & 0x0F00_0000) == 0x0F00_0000
                || (raw & 0x0FFF_FFF0) == 0x012F_FF30
                || (raw & 0x0F00_0000) == 0x0B00_0000
            {
                return [None, None]; // SVC / BLX / BL
            }
            if op26 == 0 && (raw & 0x0FB0_0000) == 0x0100_0000 && (raw & 0x90) == 0 {
                // Allow BX reg (0x012FFF1x); reject MRS/MSR/misc
                if (raw & 0x0FFF_FFF0) != 0x012F_FF10 {
                    return [None, None];
                }
            }
            if op26 == 0 && (raw & 0x0F80_0FF0) == 0x0180_0F90 {
                return [None, None]; // LDREX/STREX
            }
            if op26 == 1
                && (raw & 0x0200_0010) != 0x0200_0010
                && (raw & (1 << 20)) != 0
                && ((raw >> 12) & 0xF) == 15
            {
                return [None, None]; // LDR pc
            }
            if op26 == 0
                && ((raw & (1 << 25)) != 0 || (raw & 0x90) != 0x90)
                && (raw & 0x0190_0000) != 0x0100_0000
                && !matches!((raw >> 21) & 0xF, 0x8..=0xB)
                && ((raw >> 12) & 0xF) == 15
            {
                // CC5: Allow `MOV pc, lr` return (identical to `BX lr`).
                if (raw & 0x0FFF_FFFF) != 0x01A0_F00E {
                    return [None, None]; // DP writing pc
                }
            }
            let (_, _, _, _, may_throw) = insn_gpr_vfp_rw(raw);
            if may_throw {
                return [None, None];
            }
            if let Some((rn, _, _)) = match_stream_postinc_load(raw) {
                if in_loop {
                    loop_loads[rn as usize] += 1;
                }
                total_loads[rn as usize] += 1;
                blk_stream_rn[bi] |= 1u16 << rn;
            }
        }
    }

    // CC5: Backward reachability per base register so post-loop epilogue blocks that write
    // return values (e.g. `r0`) + restore `lr` (`LDR lr, [sp], #4`) without ever reaching
    // another streaming load on `r0`/`r1` do not disqualify streaming bases (e.g. `#9 0x0028AA60`).
    let mut future_stream_out = vec![0u16; n_blks];
    let mut future_stream_in = blk_stream_rn.clone();
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..n_blks).rev() {
            let mut out = 0u16;
            for e in &func.blocks[bi].successors {
                if let Some(&si) = e.target.and_then(|t| pc_to_bi.get(&t)) {
                    out |= future_stream_in[si];
                } else if matches!(e.kind, EdgeKind::IndirectBranch | EdgeKind::Unknown) {
                    out = 0x7FFF;
                }
            }
            let next_in = out | blk_stream_rn[bi];
            if out != future_stream_out[bi] || next_in != future_stream_in[bi] {
                future_stream_out[bi] = out;
                future_stream_in[bi] = next_in;
                changed = true;
            }
        }
    }

    let mut other_writes = 0u16;
    for (bi, blk) in func.blocks.iter().enumerate() {
        let mut live_rn = future_stream_out[bi];
        for insn in blk.insns.iter().rev() {
            let raw = insn.raw;
            if is_prefetch(raw) || (raw & 0x0FFF_FFFF) == 0x0320_F000 {
                continue;
            }
            if let Some((rn, rd, _)) = match_stream_postinc_load(raw) {
                other_writes |= (1u16 << rd) & live_rn;
                live_rn |= 1u16 << rn;
            } else {
                let (_, gw, _, _, _) = insn_gpr_vfp_rw(raw);
                other_writes |= gw & live_rn;
            }
        }
    }

    let mut cands: Vec<(u32, u32, u8)> = (0..15u8)
        .filter(|&r| (other_writes & (1u16 << r)) == 0 && loop_loads[r as usize] >= 1)
        .map(|r| (loop_loads[r as usize], total_loads[r as usize], r))
        .collect();
    cands.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
    let s0 = cands.first().map(|c| c.2);
    let s1 = cands.get(1).map(|c| c.2);
    [s0, s1]
}

pub fn should_inline_bl(
    caller_entry: u32,
    caller_total_insns: usize,
    caller_uses_flags: bool,
    in_loop: bool,
    target: u32,
    leaf: Option<&InlineLeafInfo>,
    block_entry_hooks: bool,
    inlined_budget_used: usize,
) -> bool {
    if block_entry_hooks || target == caller_entry {
        return false;
    }
    let Some(lf) = leaf else { return false };
    if (lf.reads_flags || lf.writes_flags) && !caller_uses_flags {
        return false;
    }
    let budget_cost = lf.body_insns
        + (lf.guarded_vfp_count as usize) * 4
        + if lf.uses_vfp { lf.mem_ops * 3 } else { 0 };
    if inlined_budget_used + budget_cost > 160 {
        return false;
    }
    let n_blks = lf.blocks.len();
    if in_loop {
        return n_blks <= 4 && lf.mem_ops <= 4 && lf.body_insns <= 16;
    }
    if n_blks == 1 && lf.mem_ops <= 1 && lf.body_insns <= 3 {
        return caller_total_insns <= 2500;
    }
    caller_total_insns <= 400 && n_blks <= 2 && lf.mem_ops <= 2 && lf.body_insns <= 6
}

pub fn plan_function_resources(
    func: &IrFunction,
    uses_flags: bool,
    vfp_mode: u8,
    program_info: Option<&AsmProgramInfo>,
    block_entry_hooks: bool,
    function_entries: &HashSet<u32>,
    external_access: &HashMap<u32, ExternalAccess>,
    fast_abi: bool,
) -> FunctionPlan {
    plan_function_resources_ex(
        func,
        uses_flags,
        vfp_mode,
        program_info,
        block_entry_hooks,
        function_entries,
        external_access,
        fast_abi,
        false,
        3,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn plan_function_resources_ex(
    func: &IrFunction,
    uses_flags: bool,
    vfp_mode: u8,
    program_info: Option<&AsmProgramInfo>,
    block_entry_hooks: bool,
    function_entries: &HashSet<u32>,
    external_access: &HashMap<u32, ExternalAccess>,
    fast_abi: bool,
    allow_borrow_w24: bool,
    abi_version: u32,
) -> FunctionPlan {
    let mut needs_guest = false;
    let mut needs_mem_reads = false;
    let mut needs_mem_writes = false;
    let mut read_weight = 0u32;
    let mut loop_write_count = 0u32;
    let mut same_base_wr_hits = 0u32;
    let mut guarded_vfp_count = 0u32;
    let mut loop_guarded_vfp_count = 0u32;
    let mut reg_call_weight = [0u32; 16];
    let mut vfp_call_weight = [0u32; 32];
    let mut reg_cs_flush_w = [0u32; 16];
    let mut reg_cs_reload_w = [0u32; 16];
    let mut vfp_cs_flush_w = [0u32; 32];
    let mut vfp_cs_reload_w = [0u32; 32];
    let mut total_call_sites = 0u32;
    let mut total_call_weight = 0u32;
    let mut fpscr_clobber_calls = 0u32;
    let mut loop_fpscr_clobber_calls = 0u32;

    let blocks = &func.blocks;
    let fn_block_pcs: FxHashSet<u32> = blocks.iter().map(|b| b.pc).collect();
    let fn_total_insns: usize = blocks.iter().map(|b| b.insns.len()).sum();

    // BY5: Merge back-edge ranges by distinct loop header `lo` so multiple back-edges to the
    // same header stay depth 1 while genuinely nested inner loops (e.g. `#2 0x001F9A24` 160-sample
    // DSP loop inside 2-channel outer loop) get higher register-promotion weight than outer loops.
    let mut loop_header_max_hi: FxHashMap<u32, u32> = fx_map();
    for blk in blocks {
        let bpc = blk.pc;
        for e in &blk.successors {
            if e.kind == EdgeKind::DirectCall {
                continue;
            }
            if let Some(ti) = e.target {
                if ti <= bpc && fn_block_pcs.contains(&ti) {
                    loop_header_max_hi
                        .entry(ti)
                        .and_modify(|hi| *hi = (*hi).max(bpc))
                        .or_insert(bpc);
                }
            }
        }
    }
    let loop_ranges: Vec<(u32, u32)> = loop_header_max_hi.into_iter().collect();
    let mut loop_pcs: FxHashSet<u32> = fx_set();
    let mut loop_depths: FxHashMap<u32, u32> = fx_map();
    if !loop_ranges.is_empty() {
        for blk in blocks {
            let depth = loop_ranges
                .iter()
                .filter(|&&(lo, hi)| lo <= blk.pc && blk.pc <= hi)
                .count() as u32;
            if depth > 0 {
                loop_pcs.insert(blk.pc);
                loop_depths.insert(blk.pc, depth);
            }
        }
    }

    let mut counts = [0u32; 16];
    let mut loop_counts = [0u32; 16];
    let mut ldm_base_counts = [0u32; 16];
    let mut ldm_base_loop_counts = [0u32; 16];
    let mut vfp_counts = [0u32; 32];
    let mut vldm_vfp_counts = [0u32; 32];
    let mut vfp_aliased = [false; 32];
    let mut fn_written_gprs = 0u16;
    let mut fn_written_vfp = 0u32;
    let mut reg_block_count = [0u32; 15];
    let mut reg_call_temp = [false; 15];
    let mut inlined_bl_targets: FxHashMap<u32, u32> = fx_map();
    let mut inlined_budget_used = 0usize;
    let has_loops = !loop_pcs.is_empty();

    for blk in blocks {
        let depth = if has_loops {
            loop_depths.get(&blk.pc).copied().unwrap_or(0)
        } else {
            0
        };
        let in_loop = depth > 0;
        let w = match depth {
            0 => 1u32,
            1 => 4,
            2 => 16,
            _ => 32,
        };
        let vw = match depth {
            0 => 1u32,
            1 => 8,
            2 => 24,
            _ => 48,
        };
        let mut blk_has_non_inlined_call = blk.successors.iter().any(|e| e.kind == EdgeKind::IndirectCall);
        if blk_has_non_inlined_call {
            let ind_cond_ok = blk.insns.last().map_or(false, |i| (i.raw >> 28) != 0xF);
            let (ind_pres_g, ind_pres_v) = if fast_abi && !block_entry_hooks && ind_cond_ok {
                program_info
                    .filter(|pi| pi.all_compiled_returns_entry_lr)
                    .map_or((0u16, 0u32), |pi| {
                        (pi.indirect_preserved_gprs, pi.indirect_preserved_vfp)
                    })
            } else {
                (0u16, 0u32)
            };
            for r in 0..15 {
                reg_call_weight[r] += w;
                reg_cs_flush_w[r] += w;
                if (ind_pres_g & (1u16 << r)) == 0 {
                    reg_cs_reload_w[r] += w;
                }
            }
            for s in 0..32 {
                vfp_call_weight[s] += w;
                vfp_cs_flush_w[s] += w;
                if (ind_pres_v & (1u32 << s)) == 0 {
                    vfp_cs_reload_w[s] += w;
                }
            }
            total_call_sites += 1;
            total_call_weight += w;
            let ind_uncond = blk.insns.last().map_or(false, |i| (i.raw >> 28) == 0xE);
            let ind_preserves_fpscr = ind_uncond
                && !block_entry_hooks
                && program_info.map_or(false, |pi| !pi.any_indirect_writes_fpscr);
            if !ind_preserves_fpscr {
                fpscr_clobber_calls += 1;
                if in_loop { loop_fpscr_clobber_calls += 1; }
            }
        }
        let n_ins = blk.insns.len();
        let mut blk_seen_gprs = 0u16;
        let mut blk_read_first_gprs = 0u16;
        let mut blk_wr_base = [0u16; 16];

        for (ii, insn) in blk.insns.iter().enumerate() {
            let raw = insn.raw;
            let (igr, igw, _, ivw, _) = insn_gpr_vfp_rw(raw);
            fn_written_gprs |= igw;
            fn_written_vfp |= ivw;
            let unseen = (!blk_seen_gprs) & 0x7FFF;
            blk_read_first_gprs |= igr & unseen;
            if (raw >> 28) != 0xE {
                blk_read_first_gprs |= igw & unseen;
            }
            blk_seen_gprs |= (igr | igw) & 0x7FFF;

            let top = (raw >> 26) & 3;
            match top {
                0 => {
                    if (raw & 0x0200_0000) != 0 {
                        if matches!(raw & 0x0FF0_0000, 0x0300_0000 | 0x0340_0000) {
                            let rd = ((raw >> 12) & 0xF) as usize;
                            counts[rd] += w;
                            if in_loop { loop_counts[rd] += w; }
                        } else {
                            let op = (raw >> 21) & 0xF;
                            if op != 0xD && op != 0xF {
                                let rn = ((raw >> 16) & 0xF) as usize;
                                counts[rn] += w;
                                if in_loop { loop_counts[rn] += w; }
                            }
                            if !(op >= 0x8 && op <= 0xB) {
                                let rd = ((raw >> 12) & 0xF) as usize;
                                counts[rd] += w;
                                if in_loop { loop_counts[rd] += w; }
                            }
                        }
                    } else if (raw & 0x0FFF_FFF0) == 0x012F_FF30 {
                        let rm = (raw & 0xF) as usize;
                        counts[rm] += w;
                        if in_loop { loop_counts[rm] += w; }
                    } else if (raw & 0x90) != 0x90 {
                        let op = (raw >> 21) & 0xF;
                        if op != 0xD && op != 0xF {
                            let rn = ((raw >> 16) & 0xF) as usize;
                            counts[rn] += w;
                            if in_loop { loop_counts[rn] += w; }
                        }
                        if !(op >= 0x8 && op <= 0xB) {
                            let rd = ((raw >> 12) & 0xF) as usize;
                            counts[rd] += w;
                            if in_loop { loop_counts[rd] += w; }
                        }
                        let rm = (raw & 0xF) as usize;
                        counts[rm] += w;
                        if in_loop { loop_counts[rm] += w; }
                        if (raw & 0x10) != 0 {
                            let rs = ((raw >> 8) & 0xF) as usize;
                            counts[rs] += w;
                            if in_loop { loop_counts[rs] += w; }
                        }
                    } else if (raw & 0x0FC0_00F0) == 0x0000_0090 {
                        for r in [((raw >> 16) & 0xF) as usize, ((raw >> 8) & 0xF) as usize, (raw & 0xF) as usize] {
                            counts[r] += w;
                            if in_loop { loop_counts[r] += w; }
                        }
                    } else {
                        let op8 = (raw >> 20) & 0xFF;
                        if (raw >> 28) != 0xF && op8 >= 0x18 && op8 <= 0x1F && (raw & 0x0000_0FF0) == 0x0000_0F90 {
                            let rn_w = ((raw >> 16) & 0xF) as usize;
                            let rd = ((raw >> 12) & 0xF) as usize;
                            if matches!(op8, 0x19 | 0x1D | 0x1F) {
                                needs_guest = true;
                                needs_mem_reads = true;
                                read_weight += w;
                            } else if matches!(op8, 0x18 | 0x1C | 0x1E) {
                                needs_guest = true;
                                needs_mem_writes = true;
                                if in_loop { loop_write_count += 1; }
                                if rn_w < 15 {
                                    if blk_wr_base[rn_w] >= 1 { same_base_wr_hits += 1; }
                                    blk_wr_base[rn_w] = blk_wr_base[rn_w].saturating_add(1);
                                }
                                let rt = (raw & 0xF) as usize;
                                counts[rt] += w;
                                if in_loop { loop_counts[rt] += w; }
                            }
                            counts[rn_w] += w;
                            counts[rd] += w;
                            if in_loop {
                                loop_counts[rn_w] += w;
                                loop_counts[rd] += w;
                            }
                        } else if matches!(
                            raw & 0x0FF0_0090,
                            0x0100_0080 | 0x0120_0080 | 0x0140_0080 | 0x0160_0080
                        ) {
                            // BB4: Signed halfword multiplies (SMLAxy / SMLAWy / SMULWy / SMLALxy / SMULxy)
                            let form = raw & 0x0FF0_0090;
                            let is_smulw = form == 0x0120_0080 && (raw & (1 << 5)) != 0;
                            let rd = ((raw >> 16) & 0xF) as usize;
                            let ra = ((raw >> 12) & 0xF) as usize;
                            let rs = ((raw >> 8) & 0xF) as usize;
                            let rm = (raw & 0xF) as usize;
                            for r in [rd, rs, rm] {
                                counts[r] += w;
                                if in_loop { loop_counts[r] += w; }
                            }
                            if form != 0x0160_0080 && !is_smulw {
                                counts[ra] += w;
                                if in_loop { loop_counts[ra] += w; }
                            }
                        } else if matches!(
                            raw & 0x0FF0_00F0,
                            0x0100_0050 | 0x0120_0050 | 0x0140_0050 | 0x0160_0050
                        ) {
                            // BB4: QADD / QSUB / QDADD / QDSUB (not memory loads!)
                            let rn_w = ((raw >> 16) & 0xF) as usize;
                            let rd = ((raw >> 12) & 0xF) as usize;
                            let rm = (raw & 0xF) as usize;
                            for r in [rn_w, rd, rm] {
                                counts[r] += w;
                                if in_loop { loop_counts[r] += w; }
                            }
                        } else {
                            let rn_w = ((raw >> 16) & 0xF) as usize;
                            let wb_ex = (raw & (1 << 21)) != 0 || (raw & (1 << 24)) == 0;
                            if (raw & 0x60) != 0 {
                                if (raw & (1 << 20)) != 0 || (raw & 0x60) == 0x40 {
                                    needs_mem_reads = true;
                                    read_weight += w;
                                } else {
                                    needs_mem_writes = true;
                                    if in_loop { loop_write_count += 1; }
                                    if rn_w < 15 {
                                        if blk_wr_base[rn_w] >= 1 { same_base_wr_hits += 1; }
                                        blk_wr_base[rn_w] = blk_wr_base[rn_w].saturating_add(1);
                                    }
                                }
                            }
                            let rn_add = if wb_ex { w + w } else { w };
                            counts[rn_w] += rn_add;
                            let rd = ((raw >> 12) & 0xF) as usize;
                            counts[rd] += w;
                            if in_loop {
                                loop_counts[rn_w] += rn_add;
                                loop_counts[rd] += w;
                            }
                        }
                    }
                }
                1 => {
                    if raw == 0xF57F_F01F {
                        needs_guest = true;
                        continue;
                    }
                    if raw >= 0xF000_0000
                        && (is_prefetch(raw)
                            || matches!(raw & 0xFFFF_FFF0, 0xF57F_F040 | 0xF57F_F050 | 0xF57F_F060))
                    {
                        continue;
                    }
                    let is_media_or_dual_mul = (raw & 0x0200_0010) == 0x0200_0010
                        && ((raw & 0x0F00_0010) == 0x0600_0010
                            || matches!(raw & 0x0FF0_00D0, 0x0740_0010 | 0x0740_0050 | 0x0700_0010 | 0x0700_0050));
                    let rn_w = ((raw >> 16) & 0xF) as usize;
                    let mut wb_s = false;
                    if !is_media_or_dual_mul {
                        wb_s = (raw & (1 << 21)) != 0 || (raw & (1 << 24)) == 0;
                        if (raw & (1 << 20)) != 0 {
                            needs_mem_reads = true;
                            read_weight += w;
                        } else {
                            needs_mem_writes = true;
                            if in_loop { loop_write_count += 1; }
                            if rn_w < 15 {
                                if blk_wr_base[rn_w] >= 1 { same_base_wr_hits += 1; }
                                blk_wr_base[rn_w] = blk_wr_base[rn_w].saturating_add(1);
                            }
                        }
                    }
                    let rn_add = if wb_s { w + w } else { w };
                    counts[rn_w] += rn_add;
                    let rd = ((raw >> 12) & 0xF) as usize;
                    counts[rd] += w;
                    if in_loop {
                        loop_counts[rn_w] += rn_add;
                        loop_counts[rd] += w;
                    }
                    if (raw & 0x0200_0000) != 0 {
                        let rm = (raw & 0xF) as usize;
                        counts[rm] += w;
                        if in_loop { loop_counts[rm] += w; }
                    }
                }
                3 => {
                    needs_guest = true;
                    if vfp_mode != 0 && is_guarded_vfp_op(raw, vfp_mode) {
                        guarded_vfp_count += 1;
                        if in_loop { loop_guarded_vfp_count += 1; }
                    }
                    if (raw & 0x0FE0_0F7F) == 0x0E00_0A10 {
                        let rt = ((raw >> 12) & 0xF) as usize;
                        counts[rt] += w;
                        if in_loop { loop_counts[rt] += w; }
                        let lane = ((((raw >> 16) & 0xF) * 2) + ((raw >> 7) & 1)) as usize;
                        vfp_counts[lane] += vw;
                    } else if matches!(raw & 0x0F30_0E00, 0x0D00_0A00 | 0x0D10_0A00) {
                        let rn_w = ((raw >> 16) & 0xF) as usize;
                        if (raw & (1 << 20)) != 0 {
                            needs_mem_reads = true;
                            read_weight += w;
                        } else {
                            needs_mem_writes = true;
                            if in_loop { loop_write_count += 1; }
                            if rn_w < 15 {
                                if blk_wr_base[rn_w] >= 1 { same_base_wr_hits += 1; }
                                blk_wr_base[rn_w] = blk_wr_base[rn_w].saturating_add(1);
                            }
                        }
                        // BF3: Count single-precision VLDM/VSTM lanes (excluding VPUSH/VPOP
                        // `sp!` and consecutive VLDM+VSTM block copies) so Vec2/Vec3/Vec4 ops
                        // (e.g. Vec3Sub 0x0027CB64) promote s0..s7 into caller-saved A64 regs!
                        if !matches!(raw & 0x0FF0_0FD0, 0x0C40_0B10 | 0x0C50_0B10)
                            && (raw & (1 << 8)) == 0
                            && !(rn_w == 13 && (raw & (1 << 21)) != 0)
                        {
                            let words = (raw & 0xFF) as usize;
                            let first = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as usize;
                            let is_vcopy_pair = ((raw & 0xFF90_0E00) == 0xEC90_0A00
                                && ii + 1 < blk.insns.len()
                                && (blk.insns[ii + 1].raw & 0xFF90_0E00) == 0xEC80_0A00
                                && (blk.insns[ii + 1].raw & 0x0040_F0FF) == (raw & 0x0040_F0FF))
                                || ((raw & 0xFF90_0E00) == 0xEC80_0A00
                                    && ii > 0
                                    && (blk.insns[ii - 1].raw & 0xFF90_0E00) == 0xEC90_0A00
                                    && (blk.insns[ii - 1].raw & 0x0040_F0FF) == (raw & 0x0040_F0FF));
                            if words > 0 && words <= 16 && first + words <= 32 && !is_vcopy_pair {
                                for lane in first..first + words {
                                    vldm_vfp_counts[lane] += vw;
                                }
                            }
                        }
                        counts[rn_w] += w;
                        if in_loop { loop_counts[rn_w] += w; }
                        if (raw & (1 << 8)) != 0 {
                            if (raw & (1 << 22)) == 0 {
                                let lane = (((raw >> 12) & 0xF) * 2) as usize;
                                vfp_aliased[lane] = true;
                                vfp_aliased[lane + 1] = true;
                            }
                        } else {
                            let lane = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as usize;
                            vfp_counts[lane] += vw;
                        }
                    } else if (raw & 0x0E00_0E00) == 0x0C00_0A00 {
                        let rn_w = ((raw >> 16) & 0xF) as usize;
                        if matches!(raw & 0x0FF0_0FD0, 0x0C40_0B10 | 0x0C50_0B10) {
                            let dbl_reg = ((raw & 0xF) + (((raw >> 5) & 1) * 16)) as usize;
                            if dbl_reg < 16 {
                                vfp_aliased[dbl_reg * 2] = true;
                                vfp_aliased[dbl_reg * 2 + 1] = true;
                            }
                        } else if (raw & (1 << 20)) != 0 {
                            needs_mem_reads = true;
                            read_weight += w;
                        } else {
                            needs_mem_writes = true;
                            if in_loop {
                                let is_vcopy = ii > 0
                                    && (raw & 0xFF90_0E00) == 0xEC80_0A00
                                    && (blk.insns[ii - 1].raw & 0xFF90_0E00) == 0xEC90_0A00;
                                loop_write_count += if is_vcopy { 2 } else { 1 };
                            }
                            if rn_w < 15 {
                                if blk_wr_base[rn_w] >= 1 { same_base_wr_hits += 1; }
                                blk_wr_base[rn_w] = blk_wr_base[rn_w].saturating_add(1);
                            }
                        }
                        // BF3: Count single-precision VLDM/VSTM lanes (excluding VPUSH/VPOP
                        // `sp!` and consecutive VLDM+VSTM block copies) so Vec2/Vec3/Vec4 ops
                        // (e.g. Vec3Sub 0x0027CB64) promote s0..s7 into caller-saved A64 regs!
                        if !matches!(raw & 0x0FF0_0FD0, 0x0C40_0B10 | 0x0C50_0B10)
                            && (raw & (1 << 8)) == 0
                            && !(rn_w == 13 && (raw & (1 << 21)) != 0)
                        {
                            let words = (raw & 0xFF) as usize;
                            let first = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as usize;
                            let is_vcopy_pair = ((raw & 0xFF90_0E00) == 0xEC90_0A00
                                && ii + 1 < blk.insns.len()
                                && (blk.insns[ii + 1].raw & 0xFF90_0E00) == 0xEC80_0A00
                                && (blk.insns[ii + 1].raw & 0x0040_F0FF) == (raw & 0x0040_F0FF))
                                || ((raw & 0xFF90_0E00) == 0xEC80_0A00
                                    && ii > 0
                                    && (blk.insns[ii - 1].raw & 0xFF90_0E00) == 0xEC90_0A00
                                    && (blk.insns[ii - 1].raw & 0x0040_F0FF) == (raw & 0x0040_F0FF));
                            if words > 0 && words <= 16 && first + words <= 32 && !is_vcopy_pair {
                                for lane in first..first + words {
                                    vldm_vfp_counts[lane] += vw;
                                }
                            }
                        }
                        counts[rn_w] += w;
                        if in_loop { loop_counts[rn_w] += w; }
                    } else if (raw & 0x0FBF_0ED0) == 0x0EB0_0A40 {
                        if (raw & (1 << 8)) != 0 {
                            if (raw & ((1 << 22) | (1 << 5))) == 0 {
                                let dl = (((raw >> 12) & 0xF) * 2) as usize;
                                let sl = ((raw & 0xF) * 2) as usize;
                                vfp_aliased[dl] = true;
                                vfp_aliased[dl + 1] = true;
                                vfp_aliased[sl] = true;
                                vfp_aliased[sl + 1] = true;
                            }
                        } else {
                            let d = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as usize;
                            let s = (((raw & 0xF) * 2) + ((raw >> 5) & 1)) as usize;
                            vfp_counts[d] += vw;
                            vfp_counts[s] += vw;
                        }
                    } else if is_vfp_binary64_supported(raw) {
                        let unary = raw & 0x0FBF_0FD0;
                        let dl = (((raw >> 12) & 0xF) * 2) as usize;
                        let rl = ((raw & 0xF) * 2) as usize;
                        if matches!(unary, 0x0EB8_0B40 | 0x0EB8_0BC0 | 0x0EB7_0AC0) {
                            // Double dst, single right (VCVT.F64.{U32,S32,F32})
                            vfp_aliased[dl] = true;
                            vfp_aliased[dl + 1] = true;
                            let right_s = (((raw & 0xF) * 2) + ((raw >> 5) & 1)) as usize;
                            vfp_counts[right_s] += vw;
                        } else if matches!(unary, 0x0EBD_0BC0 | 0x0EBC_0BC0 | 0x0EB7_0BC0) {
                            // Single dst, double right (VCVT.{S32,U32,F32}.F64)
                            let dst_s = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as usize;
                            vfp_counts[dst_s] += vw;
                            vfp_aliased[rl] = true;
                            vfp_aliased[rl + 1] = true;
                        } else if matches!(unary, 0x0EB0_0BC0 | 0x0EB1_0B40 | 0x0EB1_0BC0 | 0x0EB4_0B40 | 0x0EB4_0BC0) {
                            // Double dst & double right (VABS/VNEG/VSQRT/VCMP/VCMPE.F64)
                            vfp_aliased[dl] = true;
                            vfp_aliased[dl + 1] = true;
                            vfp_aliased[rl] = true;
                            vfp_aliased[rl + 1] = true;
                        } else {
                            // Ternary double (VMLA/VMLS/VMUL/VADD/VSUB/VDIV.F64)
                            let ll = (((raw >> 16) & 0xF) * 2) as usize;
                            vfp_aliased[dl] = true;
                            vfp_aliased[dl + 1] = true;
                            vfp_aliased[ll] = true;
                            vfp_aliased[ll + 1] = true;
                            vfp_aliased[rl] = true;
                            vfp_aliased[rl + 1] = true;
                        }
                    } else if (raw & 0x0F00_0F10) == 0x0E00_0A00 {
                        let dst = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as usize;
                        let right = (((raw & 0xF) * 2) + ((raw >> 5) & 1)) as usize;
                        let unary = raw & 0x0FBF_0FD0;
                        if unary == 0x0EB0_0AC0 || unary == 0x0EB1_0A40 {
                            vfp_counts[dst] += vw;
                            vfp_counts[right] += vw;
                        } else if vfp_mode != 0 {
                            if matches!(
                                unary,
                                0x0EB8_0AC0 | 0x0EB8_0A40 | 0x0EBC_0AC0 | 0x0EBD_0AC0
                                    | 0x0EB1_0AC0 | 0x0EB4_0A40 | 0x0EB4_0AC0
                            ) {
                                vfp_counts[dst] += vw;
                                vfp_counts[right] += vw;
                            } else {
                                let ternary = raw & 0x0FB0_0F50;
                                if matches!(ternary, 0x0E00_0A00 | 0x0E00_0A40 | 0x0E10_0A40 | 0x0E10_0A00) {
                                    let left = ((((raw >> 16) & 0xF) * 2) + ((raw >> 7) & 1)) as usize;
                                    vfp_counts[dst] += vw + vw;
                                    vfp_counts[left] += vw;
                                    vfp_counts[right] += vw;
                                } else if matches!(
                                    ternary,
                                    0x0E20_0A00 | 0x0E20_0A40 | 0x0E30_0A00 | 0x0E30_0A40 | 0x0E80_0A00
                                ) {
                                    let left = ((((raw >> 16) & 0xF) * 2) + ((raw >> 7) & 1)) as usize;
                                    vfp_counts[dst] += vw;
                                    vfp_counts[left] += vw;
                                    vfp_counts[right] += vw;
                                }
                            }
                        }
                    }
                }
                _ => {
                    // top == 2
                    if (raw & 0x0200_0000) == 0 {
                        let rn_w = ((raw >> 16) & 0xF) as usize;
                        if (raw & (1 << 20)) != 0 {
                            needs_mem_reads = true;
                            read_weight += w;
                        } else {
                            needs_mem_writes = true;
                            if in_loop {
                                let is_gcopy = ii > 0
                                    && (raw & 0xFFD0_0000) == 0xE880_0000
                                    && (blk.insns[ii - 1].raw & 0xFFD0_0000) == 0xE890_0000;
                                loop_write_count += if is_gcopy { 2 } else { 1 };
                            }
                            if rn_w < 15 {
                                if blk_wr_base[rn_w] >= 1 { same_base_wr_hits += 1; }
                                blk_wr_base[rn_w] = blk_wr_base[rn_w].saturating_add(1);
                            }
                        }
                        // BO3: Track non-SP LDM/STM base register uses separately and apply only
                        // in leaf functions (`total_call_sites == 0`) so helper base pointers
                        // (e.g. `#11 0x0010A470` `LDMIA r1`) promote into free caller-saved GPRs
                        // without adding call flush/reload spills in non-leaf functions.
                        if rn_w < 15 && rn_w != 13 {
                            let rn_add = if (raw & (1 << 21)) != 0 { w + w } else { w };
                            ldm_base_counts[rn_w] += rn_add;
                            if in_loop {
                                ldm_base_loop_counts[rn_w] += rn_add;
                            }
                        }
                    } else if (raw & 0x0F00_0000) == 0x0B00_0000 && (raw >> 28) != 0xF {
                        let cond_bl = (raw >> 28) & 0xF;
                        let target = branch_target(insn.pc, raw);
                        let leaf = if ii + 1 == n_ins
                            && cond_bl == 0xE
                            && function_entries.contains(&target)
                        {
                            program_info.and_then(|pi| pi.inline_leaves.get(&target))
                        } else {
                            None
                        };
                        if should_inline_bl(
                            func.entry,
                            fn_total_insns,
                            uses_flags,
                            in_loop,
                            target,
                            leaf,
                            block_entry_hooks,
                            inlined_budget_used,
                        ) {
                            let lf = leaf.unwrap();
                            inlined_bl_targets.insert(blk.pc, target);
                            inlined_budget_used += lf.body_insns
                                + (lf.guarded_vfp_count as usize) * 4
                                + if lf.uses_vfp { lf.mem_ops * 3 } else { 0 };
                            fn_written_gprs |= lf.gpr_writes;
                            fn_written_vfp |= lf.vfp_writes;
                            if lf.uses_vfp {
                                needs_guest = true;
                                if vfp_mode != 0 && lf.guarded_vfp_count > 0 {
                                    guarded_vfp_count += lf.guarded_vfp_count;
                                    if in_loop {
                                        loop_guarded_vfp_count += lf.guarded_vfp_count;
                                    }
                                }
                            }
                            if lf.reads_mem {
                                needs_mem_reads = true;
                                read_weight += w;
                            }
                            if lf.writes_mem {
                                needs_mem_writes = true;
                                if in_loop { loop_write_count += 1; }
                            }
                            for (r, &c) in lf.gpr_counts.iter().enumerate() {
                                if c != 0 {
                                    counts[r] += c * w;
                                    if in_loop { loop_counts[r] += c * w; }
                                    blk_seen_gprs |= 1u16 << r;
                                    blk_read_first_gprs |= 1u16 << r;
                                }
                            }
                            for (s, &c) in lf.vfp_counts.iter().enumerate() {
                                if c != 0 {
                                    vfp_counts[s] += c * vw;
                                }
                            }
                            if lf.vfp_aliased != 0 {
                                for s in 0..32 {
                                    if (lf.vfp_aliased & (1u32 << s)) != 0 {
                                        vfp_aliased[s] = true;
                                    }
                                }
                            }
                            continue;
                        }
                        blk_has_non_inlined_call = true;
                        total_call_sites += 1;
                        total_call_weight += w;
                        let bl_preserves_fpscr = cond_bl != 0xF
                            && !block_entry_hooks
                            && (program_info
                                .and_then(|pi| pi.callee_summaries.get(&target))
                                .map_or(false, |sm| !sm.writes_fpscr_mode)
                                || external_access
                                    .get(&target)
                                    .map_or(false, |ext| !ext.touches_vfp));
                        if !bl_preserves_fpscr {
                            fpscr_clobber_calls += 1;
                            if in_loop { loop_fpscr_clobber_calls += 1; }
                        }
                        let mut gpr_touch = 0x7FFFu16;
                        let mut vfp_touch = 0xFFFF_FFFFu32;
                        let mut gpr_flush = 0x7FFFu16;
                        let mut gpr_reload = 0x7FFFu16;
                        let mut vfp_flush = 0xFFFF_FFFFu32;
                        let mut vfp_reload = 0xFFFF_FFFFu32;
                        if cond_bl != 0xF && !block_entry_hooks {
                            if let Some(sm) = program_info.and_then(|pi| pi.callee_summaries.get(&target)) {
                                if !sm.may_throw {
                                    gpr_touch = sm.gpr_reads | sm.gpr_writes;
                                    vfp_touch = sm.vfp_reads | sm.vfp_writes;
                                    gpr_flush = gpr_touch | (1u16 << 14);
                                    gpr_reload = sm.gpr_writes & !sm.preserved_gprs;
                                    vfp_flush = vfp_touch;
                                    vfp_reload = sm.vfp_writes & !sm.preserved_vfp;
                                } else {
                                    // BV1: Even when `may_throw`, BJ3 skips reloading `preserved_gprs`/`preserved_vfp`
                                    // into host callee-saved registers on normal return.
                                    gpr_reload = 0x7FFFu16 & !sm.preserved_gprs;
                                    vfp_reload = 0xFFFF_FFFFu32 & !sm.preserved_vfp;
                                }
                            } else if let Some(ext) = external_access.get(&target) {
                                gpr_touch = ext.in_gpr_mask | ext.out_gpr_mask;
                                vfp_touch = if ext.touches_vfp { 0xFFFF_FFFF } else { 0 };
                                gpr_flush = gpr_touch | (1u16 << 14);
                                gpr_reload = ext.out_gpr_mask;
                                vfp_flush = vfp_touch;
                                vfp_reload = vfp_touch;
                            }
                        }
                        for r in 0..15 {
                            let bit = 1u16 << r;
                            if (gpr_touch & bit) != 0 {
                                reg_call_weight[r] += w;
                            }
                            if (gpr_flush & bit) != 0 {
                                reg_cs_flush_w[r] += w;
                            }
                            if (gpr_reload & bit) != 0 {
                                reg_cs_reload_w[r] += w;
                            }
                        }
                        for s in 0..32 {
                            let bit = 1u32 << s;
                            if (vfp_touch & bit) != 0 {
                                vfp_call_weight[s] += w;
                            }
                            if (vfp_flush & bit) != 0 {
                                vfp_cs_flush_w[s] += w;
                            }
                            if (vfp_reload & bit) != 0 {
                                vfp_cs_reload_w[s] += w;
                            }
                        }
                    }
                }
            }
        }
        if blk_seen_gprs != 0 {
            for r in 0..15 {
                let bit = 1u16 << r;
                if (blk_seen_gprs & bit) != 0 {
                    reg_block_count[r] += 1;
                    if blk_has_non_inlined_call && (blk_read_first_gprs & bit) == 0 {
                        reg_call_temp[r] = true;
                    }
                }
            }
        }
    }

    if total_call_sites == 0 {
        for r in 0..15 {
            if ldm_base_counts[r] != 0 {
                counts[r] += ldm_base_counts[r];
                loop_counts[r] += ldm_base_loop_counts[r];
            }
        }
    }

    let needs_memory = needs_mem_reads || needs_mem_writes;
    let abi_v4 = abi_version >= 4;
    let mut pool: Vec<u8> = Vec::with_capacity(10);
    if fast_abi {
        // AY1 / ABI-v4 Rank 4: Under fast_abi, x19 (flat_read_table) and x22 (WriteTableBase)
        // are pinned live across all fast-ABI calls. In ABI-v3, x23 (frame->guest) is also pinned;
        // in ABI-v4, x21 holds the unified Sm3dlAotRunState so x20 and x23 are free callee-saved
        // promoted GPRs for ALL functions (expanding the non-leaf pool from 4 to 6 GPRs!).
        if !uses_flags { pool.push(24); }
        if abi_v4 {
            pool.extend_from_slice(&[25, 26, 27, 28, 20, 23]);
        } else {
            pool.extend_from_slice(&[25, 26, 27, 28]);
        }
        if total_call_sites == 0 {
            if !needs_mem_reads { pool.push(19); }
            if !abi_v4 && !needs_guest { pool.push(23); }
            if !needs_mem_writes { pool.push(22); }
            // BZ3: In register-starved loop leaves (`total_call_sites == 0 && has_loops`) whose
            // block live-in and return flags are dead, offer `w24` LAST in `pool` (e.g. `#2 0x0010C474`
            // Yaz0, `#4 0x001F9A24` DSP — pairs with x23 for zero extra prologue/epilogue insns!).
            // Never borrow in non-leaf or non-loop functions (avoids call-site spills & icache bloat).
            if uses_flags && allow_borrow_w24 && has_loops {
                pool.push(24);
            }
        }
    } else {
        pool.push(19);
        if abi_v4 {
            pool.push(20);
            pool.push(23);
        } else if !needs_guest {
            pool.push(23);
        }
        if !uses_flags { pool.push(24); }
        pool.extend_from_slice(&[25, 26, 27, 28]);
        if !needs_memory { pool.push(22); }
        if total_call_sites == 0 && uses_flags && allow_borrow_w24 && has_loops {
            pool.push(24);
        }
    }

    // BJ1a + BY2: In non-loop functions, count effective FPSCR guard sites after
    // `try_emit_coalesced_vfp_run` (`min_count = 2` when `!use_fpscr_cache`).
    // If the entire function emits <= 1 FPSCR guard (e.g. `#5 0x0027CB64` Vec3f::sub), caching
    // `fpscr_bad` in a callee-saved register or stack spill only adds overhead with zero reuse!
    let effective_vfp_guards = if needs_guest && !has_loops && guarded_vfp_count >= 2 && vfp_mode != 0 {
        let mut guards = 0u32;
        for blk in &func.blocks {
            let insns = &blk.insns;
            let n = insns.len();
            let coal_limit = if n >= 2
                && blk.successors.len() == 1
                && blk.successors[0].kind == EdgeKind::Fallthrough
            {
                n
            } else {
                n.saturating_sub(1)
            };
            let mut i = 0usize;
            while i < n {
                let raw = insns[i].raw;
                if i + 1 < coal_limit
                    && matches!(crate::emitter::vfp::vfp_coalesce_kind(raw), 1 | 2)
                {
                    let mut run_guarded = 1u32;
                    let mut last_end = i + 1;
                    let mut end = i + 1;
                    let cap = coal_limit.min(i + 24);
                    while end < cap {
                        let k = crate::emitter::vfp::vfp_coalesce_kind(insns[end].raw);
                        if k == 0 {
                            break;
                        }
                        if k == 1 || k == 2 {
                            run_guarded += 1;
                            last_end = end + 1;
                        }
                        end += 1;
                    }
                    if run_guarded >= 2 {
                        guards += 1;
                        i = last_end;
                        continue;
                    }
                }
                if is_guarded_vfp_op(raw, vfp_mode) {
                    guards += 1;
                }
                i += 1;
            }
            if let Some(&inl_tgt) = inlined_bl_targets.get(&blk.pc) {
                if let Some(lf) = program_info.and_then(|pi| pi.inline_leaves.get(&inl_tgt)) {
                    if lf.guarded_vfp_count > 0 {
                        guards += 1;
                    }
                }
            }
        }
        guards
    } else {
        guarded_vfp_count
    };

    // BY2: Only count calls that can actually write FPSCR toward the cache profitability threshold.
    let use_fpscr_cache = needs_guest
        && ((loop_guarded_vfp_count >= 1 && loop_fpscr_clobber_calls == 0)
            || (loop_guarded_vfp_count >= 2 && loop_guarded_vfp_count > loop_fpscr_clobber_calls)
            || (!has_loops && effective_vfp_guards >= 2 + fpscr_clobber_calls));

    // CC5: Allow read-only loop streaming bases whenever `loop_write_count == 0`
    // (even if prologue/epilogue spill `lr` to stack, e.g. `#9 0x0028AA60`), disabling
    // `wcache` so `(x5, w17)` remains dedicated to `stream_read_bases[1]`.
    let mut stream_read_bases = if !block_entry_hooks
        && total_call_sites == 0
        && inlined_bl_targets.is_empty()
        && needs_mem_reads
        && loop_write_count == 0
    {
        detect_ro_stream_read_bases(func, &loop_pcs)
    } else {
        [None, None]
    };

    let mut csgpr_pool: Vec<u8> = Vec::with_capacity(7);
    if !block_entry_hooks {
        if !use_fpscr_cache { csgpr_pool.push(8); }
        csgpr_pool.push(6);
        // AT3: Reserve wcache registers (`w17`, `x5` fp_reg, `x7` ptr_reg) in multi-store loops
        // (`loop_write_count >= 2`) and non-leaf functions with same-base multi-store clusters
        // (`total_call_sites > 0 && same_base_wr_hits >= 2`), where callee-saved `pool` already
        // covers the top GPRs and `wcache` directly eliminates repeated write-page lookups.
        let reserve_wcache = loop_write_count >= 2 || (total_call_sites > 0 && same_base_wr_hits >= 2);
        if !reserve_wcache {
            csgpr_pool.push(7);
            if stream_read_bases[1].is_none() {
                csgpr_pool.extend_from_slice(&[5, 17]);
            }
        }
        // Not with a VSTM / VPUSH either: its slow path calls `ShardHelper::Vstm` directly (no
        // `csw` wrapper), and the two-page path there uses x15/x16 for the second page, which
        // would overwrite the guest registers held in them (found by the exec_tests fuzzer).
        let has_vfp_block_store = func
            .blocks
            .iter()
            .chain(inlined_bl_targets.values().filter_map(|t| {
                program_info.and_then(|pi| pi.inline_leaves.get(t)).map(|lf| lf.blocks.iter())
            }).flatten())
            .flat_map(|b| b.insns.iter())
            .any(|i| is_vfp_block_store(i.raw));
        if !needs_mem_reads && !has_vfp_block_store {
            csgpr_pool.extend_from_slice(&[15, 16]);
        }
        // BV3: In read-only integer leaves (`total_call_sites == 0 && !needs_mem_writes && !needs_guest`),
        // `w2` is never clobbered by hot code, SWAR loops, or `RcRd*`/`TryRd*` probes (only `.cold` C++
        // calls touch it, where `csgpr` is already flushed/reloaded), eliminating callee-saved spills
        // such as `x25` in `#1 0x00292308` (`strcmp`). Not with an LDM: its slow path passes the
        // register list in `w2` before the `csw` wrapper flushes `csgpr`, which would store that
        // list into the guest register held in `w2`.
        let has_block_load = func
            .blocks
            .iter()
            .flat_map(|b| b.insns.iter())
            .any(|i| (i.raw >> 28) != 0xF && (i.raw & 0x0E10_0000) == 0x0810_0000);
        if total_call_sites == 0 && !needs_mem_writes && !needs_guest && !has_block_load {
            csgpr_pool.push(2);
        }
    }

    let cs_gpr_call_cost = |r: usize| -> u32 {
        if (fn_written_gprs & (1 << r)) == 0 {
            reg_cs_reload_w[r]
        } else {
            reg_cs_flush_w[r] + reg_cs_reload_w[r]
        }
    };
    let caller_gpr_call_cost = |r: usize| -> u32 {
        if (fn_written_gprs & (1 << r)) == 0 {
            total_call_weight
        } else {
            2 * total_call_weight
        }
    };
    let gpr_min_count = |r: usize, caller_saved: bool| -> u32 {
        let is_ro = (fn_written_gprs & (1 << r)) == 0;
        if caller_saved {
            let cw = total_call_weight;
            if cw == 0 { return 2; }
            return if is_ro { (1 + cw).max(3) } else { 3 + 2 * cw };
        }
        let cost = cs_gpr_call_cost(r);
        if cost == 0 { return 3; }
        if loop_counts[r] > 0 {
            if is_ro { (1 + cost).max(3) } else { 3 + cost }
        } else {
            if is_ro { (2 + cost).max(3) } else { 3 + cost }
        }
    };
    let is_call_temp_gpr = |r: usize| -> bool {
        reg_call_weight[r] > 0 && reg_block_count[r] == 1 && reg_call_temp[r]
    };

    let mut reg_map = [None; 15];
    let mut rtab_reg: Option<u8> = if fast_abi {
        if needs_mem_reads { Some(19) } else { None }
    } else if needs_mem_reads && !needs_mem_writes {
        Some(22)
    } else {
        None
    };

    if total_call_sites == 0 && !csgpr_pool.is_empty() {
        let mut cs_cands: Vec<(u32, usize)> = (0..15)
            .filter(|&r| counts[r] >= 2)
            .map(|r| (counts[r], r))
            .collect();
        cs_cands.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        for (&(_, r), &h) in cs_cands.iter().zip(csgpr_pool.iter()) {
            reg_map[r] = Some(h);
        }
        let mut ranked: Vec<(u32, u8, i8)> = (0..15)
            .filter(|&r| reg_map[r].is_none() && counts[r] >= 3)
            .map(|r| (counts[r], 0u8, r as i8))
            .collect();
        if !fast_abi && needs_mem_reads && needs_mem_writes && read_weight >= 2 {
            ranked.push((read_weight, 1u8, -1));
        }
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        for (&(_, _, slot), &h) in ranked.iter().zip(pool.iter()) {
            if slot == -1 { rtab_reg = Some(h); } else { reg_map[slot as usize] = Some(h); }
        }
        // AY1: In a fast_abi RW leaf, x19 is pinned as rtab_reg at zero prologue cost,
        // but if a hot overflow GPR's weighted uses beat `read_weight + 2` (1 save/restore +
        // `[x22, #-8]` loads), borrowing x19 (saved & restored via saved_regs) is a net win.
        if fast_abi && needs_mem_reads && needs_mem_writes {
            if let Some(&(ov_cnt, _, slot)) = ranked.get(pool.len()) {
                if slot >= 0 && ov_cnt > read_weight.saturating_add(2) {
                    reg_map[slot as usize] = Some(19);
                    rtab_reg = None;
                }
            }
        }
    } else {
        // BV1: Swap-only callee-saved priority for non-leaf promoted GPRs:
        //   Select the exact same promoted set (`S_pool ∪ S_cs`, so zero extra `sm3dl_csw_*` stubs,
        //   zero `.eh_frame` growth, and zero `wcache` displacement), then — whenever `S_cs` is
        //   non-empty — partition the selected GPRs so call-preserved regs (`pref > 0`, e.g. `r4..r11`)
        //   take host callee-saved `pool` (`w25..w28`) first and call-clobbered regs (`pref == 0`,
        //   e.g. `r0..r3`) take `csgpr_pool` (`w8, w6`), eliminating redundant post-call reloads.
        let mut ranked: Vec<(u32, u8, i8)> = (0..15)
            .filter(|&r| counts[r] >= gpr_min_count(r, false) && !is_call_temp_gpr(r))
            .map(|r| (counts[r], 0u8, r as i8))
            .collect();
        if !fast_abi && needs_mem_reads && needs_mem_writes && read_weight >= 2 {
            ranked.push((read_weight, 1u8, -1));
        }
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let mut selected_gprs: Vec<usize> = Vec::with_capacity(pool.len() + csgpr_pool.len());
        let mut pool_used = 0usize;
        for &(_, _, slot) in ranked.iter().take(pool.len()) {
            if slot == -1 {
                rtab_reg = Some(pool[pool_used]);
            } else {
                selected_gprs.push(slot as usize);
            }
            pool_used += 1;
        }
        let gpr_cs_thresh = |r: usize| -> u32 {
            if loop_counts[r] > 0 {
                gpr_min_count(r, true)
            } else if (fn_written_gprs & (1 << r)) == 0 {
                (2 + total_call_weight).max(3)
            } else {
                3 + 2 * total_call_weight
            }
        };
        let mut cs_count = 0usize;
        if !csgpr_pool.is_empty() {
            let mut cs_extra: Vec<(u32, usize)> = (0..15)
                .filter(|&r| {
                    !selected_gprs.contains(&r)
                        && !is_call_temp_gpr(r)
                        && counts[r] >= gpr_cs_thresh(r)
                })
                .map(|r| (counts[r], r))
                .collect();
            cs_extra.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            for &(_, r) in cs_extra.iter().take(csgpr_pool.len()) {
                selected_gprs.push(r);
                cs_count += 1;
            }
        }
        let avail_pool_regs: Vec<u8> = pool
            .iter()
            .copied()
            .filter(|&h| rtab_reg != Some(h))
            .collect();
        // CB4: Adjacent-pair zero-call-cost callee-saved promotion into remaining free
        // `avail_pool_regs` slots (reserving 1 slot if `use_fpscr_cache`). When a hot loop GPR `r`
        // just missed `gpr_min_count` due to an in-loop call, promoting `r` alongside its already-
        // selected even/odd partner `r ^ 1` pairs into a single `stp`/`ldp` at every call site!
        let cb4_pool_cap = avail_pool_regs.len().saturating_sub(if use_fpscr_cache { 1 } else { 0 });
        if cs_count == 0 && !selected_gprs.is_empty() && selected_gprs.len() < cb4_pool_cap {
            let mut pair_cands: Vec<(u32, u32, usize)> = (0..15)
                .filter(|&r| {
                    if selected_gprs.contains(&r)
                        || is_call_temp_gpr(r)
                        || loop_counts[r] < 8
                    {
                        return false;
                    }
                    let p = r ^ 1;
                    if p >= 15 || !selected_gprs.contains(&p) {
                        return false;
                    }
                    if reg_cs_reload_w[r] != reg_cs_reload_w[p] {
                        return false;
                    }
                    let r_wr = (fn_written_gprs & (1 << r)) != 0;
                    if r_wr {
                        (fn_written_gprs & (1 << p)) != 0
                            && reg_cs_flush_w[r] == reg_cs_flush_w[p]
                    } else {
                        true
                    }
                })
                .map(|r| (loop_counts[r], counts[r], r))
                .collect();
            pair_cands.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
            let slots_left = cb4_pool_cap - selected_gprs.len();
            for &(_, _, r) in pair_cands.iter().take(slots_left) {
                selected_gprs.push(r);
            }
        }
        if cs_count == 0 {
            for (&r, &h) in selected_gprs.iter().zip(avail_pool_regs.iter()) {
                reg_map[r] = Some(h);
            }
        } else {
            // Partition `selected_gprs`: `!ok_cl` first, then highest `pref = caller_cost - cs_cost`
            // take `avail_pool_regs`; remaining (`pref == 0` clobbered) take `csgpr_pool`.
            selected_gprs.sort_by(|&a, &b| {
                let a_must = counts[a] < gpr_cs_thresh(a);
                let b_must = counts[b] < gpr_cs_thresh(b);
                let a_pref = caller_gpr_call_cost(a).saturating_sub(cs_gpr_call_cost(a));
                let b_pref = caller_gpr_call_cost(b).saturating_sub(cs_gpr_call_cost(b));
                b_must
                    .cmp(&a_must)
                    .then(b_pref.cmp(&a_pref))
                    .then(counts[b].cmp(&counts[a]))
                    .then(a.cmp(&b))
            });
            let n_pool = avail_pool_regs.len().min(selected_gprs.len());
            for (&r, &h) in selected_gprs[..n_pool].iter().zip(avail_pool_regs.iter()) {
                reg_map[r] = Some(h);
            }
            for (&r, &h) in selected_gprs[n_pool..].iter().zip(csgpr_pool.iter()) {
                reg_map[r] = Some(h);
            }
        }
    }

    let mut fpscr_bad_reg: Option<u8> = None;
    if use_fpscr_cache {
        let mut used_mask = 0u32;
        for h in reg_map.iter().flatten() {
            used_mask |= 1u32 << *h;
        }
        if let Some(rt) = rtab_reg {
            if rt != 22 {
                used_mask |= 1u32 << rt;
            }
        }
        for &cand in &pool {
            if (used_mask & (1u32 << cand)) == 0 {
                fpscr_bad_reg = Some(cand);
                break;
            }
        }
    }

    let mut vfp_map = [None; 32];
    if needs_guest {
        let use_csvfp = !block_entry_hooks;
        if total_call_sites == 0 && use_csvfp {
            // BF3: Only merge VLDM.32/VSTM.32 lane counts in leaf functions (`total_call_sites == 0`)
            // for lanes that also have non-VLDM arithmetic/VMOV uses (`vfp_counts[s] > 0`), avoiding
            // callee-saved d8..d15 spills and call-site flush/reload bloat in non-leaf functions.
            for s in 0..32 {
                if vfp_counts[s] > 0 && vldm_vfp_counts[s] > 0 {
                    vfp_counts[s] += vldm_vfp_counts[s];
                }
            }
            let mut vfp_pool = Vec::with_capacity(VFP_CALLER_SAVED_POOL.len() + VFP_PROMO_POOL.len());
            vfp_pool.extend_from_slice(&VFP_CALLER_SAVED_POOL);
            vfp_pool.extend_from_slice(&VFP_PROMO_POOL);
            let mut vfp_ranked: Vec<(u32, usize)> = (0..32)
                .filter(|&s| !vfp_aliased[s] && vfp_counts[s] >= 2)
                .map(|s| (vfp_counts[s], s))
                .collect();
            vfp_ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            for (idx_v, &(cnt, lane)) in vfp_ranked.iter().enumerate() {
                if idx_v >= vfp_pool.len() { break; }
                let h = vfp_pool[idx_v];
                if is_callee_saved_vfp(h) && cnt < 3 { continue; }
                vfp_map[lane] = Some(h);
            }
        } else {
            // BV1: Same callee-saved priority for non-leaf VFP lanes (`s8..s15` vs `s16..s31, s5..s7`):
            // preserved VFP lanes (`vfp_cs_pref > 0`) take `VFP_PROMO_POOL` (`s8..s15`) first;
            // call-clobbered lanes (`vfp_cs_pref == 0`) take `VFP_CALLER_SAVED_POOL` first to avoid
            // prologue/epilogue `d8..d15` stack spills and keep `s8..s15` free for preserved lanes.
            let cs_vfp_call_cost = |s: usize| -> u32 {
                if (fn_written_vfp & (1u32 << s)) == 0 {
                    vfp_cs_reload_w[s]
                } else {
                    vfp_cs_flush_w[s] + vfp_cs_reload_w[s]
                }
            };
            let caller_vfp_call_cost = |s: usize| -> u32 {
                if (fn_written_vfp & (1u32 << s)) == 0 {
                    total_call_weight
                } else {
                    2 * total_call_weight
                }
            };
            let vfp_cs_thresh = |s: usize| -> u32 {
                let cost = cs_vfp_call_cost(s);
                if cost == 0 {
                    3
                } else if (fn_written_vfp & (1u32 << s)) == 0 {
                    (1 + cost).max(3)
                } else {
                    3 + cost
                }
            };
            let vfp_caller_thresh = |s: usize| -> u32 {
                let is_ro = (fn_written_vfp & (1u32 << s)) == 0;
                if has_loops {
                    if is_ro { (1 + total_call_weight).max(3) } else { 3 + 2 * total_call_weight }
                } else if is_ro {
                    (2 + total_call_weight).max(3)
                } else {
                    3 + 2 * total_call_weight
                }
            };
            // BV1: Swap-only callee-saved priority for non-leaf promoted VFP lanes (zero extra
            // caller-saved promotions / `sm3dl_csw_*` stubs; only reassigns when overflow exists).
            let mut vfp_ranked: Vec<(u32, usize)> = (0..32)
                .filter(|&s| !vfp_aliased[s] && vfp_counts[s] >= vfp_cs_thresh(s))
                .map(|s| (vfp_counts[s], s))
                .collect();
            vfp_ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut sel_vfp: Vec<usize> = vfp_ranked
                .iter()
                .take(VFP_PROMO_POOL.len())
                .map(|&(_, s)| s)
                .collect();
            let mut vcs_count = 0usize;
            if use_csvfp {
                let mut cs_vfp_extra: Vec<(u32, usize)> = (0..32)
                    .filter(|&s| {
                        !vfp_aliased[s]
                            && !sel_vfp.contains(&s)
                            && vfp_counts[s] >= vfp_caller_thresh(s)
                    })
                    .map(|s| (vfp_counts[s], s))
                    .collect();
                cs_vfp_extra.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
                for &(_, lane) in cs_vfp_extra.iter().take(VFP_CALLER_SAVED_POOL.len()) {
                    sel_vfp.push(lane);
                    vcs_count += 1;
                }
            }
            if vcs_count == 0 {
                for (&lane, &h) in sel_vfp.iter().zip(VFP_PROMO_POOL.iter()) {
                    vfp_map[lane] = Some(h);
                }
            } else {
                sel_vfp.sort_by(|&a, &b| {
                    let a_must = vfp_counts[a] < vfp_caller_thresh(a);
                    let b_must = vfp_counts[b] < vfp_caller_thresh(b);
                    let a_pref = caller_vfp_call_cost(a).saturating_sub(cs_vfp_call_cost(a));
                    let b_pref = caller_vfp_call_cost(b).saturating_sub(cs_vfp_call_cost(b));
                    b_must
                        .cmp(&a_must)
                        .then(b_pref.cmp(&a_pref))
                        .then(vfp_counts[b].cmp(&vfp_counts[a]))
                        .then(a.cmp(&b))
                });
                let n_vp = VFP_PROMO_POOL.len().min(sel_vfp.len());
                for (&lane, &h) in sel_vfp[..n_vp].iter().zip(VFP_PROMO_POOL.iter()) {
                    vfp_map[lane] = Some(h);
                }
                for (&lane, &h) in sel_vfp[n_vp..].iter().zip(VFP_CALLER_SAVED_POOL.iter()) {
                    vfp_map[lane] = Some(h);
                }
            }
        }
    }

    // BF2b + CC5: Keep only streaming read bases promoted in `reg_map` (compacting slot 1 -> 0).
    for slot in &mut stream_read_bases {
        if let Some(rn) = *slot {
            if reg_map[rn as usize].is_none() {
                *slot = None;
            }
        }
    }
    if stream_read_bases[0].is_none() && stream_read_bases[1].is_some() {
        stream_read_bases[0] = stream_read_bases[1].take();
    }

    // AK: Zero-register-pressure write-page cache register selection.
    // Only uses caller-saved GPRs NOT assigned in `reg_map` (and not `w8` when FPSCR cache
    // spills to `w8`; when `fpscr_bad_reg.is_some()`, `w8` is automatically reclaimed here!).
    // `w17` is fixed as `wcache_off` (auto-poisoned to `0x2000` by all C++ slow helpers).
    // Disabled when `stream_read_bases[0].is_some()` so `(x5, w17)` stays dedicated to slot 1.
    let mut wcache_fp_reg: Option<u8> = None;
    let mut wcache_ptr_reg: Option<u8> = None;
    if !block_entry_hooks && needs_mem_writes && stream_read_bases[0].is_none() {
        let mut used_cs_mask = 0u32;
        for h in reg_map.iter().flatten() {
            used_cs_mask |= 1u32 << *h;
        }
        if use_fpscr_cache && fpscr_bad_reg.is_none() {
            used_cs_mask |= 1u32 << 8;
        }
        if (used_cs_mask & (1u32 << 17)) == 0 {
            for &cand in &[5u8, 7, 6, 8] {
                if (used_cs_mask & (1u32 << cand)) == 0 {
                    if wcache_fp_reg.is_none() {
                        wcache_fp_reg = Some(cand);
                    } else if wcache_ptr_reg.is_none() {
                        wcache_ptr_reg = Some(cand);
                        break;
                    }
                }
            }
        }
    }

    FunctionPlan {
        needs_guest,
        needs_mem_reads,
        needs_mem_writes,
        rtab_reg,
        use_fpscr_cache,
        fpscr_bad_reg,
        loop_pcs,
        reg_map,
        vfp_map,
        inlined_bl_targets,
        fn_written_gprs,
        fn_written_vfp,
        wcache_fp_reg,
        wcache_ptr_reg,
        stream_read_bases,
    }
}

/// A VSTM / VPUSH of single or double registers (IA, IA! or DB!), not a VSTR or a
/// two-register VMOV.
fn is_vfp_block_store(raw: u32) -> bool {
    let pu = (raw >> 23) & 3;
    (raw >> 28) != 0xF
        && (raw & 0x0E10_0E00) == 0x0C00_0A00
        && (pu == 1 || (pu == 2 && (raw >> 21) & 1 == 1))
}
