//! Whole-program interprocedural summaries for AArch64 direct codegen:
//! - Tiny inlineable leaf classification (`InlineLeafInfo`)
//! - Transitive callee GPR / VFP / FPSCR-mode / may_throw summaries (`CalleeSummary`)
//!
//! Exact port of `compute_asm_program_info` in `whole_aot_aarch64_asm.py`.

use std::collections::{HashMap, HashSet};

use starboard_a64_elf::fxhash::{fx_map, fx_map_cap, fx_set, fx_set_cap, FxHashMap, FxHashSet};

use crate::abi::{branch_target, is_prefetch, ExternalAccess};
use crate::ir::{EdgeKind, IrBlock, IrFunction};
use crate::liveness::instruction_effects_raw;

#[derive(Debug, Clone)]
pub struct InlineLeafInfo {
    pub entry: u32,
    pub blocks: Vec<IrBlock>,
    pub body_insns: usize,
    pub mem_ops: usize,
    pub reads_mem: bool,
    pub writes_mem: bool,
    pub uses_vfp: bool,
    pub guarded_vfp_count: u32,
    pub reads_flags: bool,
    pub writes_flags: bool,
    pub gpr_writes: u16,
    pub vfp_writes: u32,
    pub vfp_aliased: u32,
    pub gpr_counts: [u32; 15],
    pub vfp_counts: [u32; 32],
    pub write_rns: Vec<u8>,
}

#[derive(Debug, Clone, Copy)]
pub struct CalleeSummary {
    pub gpr_reads: u16,
    pub gpr_writes: u16,
    pub vfp_reads: u32,
    pub vfp_writes: u32,
    pub may_throw: bool,
    pub writes_fpscr_mode: bool,
    /// BJ3 + CB1: Callee-saved GPRs (`r4..r11, sp`, subset of `0x2FF0`) guaranteed identical on
    /// normal return (`x0 == return_pc`) via verified stack `PUSH`/`POP` frame or untouched+transitive
    /// preservation — even when `may_throw == true`.
    pub preserved_gprs: u16,
    /// BJ3: Callee-saved VFP lanes (`s16..s31`, subset of `0xFFFF_0000`) guaranteed identical
    /// on normal return via verified `VPUSH`/`VPOP` or untouched+transitive preservation.
    pub preserved_vfp: u32,
}

pub struct AsmProgramInfo {
    pub inline_leaves: FxHashMap<u32, InlineLeafInfo>,
    pub callee_summaries: FxHashMap<u32, CalleeSummary>,
    pub asm_entries: FxHashSet<u32>,
    /// AZ2: Fast-ABI entries that have >= 1 extra dispatch (resume) entry != `func.entry`
    /// and therefore inspect `w0` (`is_resume`) in their prologue.
    pub has_resume_entries: FxHashSet<u32>,
    /// AZ3 + CB2 + CF1: Compiled entries provably guaranteed to produce `Sm3dlWholeAotFlowKind::Returned`
    /// (kind == 0) ONLY with `pc == entry_lr` (either never modifying `lr` or verified stack-saved
    /// `PUSH/STR lr` -> `POP/LDR pc` with `epi_abn_lbl` guarding abnormal call exits). Direct `BL`
    /// callers check `cbnz w0`.
    pub returns_entry_lr: FxHashSet<u32>,
    /// CF1: True iff every compiled fast-ABI main entry in `asm_entries` is in `returns_entry_lr`.
    pub all_compiled_returns_entry_lr: bool,
    /// BY2: True if any `can_be_indirect_target` compiled function (or any external entry not
    /// proven VFP-free in `external_access`) may modify VFP `FPSCR` control bits (`VMSR FPSCR`).
    pub any_indirect_writes_fpscr: bool,
    /// CD3: True if any compiled function may read `FPSCR[31:28]` (`VMRS`) from function entry
    /// or after a call return (`Resume`) before unconditionally killing it (`VCMP`/`VCMPE`/`VMSR`),
    /// or if any external entry may touch VFP. When false, `FPSCR[31:28]` is never live across
    /// function/call boundaries and dead `FPSCR` writes in fused `VCMP+VMRS` can be elided.
    pub any_return_fpscr_nzcv_live: bool,
    /// CY-1: Greatest fixed-point intersection of callee-saved GPRs (`0x2FF0`) and VFP lanes
    /// (`0xFFFF_0000`) guaranteed preserved on `w0 == 0` (`FlowKind::Returned`) across EVERY
    /// compiled fast-ABI main entry in `asm_entries ∩ returns_entry_lr \ indirect_reject_entries`.
    /// Sound for fast-ABI `BLX` / indirect-call post-call reload elision on callee-saved host
    /// ARM64 registers.
    pub indirect_preserved_gprs: u16,
    pub indirect_preserved_vfp: u32,
    /// CY-1: Small set of compiled `returns_entry_lr` entries that violate full AAPCS
    /// callee-saved preservation (`0x2FF0` / `0xFFFF_0000`) and therefore have their dispatch
    /// table `OwnerEntry` tagged `entry ^ 1` so `sm3dl_afast_indirect`/`sm3dl_afast_tail_indirect`
    /// reject them to `FlowKind::Branch` (unwinding through `sm3dl_afast_run_loop`) while direct
    /// `BL` calls still invoke them at full speed using their exact `CalleeSummary`.
    pub indirect_reject_entries: FxHashSet<u32>,
}

/// Conservative `(vfp_reads_mask, vfp_writes_mask)` over `s0..s31` for a `top == 3` insn.
pub const fn vfp_insn_rw_masks(raw: u32) -> (u32, u32) {
    if (raw & 0x0FE0_0F7F) == 0x0E00_0A10 {
        let lane = (((raw >> 16) & 0xF) * 2) + ((raw >> 7) & 1);
        let bit = 1u32 << lane;
        return if (raw & (1 << 20)) != 0 { (bit, 0) } else { (0, bit) };
    }
    if matches!(raw & 0x0F30_0E00, 0x0D00_0A00 | 0x0D10_0A00) {
        let is_dbl = (raw & (1 << 8)) != 0;
        let bits = if is_dbl {
            if (raw & (1 << 22)) != 0 {
                return (0, 0);
            }
            let lane = ((raw >> 12) & 0xF) * 2;
            3u32 << lane
        } else {
            let lane = (((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1);
            1u32 << lane
        };
        return if (raw & (1 << 20)) != 0 { (0, bits) } else { (bits, 0) };
    }
    if matches!(raw & 0x0FF0_0FD0, 0x0C40_0B10 | 0x0C50_0B10) {
        let dbl_reg = (raw & 0xF) + (((raw >> 5) & 1) * 16);
        if dbl_reg < 16 {
            let bits = 3u32 << (dbl_reg * 2);
            return if (raw & (1 << 20)) != 0 { (bits, 0) } else { (0, bits) };
        }
        return (0xFFFF_FFFF, 0xFFFF_FFFF);
    }
    if (raw & 0x0FBF_0ED0) == 0x0EB0_0A40 {
        if (raw & (1 << 8)) != 0 {
            if (raw & ((1 << 22) | (1 << 5))) == 0 {
                let dl = ((raw >> 12) & 0xF) * 2;
                let sl = (raw & 0xF) * 2;
                return (3u32 << sl, 3u32 << dl);
            }
            return (0xFFFF_FFFF, 0xFFFF_FFFF);
        }
        let dst = (((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1);
        let src = ((raw & 0xF) * 2) + ((raw >> 5) & 1);
        return (1u32 << src, 1u32 << dst);
    }
    if matches!(raw & 0x0FFF_0FFF, 0x0EF1_0A10 | 0x0EE1_0A10) {
        return (0, 0);
    }
    if crate::abi::is_vfp_binary64_supported(raw) {
        let unary = raw & 0x0FBF_0FD0;
        let dl = ((raw >> 12) & 0xF) * 2;
        let rl = (raw & 0xF) * 2;
        if matches!(unary, 0x0EB8_0B40 | 0x0EB8_0BC0 | 0x0EB7_0AC0) {
            let right_s = ((raw & 0xF) * 2) + ((raw >> 5) & 1);
            return (1u32 << right_s, 3u32 << dl);
        }
        if matches!(unary, 0x0EBD_0BC0 | 0x0EBC_0BC0 | 0x0EB7_0BC0) {
            let dst_s = (((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1);
            return (3u32 << rl, 1u32 << dst_s);
        }
        if matches!(unary, 0x0EB4_0B40 | 0x0EB4_0BC0) {
            return ((3u32 << dl) | (3u32 << rl), 0);
        }
        if matches!(unary, 0x0EB0_0BC0 | 0x0EB1_0B40 | 0x0EB1_0BC0) {
            return (3u32 << rl, 3u32 << dl);
        }
        let ll = ((raw >> 16) & 0xF) * 2;
        let ternary = raw & 0x0FB0_0F50;
        if matches!(ternary, 0x0E00_0B00 | 0x0E00_0B40 | 0x0E10_0B00 | 0x0E10_0B40) {
            return ((3u32 << dl) | (3u32 << ll) | (3u32 << rl), 3u32 << dl);
        }
        return ((3u32 << ll) | (3u32 << rl), 3u32 << dl);
    }
    if (raw & 0x0F00_0F10) == 0x0E00_0A00 {
        let dst = (((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1);
        let right = ((raw & 0xF) * 2) + ((raw >> 5) & 1);
        let unary = raw & 0x0FBF_0FD0;
        if unary == 0x0EB4_0A40 || unary == 0x0EB4_0AC0 {
            return if (raw & (1 << 16)) != 0 {
                (1u32 << dst, 0)
            } else {
                ((1u32 << dst) | (1u32 << right), 0)
            };
        }
        if matches!(
            unary,
            0x0EB0_0AC0 | 0x0EB1_0A40 | 0x0EB8_0AC0 | 0x0EB8_0A40 | 0x0EBC_0AC0 | 0x0EBD_0AC0 | 0x0EB1_0AC0
        ) {
            return (1u32 << right, 1u32 << dst);
        }
        let ternary = raw & 0x0FB0_0F50;
        if matches!(ternary, 0x0E00_0A00 | 0x0E00_0A40 | 0x0E10_0A40 | 0x0E10_0A00) {
            let left = (((raw >> 16) & 0xF) * 2) + ((raw >> 7) & 1);
            return ((1u32 << dst) | (1u32 << left) | (1u32 << right), 1u32 << dst);
        }
        if matches!(ternary, 0x0E20_0A00 | 0x0E20_0A40 | 0x0E30_0A00 | 0x0E30_0A40 | 0x0E80_0A00) {
            let left = (((raw >> 16) & 0xF) * 2) + ((raw >> 7) & 1);
            return ((1u32 << left) | (1u32 << right), 1u32 << dst);
        }
    }
    (0xFFFF_FFFF, 0xFFFF_FFFF)
}

#[inline]
const fn gbit(r: u32) -> u16 {
    if r < 15 { 1u16 << r } else { 0 }
}

/// Exact/conservative `(gpr_reads, gpr_writes, vfp_reads, vfp_writes, may_throw)`
/// over `r0..r14` and `s0..s31` for a single A32 instruction word.
pub const fn insn_gpr_vfp_rw(raw: u32) -> (u16, u16, u32, u32, bool) {
    let cond = (raw >> 28) & 0xF;
    if cond == 0xF {
        if raw == 0xF57F_F01F
            || is_prefetch(raw)
            || matches!(raw & 0xFFFF_FFF0, 0xF57F_F040 | 0xF57F_F050 | 0xF57F_F060)
        {
            return (0, 0, 0, 0, false);
        }
        return (0x7FFF, 0x7FFF, 0xFFFF_FFFF, 0xFFFF_FFFF, true);
    }

    let top = (raw >> 26) & 3;
    if top == 0 {
        if (raw & 0x0FFF_FFFF) == 0x0320_F000 {
            return (0, 0, 0, 0, false);
        }
        if matches!(raw & 0x0FF0_0000, 0x0300_0000 | 0x0340_0000) {
            let b = gbit((raw >> 12) & 0xF);
            return (if (raw & 0x0040_0000) != 0 { b } else { 0 }, b, 0, 0, false);
        }
        if (raw & 0x0FFF_FFF0) == 0x012F_FF10 {
            return (gbit(raw & 0xF), 0, 0, 0, false);
        }
        if (raw & 0x0FFF_FFF0) == 0x012F_FF30 {
            return (gbit(raw & 0xF), 1 << 14, 0, 0, true);
        }
        if (raw & 0x0FBF_0FFF) == 0x010F_0000 {
            return (0, gbit((raw >> 12) & 0xF), 0, 0, false);
        }
        if (raw & 0x0FB0_FFF0) == 0x0120_F000 {
            return (gbit(raw & 0xF), 0, 0, 0, false);
        }
        if (raw & 0x0FFF_0FF0) == 0x016F_0F10 {
            return (gbit(raw & 0xF), gbit((raw >> 12) & 0xF), 0, 0, false);
        }
        if (raw & 0x0200_0000) != 0 {
            if (raw & 0x0190_0000) == 0x0100_0000 {
                if (raw & 0x0FB0_F000) == 0x0320_F000 {
                    return (0, 0, 0, 0, false);
                }
                return (0x7FFF, 0x7FFF, 0, 0, false);
            }
            let op = (raw >> 21) & 0xF;
            let rn = (raw >> 16) & 0xF;
            let rd = (raw >> 12) & 0xF;
            let gr = if op == 0xD || op == 0xF { 0 } else { gbit(rn) };
            let gw = if op >= 0x8 && op <= 0xB { 0 } else { gbit(rd) };
            return (gr, gw, 0, 0, false);
        }
        if (raw & 0x90) != 0x90 {
            if (raw & 0x0FF0_0090) == 0x0160_0080 {
                // SMULxy: rd = (rm * rs)
                let rd = (raw >> 16) & 0xF;
                let rs = (raw >> 8) & 0xF;
                let rm = raw & 0xF;
                return (gbit(rm) | gbit(rs), gbit(rd), 0, 0, false);
            }
            if (raw & 0x0FF0_0090) == 0x0100_0080 {
                // SMLAxy: rd = (rm * rs) + ra
                let rd = (raw >> 16) & 0xF;
                let ra = (raw >> 12) & 0xF;
                let rs = (raw >> 8) & 0xF;
                let rm = raw & 0xF;
                return (gbit(rm) | gbit(rs) | gbit(ra), gbit(rd), 0, 0, false);
            }
            if (raw & 0x0FF0_0090) == 0x0140_0080 {
                // SMLALxy: {rdhi, rdlo} += rm * rs
                let rdhi = (raw >> 16) & 0xF;
                let rdlo = (raw >> 12) & 0xF;
                let rs = (raw >> 8) & 0xF;
                let rm = raw & 0xF;
                let pair = gbit(rdhi) | gbit(rdlo);
                return (gbit(rm) | gbit(rs) | pair, pair, 0, 0, false);
            }
            if matches!(raw & 0x0FF0_00F0, 0x0100_0050 | 0x0120_0050 | 0x0140_0050 | 0x0160_0050) {
                // QADD/QSUB/QDADD/QDSUB: rd = sat(rm ± rn)
                let rn = (raw >> 16) & 0xF;
                let rd = (raw >> 12) & 0xF;
                let rm = raw & 0xF;
                return (gbit(rn) | gbit(rm), gbit(rd), 0, 0, false);
            }
            if (raw & 0x0FF0_00B0) == 0x0120_00A0 {
                // SMULWy: rd = (rm * rs_y) >> 16
                let rd = (raw >> 16) & 0xF;
                let rs = (raw >> 8) & 0xF;
                let rm = raw & 0xF;
                return (gbit(rm) | gbit(rs), gbit(rd), 0, 0, false);
            }
            if (raw & 0x0FF0_00B0) == 0x0120_0080 {
                // SMLAWy: rd = ((rm * rs_y) >> 16) + ra
                let rd = (raw >> 16) & 0xF;
                let ra = (raw >> 12) & 0xF;
                let rs = (raw >> 8) & 0xF;
                let rm = raw & 0xF;
                return (gbit(rm) | gbit(rs) | gbit(ra), gbit(rd), 0, 0, false);
            }
            if (raw & 0x0190_0000) == 0x0100_0000 {
                return (0x7FFF, 0x7FFF, 0, 0, false);
            }
            let op = (raw >> 21) & 0xF;
            let rn = (raw >> 16) & 0xF;
            let rd = (raw >> 12) & 0xF;
            let rm = raw & 0xF;
            let mut gr = gbit(rm) | if op == 0xD || op == 0xF { 0 } else { gbit(rn) };
            if (raw & 0x10) != 0 {
                gr |= gbit((raw >> 8) & 0xF);
            }
            let gw = if op >= 0x8 && op <= 0xB { 0 } else { gbit(rd) };
            return (gr, gw, 0, 0, false);
        }
        if (raw & 0x0FC0_00F0) == 0x0000_0090 {
            let rd = (raw >> 16) & 0xF;
            let rn = (raw >> 12) & 0xF;
            let rs = (raw >> 8) & 0xF;
            let rm = raw & 0xF;
            let gr = gbit(rm) | gbit(rs) | if (raw & (1 << 21)) != 0 { gbit(rn) } else { 0 };
            return (gr, gbit(rd), 0, 0, false);
        }
        if (raw & 0x0FF0_00F0) == 0x0060_0090 {
            // MLS: rd = ra - rm * rs
            let rd = (raw >> 16) & 0xF;
            let ra = (raw >> 12) & 0xF;
            let rs = (raw >> 8) & 0xF;
            let rm = raw & 0xF;
            return (gbit(rm) | gbit(rs) | gbit(ra), gbit(rd), 0, 0, false);
        }
        if (raw & 0x0FF0_00F0) == 0x0040_0090 {
            // UMAAL: {rdhi, rdlo} = rm * rs + rdlo + rdhi
            let rdhi = (raw >> 16) & 0xF;
            let rdlo = (raw >> 12) & 0xF;
            let rs = (raw >> 8) & 0xF;
            let rm = raw & 0xF;
            let pair = gbit(rdhi) | gbit(rdlo);
            return (gbit(rm) | gbit(rs) | pair, pair, 0, 0, false);
        }
        if (raw & 0x0F80_00F0) == 0x0080_0090 {
            let rdhi = (raw >> 16) & 0xF;
            let rdlo = (raw >> 12) & 0xF;
            let rs = (raw >> 8) & 0xF;
            let rm = raw & 0xF;
            let mut gr = gbit(rm) | gbit(rs);
            if (raw & (1 << 21)) != 0 {
                gr |= gbit(rdhi) | gbit(rdlo);
            }
            let gw = gbit(rdhi) | gbit(rdlo);
            return (gr, gw, 0, 0, false);
        }
        if (raw & 0x0E00_0090) == 0x0000_0090
            && (raw & 0x60) != 0
            && (raw & 0x0180_00F0) != 0x0180_0090
        {
            let op = (raw >> 5) & 3;
            let load = (raw & (1 << 20)) != 0;
            let rn = (raw >> 16) & 0xF;
            let rt = (raw >> 12) & 0xF;
            let wb = (raw & (1 << 21)) != 0 || (raw & (1 << 24)) == 0;
            let mut gr = gbit(rn);
            if (raw & (1 << 22)) == 0 {
                gr |= gbit(raw & 0xF);
            }
            let mut gw = if wb { gbit(rn) } else { 0 };
            if (op == 2 || op == 3) && !load {
                let pair = gbit(rt) | gbit((rt + 1) & 0xF);
                if op == 2 { gw |= pair; } else { gr |= pair; }
            } else if load {
                gw |= gbit(rt);
            } else {
                gr |= gbit(rt);
            }
            return (gr, gw, 0, 0, false);
        }
        let op8 = (raw >> 20) & 0xFF;
        if op8 >= 0x18 && op8 <= 0x1F && (raw & 0x0000_0FF0) == 0x0000_0F90 {
            let rn = (raw >> 16) & 0xF;
            let rd = (raw >> 12) & 0xF;
            if matches!(op8, 0x19 | 0x1D | 0x1F) {
                return (gbit(rn), gbit(rd), 0, 0, false);
            }
            if matches!(op8, 0x18 | 0x1C | 0x1E) {
                return (gbit(rn) | gbit(raw & 0xF), gbit(rd), 0, 0, false);
            }
            if op8 == 0x1B {
                let rt = rd & 0xE;
                return (gbit(rn), gbit(rt) | gbit(rt + 1), 0, 0, false);
            }
            let rt = raw & 0xE;
            return (gbit(rn) | gbit(rt) | gbit(rt + 1), gbit(rd), 0, 0, false);
        }
        return (0x7FFF, 0x7FFF, 0, 0, false);
    }

    if top == 1 {
        if (raw & 0x0200_0010) == 0x0200_0010 {
            if matches!(raw & 0x0FF0_00D0, 0x0700_0010 | 0x0700_0050) {
                let rd = (raw >> 16) & 0xF;
                let ra = (raw >> 12) & 0xF;
                let rm = (raw >> 8) & 0xF;
                let rn = raw & 0xF;
                let gr = gbit(rn) | gbit(rm) | if ra == 15 { 0 } else { gbit(ra) };
                return (gr, gbit(rd), 0, 0, false);
            }
            if matches!(raw & 0x0FF0_00D0, 0x0740_0010 | 0x0740_0050) {
                let rd_hi = (raw >> 16) & 0xF;
                let rd_lo = (raw >> 12) & 0xF;
                let rs = (raw >> 8) & 0xF;
                let rm = raw & 0xF;
                let gr = gbit(rm) | gbit(rs) | gbit(rd_lo) | gbit(rd_hi);
                let gw = gbit(rd_lo) | gbit(rd_hi);
                return (gr, gw, 0, 0, false);
            }
            if (raw & 0x0F80_0070) == 0x0680_0070 {
                let rn = (raw >> 16) & 0xF;
                let rd = (raw >> 12) & 0xF;
                let rm = raw & 0xF;
                let gr = gbit(rm) | if rn == 15 { 0 } else { gbit(rn) };
                return (gr, gbit(rd), 0, 0, false);
            }
            if (raw & 0x0FA0_0070) == 0x07A0_0050 {
                return (gbit(raw & 0xF), gbit((raw >> 12) & 0xF), 0, 0, false);
            }
            if (raw & 0x0FE0_0070) == 0x07C0_0010 {
                let rd = (raw >> 12) & 0xF;
                let rn = raw & 0xF;
                let gr = gbit(rd) | if rn == 15 { 0 } else { gbit(rn) };
                return (gr, gbit(rd), 0, 0, false);
            }
            if (raw & 0x0FBF_0F30) == 0x06BF_0F30 {
                return (gbit(raw & 0xF), gbit((raw >> 12) & 0xF), 0, 0, false);
            }
            if matches!(raw & 0x0FE0_0030, 0x06A0_0010 | 0x06E0_0010)
                || matches!(raw & 0x0FF0_0FF0, 0x06A0_0F30 | 0x06E0_0F30)
            {
                return (gbit(raw & 0xF), gbit((raw >> 12) & 0xF), 0, 0, false);
            }
            if (raw & 0x0F80_0010) == 0x0600_0010 {
                return (gbit((raw >> 16) & 0xF) | gbit(raw & 0xF), gbit((raw >> 12) & 0xF), 0, 0, false);
            }
            if matches!(raw & 0x0FF0_0070, 0x0680_0010 | 0x0680_0050) {
                return (gbit((raw >> 16) & 0xF) | gbit(raw & 0xF), gbit((raw >> 12) & 0xF), 0, 0, false);
            }
            if (raw & 0x0FF0_0030) == 0x0750_0010 && matches!((raw >> 6) & 3, 0 | 3) {
                // SMMUL / SMMLA / SMMLS
                let rd = (raw >> 16) & 0xF;
                let ra = (raw >> 12) & 0xF;
                let rm = (raw >> 8) & 0xF;
                let rn = raw & 0xF;
                let gr = gbit(rn) | gbit(rm) | if ra == 15 { 0 } else { gbit(ra) };
                return (gr, gbit(rd), 0, 0, false);
            }
            if (raw & 0x0FF0_00F0) == 0x0780_0010 {
                // USAD8 / USADA8
                let rd = (raw >> 16) & 0xF;
                let ra = (raw >> 12) & 0xF;
                let rm = (raw >> 8) & 0xF;
                let rn = raw & 0xF;
                let gr = gbit(rn) | gbit(rm) | if ra == 15 { 0 } else { gbit(ra) };
                return (gr, gbit(rd), 0, 0, false);
            }
            return (0x7FFF, 0x7FFF, 0, 0, false);
        }
        let rn = (raw >> 16) & 0xF;
        let rt = (raw >> 12) & 0xF;
        let wb = (raw & (1 << 21)) != 0 || (raw & (1 << 24)) == 0;
        let mut gr = gbit(rn) | if (raw & (1 << 25)) != 0 { gbit(raw & 0xF) } else { 0 };
        let mut gw = if wb { gbit(rn) } else { 0 };
        if (raw & (1 << 20)) != 0 { gw |= gbit(rt); } else { gr |= gbit(rt); }
        return (gr, gw, 0, 0, false);
    }

    if top == 2 {
        if (raw & 0x0200_0000) == 0 {
            let rn = (raw >> 16) & 0xF;
            let regs = (raw & 0x7FFF) as u16;
            let mut gr = gbit(rn);
            let mut gw = if (raw & (1 << 21)) != 0 { gbit(rn) } else { 0 };
            if (raw & (1 << 20)) != 0 { gw |= regs; } else { gr |= regs; }
            return (gr, gw, 0, 0, false);
        }
        return (0, if (raw & (1 << 24)) != 0 { 1 << 14 } else { 0 }, 0, 0, false);
    }

    // top == 3
    if (raw & 0x0F00_0000) == 0x0F00_0000 {
        return (0x7FFF, 0x7FFF, 0xFFFF_FFFF, 0xFFFF_FFFF, true);
    }
    if (raw & 0x0FFF_0FFF) == 0x0E1D_0F70 {
        return (0, gbit((raw >> 12) & 0xF), 0, 0, false);
    }
    if matches!(raw & 0x0FFF_0FFF, 0x0E07_0F9A | 0x0E07_0FBA) {
        return (gbit((raw >> 12) & 0xF), 0, 0, 0, false);
    }
    if (raw & 0x0FFF_0FFF) == 0x0EF1_0A10 {
        let rt = (raw >> 12) & 0xF;
        return (0, if rt == 15 { 0 } else { gbit(rt) }, 0, 0, false);
    }
    if (raw & 0x0FFF_0FFF) == 0x0EE1_0A10 {
        return (gbit((raw >> 12) & 0xF), 0, 0, 0, false);
    }
    if matches!(raw & 0x0FF0_0FD0, 0x0C40_0B10 | 0x0C50_0B10) {
        let rt = (raw >> 12) & 0xF;
        let rt2 = (raw >> 16) & 0xF;
        let m = (raw & 0xF) + (((raw >> 5) & 1) * 16);
        let vbits = if m < 16 { 3u32 << (m * 2) } else { 0 };
        let gpair = gbit(rt) | gbit(rt2);
        return if (raw & (1 << 20)) != 0 { (0, gpair, vbits, 0, false) } else { (gpair, 0, 0, vbits, false) };
    }
    if matches!(raw & 0x0F30_0E00, 0x0D00_0A00 | 0x0D10_0A00) {
        let (vr, vw) = vfp_insn_rw_masks(raw);
        return (gbit((raw >> 16) & 0xF), 0, vr, vw, false);
    }
    let is_vp = matches!(raw & 0x0FBF_0E00, 0x0D2D_0A00 | 0x0CBD_0A00);
    if is_vp || (raw & 0x0E00_0E00) == 0x0C00_0A00 {
        let rn = if is_vp { 13 } else { (raw >> 16) & 0xF };
        let wb = is_vp || (raw & (1 << 21)) != 0;
        let load = (raw & (1 << 20)) != 0;
        let words = raw & 0xFF;
        let is_dbl = (raw & (1 << 8)) != 0;
        let hb = (raw & (1 << 22)) != 0;
        let first = ((raw >> 12) & 0xF) * 2 + if is_dbl { 0 } else if hb { 1 } else { 0 };
        let vbits = if is_dbl && hb {
            0
        } else if words > 0 && first + words <= 32 {
            if words == 32 { 0xFFFF_FFFF } else { ((1u32 << words) - 1) << first }
        } else {
            0xFFFF_FFFF
        };
        let gr = gbit(rn);
        let gw = if wb { gr } else { 0 };
        return (gr, gw, if load { 0 } else { vbits }, if load { vbits } else { 0 }, false);
    }
    if (raw & 0x0FE0_0F7F) == 0x0E00_0A10 {
        let rt = (raw >> 12) & 0xF;
        let (vr, vw) = vfp_insn_rw_masks(raw);
        let gb = gbit(rt);
        return if (raw & (1 << 20)) != 0 { (0, gb, vr, vw, false) } else { (gb, 0, vr, vw, false) };
    }
    if (raw & 0x0F00_0E10) == 0x0E00_0A00 {
        let (vr, vw) = vfp_insn_rw_masks(raw);
        return (0, 0, vr, vw, false);
    }
    (0x7FFF, 0x7FFF, 0xFFFF_FFFF, 0xFFFF_FFFF, false)
}

#[inline]
pub const fn insn_writes_fpscr_mode(raw: u32) -> bool {
    // Only `VMSR FPSCR, Rt` can modify `guest.fpscr[24:8]` (control/rounding/FTZ/stride bits)
    // in our AArch64 emitter; all other `top == 3` instructions either leave control bits
    // untouched or exit immediately via `FlowKind::Unsupported` without returning to any caller.
    (raw >> 28) != 0xF && (raw & 0x0FFF_0FFF) == 0x0EE1_0A10
}

fn classify_inline_leaf(func: &IrFunction, external_entries: &FxHashSet<u32>) -> Option<InlineLeafInfo> {
    let n_blocks = func.blocks.len();
    if n_blocks == 0 || n_blocks > 4 || external_entries.contains(&func.entry) || !func.direct_calls.is_empty() {
        return None;
    }
    let mut leaf_blocks = func.blocks.clone();
    leaf_blocks.sort_by_key(|b| b.pc);
    if leaf_blocks[0].pc != func.entry {
        return None;
    }
    let block_pcs: FxHashSet<u32> = leaf_blocks.iter().map(|b| b.pc).collect();

    let mut reads_mem = false;
    let mut writes_mem = false;
    let mut uses_vfp = false;
    let mut guarded_vfp_count = 0u32;
    let mut reads_flags = false;
    let mut writes_flags = false;
    let mut gpr_writes = 0u16;
    let mut vfp_writes = 0u32;
    let mut vfp_aliased = 0u32;
    let mut body_insns = 0usize;
    let mut mem_ops = 0usize;
    let mut gpr_counts = [0u32; 16];
    let mut vfp_counts = [0u32; 32];
    let mut write_rns: Vec<u8> = Vec::new();

    for blk in &leaf_blocks {
        if blk.insns.is_empty() || blk.successors.is_empty() {
            return None;
        }
        let bpc = blk.pc;
        let term = *blk.insns.last().unwrap();
        let term_raw = term.raw;
        let term_cond = (term_raw >> 28) & 0xF;
        if term_cond == 0xF {
            return None;
        }
        let non_term_len: usize;
        if term_raw == 0xE12F_FF1E || term_raw == 0xE1A0_F00E {
            if blk.successors.len() != 1 || blk.successors[0].kind != EdgeKind::Return {
                return None;
            }
            non_term_len = blk.insns.len() - 1;
        } else if matches!(term_raw & 0x0FFF_FFFF, 0x012F_FF1E | 0x01A0_F00E) {
            reads_flags = true;
            let ft_pc = term.pc.wrapping_add(4);
            if !block_pcs.contains(&ft_pc) || ft_pc <= bpc {
                return None;
            }
            let (mut has_ret, mut has_ft) = (false, false);
            for e in &blk.successors {
                match e.kind {
                    EdgeKind::Return => has_ret = true,
                    EdgeKind::Fallthrough if e.target == Some(ft_pc) => has_ft = true,
                    _ => return None,
                }
            }
            if !has_ret || !has_ft {
                return None;
            }
            non_term_len = blk.insns.len() - 1;
            body_insns += 1;
        } else if (term_raw & 0x0F00_0000) == 0x0A00_0000 {
            let btarg = branch_target(term.pc, term_raw);
            if !block_pcs.contains(&btarg) || btarg <= bpc {
                return None;
            }
            if term_cond < 0xE {
                reads_flags = true;
                let ft_pc = term.pc.wrapping_add(4);
                if !block_pcs.contains(&ft_pc) || ft_pc <= bpc {
                    return None;
                }
            }
            for e in &blk.successors {
                if !matches!(e.kind, EdgeKind::Branch | EdgeKind::Fallthrough) {
                    return None;
                }
                let t = e.target?;
                if !block_pcs.contains(&t) || t <= bpc {
                    return None;
                }
            }
            non_term_len = blk.insns.len() - 1;
            body_insns += 1;
        } else if blk.successors.len() == 1 && blk.successors[0].kind == EdgeKind::Fallthrough {
            let ft_pc = blk.successors[0].target?;
            if !block_pcs.contains(&ft_pc) || ft_pc <= bpc {
                return None;
            }
            non_term_len = blk.insns.len();
        } else {
            return None;
        }

        body_insns += non_term_len;
        if body_insns > 12 {
            return None;
        }

        // Mem kind tags: 0=srd, 1=swr, 2=xrd, 3=xwr, 4=post_ldr, 5=post_str, 6=ldr, 7=str, 8=vldr, 9=vstr
        let mut mem_entries: Vec<(u8, u8)> = Vec::new();
        for insn in &blk.insns[..non_term_len] {
            let raw = insn.raw;
            let cond = (raw >> 28) & 0xF;
            if cond == 0xF {
                return None;
            }
            if cond < 0xE {
                reads_flags = true;
            }
            let eff = instruction_effects_raw(raw);
            if eff.barrier {
                return None;
            }
            if eff.flag_reads != 0 {
                reads_flags = true;
            }
            if eff.flag_writes != 0 {
                writes_flags = true;
            }
            let (_, igw, _, ivw, imt) = insn_gpr_vfp_rw(raw);
            if imt || (igw & (1 << 14)) != 0 {
                return None;
            }
            gpr_writes |= igw;
            vfp_writes |= ivw;

            let top = (raw >> 26) & 3;
            match top {
                0 => {
                    if (raw & 0x0FFF_FFFF) == 0x0320_F000 {
                        continue;
                    }
                    if (raw & 0x0200_0000) != 0 {
                        if (raw & 0x0FB0_0000) == 0x0300_0000 {
                            let rd = ((raw >> 12) & 0xF) as usize;
                            if rd == 15 { return None; }
                            gpr_counts[rd] += 1;
                            continue;
                        }
                        if (raw & 0x0190_0000) == 0x0100_0000 { return None; }
                        let op = (raw >> 21) & 0xF;
                        let rd = ((raw >> 12) & 0xF) as usize;
                        let rn = ((raw >> 16) & 0xF) as usize;
                        let is_cmp = op >= 0x8 && op <= 0xB;
                        if !is_cmp && rd == 15 { return None; }
                        if (raw & (1 << 20)) != 0 { writes_flags = true; }
                        if op >= 0x5 && op <= 0x7 { reads_flags = true; }
                        if op != 0xD && op != 0xF { gpr_counts[rn] += 1; }
                        if !is_cmp { gpr_counts[rd] += 1; }
                        continue;
                    }
                    if (raw & 0x0FFF_0FF0) == 0x016F_0F10 {
                        let rd = ((raw >> 12) & 0xF) as usize;
                        let rm = (raw & 0xF) as usize;
                        if rd == 15 || rm == 15 { return None; }
                        gpr_counts[rd] += 1;
                        gpr_counts[rm] += 1;
                        continue;
                    }
                    if (raw & 0x90) != 0x90 {
                        if (raw & 0x0190_0000) == 0x0100_0000 { return None; }
                        let op = (raw >> 21) & 0xF;
                        let rd = ((raw >> 12) & 0xF) as usize;
                        let rn = ((raw >> 16) & 0xF) as usize;
                        let rm = (raw & 0xF) as usize;
                        let is_cmp = op >= 0x8 && op <= 0xB;
                        if (!is_cmp && rd == 15) || rm == 15 { return None; }
                        if (raw & (1 << 4)) != 0 {
                            let rs = ((raw >> 8) & 0xF) as usize;
                            if rs == 15 { return None; }
                            gpr_counts[rs] += 1;
                        } else if ((raw >> 5) & 3) == 3 && ((raw >> 7) & 0x1F) == 0 {
                            reads_flags = true;
                        }
                        if (raw & (1 << 20)) != 0 { writes_flags = true; }
                        if op >= 0x5 && op <= 0x7 { reads_flags = true; }
                        if op != 0xD && op != 0xF { gpr_counts[rn] += 1; }
                        if !is_cmp { gpr_counts[rd] += 1; }
                        gpr_counts[rm] += 1;
                        continue;
                    }
                    if (raw & 0x0FC0_00F0) == 0x0000_0090 {
                        let rd = ((raw >> 16) & 0xF) as usize;
                        if rd == 15 { return None; }
                        if (raw & (1 << 20)) != 0 { writes_flags = true; }
                        gpr_counts[rd] += 1;
                        gpr_counts[((raw >> 8) & 0xF) as usize] += 1;
                        gpr_counts[(raw & 0xF) as usize] += 1;
                        if (raw & (1 << 21)) != 0 {
                            gpr_counts[((raw >> 12) & 0xF) as usize] += 1;
                        }
                        continue;
                    }
                    if (raw & 0x0E00_0090) == 0x0000_0090
                        && (raw & 0x60) != 0
                        && !matches!(raw & 0x0FF0_0090, 0x0100_0080 | 0x0140_0080 | 0x0160_0080)
                    {
                        let op = (raw >> 5) & 3;
                        let enc_load = (raw & (1 << 20)) != 0;
                        let dbl = (op == 2 || op == 3) && !enc_load;
                        let is_load = enc_load || (dbl && op == 2);
                        let rd = ((raw >> 12) & 0xF) as usize;
                        let rn = ((raw >> 16) & 0xF) as usize;
                        let wb = (raw & (1 << 21)) != 0 || (raw & (1 << 24)) == 0;
                        if rd == 15 || (rn == 15 && (!is_load || wb)) { return None; }
                        if dbl && (rd >= 14 || (rd & 1) != 0) { return None; }
                        if (raw & (1 << 22)) == 0 && (raw & 0xF) == 15 { return None; }
                        if is_load {
                            reads_mem = true;
                            mem_entries.push((2, rn as u8));
                        } else {
                            writes_mem = true;
                            write_rns.push(rn as u8);
                            mem_entries.push((3, rn as u8));
                        }
                        gpr_counts[rn] += if wb { 2 } else { 1 };
                        gpr_counts[rd] += 1;
                        if dbl { gpr_counts[rd + 1] += 1; }
                        if (raw & (1 << 22)) == 0 {
                            gpr_counts[(raw & 0xF) as usize] += 1;
                        }
                        continue;
                    }
                    return None;
                }
                1 => {
                    if (raw & 0x0200_0010) == 0x0200_0010 {
                        let rd = ((raw >> 12) & 0xF) as usize;
                        if rd == 15 { return None; }
                        if (raw & 0x0F80_0070) == 0x0680_0070 {
                            let rn = ((raw >> 16) & 0xF) as usize;
                            if rn != 15 { gpr_counts[rn] += 1; }
                            gpr_counts[rd] += 1;
                            gpr_counts[(raw & 0xF) as usize] += 1;
                            continue;
                        }
                        if matches!(raw & 0x0FF0_0070, 0x0680_0010 | 0x0680_0050) {
                            let rn = ((raw >> 16) & 0xF) as usize;
                            let rm = (raw & 0xF) as usize;
                            if rn == 15 || rm == 15 { return None; }
                            gpr_counts[rn] += 1;
                            gpr_counts[rd] += 1;
                            gpr_counts[rm] += 1;
                            continue;
                        }
                        if (raw & 0x0FA0_0070) == 0x07A0_0050 {
                            gpr_counts[rd] += 1;
                            gpr_counts[(raw & 0xF) as usize] += 1;
                            continue;
                        }
                        if (raw & 0x0FE0_0070) == 0x07C0_0010 {
                            let rn = (raw & 0xF) as usize;
                            gpr_counts[rd] += 1;
                            if rn != 15 { gpr_counts[rn] += 1; }
                            continue;
                        }
                        if (raw & 0x0FBF_0F30) == 0x06BF_0F30 {
                            gpr_counts[rd] += 1;
                            gpr_counts[(raw & 0xF) as usize] += 1;
                            continue;
                        }
                        return None;
                    }
                    if (raw & 0x0120_0000) == 0x0020_0000 { return None; }
                    let rd = ((raw >> 12) & 0xF) as usize;
                    let rn = ((raw >> 16) & 0xF) as usize;
                    let wb = (raw & (1 << 21)) != 0 || (raw & (1 << 24)) == 0;
                    let is_ld = (raw & (1 << 20)) != 0;
                    if rd == 15 || (rn == 15 && (!is_ld || wb)) { return None; }
                    if is_ld {
                        reads_mem = true;
                        let mk = if cond == 0xE && (raw & 0xFFF0_0FFF) == 0xE490_0004 && rd != rn {
                            4
                        } else if cond == 0xE && (raw & 0xFF70_0000) == 0xE510_0000 && rn != 15 {
                            6
                        } else {
                            0
                        };
                        mem_entries.push((mk, rn as u8));
                    } else {
                        writes_mem = true;
                        write_rns.push(rn as u8);
                        let mk = if cond == 0xE && (raw & 0xFFF0_0FFF) == 0xE480_0004 && rd != rn {
                            5
                        } else if cond == 0xE && (raw & 0xFF70_0000) == 0xE500_0000 && rn != 15 {
                            7
                        } else {
                            1
                        };
                        mem_entries.push((mk, rn as u8));
                    }
                    gpr_counts[rn] += if wb { 2 } else { 1 };
                    gpr_counts[rd] += 1;
                    if (raw & 0x0200_0000) != 0 {
                        gpr_counts[(raw & 0xF) as usize] += 1;
                    }
                }
                3 => {
                    if matches!(raw & 0x0F30_0E00, 0x0D00_0A00 | 0x0D10_0A00) {
                        let is_dbl = (raw & (1 << 8)) != 0;
                        let rn = ((raw >> 16) & 0xF) as usize;
                        let is_ld = (raw & (1 << 20)) != 0;
                        if (rn == 15 && !is_ld) || (is_dbl && (raw & (1 << 22)) != 0) {
                            return None;
                        }
                        uses_vfp = true;
                        if is_dbl {
                            let dl = ((raw >> 12) & 0xF) * 2;
                            vfp_aliased |= 3u32 << dl;
                        } else {
                            let lane = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as usize;
                            vfp_counts[lane] += 1;
                        }
                        gpr_counts[rn] += 1;
                        if is_ld {
                            reads_mem = true;
                            mem_entries.push((if !is_dbl && cond == 0xE && rn != 15 { 8 } else { 0 }, rn as u8));
                        } else {
                            writes_mem = true;
                            write_rns.push(rn as u8);
                            mem_entries.push((if !is_dbl && cond == 0xE { 9 } else { 1 }, rn as u8));
                        }
                        continue;
                    }
                    if matches!(raw & 0x0FF0_0FD0, 0x0C40_0B10 | 0x0C50_0B10) {
                        let rt = ((raw >> 12) & 0xF) as usize;
                        let rt2 = ((raw >> 16) & 0xF) as usize;
                        let dm = (raw & 0xF) + (((raw >> 5) & 1) * 16);
                        if rt == 15 || rt2 == 15 || dm >= 16 { return None; }
                        uses_vfp = true;
                        vfp_aliased |= 3u32 << (dm * 2);
                        gpr_counts[rt] += 1;
                        gpr_counts[rt2] += 1;
                        continue;
                    }
                    if (raw & 0x0FE0_0F7F) == 0x0E00_0A10 {
                        let rt = ((raw >> 12) & 0xF) as usize;
                        if rt == 15 { return None; }
                        uses_vfp = true;
                        let lane = ((((raw >> 16) & 0xF) * 2) + ((raw >> 7) & 1)) as usize;
                        vfp_counts[lane] += 1;
                        gpr_counts[rt] += 1;
                        continue;
                    }
                    if (raw & 0x0FBF_0ED0) == 0x0EB0_0A40 {
                        if (raw & (1 << 8)) != 0 {
                            if (raw & ((1 << 22) | (1 << 5))) != 0 { return None; }
                            uses_vfp = true;
                            let dl = ((raw >> 12) & 0xF) * 2;
                            let sl = (raw & 0xF) * 2;
                            vfp_aliased |= (3u32 << dl) | (3u32 << sl);
                        } else {
                            uses_vfp = true;
                            let dst = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as usize;
                            let src = (((raw & 0xF) * 2) + ((raw >> 5) & 1)) as usize;
                            vfp_counts[dst] += 1;
                            vfp_counts[src] += 1;
                        }
                        continue;
                    }
                    // CA5: Single-precision non-SP VLDMIA/VSTMIA (e.g. Vec3f::sub/add/scale 0x0027CB64).
                    if matches!(raw & 0x0F90_0F00, 0x0C80_0A00 | 0x0C90_0A00) {
                        let rn = ((raw >> 16) & 0xF) as usize;
                        let wb = (raw & (1 << 21)) != 0;
                        let is_ld = (raw & (1 << 20)) != 0;
                        let words = (raw & 0xFF) as usize;
                        let first = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as usize;
                        if rn == 15 || (rn == 13 && wb) || words == 0 || words > 8 || first + words > 32 {
                            return None;
                        }
                        uses_vfp = true;
                        gpr_counts[rn] += if wb { 2 } else { 1 };
                        for lane in first..first + words {
                            vfp_counts[lane] += 1;
                        }
                        if is_ld {
                            reads_mem = true;
                            mem_entries.push((0, rn as u8));
                        } else {
                            writes_mem = true;
                            write_rns.push(rn as u8);
                            mem_entries.push((1, rn as u8));
                        }
                        continue;
                    }
                    // CA5: Single-precision VFP arithmetic (VABS/VNEG/VSQRT/VCVT/VMLA/VMLS/VMUL/VADD/VSUB/VDIV),
                    // excluding VCMP/VMRS/VMSR which touch FPSCR flags or control bits.
                    if (raw & 0x0F00_0F10) == 0x0E00_0A00 {
                        let dst = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as usize;
                        let right = (((raw & 0xF) * 2) + ((raw >> 5) & 1)) as usize;
                        let unary = raw & 0x0FBF_0FD0;
                        if matches!(
                            unary,
                            0x0EB0_0AC0 // VABS
                                | 0x0EB1_0A40 // VNEG
                                | 0x0EB1_0AC0 // VSQRT
                                | 0x0EB8_0AC0 // VCVT.F32.S32
                                | 0x0EB8_0A40 // VCVT.F32.U32
                                | 0x0EBC_0AC0 // VCVT.U32.F32
                                | 0x0EBD_0AC0 // VCVT.S32.F32
                        ) {
                            uses_vfp = true;
                            if !matches!(unary, 0x0EB0_0AC0 | 0x0EB1_0A40) {
                                guarded_vfp_count += 1;
                            }
                            vfp_counts[dst] += 1;
                            vfp_counts[right] += 1;
                            continue;
                        }
                        let ternary = raw & 0x0FB0_0F50;
                        if matches!(
                            ternary,
                            0x0E00_0A00 // VMLA
                                | 0x0E00_0A40 // VMLS
                                | 0x0E10_0A40 // VNMLA
                                | 0x0E10_0A00 // VNMLS
                                | 0x0E20_0A00 // VMUL
                                | 0x0E20_0A40 // VNMUL
                                | 0x0E30_0A00 // VADD
                                | 0x0E30_0A40 // VSUB
                                | 0x0E80_0A00 // VDIV
                        ) {
                            let left = ((((raw >> 16) & 0xF) * 2) + ((raw >> 7) & 1)) as usize;
                            uses_vfp = true;
                            guarded_vfp_count += 1;
                            vfp_counts[dst] += 1;
                            vfp_counts[left] += 1;
                            vfp_counts[right] += 1;
                            continue;
                        }
                    }
                    return None;
                }
                _ => return None,
            }
        }

        let mut prev_coal: Option<(u8, u8)> = None;
        for (kind, rn) in mem_entries {
            let is_coal = kind >= 4;
            if is_coal && prev_coal == Some((kind, rn)) {
                continue;
            }
            mem_ops += 1;
            prev_coal = if is_coal { Some((kind, rn)) } else { None };
        }
    }

    // The flags before the leaf reach its return when it writes only some of them,
    // or writes them on some paths only: for the caller's flag liveness that is a read.
    if writes_flags && !reads_flags {
        let liv = crate::liveness::compute_inline_leaf_liveness(&leaf_blocks, crate::liveness::FLAG_NZCV);
        if liv.block_live_in.get(&func.entry).copied().unwrap_or(crate::liveness::FLAG_NZCV) != 0 {
            reads_flags = true;
        }
    }

    let mut gc15 = [0u32; 15];
    gc15.copy_from_slice(&gpr_counts[..15]);
    Some(InlineLeafInfo {
        entry: func.entry,
        blocks: leaf_blocks,
        body_insns,
        mem_ops,
        reads_mem,
        writes_mem,
        uses_vfp,
        guarded_vfp_count,
        reads_flags,
        writes_flags,
        gpr_writes,
        vfp_writes,
        vfp_aliased,
        gpr_counts: gc15,
        vfp_counts,
        write_rns,
    })
}

pub fn compute_asm_program_info(
    functions: &[IrFunction],
    external_entries: &HashSet<u32>,
    asm_entries: HashSet<u32>,
) -> AsmProgramInfo {
    let empty_ext = HashMap::new();
    compute_asm_program_info_with_ext(functions, external_entries, &empty_ext, asm_entries)
}

pub fn compute_asm_program_info_with_ext(
    functions: &[IrFunction],
    external_entries: &HashSet<u32>,
    external_access: &HashMap<u32, ExternalAccess>,
    asm_entries: HashSet<u32>,
) -> AsmProgramInfo {
    compute_asm_program_info_ex(functions, external_entries, external_access, asm_entries, true)
}

pub fn compute_asm_program_info_ex(
    functions: &[IrFunction],
    external_entries: &HashSet<u32>,
    external_access: &HashMap<u32, ExternalAccess>,
    asm_entries: HashSet<u32>,
    fast_indirect: bool,
) -> AsmProgramInfo {
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(12);
    compute_asm_program_info_ex_jobs(
        functions,
        external_entries,
        external_access,
        asm_entries,
        fast_indirect,
        workers,
    )
}

pub fn compute_asm_program_info_ex_jobs(
    functions: &[IrFunction],
    external_entries: &HashSet<u32>,
    external_access: &HashMap<u32, ExternalAccess>,
    asm_entries: HashSet<u32>,
    fast_indirect: bool,
    jobs: usize,
) -> AsmProgramInfo {
    let n = functions.len();
    let mut entry_to_idx: FxHashMap<u32, usize> = fx_map_cap(n);
    for (i, f) in functions.iter().enumerate() {
        entry_to_idx.insert(f.entry, i);
    }
    let ext_entries_fx: FxHashSet<u32> = external_entries.iter().copied().collect();
    let asm_entries: FxHashSet<u32> = asm_entries.into_iter().collect();

    let mut inline_leaves: FxHashMap<u32, InlineLeafInfo> = fx_map();
    let mut has_resume_entries: FxHashSet<u32> = fx_set();
    let mut gpr_r = vec![0u16; n];
    let mut gpr_w = vec![0u16; n];
    let mut vfp_r = vec![0u32; n];
    let mut vfp_w = vec![0u32; n];
    let mut may_throw = vec![false; n];
    let mut writes_fpscr = vec![false; n];
    let mut has_ind_transfer = vec![false; n];
    let mut callers: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut ret_lr_ok = vec![true; n];
    let mut ret_lr_tail_callers: Vec<Vec<usize>> = vec![Vec::new(); n];
    // BJ3: Per-function preservation state for unified greatest fixed-point.
    let mut local_gpr_w = vec![0u16; n];
    let mut local_vfp_w = vec![0u32; n];
    let mut local_ext_clobber_g = vec![0u16; n];
    let mut local_ext_clobber_v = vec![0u32; n];
    let mut local_no_unknown = vec![false; n];
    let mut local_unt_ok = vec![false; n];
    let mut all_callees: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut stack_ret_lr = vec![false; n];
    let mut stack_lr_tail_deps: Vec<Vec<usize>> = vec![Vec::new(); n];

    struct PerFnInfo {
        inline_leaf: Option<InlineLeafInfo>,
        has_resume: bool,
        stack_ret_lr: bool,
        stack_lr_tail_deps: Vec<usize>,
        local_gpr_w: u16,
        local_vfp_w: u32,
        local_ext_clobber_g: u16,
        local_ext_clobber_v: u32,
        local_no_unknown: bool,
        local_unt_ok: bool,
        gpr_r: u16,
        gpr_w: u16,
        vfp_r: u32,
        vfp_w: u32,
        may_throw: bool,
        writes_fpscr: bool,
        has_ind_transfer: bool,
        lr_ok: bool,
        push_pop_lr_ok: bool,
        cset: Vec<usize>,
        lr_tails: Vec<usize>,
    }

    let analyze_one = |func: &IrFunction| -> PerFnInfo {
        let inline_leaf = classify_inline_leaf(func, &ext_entries_fx);
        let has_resume = func.effective_dispatch_entries().iter().any(|&e| e != func.entry);
        let lr_info = verify_returns_entry_lr(func, &ext_entries_fx, &entry_to_idx);

        let mut gr = 0u16;
        let mut gw = 0u16;
        let mut vr = 0u32;
        let mut vw = 0u32;
        let mut mt = ext_entries_fx.contains(&func.entry);
        let mut unt_bad = mt;
        let mut wf = ext_entries_fx.contains(&func.entry)
            && external_access.get(&func.entry).map_or(true, |ext| ext.touches_vfp);
        let mut ind_xfer = false;
        let mut lr_ok = !mt && !func.blocks.is_empty();
        let mut ext_cg = 0u16;
        let mut ext_cv = 0u32;
        let mut lgw = 0u16;
        let mut lvw = 0u32;
        let mut block_pcs: FxHashSet<u32> = fx_set_cap(func.blocks.len());
        for b in &func.blocks {
            block_pcs.insert(b.pc);
        }
        let mut cset: Vec<usize> = Vec::new();
        let mut lr_tails: Vec<usize> = Vec::new();

        let entry_push_count: Option<u32> = if !mt && !func.blocks.is_empty() {
            let entry_reentered = func.blocks.iter().any(|b| {
                b.successors.iter().any(|e| e.target == Some(func.entry))
            });
            if entry_reentered {
                None
            } else {
                func.blocks
                    .iter()
                    .find(|b| b.pc == func.entry)
                    .and_then(|b| b.insns.first())
                    .and_then(|i| {
                        // Unconditional STMDB sp!, {..., lr} with pc=0, sp=0, lr=1
                        if (i.raw & 0xFFFF_E000) == 0xE92D_4000 {
                            let cnt = (i.raw & 0xFFFF).count_ones();
                            if cnt >= 1 { Some(cnt) } else { None }
                        } else {
                            None
                        }
                    })
            }
        } else {
            None
        };
        let mut push_pop_lr_ok = entry_push_count.is_some();

        for blk in &func.blocks {
            if blk.successors.is_empty() {
                mt = true;
                unt_bad = true;
                wf = true;
                lr_ok = false;
                push_pop_lr_ok = false;
            }
            let term_raw = blk.insns.last().map(|i| i.raw).unwrap_or(0);
            let mut blk_has_ret = false;
            for e in &blk.successors {
                match e.kind {
                    EdgeKind::Branch | EdgeKind::Fallthrough | EdgeKind::Resume | EdgeKind::SwitchCase => {
                        match e.target {
                            None => {
                                mt = true;
                                unt_bad = true;
                                wf = true;
                                lr_ok = false;
                                push_pop_lr_ok = false;
                            }
                            Some(t) if !block_pcs.contains(&t) => {
                                push_pop_lr_ok = false;
                                if !ext_entries_fx.contains(&t) {
                                    if let Some(&ti) = entry_to_idx.get(&t) {
                                        if !cset.contains(&ti) {
                                            cset.push(ti);
                                        }
                                        if matches!(e.kind, EdgeKind::Branch | EdgeKind::Fallthrough) {
                                            if !lr_tails.contains(&ti) {
                                                lr_tails.push(ti);
                                            }
                                        } else {
                                            lr_ok = false;
                                        }
                                        continue;
                                    }
                                }
                                if matches!(e.kind, EdgeKind::Branch | EdgeKind::Fallthrough) {
                                    // AZ1: Known leaf external tail-call override (e.g. Mtx3x4CopyIfDistinct).
                                    if let Some(ext) = external_access.get(&t) {
                                        gr |= ext.in_gpr_mask | (1 << 14);
                                        gw |= ext.out_gpr_mask;
                                        ext_cg |= ext.out_gpr_mask;
                                        if ext.touches_vfp {
                                            vr = 0xFFFF_FFFF;
                                            vw = 0xFFFF_FFFF;
                                            ext_cv = 0xFFFF_FFFF;
                                            wf = true;
                                        }
                                    } else {
                                        mt = true;
                                        unt_bad = true;
                                        wf = true;
                                    }
                                } else {
                                    mt = true;
                                    unt_bad = true;
                                    wf = true;
                                }
                                lr_ok = false;
                            }
                            _ => {
                                if e.kind == EdgeKind::Resume {
                                    push_pop_lr_ok = false;
                                }
                            }
                        }
                    }
                    EdgeKind::DirectCall => {
                        lr_ok = false;
                        push_pop_lr_ok = false;
                        if let Some(t) = e.target {
                            if !ext_entries_fx.contains(&t) {
                                if let Some(&ti) = entry_to_idx.get(&t) {
                                    if !cset.contains(&ti) {
                                        cset.push(ti);
                                    }
                                    continue;
                                }
                            }
                            if let Some(ext) = external_access.get(&t) {
                                // AZ1: Known leaf external override (e.g. Mtx3x4Multiply / Mtx3x4CopyIfDistinct).
                                gr |= ext.in_gpr_mask | (1 << 14);
                                gw |= ext.out_gpr_mask | (1 << 14);
                                ext_cg |= ext.out_gpr_mask;
                                if ext.touches_vfp {
                                    vr = 0xFFFF_FFFF;
                                    vw = 0xFFFF_FFFF;
                                    ext_cv = 0xFFFF_FFFF;
                                    wf = true;
                                }
                            } else {
                                mt = true;
                                unt_bad = true;
                                wf = true;
                            }
                        } else {
                            mt = true;
                            unt_bad = true;
                            wf = true;
                        }
                    }
                    EdgeKind::Return => {
                        blk_has_ret = true;
                        if !matches!(term_raw & 0x0FFF_FFFF, 0x012F_FF1E | 0x01A0_F00E) {
                            lr_ok = false;
                        }
                        if let Some(pcnt) = entry_push_count {
                            // LDMIA{cond} sp!, {..., pc} with sp=0, pc=1 and exact matching reg count
                            let is_matching_pop = (term_raw >> 28) != 0xF
                                && (term_raw & 0x0FFF_A000) == 0x08BD_8000
                                && (term_raw & 0xFFFF).count_ones() == pcnt;
                            if !is_matching_pop {
                                push_pop_lr_ok = false;
                            }
                        }
                    }
                    EdgeKind::Svc => {
                        // CTR kernel SVCs preserve VFP FPSCR control bits (never taint `wf`)
                        // and always exit via `FlowKind::Svc` (`w0 != 0`), never returning `w0 == 0`.
                        mt = true;
                        push_pop_lr_ok = false;
                    }
                    EdgeKind::IndirectCall | EdgeKind::IndirectBranch => {
                        mt = true;
                        ind_xfer = true;
                        lr_ok = false;
                        push_pop_lr_ok = false;
                    }
                    EdgeKind::Unknown => {
                        // Unsupported instructions exit immediately via `FlowKind::Unsupported`
                        // without modifying `guest.fpscr` or returning normally to callers.
                        mt = true;
                        unt_bad = true;
                        lr_ok = false;
                        push_pop_lr_ok = false;
                    }
                    _ => {
                        mt = true;
                        unt_bad = true;
                        wf = true;
                        lr_ok = false;
                        push_pop_lr_ok = false;
                    }
                }
            }
            for (idx, insn) in blk.insns.iter().enumerate() {
                let raw = insn.raw;
                let (igr, igw, ivr, ivw, imt) = insn_gpr_vfp_rw(raw);
                gr |= igr;
                gw |= igw;
                vr |= ivr;
                vw |= ivw;
                let is_blx = (raw >> 28) != 0xF && (raw & 0x0FFF_FFF0) == 0x012F_FF30;
                let is_svc = (raw >> 28) != 0xF && (raw & 0x0F00_0000) == 0x0F00_0000;
                // CY-1: `SVC` always exits via `FlowKind::Svc` (`w0 != 0`), never returning `w0 == 0`
                // directly to callers, so it does not clobber untouched regs on `w0 == 0` paths.
                if !is_svc {
                    lgw |= igw;
                    lvw |= ivw;
                }
                if imt {
                    mt = true;
                    if !is_blx && !is_svc {
                        unt_bad = true;
                        wf = true;
                    }
                }
                if !wf && insn_writes_fpscr_mode(raw) {
                    // BY2 monotonic soundness: an unconditional `MOV Rt, #imm; VMSR FPSCR, Rt`
                    // writing a fast-mode FPSCR constant (`(imm & 0x01FF_FF00) == 0x0100_0000`,
                    // e.g. CRT `__fp_init` `0x0300_0000`) always produces `fpscr_bad == 0`, so it
                    // can never invalidate a caller's cached `fpscr_bad == 0` fast-path check
                    // (and a stale non-zero cache strictly falls back to the exact soft-VFP helper).
                    let rt = (raw >> 12) & 0xF;
                    let fast_mode_const = idx > 0 && {
                        let prev = blk.insns[idx - 1].raw;
                        (prev & 0xFFFF_F000) == (0xE3A0_0000 | (rt << 12)) && {
                            let imm = (prev & 0xFF).rotate_right(((prev >> 8) & 0xF) * 2);
                            (imm & 0x01FF_FF00) == 0x0100_0000
                        }
                    };
                    if !fast_mode_const {
                        wf = true;
                    }
                }
                if lr_ok {
                    // Reject any instruction that can write r14 (lr), or LDM/LDR writing pc.
                    let cond = (raw >> 28) & 0xF;
                    let writes_lr = (igw & (1 << 14)) != 0;
                    let loads_pc = cond != 0xF
                        && ((raw & 0x0E10_8000) == 0x0810_8000 || (raw & 0x0C10_F000) == 0x0410_F000);
                    if writes_lr || loads_pc {
                        lr_ok = false;
                    }
                }
                if push_pop_lr_ok {
                    let is_entry_push = blk.pc == func.entry && idx == 0;
                    let is_term_pop = blk_has_ret && idx + 1 == blk.insns.len();
                    if !is_entry_push && !is_term_pop {
                        let writes_sp = (igw & (1 << 13)) != 0;
                        let cond = (raw >> 28) & 0xF;
                        let top = (raw >> 26) & 3;
                        let writes_pc = cond == 0xF
                            || ((raw & 0x0E10_8000) == 0x0810_8000)
                            || ((raw & 0x0C10_F000) == 0x0410_F000)
                            || (top == 0 && ((raw >> 12) & 0xF) == 15 && !matches!((raw >> 21) & 0xF, 0x8..=0xB));
                        if imt || writes_sp || writes_pc || insn_may_write_memory(raw) {
                            push_pop_lr_ok = false;
                        }
                    }
                }
            }
        }

        if mt {
            gr = 0x7FFF;
            gw = 0x7FFF;
            vr = 0xFFFF_FFFF;
            vw = 0xFFFF_FFFF;
        }
        PerFnInfo {
            inline_leaf,
            has_resume,
            stack_ret_lr: lr_info.verified,
            stack_lr_tail_deps: lr_info.tail_deps,
            local_gpr_w: lgw,
            local_vfp_w: lvw,
            local_ext_clobber_g: ext_cg,
            local_ext_clobber_v: ext_cv,
            local_no_unknown: !mt && !func.blocks.is_empty(),
            local_unt_ok: !unt_bad && !func.blocks.is_empty() && (fast_indirect || !ind_xfer),
            gpr_r: gr,
            gpr_w: gw,
            vfp_r: vr,
            vfp_w: vw,
            may_throw: mt,
            writes_fpscr: wf,
            has_ind_transfer: ind_xfer,
            lr_ok,
            push_pop_lr_ok,
            cset,
            lr_tails,
        }
    };

    let per_fn_info: Vec<PerFnInfo> = if jobs > 1 && n >= 256 {
        let workers = jobs.min(n);
        let chunk_size = (n + workers - 1) / workers;
        let parts: Vec<Vec<PerFnInfo>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for slice in functions.chunks(chunk_size) {
                let analyze_ref = &analyze_one;
                handles.push(scope.spawn(move || {
                    let mut out = Vec::with_capacity(slice.len());
                    for f in slice {
                        out.push(analyze_ref(f));
                    }
                    out
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("program_info scan worker"))
                .collect()
        });
        let mut flat = Vec::with_capacity(n);
        for p in parts {
            flat.extend(p);
        }
        flat
    } else {
        functions.iter().map(analyze_one).collect()
    };

    for (fi, info) in per_fn_info.into_iter().enumerate() {
        let entry = functions[fi].entry;
        if let Some(leaf) = info.inline_leaf {
            inline_leaves.insert(entry, leaf);
        }
        if info.has_resume {
            has_resume_entries.insert(entry);
        }
        stack_ret_lr[fi] = info.stack_ret_lr;
        stack_lr_tail_deps[fi] = info.stack_lr_tail_deps;
        local_gpr_w[fi] = info.local_gpr_w;
        local_vfp_w[fi] = info.local_vfp_w;
        local_ext_clobber_g[fi] = info.local_ext_clobber_g;
        local_ext_clobber_v[fi] = info.local_ext_clobber_v;
        local_no_unknown[fi] = info.local_no_unknown;
        local_unt_ok[fi] = info.local_unt_ok;
        gpr_r[fi] = info.gpr_r;
        gpr_w[fi] = info.gpr_w;
        vfp_r[fi] = info.vfp_r;
        vfp_w[fi] = info.vfp_w;
        may_throw[fi] = info.may_throw;
        writes_fpscr[fi] = info.writes_fpscr;
        has_ind_transfer[fi] = info.has_ind_transfer;
        // CF1: `epi_abn_lbl` converts any abnormal `Returned(0)` exit from a callee (e.g. BLX,
        // external call, or non-returns_entry_lr BL) into `Branch(1)`, so verified stack-saved LR
        // functions (`stack_ret_lr[fi]`) only depend on their direct tail-call targets (`stack_tail_deps[fi]`).
        let stack_lr_cand = stack_ret_lr[fi];
        ret_lr_ok[fi] = info.lr_ok || info.push_pop_lr_ok || stack_lr_cand;
        for &ti in &info.cset {
            callers[ti].push(fi);
        }
        all_callees[fi] = info.cset;
        if stack_lr_cand && !info.lr_ok && !info.push_pop_lr_ok {
            for &ti in &stack_lr_tail_deps[fi] {
                ret_lr_tail_callers[ti].push(fi);
            }
        } else if info.lr_ok {
            for ti in info.lr_tails {
                ret_lr_tail_callers[ti].push(fi);
            }
        }
    }

    let mut worklist: Vec<usize> = (0..n).collect();
    let mut in_work = vec![true; n];
    while let Some(cur) = worklist.pop() {
        in_work[cur] = false;
        let (c_gr, c_gw, c_vr, c_vw, c_mt, c_wf) =
            (gpr_r[cur], gpr_w[cur], vfp_r[cur], vfp_w[cur], may_throw[cur], writes_fpscr[cur]);
        for &caller in &callers[cur] {
            let new_mt = may_throw[caller] || c_mt;
            let new_wf = writes_fpscr[caller] || c_wf;
            let (new_gr, new_gw, new_vr, new_vw) = if new_mt {
                (0x7FFF, 0x7FFF, 0xFFFF_FFFF, 0xFFFF_FFFF)
            } else {
                (gpr_r[caller] | c_gr, gpr_w[caller] | c_gw, vfp_r[caller] | c_vr, vfp_w[caller] | c_vw)
            };
            if new_mt != may_throw[caller]
                || new_wf != writes_fpscr[caller]
                || new_gr != gpr_r[caller]
                || new_gw != gpr_w[caller]
                || new_vr != vfp_r[caller]
                || new_vw != vfp_w[caller]
            {
                may_throw[caller] = new_mt;
                writes_fpscr[caller] = new_wf;
                gpr_r[caller] = new_gr;
                gpr_w[caller] = new_gw;
                vfp_r[caller] = new_vr;
                vfp_w[caller] = new_vw;
                if !in_work[caller] {
                    in_work[caller] = true;
                    worklist.push(caller);
                }
            }
        }
    }

    // BY2: Decouple `writes_fpscr_mode` from `may_throw`: propagate indirect FPSCR writes
    // ONLY when some `can_be_indirect_target` function or external entry may actually touch FPSCR.
    let any_indirect_writes_fpscr = functions
        .iter()
        .enumerate()
        .any(|(fi, f)| f.can_be_indirect_target && writes_fpscr[fi])
        || external_entries
            .iter()
            .any(|t| external_access.get(t).map_or(true, |ext| ext.touches_vfp));
    if any_indirect_writes_fpscr {
        let mut wf_work: Vec<usize> = Vec::new();
        for fi in 0..n {
            if has_ind_transfer[fi] && !writes_fpscr[fi] {
                writes_fpscr[fi] = true;
                wf_work.push(fi);
            }
        }
        while let Some(cur) = wf_work.pop() {
            for &caller in &callers[cur] {
                if !writes_fpscr[caller] {
                    writes_fpscr[caller] = true;
                    wf_work.push(caller);
                }
            }
        }
    }

    // CG1: With universal fast-ABI `force_branch_returns` enforcement on unverified functions
    // and `sm3dl_afast_tail_indirect` sub-entry rejection, every compiled fast-ABI main entry in
    // `asm_entries` guarantees `w0 == 0 => pc == entry_lr`. Direct tail calls to other compiled
    // entries never violate `returns_entry_lr`; only tail calls to non-asm non-verified entries
    // can taint callers in the static fixed point.
    let mut bad_lr: Vec<usize> = (0..n)
        .filter(|&i| !ret_lr_ok[i] && !asm_entries.contains(&functions[i].entry))
        .collect();
    while let Some(cur) = bad_lr.pop() {
        for &caller in &ret_lr_tail_callers[cur] {
            if ret_lr_ok[caller] {
                ret_lr_ok[caller] = false;
                bad_lr.push(caller);
            }
        }
    }
    let mut returns_entry_lr: FxHashSet<u32> = fx_set_cap(n);
    for (fi, f) in functions.iter().enumerate() {
        if ret_lr_ok[fi] {
            returns_entry_lr.insert(f.entry);
        }
    }
    // CG1: Every compiled fast-ABI main entry in `asm_entries` satisfies `w0 == 0 => pc == entry_lr`
    // (either statically proven in `returns_entry_lr`, or enforced via `force_branch_returns`).
    let all_compiled_returns_entry_lr = !asm_entries.is_empty();

    // BJ3 + CB1 + CY-1: Greatest fixed-point for callee-saved GPR (`r4..r11, sp` = `0x2FF0`) and
    // VFP (`s16..s31`) preservation, including sound indirect-call/tail-call preservation when
    // `fast_indirect` enforces that every `w0 == 0` indirect return came from a compiled main
    // entry in `asm_entries ∩ returns_entry_lr`.
    let ind_pres_enabled = fast_indirect && !asm_entries.is_empty();
    let mut stack_pres_g = vec![0u16; n];
    let mut stack_pres_v = vec![0u32; n];
    let mut stack_cdep_g = vec![0u16; n];
    let mut stack_cdep_v = vec![0u32; n];
    let mut stack_pres_has_ind_tail = vec![false; n];
    let mut stack_has_ind_call_dep = vec![false; n];
    let mut stack_pres_tail_deps: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut stack_call_deps: Vec<Vec<usize>> = vec![Vec::new(); n];
    let sp_infos: Vec<StackPreservedInfo> = if jobs > 1 && n >= 256 {
        let workers = jobs.min(n);
        let chunk_size = (n + workers - 1) / workers;
        let ext_ref = &ext_entries_fx;
        let idx_ref = &entry_to_idx;
        let asm_ref = &asm_entries;
        let ret_ref = &returns_entry_lr;
        let parts: Vec<Vec<StackPreservedInfo>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for slice in functions.chunks(chunk_size) {
                handles.push(scope.spawn(move || {
                    let mut out = Vec::with_capacity(slice.len());
                    for func in slice {
                        out.push(analyze_stack_preserved_regs(
                            func,
                            ext_ref,
                            external_access,
                            idx_ref,
                            asm_ref,
                            ret_ref,
                            ind_pres_enabled,
                        ));
                    }
                    out
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("stack_preserved_regs worker"))
                .collect()
        });
        let mut flat = Vec::with_capacity(n);
        for p in parts {
            flat.extend(p);
        }
        flat
    } else {
        functions
            .iter()
            .map(|func| {
                analyze_stack_preserved_regs(
                    func,
                    &ext_entries_fx,
                    external_access,
                    &entry_to_idx,
                    &asm_entries,
                    &returns_entry_lr,
                    ind_pres_enabled,
                )
            })
            .collect()
    };
    for (fi, sp_info) in sp_infos.into_iter().enumerate() {
        stack_pres_g[fi] = sp_info.gprs;
        stack_pres_v[fi] = sp_info.vfp;
        stack_cdep_g[fi] = sp_info.call_dep_gprs;
        stack_cdep_v[fi] = sp_info.call_dep_vfp;
        stack_pres_has_ind_tail[fi] = sp_info.has_ind_tail;
        stack_has_ind_call_dep[fi] = sp_info.has_ind_call_dep;
        stack_pres_tail_deps[fi] = sp_info.tail_deps;
        stack_call_deps[fi] = sp_info.call_deps;
    }

    let ind_target_idxs: Vec<usize> = if ind_pres_enabled {
        functions
            .iter()
            .enumerate()
            .filter(|(_, f)| asm_entries.contains(&f.entry) && returns_entry_lr.contains(&f.entry))
            .map(|(fi, _)| fi)
            .collect()
    } else {
        Vec::new()
    };
    let mut pres_g = vec![0u16; n];
    let mut pres_v = vec![0u32; n];
    for (fi, f) in functions.iter().enumerate() {
        if !external_entries.contains(&f.entry) && !f.blocks.is_empty() {
            let unt_ok = if ind_pres_enabled {
                local_unt_ok[fi]
            } else {
                local_no_unknown[fi]
            };
            let unt_g = if unt_ok {
                0x2FF0 & !local_gpr_w[fi] & !local_ext_clobber_g[fi]
            } else {
                0
            };
            let unt_v = if unt_ok {
                0xFFFF_0000 & !local_vfp_w[fi] & !local_ext_clobber_v[fi]
            } else {
                0
            };
            let (sg, sv) = if stack_pres_has_ind_tail[fi] && !ind_pres_enabled {
                (0u16, 0u32)
            } else {
                (stack_pres_g[fi], stack_pres_v[fi])
            };
            let (cg, cv) = if (stack_pres_has_ind_tail[fi] || stack_has_ind_call_dep[fi]) && !ind_pres_enabled {
                (0u16, 0u32)
            } else {
                (stack_cdep_g[fi], stack_cdep_v[fi])
            };
            pres_g[fi] = sg | cg | unt_g;
            pres_v[fi] = sv | cv | unt_v;
        }
    }
    let step_pres = |fi: usize, cur_g: &[u16], cur_v: &[u32], ind_g: u16, ind_v: u32| -> (u16, u32) {
        let (mut from_stack_g, mut from_stack_v) = if stack_pres_has_ind_tail[fi] {
            if ind_pres_enabled {
                (stack_pres_g[fi] & ind_g, stack_pres_v[fi] & ind_v)
            } else {
                (0u16, 0u32)
            }
        } else {
            (stack_pres_g[fi], stack_pres_v[fi])
        };
        for &ti in &stack_pres_tail_deps[fi] {
            from_stack_g &= cur_g[ti];
            from_stack_v &= cur_v[ti];
        }
        let (mut from_cdep_g, mut from_cdep_v) = if stack_pres_has_ind_tail[fi] || stack_has_ind_call_dep[fi] {
            if ind_pres_enabled {
                (stack_cdep_g[fi] & ind_g, stack_cdep_v[fi] & ind_v)
            } else {
                (0u16, 0u32)
            }
        } else {
            (stack_cdep_g[fi], stack_cdep_v[fi])
        };
        if from_cdep_g != 0 || from_cdep_v != 0 {
            for &ti in &stack_pres_tail_deps[fi] {
                from_cdep_g &= cur_g[ti];
                from_cdep_v &= cur_v[ti];
            }
            for &ci in &stack_call_deps[fi] {
                from_cdep_g &= cur_g[ci];
                from_cdep_v &= cur_v[ci];
                if from_cdep_g == 0 && from_cdep_v == 0 {
                    break;
                }
            }
        }
        let unt_ok = if ind_pres_enabled {
            local_unt_ok[fi]
        } else {
            local_no_unknown[fi]
        };
        let (mut from_unt_g, mut from_unt_v) = if unt_ok {
            (
                0x2FF0 & !local_gpr_w[fi] & !local_ext_clobber_g[fi],
                0xFFFF_0000 & !local_vfp_w[fi] & !local_ext_clobber_v[fi],
            )
        } else {
            (0u16, 0u32)
        };
        if from_unt_g != 0 || from_unt_v != 0 {
            if has_ind_transfer[fi] {
                from_unt_g &= ind_g;
                from_unt_v &= ind_v;
            }
            for &ci in &all_callees[fi] {
                if ind_pres_enabled
                    && asm_entries.contains(&functions[ci].entry)
                    && !returns_entry_lr.contains(&functions[ci].entry)
                {
                    continue;
                }
                from_unt_g &= cur_g[ci];
                from_unt_v &= cur_v[ci];
                if from_unt_g == 0 && from_unt_v == 0 {
                    break;
                }
            }
        }
        (from_stack_g | from_cdep_g | from_unt_g, from_stack_v | from_cdep_v | from_unt_v)
    };

    // CY-1: Identify the tiny set of non-AAPCS outliers (e.g. internal math sub-entries or
    // mis-discovered switch-case labels) that violate full `(0x2FF0, 0xFFFF_0000)` preservation
    // even under full AAPCS indirect targets. When small (`<= max(8, 10%)`), tag their dispatch
    // `OwnerEntry` with `entry ^ 1` so `sm3dl_afast_indirect`/`sm3dl_afast_tail_indirect` reject
    // them via `FlowKind::Branch`, keeping indirect preservation 100% full and sound.
    let mut indirect_reject_entries: FxHashSet<u32> = fx_set();
    if ind_pres_enabled && !ind_target_idxs.is_empty() {
        let mut c_pres_g = pres_g.clone();
        let mut c_pres_v = pres_v.clone();
        let mut c_changed = true;
        while c_changed {
            c_changed = false;
            for fi in 0..n {
                if c_pres_g[fi] == 0 && c_pres_v[fi] == 0 {
                    continue;
                }
                let (new_g, new_v) = step_pres(fi, &c_pres_g, &c_pres_v, 0x2FF0, 0xFFFF_0000);
                if new_g != c_pres_g[fi] || new_v != c_pres_v[fi] {
                    c_pres_g[fi] = new_g;
                    c_pres_v[fi] = new_v;
                    c_changed = true;
                }
            }
        }
        let mut cand_reject: FxHashSet<u32> = fx_set();
        for &ti in &ind_target_idxs {
            if c_pres_g[ti] != 0x2FF0 || c_pres_v[ti] != 0xFFFF_0000 {
                cand_reject.insert(functions[ti].entry);
            }
        }
        let max_reject = (ind_target_idxs.len() / 10).max(8);
        if !cand_reject.is_empty()
            && cand_reject.len() <= max_reject
            && cand_reject.len() < ind_target_idxs.len()
        {
            indirect_reject_entries = cand_reject;
        }
    }
    let active_ind_targets: Vec<usize> = ind_target_idxs
        .into_iter()
        .filter(|&ti| !indirect_reject_entries.contains(&functions[ti].entry))
        .collect();

    let mut indirect_preserved_gprs = 0u16;
    let mut indirect_preserved_vfp = 0u32;
    let mut pres_changed = true;
    while pres_changed {
        pres_changed = false;
        let (ind_g, ind_v) = if !active_ind_targets.is_empty() {
            let mut ig = 0x2FF0u16;
            let mut iv = 0xFFFF_0000u32;
            for &ti in &active_ind_targets {
                ig &= pres_g[ti];
                iv &= pres_v[ti];
                if ig == 0 && iv == 0 {
                    break;
                }
            }
            (ig, iv)
        } else {
            (0u16, 0u32)
        };
        indirect_preserved_gprs = ind_g;
        indirect_preserved_vfp = ind_v;
        for fi in 0..n {
            if pres_g[fi] == 0 && pres_v[fi] == 0 {
                continue;
            }
            let (new_g, new_v) = step_pres(fi, &pres_g, &pres_v, ind_g, ind_v);
            if new_g != pres_g[fi] || new_v != pres_v[fi] {
                pres_g[fi] = new_g;
                pres_v[fi] = new_v;
                pres_changed = true;
            }
        }
    }

    let mut callee_summaries = fx_map_cap(n);
    for (fi, f) in functions.iter().enumerate() {
        callee_summaries.insert(
            f.entry,
            CalleeSummary {
                gpr_reads: gpr_r[fi],
                gpr_writes: gpr_w[fi],
                vfp_reads: vfp_r[fi],
                vfp_writes: vfp_w[fi],
                may_throw: may_throw[fi],
                writes_fpscr_mode: writes_fpscr[fi],
                preserved_gprs: pres_g[fi],
                preserved_vfp: pres_v[fi],
            },
        );
    }

    // CD3: Whole-program check for whether any function reads `FPSCR[31:28]` across a function
    // entry or call-resume boundary (or any external entry touches VFP).
    let mut any_return_fpscr_nzcv_live = external_entries
        .iter()
        .any(|t| external_access.get(t).map_or(true, |ext| ext.touches_vfp));
    if !any_return_fpscr_nzcv_live {
        for f in functions {
            let mut has_reader = false;
            for blk in &f.blocks {
                for insn in &blk.insns {
                    let raw = insn.raw;
                    if (raw >> 28) != 0xF && (raw & 0x0FFF_0FFF) == 0x0EF1_0A10 {
                        has_reader = true;
                        break;
                    }
                }
                if has_reader {
                    break;
                }
            }
            if !has_reader {
                continue;
            }
            let nb = f.blocks.len();
            let mut idx_of: FxHashMap<u32, usize> = fx_map_cap(nb);
            for (bi, blk) in f.blocks.iter().enumerate() {
                idx_of.insert(blk.pc, bi);
            }
            let mut gen = vec![false; nb];
            let mut kill = vec![false; nb];
            let mut succs: Vec<Vec<usize>> = vec![Vec::new(); nb];
            let mut is_resume_blk = vec![false; nb];
            let mut has_unknown_ind = false;
            for (bi, blk) in f.blocks.iter().enumerate() {
                let mut uncond_live = false;
                let mut cond_live = 0u16;
                let mut k = false;
                for insn in blk.insns.iter().rev() {
                    crate::liveness::fpscr_nzcv_step_rev(
                        insn.raw,
                        &mut uncond_live,
                        &mut cond_live,
                        &mut k,
                    );
                }
                gen[bi] = uncond_live || cond_live != 0;
                kill[bi] = k;
                for e in &blk.successors {
                    if let Some(t) = e.target {
                        if let Some(&si) = idx_of.get(&t) {
                            if e.kind == EdgeKind::Resume {
                                is_resume_blk[si] = true;
                            }
                            if !succs[bi].contains(&si) {
                                succs[bi].push(si);
                            }
                        }
                    } else if matches!(e.kind, EdgeKind::IndirectBranch | EdgeKind::Unknown) {
                        has_unknown_ind = true;
                    }
                }
            }
            let mut live_in = gen.clone();
            let mut changed = true;
            while changed {
                changed = false;
                for bi in (0..nb).rev() {
                    let mut out = false;
                    for &si in &succs[bi] {
                        if live_in[si] {
                            out = true;
                            break;
                        }
                    }
                    let lv = gen[bi] || (out && !kill[bi]);
                    if lv != live_in[bi] {
                        live_in[bi] = lv;
                        changed = true;
                    }
                }
            }
            let entry_live = idx_of.get(&f.entry).map_or(false, |&ei| live_in[ei]);
            let resume_live = (0..nb).any(|bi| is_resume_blk[bi] && live_in[bi]);
            if entry_live || resume_live || (has_unknown_ind && live_in.iter().any(|&v| v)) {
                any_return_fpscr_nzcv_live = true;
                break;
            }
        }
    }

    AsmProgramInfo {
        inline_leaves,
        callee_summaries,
        asm_entries,
        has_resume_entries,
        returns_entry_lr,
        all_compiled_returns_entry_lr,
        any_indirect_writes_fpscr,
        any_return_fpscr_nzcv_live,
        indirect_preserved_gprs,
        indirect_preserved_vfp,
        indirect_reject_entries,
    }
}

struct StackPreservedInfo {
    gprs: u16,
    vfp: u32,
    call_dep_gprs: u16,
    call_dep_vfp: u32,
    tail_deps: Vec<usize>,
    has_ind_tail: bool,
    call_deps: Vec<usize>,
    has_ind_call_dep: bool,
}

/// Shared sound check for whether an `sp`-reading instruction `raw` at `sp_delta` cannot
/// overwrite or escape a pointer overlapping the 4-byte saved stack slot `[slot_off, slot_off+4)`.
fn check_sp_read_against_slot(raw: u32, sp_delta: i32, slot_off: i32) -> bool {
    let cond = (raw >> 28) & 0xF;
    if cond == 0xF {
        return false;
    }
    let overlaps = |lo: i32, hi: i32| hi > slot_off && lo < slot_off + 4;
    let top = (raw >> 26) & 3;
    match top {
        0 => {
            if (raw & 0x0FFF_0FFF) == 0x01A0_000D {
                !overlaps(sp_delta, sp_delta + 1)
            } else if (raw & 0x0FEF_0000) == 0x028D_0000 {
                let imm = (raw & 0xFF).rotate_right(((raw >> 8) & 0xF) * 2) as i32;
                let addr = sp_delta.wrapping_add(imm);
                !overlaps(addr, addr + 1)
            } else if (raw & 0x0FEF_0000) == 0x024D_0000 {
                let imm = (raw & 0xFF).rotate_right(((raw >> 8) & 0xF) * 2) as i32;
                let addr = sp_delta.wrapping_sub(imm);
                !overlaps(addr, addr + 1)
            } else if ((raw & 0x0200_0000) != 0 || (raw & 0x90) != 0x90)
                && (raw & 0x0190_0000) != 0x0100_0000
                && matches!((raw >> 21) & 0xF, 0x8..=0xB)
            {
                true
            } else if (raw & 0x0E00_0090) == 0x0000_0090
                && (raw & 0x60) != 0
                && (raw & 0x0180_00F0) != 0x0180_0090
            {
                let rn = (raw >> 16) & 0xF;
                let op = (raw >> 5) & 3;
                let enc_load = (raw & (1 << 20)) != 0;
                let is_store = !enc_load && op != 2;
                if is_store && rn == 13 {
                    if (raw & (1 << 22)) != 0 && (raw & (1 << 24)) != 0 {
                        let mag = (((raw >> 4) & 0xF0) | (raw & 0xF)) as i32;
                        let off = if (raw & (1 << 23)) != 0 { mag } else { -mag };
                        let sz = if op == 3 { 8 } else { 2 };
                        !overlaps(sp_delta + off, sp_delta + off + sz)
                    } else {
                        false
                    }
                } else {
                    rn == 13
                }
            } else {
                false
            }
        }
        1 => {
            if (raw & 0x0200_0010) == 0x0200_0010 {
                false
            } else {
                let rn = (raw >> 16) & 0xF;
                let is_load = (raw & (1 << 20)) != 0;
                if !is_load && rn == 13 {
                    if (raw & (1 << 25)) == 0 && (raw & (1 << 24)) != 0 {
                        let mag = (raw & 0xFFF) as i32;
                        let off = if (raw & (1 << 23)) != 0 { mag } else { -mag };
                        let sz = if (raw & (1 << 22)) != 0 { 1 } else { 4 };
                        !overlaps(sp_delta + off, sp_delta + off + sz)
                    } else {
                        false
                    }
                } else {
                    is_load && rn == 13
                }
            }
        }
        2 => {
            if (raw & 0x0200_0000) == 0 && ((raw >> 16) & 0xF) == 13 {
                if (raw & (1 << 20)) != 0 {
                    true
                } else if (raw & (1 << 21)) == 0 {
                    // Non-writeback STM{IA/IB/DA/DB} sp, {regs}
                    let cnt = (raw & 0xFFFF).count_ones() as i32;
                    let p = (raw & (1 << 24)) != 0;
                    let u = (raw & (1 << 23)) != 0;
                    let lo = match (p, u) {
                        (false, true) => sp_delta,
                        (true, true) => sp_delta + 4,
                        (false, false) => sp_delta - cnt * 4 + 4,
                        (true, false) => sp_delta - cnt * 4,
                    };
                    !overlaps(lo, lo + cnt * 4)
                } else {
                    false
                }
            } else {
                false
            }
        }
        _ => {
            if (raw & 0x0F30_0E00) == 0x0D10_0A00 {
                true
            } else if (raw & 0x0F30_0E00) == 0x0D00_0A00 && ((raw >> 16) & 0xF) == 13 {
                let mag = ((raw & 0xFF) * 4) as i32;
                let off = if (raw & (1 << 23)) != 0 { mag } else { -mag };
                let sz = if (raw & (1 << 8)) != 0 { 8 } else { 4 };
                !overlaps(sp_delta + off, sp_delta + off + sz)
            } else if (raw & 0x0E00_0E00) == 0x0C00_0A00 {
                if (raw & (1 << 20)) != 0 {
                    true
                } else if ((raw >> 16) & 0xF) == 13 && (raw & 0x0FB0_0E00) == 0x0C80_0A00 {
                    // Non-writeback VSTMIA sp, {...}
                    let words = (raw & 0xFF) as i32;
                    !overlaps(sp_delta, sp_delta + words * 4)
                } else {
                    false
                }
            } else {
                false
            }
        }
    }
}

/// BJ3 + CB1 + CU1: Forward-dataflow callee-saved register preservation verifier returning
/// `StackPreservedInfo`. Tracks `sp_delta` and each callee-saved register (`r4..r11`, `s16..s31`)
/// across arbitrary CFGs including shrink-wrapped prologues, conditional epilogues, multi-step
/// stack frames, `STR/LDR [sp, #imm]`, `VSTR/VLDR [sp, #imm]`, `LDR pc, [sp], #imm`, switches,
/// `SVC`s, and direct/fallthrough tail calls.
fn analyze_stack_preserved_regs(
    func: &IrFunction,
    external_entries: &FxHashSet<u32>,
    external_access: &HashMap<u32, ExternalAccess>,
    entry_to_idx: &FxHashMap<u32, usize>,
    asm_entries: &FxHashSet<u32>,
    returns_entry_lr: &FxHashSet<u32>,
    ind_pres_enabled: bool,
) -> StackPreservedInfo {
    let empty = || StackPreservedInfo {
        gprs: 0,
        vfp: 0,
        call_dep_gprs: 0,
        call_dep_vfp: 0,
        tail_deps: Vec::new(),
        has_ind_tail: false,
        call_deps: Vec::new(),
        has_ind_call_dep: false,
    };
    if external_entries.contains(&func.entry) || func.blocks.is_empty() {
        return empty();
    }
    let nb = func.blocks.len();
    let mut pc_to_bi: FxHashMap<u32, usize> = fx_map_cap(nb);
    for (bi, blk) in func.blocks.iter().enumerate() {
        pc_to_bi.insert(blk.pc, bi);
    }
    let Some(&entry_bi) = pc_to_bi.get(&func.entry) else {
        return empty();
    };

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum RegState {
        InReg { dep: bool },
        OnStack { off: i32, stack_dep: bool, in_reg: Option<bool> },
        Top,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct PresState {
        sp_delta: Option<i32>,
        g: [RegState; 8],
        v: [RegState; 16],
    }

    #[inline]
    fn join_opt_dep(a: Option<bool>, b: Option<bool>) -> Option<bool> {
        match (a, b) {
            (Some(x), Some(y)) => Some(x || y),
            _ => None,
        }
    }
    #[inline]
    fn in_reg_dep(r: RegState) -> Option<bool> {
        match r {
            RegState::InReg { dep } => Some(dep),
            RegState::OnStack { in_reg, .. } => in_reg,
            RegState::Top => None,
        }
    }
    #[inline]
    fn demote_slot(r: RegState) -> RegState {
        match r {
            RegState::OnStack { in_reg: Some(dep), .. } => RegState::InReg { dep },
            RegState::OnStack { in_reg: None, .. } => RegState::Top,
            other => other,
        }
    }
    #[inline]
    fn kill_reg(r: RegState) -> RegState {
        match r {
            RegState::InReg { .. } => RegState::Top,
            RegState::OnStack { off, stack_dep, .. } => {
                RegState::OnStack { off, stack_dep, in_reg: None }
            }
            RegState::Top => RegState::Top,
        }
    }
    #[inline]
    fn mark_call_dep_reg(r: RegState) -> RegState {
        match r {
            RegState::InReg { .. } => RegState::InReg { dep: true },
            RegState::OnStack { off, stack_dep, in_reg: Some(_) } => {
                RegState::OnStack { off, stack_dep, in_reg: Some(true) }
            }
            other => other,
        }
    }
    #[inline]
    fn join_reg_same_sp(a: RegState, b: RegState) -> RegState {
        if a == b {
            return a;
        }
        match (a, b) {
            (
                RegState::OnStack { off: o1, stack_dep: s1, in_reg: r1 },
                RegState::OnStack { off: o2, stack_dep: s2, in_reg: r2 },
            ) if o1 == o2 => RegState::OnStack {
                off: o1,
                stack_dep: s1 || s2,
                in_reg: join_opt_dep(r1, r2),
            },
            _ => match (in_reg_dep(a), in_reg_dep(b)) {
                (Some(d1), Some(d2)) => RegState::InReg { dep: d1 || d2 },
                _ => RegState::Top,
            },
        }
    }
    fn join_state(a: PresState, b: PresState) -> PresState {
        if a == b {
            return a;
        }
        if a.sp_delta.is_some() && a.sp_delta == b.sp_delta {
            let mut g = [RegState::Top; 8];
            let mut v = [RegState::Top; 16];
            for i in 0..8 {
                g[i] = join_reg_same_sp(a.g[i], b.g[i]);
            }
            for i in 0..16 {
                v[i] = join_reg_same_sp(a.v[i], b.v[i]);
            }
            PresState { sp_delta: a.sp_delta, g, v }
        } else {
            let mut g = [RegState::Top; 8];
            let mut v = [RegState::Top; 16];
            for i in 0..8 {
                g[i] = match (in_reg_dep(a.g[i]), in_reg_dep(b.g[i])) {
                    (Some(d1), Some(d2)) => RegState::InReg { dep: d1 || d2 },
                    _ => RegState::Top,
                };
            }
            for i in 0..16 {
                v[i] = match (in_reg_dep(a.v[i]), in_reg_dep(b.v[i])) {
                    (Some(d1), Some(d2)) => RegState::InReg { dep: d1 || d2 },
                    _ => RegState::Top,
                };
            }
            PresState { sp_delta: None, g, v }
        }
    }
    #[inline]
    fn top_state() -> PresState {
        PresState {
            sp_delta: None,
            g: [RegState::Top; 8],
            v: [RegState::Top; 16],
        }
    }
    #[inline]
    fn demote_all_sp(st: &mut PresState) {
        st.sp_delta = None;
        for r in &mut st.g {
            *r = demote_slot(*r);
        }
        for r in &mut st.v {
            *r = demote_slot(*r);
        }
    }
    #[inline]
    fn demote_below_sp(st: &mut PresState, new_sp: i32) {
        for r in &mut st.g {
            if let RegState::OnStack { off, .. } = *r {
                if off < new_sp {
                    *r = demote_slot(*r);
                }
            }
        }
        for r in &mut st.v {
            if let RegState::OnStack { off, .. } = *r {
                if off < new_sp {
                    *r = demote_slot(*r);
                }
            }
        }
    }
    #[inline]
    fn kill_overlapping_slots(st: &mut PresState, w_lo: i32, w_hi: i32) {
        for r in &mut st.g {
            if let RegState::OnStack { off, .. } = *r {
                if w_hi > off && w_lo < off + 4 {
                    *r = demote_slot(*r);
                }
            }
        }
        for r in &mut st.v {
            if let RegState::OnStack { off, .. } = *r {
                if w_hi > off && w_lo < off + 4 {
                    *r = demote_slot(*r);
                }
            }
        }
    }
    #[inline]
    fn kill_in_reg_keep_stack(mut st: PresState) -> PresState {
        for r in &mut st.g {
            *r = kill_reg(*r);
        }
        for r in &mut st.v {
            *r = kill_reg(*r);
        }
        st
    }
    #[inline]
    fn mark_call_dep_keep_stack(mut st: PresState) -> PresState {
        for r in &mut st.g {
            *r = mark_call_dep_reg(*r);
        }
        for r in &mut st.v {
            *r = mark_call_dep_reg(*r);
        }
        st
    }

    fn step_insn(mut st: PresState, raw: u32, is_call_or_ctrl_term: bool) -> PresState {
        let cond = (raw >> 28) & 0xF;
        if cond == 0xF {
            if is_prefetch(raw)
                || raw == 0xF57F_F01F
                || (raw & 0xFFFF_FFF0) == 0xF57F_F040
                || (raw & 0xFFFF_FFF0) == 0xF57F_F050
                || (raw & 0xFFFF_FFF0) == 0xF57F_F060
            {
                return st;
            }
            return top_state();
        }
        // SVC preserves sp and OnStack slots >= sp_delta, but may clobber unsaved regs (e.g. svcQueryMemory).
        if (raw & 0x0F00_0000) == 0x0F00_0000 {
            return kill_in_reg_keep_stack(st);
        }
        if cond == 0xE {
            if let Some(d) = st.sp_delta {
                // PUSH {regs} (`STMDB sp!, {regs}`, pc=0, sp=0)
                if (raw & 0xFFFF_A000) == 0xE92D_0000 && (raw & 0xFFFF) != 0 {
                    let rmask = raw & 0xFFFF;
                    let cnt = rmask.count_ones() as i32;
                    let Some(new_sp) = d.checked_sub(cnt * 4) else {
                        demote_all_sp(&mut st);
                        return st;
                    };
                    st.sp_delta = Some(new_sp);
                    let mut off = new_sp;
                    for r in 0..16usize {
                        if (rmask & (1u32 << r)) != 0 {
                            if (4..=11).contains(&r) {
                                if let RegState::InReg { dep } = st.g[r - 4] {
                                    st.g[r - 4] = RegState::OnStack {
                                        off,
                                        stack_dep: dep,
                                        in_reg: Some(dep),
                                    };
                                }
                            }
                            off += 4;
                        }
                    }
                    return st;
                }
                // STR Rt, [sp, #-imm]! (imm >= 4)
                if (raw & 0xFFFF_0000) == 0xE52D_0000 && (raw & 0xFFF) >= 4 {
                    let rt = ((raw >> 12) & 0xF) as usize;
                    let imm = (raw & 0xFFF) as i32;
                    let Some(new_sp) = d.checked_sub(imm) else {
                        demote_all_sp(&mut st);
                        return st;
                    };
                    st.sp_delta = Some(new_sp);
                    if (4..=11).contains(&rt) {
                        if let RegState::InReg { dep } = st.g[rt - 4] {
                            st.g[rt - 4] = RegState::OnStack {
                                off: new_sp,
                                stack_dep: dep,
                                in_reg: Some(dep),
                            };
                        }
                    }
                    return st;
                }
                // VPUSH {s/d...}
                if (raw & 0xFFBF_0E00) == 0xED2D_0A00 {
                    let is_dbl = (raw & (1 << 8)) != 0;
                    let hb = (raw & (1 << 22)) != 0;
                    let words = (raw & 0xFF) as usize;
                    let first = (((raw >> 12) & 0xF) * 2) as usize
                        + if is_dbl { 0 } else if hb { 1 } else { 0 };
                    if !(is_dbl && hb) && words > 0 && first + words <= 32 {
                        if let Some(new_sp) = d.checked_sub((words as i32) * 4) {
                            st.sp_delta = Some(new_sp);
                            for k in 0..words {
                                let lane = first + k;
                                if lane >= 16 {
                                    if let RegState::InReg { dep } = st.v[lane - 16] {
                                        st.v[lane - 16] = RegState::OnStack {
                                            off: new_sp + (k as i32) * 4,
                                            stack_dep: dep,
                                            in_reg: Some(dep),
                                        };
                                    }
                                }
                            }
                            return st;
                        }
                    }
                    demote_all_sp(&mut st);
                    return st;
                }
                // SUB sp, sp, #imm
                if (raw & 0xFFFF_F000) == 0xE24D_D000 {
                    let imm = (raw & 0xFF).rotate_right(((raw >> 8) & 0xF) * 2) as i32;
                    if let Some(new_sp) = d.checked_sub(imm) {
                        st.sp_delta = Some(new_sp);
                    } else {
                        demote_all_sp(&mut st);
                    }
                    return st;
                }
                // ADD sp, sp, #imm
                if (raw & 0xFFFF_F000) == 0xE28D_D000 {
                    let imm = (raw & 0xFF).rotate_right(((raw >> 8) & 0xF) * 2) as i32;
                    if let Some(new_sp) = d.checked_add(imm) {
                        st.sp_delta = Some(new_sp);
                        demote_below_sp(&mut st, new_sp);
                    } else {
                        demote_all_sp(&mut st);
                    }
                    return st;
                }
                // POP {regs} without pc (`LDMIA sp!, {regs}`, pc=0, sp=0)
                if (raw & 0xFFFF_A000) == 0xE8BD_0000 && (raw & 0xFFFF) != 0 {
                    let rmask = raw & 0xFFFF;
                    let cnt = rmask.count_ones() as i32;
                    let Some(new_sp) = d.checked_add(cnt * 4) else {
                        demote_all_sp(&mut st);
                        for r in 4..=11usize {
                            if (rmask & (1u32 << r)) != 0 {
                                st.g[r - 4] = RegState::Top;
                            }
                        }
                        return st;
                    };
                    let mut off = d;
                    for r in 0..16usize {
                        if (rmask & (1u32 << r)) != 0 {
                            if (4..=11).contains(&r) {
                                st.g[r - 4] = match st.g[r - 4] {
                                    RegState::OnStack { off: s_off, stack_dep, .. } if s_off == off => {
                                        RegState::OnStack { off: s_off, stack_dep, in_reg: Some(stack_dep) }
                                    }
                                    other => kill_reg(other),
                                };
                            }
                            off += 4;
                        }
                    }
                    st.sp_delta = Some(new_sp);
                    demote_below_sp(&mut st, new_sp);
                    return st;
                }
                // LDR Rt, [sp], #imm (rt != sp, rt != pc, imm >= 4)
                if (raw & 0xFFFF_0000) == 0xE49D_0000 && (raw & 0xFFF) >= 4 {
                    let rt = ((raw >> 12) & 0xF) as usize;
                    if rt != 13 && rt != 15 {
                        let imm = (raw & 0xFFF) as i32;
                        let Some(new_sp) = d.checked_add(imm) else {
                            demote_all_sp(&mut st);
                            if (4..=11).contains(&rt) {
                                st.g[rt - 4] = RegState::Top;
                            }
                            return st;
                        };
                        if (4..=11).contains(&rt) {
                            st.g[rt - 4] = match st.g[rt - 4] {
                                RegState::OnStack { off: s_off, stack_dep, .. } if s_off == d => {
                                    RegState::OnStack { off: s_off, stack_dep, in_reg: Some(stack_dep) }
                                }
                                other => kill_reg(other),
                            };
                        }
                        st.sp_delta = Some(new_sp);
                        demote_below_sp(&mut st, new_sp);
                        return st;
                    }
                }
                // VPOP {s/d...}
                if (raw & 0xFFBF_0E00) == 0xECBD_0A00 {
                    let is_dbl = (raw & (1 << 8)) != 0;
                    let hb = (raw & (1 << 22)) != 0;
                    let words = (raw & 0xFF) as usize;
                    let first = (((raw >> 12) & 0xF) * 2) as usize
                        + if is_dbl { 0 } else if hb { 1 } else { 0 };
                    if !(is_dbl && hb) && words > 0 && first + words <= 32 {
                        if let Some(new_sp) = d.checked_add((words as i32) * 4) {
                            for k in 0..words {
                                let lane = first + k;
                                if lane >= 16 {
                                    let slot_addr = d + (k as i32) * 4;
                                    st.v[lane - 16] = match st.v[lane - 16] {
                                        RegState::OnStack { off: s_off, stack_dep, .. } if s_off == slot_addr => {
                                            RegState::OnStack { off: s_off, stack_dep, in_reg: Some(stack_dep) }
                                        }
                                        other => kill_reg(other),
                                    };
                                }
                            }
                            st.sp_delta = Some(new_sp);
                            demote_below_sp(&mut st, new_sp);
                            return st;
                        }
                    }
                    demote_all_sp(&mut st);
                    st.v = [RegState::Top; 16];
                    return st;
                }
                // STR Rt, [sp, #imm] (unsigned positive offset)
                if (raw & 0xFFFF_0000) == 0xE58D_0000 {
                    let rt = ((raw >> 12) & 0xF) as usize;
                    let imm = (raw & 0xFFF) as i32;
                    if let Some(w_off) = d.checked_add(imm) {
                        kill_overlapping_slots(&mut st, w_off, w_off + 4);
                        if (4..=11).contains(&rt) {
                            if let RegState::InReg { dep } = st.g[rt - 4] {
                                st.g[rt - 4] = RegState::OnStack {
                                    off: w_off,
                                    stack_dep: dep,
                                    in_reg: Some(dep),
                                };
                            }
                        }
                        return st;
                    }
                }
                // LDR Rt, [sp, #imm] (unsigned positive offset, rt != sp, rt != pc)
                if (raw & 0xFFFF_0000) == 0xE59D_0000 {
                    let rt = ((raw >> 12) & 0xF) as usize;
                    if rt != 13 && rt != 15 {
                        let imm = (raw & 0xFFF) as i32;
                        if (4..=11).contains(&rt) {
                            let r_off = d.checked_add(imm);
                            st.g[rt - 4] = match st.g[rt - 4] {
                                RegState::OnStack { off: s_off, stack_dep, .. } if Some(s_off) == r_off => {
                                    RegState::OnStack { off: s_off, stack_dep, in_reg: Some(stack_dep) }
                                }
                                other => kill_reg(other),
                            };
                        }
                        return st;
                    }
                }
                // VSTR Sd/Dd, [sp, #imm] (unsigned positive offset)
                if (raw & 0xFFBF_0E00) == 0xED8D_0A00 {
                    let is_dbl = (raw & (1 << 8)) != 0;
                    let hb = (raw & (1 << 22)) != 0;
                    if !(is_dbl && hb) {
                        let imm = ((raw & 0xFF) * 4) as i32;
                        let sz = if is_dbl { 8 } else { 4 };
                        if let Some(w_off) = d.checked_add(imm) {
                            kill_overlapping_slots(&mut st, w_off, w_off + sz);
                            let lane0 = (((raw >> 12) & 0xF) * 2) as usize
                                + if is_dbl { 0 } else if hb { 1 } else { 0 };
                            let n_lanes = if is_dbl { 2 } else { 1 };
                            for k in 0..n_lanes {
                                let lane = lane0 + k;
                                if lane >= 16 {
                                    if let RegState::InReg { dep } = st.v[lane - 16] {
                                        st.v[lane - 16] = RegState::OnStack {
                                            off: w_off + (k as i32) * 4,
                                            stack_dep: dep,
                                            in_reg: Some(dep),
                                        };
                                    }
                                }
                            }
                            return st;
                        }
                    }
                }
                // VLDR Sd/Dd, [sp, #imm] (unsigned positive offset)
                if (raw & 0xFFBF_0E00) == 0xED9D_0A00 {
                    let is_dbl = (raw & (1 << 8)) != 0;
                    let hb = (raw & (1 << 22)) != 0;
                    if !(is_dbl && hb) {
                        let imm = ((raw & 0xFF) * 4) as i32;
                        let r_off = d.checked_add(imm);
                        let lane0 = (((raw >> 12) & 0xF) * 2) as usize
                            + if is_dbl { 0 } else if hb { 1 } else { 0 };
                        let n_lanes = if is_dbl { 2 } else { 1 };
                        for k in 0..n_lanes {
                            let lane = lane0 + k;
                            if lane >= 16 {
                                let want = r_off.map(|o| o + (k as i32) * 4);
                                st.v[lane - 16] = match st.v[lane - 16] {
                                    RegState::OnStack { off: s_off, stack_dep, .. } if Some(s_off) == want => {
                                        RegState::OnStack { off: s_off, stack_dep, in_reg: Some(stack_dep) }
                                    }
                                    other => kill_reg(other),
                                };
                            }
                        }
                        return st;
                    }
                }
            }
        }

        let (igr, igw, _, ivw, _) = insn_gpr_vfp_rw(raw);
        if (igw & (1 << 13)) != 0 {
            demote_all_sp(&mut st);
        }
        if (igr & (1 << 13)) != 0 {
            if let Some(d) = st.sp_delta {
                for r in &mut st.g {
                    if let RegState::OnStack { off, .. } = *r {
                        if !check_sp_read_against_slot(raw, d, off) {
                            *r = demote_slot(*r);
                        }
                    }
                }
                for r in &mut st.v {
                    if let RegState::OnStack { off, .. } = *r {
                        if !check_sp_read_against_slot(raw, d, off) {
                            *r = demote_slot(*r);
                        }
                    }
                }
            }
        }
        for r in 4..=11usize {
            if (igw & (1u16 << r)) != 0 {
                st.g[r - 4] = kill_reg(st.g[r - 4]);
            }
        }
        for l in 16..32usize {
            if (ivw & (1u32 << l)) != 0 {
                st.v[l - 16] = kill_reg(st.v[l - 16]);
            }
        }
        if !is_call_or_ctrl_term {
            let top = (raw >> 26) & 3;
            let writes_pc = (raw & 0x0E10_8000) == 0x0810_8000
                || (raw & 0x0C10_F000) == 0x0410_F000
                || (top == 0 && ((raw >> 12) & 0xF) == 15 && !matches!((raw >> 21) & 0xF, 0x8..=0xB));
            if writes_pc {
                return top_state();
            }
        }
        st
    }

    let step_block_states = |blk: &IrBlock, mut st: PresState| -> (PresState, PresState, u32, bool) {
        let n_insns = blk.insns.len();
        let has_ret = blk.successors.iter().any(|e| e.kind == EdgeKind::Return);
        let has_ind_br = blk.successors.iter().any(|e| e.kind == EdgeKind::IndirectBranch);
        let has_call = blk
            .successors
            .iter()
            .any(|e| matches!(e.kind, EdgeKind::DirectCall | EdgeKind::IndirectCall));
        let has_svc = blk.successors.iter().any(|e| e.kind == EdgeKind::Svc);
        let has_switch = blk.successors.iter().any(|e| e.kind == EdgeKind::SwitchCase);
        let has_br = blk.successors.iter().any(|e| e.kind == EdgeKind::Branch);
        let term_is_ctrl = has_ret || has_ind_br || has_call || has_svc || has_switch || has_br;

        let body_len = if term_is_ctrl { n_insns - 1 } else { n_insns };
        let term_raw = blk.insns[n_insns - 1].raw;
        let term_cond = (term_raw >> 28) & 0xF;
        let cond_region_start = if term_is_ctrl && !has_call && !has_svc && term_cond < 0xE {
            let mut s = body_len;
            while s > 0 && instruction_effects_raw(blk.insns[s - 1].raw).flag_writes == 0 {
                s -= 1;
            }
            s
        } else {
            body_len
        };
        for insn in &blk.insns[..cond_region_start] {
            st = step_insn(st, insn.raw, false);
        }
        let mut fallthrough_base_st = st;
        let mut taken_st = st;
        for insn in &blk.insns[cond_region_start..body_len] {
            let icond = (insn.raw >> 28) & 0xF;
            if icond == term_cond {
                taken_st = step_insn(taken_st, (insn.raw & 0x0FFF_FFFF) | 0xE000_0000, false);
            } else if icond == (term_cond ^ 1) {
                fallthrough_base_st =
                    step_insn(fallthrough_base_st, (insn.raw & 0x0FFF_FFFF) | 0xE000_0000, false);
            } else {
                taken_st = step_insn(taken_st, insn.raw, false);
                fallthrough_base_st = step_insn(fallthrough_base_st, insn.raw, false);
            }
        }
        let (post_term_st, propagate_resume) = if !term_is_ctrl {
            (fallthrough_base_st, true)
        } else if has_svc {
            // SVC always exits via `FlowKind::Svc` (`w0 != 0`), so on a `w0 == 0` invocation
            // an unconditional SVC never reaches its Resume block and a conditional SVC only
            // reaches Resume/Fallthrough when skipped (preserving `fallthrough_base_st`).
            (fallthrough_base_st, term_cond < 0xE)
        } else if has_call {
            let mut direct_target: Option<u32> = None;
            let mut is_ind_call = false;
            for e in &blk.successors {
                match e.kind {
                    EdgeKind::DirectCall => direct_target = e.target,
                    EdgeKind::IndirectCall => is_ind_call = true,
                    _ => {}
                }
            }
            if !is_ind_call {
                if let Some(t) = direct_target {
                    if !external_entries.contains(&t) {
                        if let Some(&_ci) = entry_to_idx.get(&t) {
                            if ind_pres_enabled && asm_entries.contains(&t) && !returns_entry_lr.contains(&t) {
                                // `force_branch_returns` callee never returns `w0 == 0`.
                                (fallthrough_base_st, term_cond < 0xE)
                            } else {
                                let s0 = mark_call_dep_keep_stack(fallthrough_base_st);
                                let ps = if term_cond < 0xE { join_state(s0, fallthrough_base_st) } else { s0 };
                                (ps, true)
                            }
                        } else if let Some(ext) = external_access.get(&t) {
                            let mut s0 = fallthrough_base_st;
                            if (ext.out_gpr_mask & (1 << 13)) != 0 {
                                demote_all_sp(&mut s0);
                            }
                            for r in 4..=11usize {
                                if (ext.out_gpr_mask & (1u16 << r)) != 0 {
                                    s0.g[r - 4] = kill_reg(s0.g[r - 4]);
                                }
                            }
                            if ext.touches_vfp {
                                for rv in &mut s0.v {
                                    *rv = kill_reg(*rv);
                                }
                            }
                            let ps = if term_cond < 0xE { join_state(s0, fallthrough_base_st) } else { s0 };
                            (ps, true)
                        } else {
                            let s0 = kill_in_reg_keep_stack(fallthrough_base_st);
                            let ps = if term_cond < 0xE { join_state(s0, fallthrough_base_st) } else { s0 };
                            (ps, true)
                        }
                    } else if let Some(ext) = external_access.get(&t) {
                        let mut s0 = fallthrough_base_st;
                        if (ext.out_gpr_mask & (1 << 13)) != 0 {
                            demote_all_sp(&mut s0);
                        }
                        for r in 4..=11usize {
                            if (ext.out_gpr_mask & (1u16 << r)) != 0 {
                                s0.g[r - 4] = kill_reg(s0.g[r - 4]);
                            }
                        }
                        if ext.touches_vfp {
                            for rv in &mut s0.v {
                                *rv = kill_reg(*rv);
                            }
                        }
                        let ps = if term_cond < 0xE { join_state(s0, fallthrough_base_st) } else { s0 };
                        (ps, true)
                    } else {
                        let s0 = kill_in_reg_keep_stack(fallthrough_base_st);
                        let ps = if term_cond < 0xE { join_state(s0, fallthrough_base_st) } else { s0 };
                        (ps, true)
                    }
                } else {
                    let s0 = kill_in_reg_keep_stack(fallthrough_base_st);
                    let ps = if term_cond < 0xE { join_state(s0, fallthrough_base_st) } else { s0 };
                    (ps, true)
                }
            } else {
                let s0 = mark_call_dep_keep_stack(fallthrough_base_st);
                let ps = if term_cond < 0xE { join_state(s0, fallthrough_base_st) } else { s0 };
                (ps, true)
            }
        } else {
            (fallthrough_base_st, true)
        };
        (taken_st, post_term_st, term_raw, propagate_resume)
    };

    // Forward dataflow fixed-point over all blocks reachable from `entry_bi`.
    let mut in_state: Vec<Option<PresState>> = vec![None; nb];
    in_state[entry_bi] = Some(PresState {
        sp_delta: Some(0),
        g: [RegState::InReg { dep: false }; 8],
        v: [RegState::InReg { dep: false }; 16],
    });
    let mut work: Vec<usize> = vec![entry_bi];
    let mut in_work = vec![false; nb];
    in_work[entry_bi] = true;

    while let Some(bi) = work.pop() {
        in_work[bi] = false;
        let blk = &func.blocks[bi];
        if blk.insns.is_empty() {
            continue;
        }
        let st = in_state[bi].unwrap();
        let (taken_st, post_term_st, _, propagate_resume) = step_block_states(blk, st);
        for e in &blk.successors {
            if matches!(
                e.kind,
                EdgeKind::Branch | EdgeKind::Fallthrough | EdgeKind::Resume | EdgeKind::SwitchCase
            ) {
                if matches!(e.kind, EdgeKind::Resume | EdgeKind::Fallthrough) && !propagate_resume {
                    continue;
                }
                if let Some(t) = e.target {
                    if let Some(&tbi) = pc_to_bi.get(&t) {
                        let edge_st = if matches!(e.kind, EdgeKind::Resume | EdgeKind::Fallthrough) {
                            post_term_st
                        } else {
                            taken_st
                        };
                        let next_st = match in_state[tbi] {
                            None => edge_st,
                            Some(old) => join_state(old, edge_st),
                        };
                        if in_state[tbi] != Some(next_st) {
                            in_state[tbi] = Some(next_st);
                            if !in_work[tbi] {
                                in_work[tbi] = true;
                                work.push(tbi);
                            }
                        }
                    }
                }
            }
        }
    }

    // Intersect preserved registers across every reachable normal-return / compiled-tail exit.
    let mut g_ok: u16 = 0x0FF0; // r4..=r11 (callee-independent)
    let mut v_ok: u32 = 0xFFFF_0000; // s16..=s31 (callee-independent)
    let mut g_dep_ok: u16 = 0x0FF0; // r4..=r11 (modulo call_deps / ind_call)
    let mut v_dep_ok: u32 = 0xFFFF_0000; // s16..=s31 (modulo call_deps / ind_call)
    let mut sp_ok = true;
    let mut has_exit = false;
    let mut has_ind_tail = false;
    let mut has_ind_call_dep = false;
    let mut tail_deps: Vec<usize> = Vec::new();
    let mut call_deps: Vec<usize> = Vec::new();

    let intersect_state = |st: PresState,
                           g_ok: &mut u16,
                           v_ok: &mut u32,
                           g_dep_ok: &mut u16,
                           v_dep_ok: &mut u32,
                           sp_ok: &mut bool| {
        if st.sp_delta != Some(0) {
            *sp_ok = false;
        }
        for r in 4..=11usize {
            match in_reg_dep(st.g[r - 4]) {
                Some(false) => {}
                Some(true) => {
                    *g_ok &= !(1u16 << r);
                }
                None => {
                    *g_ok &= !(1u16 << r);
                    *g_dep_ok &= !(1u16 << r);
                }
            }
        }
        for l in 16..32usize {
            match in_reg_dep(st.v[l - 16]) {
                Some(false) => {}
                Some(true) => {
                    *v_ok &= !(1u32 << l);
                }
                None => {
                    *v_ok &= !(1u32 << l);
                    *v_dep_ok &= !(1u32 << l);
                }
            }
        }
    };

    for (bi, blk) in func.blocks.iter().enumerate() {
        let Some(st) = in_state[bi] else {
            continue;
        };
        if blk.insns.is_empty() || blk.successors.is_empty() {
            return empty();
        }
        let (taken_st, post_term_st, term_raw, propagate_resume) = step_block_states(blk, st);
        let term_cond = (term_raw >> 28) & 0xF;
        let has_call_or_svc = blk
            .successors
            .iter()
            .any(|e| matches!(e.kind, EdgeKind::DirectCall | EdgeKind::IndirectCall | EdgeKind::Svc));
        if has_call_or_svc && propagate_resume && !blk.successors.iter().any(|e| e.kind == EdgeKind::Resume) {
            let ret_pc = blk.insns.last().unwrap().pc.wrapping_add(4);
            if pc_to_bi.contains_key(&ret_pc) || entry_to_idx.contains_key(&ret_pc) {
                return empty();
            }
        }
        for e in &blk.successors {
            match e.kind {
                EdgeKind::Return => {
                    has_exit = true;
                    if term_cond == 0xF {
                        return empty();
                    }
                    if matches!(term_raw & 0x0FFF_FFFF, 0x012F_FF1E | 0x01A0_F00E) {
                        intersect_state(
                            taken_st,
                            &mut g_ok,
                            &mut v_ok,
                            &mut g_dep_ok,
                            &mut v_dep_ok,
                            &mut sp_ok,
                        );
                    } else if (term_raw & 0x0FFF_A000) == 0x08BD_8000 {
                        // POP{cond} {..., pc}
                        let rmask = term_raw & 0xFFFF;
                        let cnt = rmask.count_ones() as i32;
                        if let Some(d) = taken_st.sp_delta {
                            if d.checked_add(cnt * 4) != Some(0) {
                                sp_ok = false;
                            }
                            let mut off = d;
                            let mut popped_off: [Option<i32>; 8] = [None; 8];
                            for r in 0..16usize {
                                if (rmask & (1u32 << r)) != 0 {
                                    if (4..=11).contains(&r) {
                                        popped_off[r - 4] = Some(off);
                                    }
                                    off += 4;
                                }
                            }
                            for r in 4..=11usize {
                                let res = if let Some(poff) = popped_off[r - 4] {
                                    match taken_st.g[r - 4] {
                                        RegState::OnStack { off: s_off, stack_dep, .. } if s_off == poff => {
                                            Some(stack_dep)
                                        }
                                        _ => None,
                                    }
                                } else {
                                    in_reg_dep(taken_st.g[r - 4])
                                };
                                match res {
                                    Some(false) => {}
                                    Some(true) => {
                                        g_ok &= !(1u16 << r);
                                    }
                                    None => {
                                        g_ok &= !(1u16 << r);
                                        g_dep_ok &= !(1u16 << r);
                                    }
                                }
                            }
                        } else {
                            sp_ok = false;
                            for r in 4..=11usize {
                                if (rmask & (1u32 << r)) != 0 {
                                    g_ok &= !(1u16 << r);
                                    g_dep_ok &= !(1u16 << r);
                                } else {
                                    match in_reg_dep(taken_st.g[r - 4]) {
                                        Some(false) => {}
                                        Some(true) => {
                                            g_ok &= !(1u16 << r);
                                        }
                                        None => {
                                            g_ok &= !(1u16 << r);
                                            g_dep_ok &= !(1u16 << r);
                                        }
                                    }
                                }
                            }
                        }
                        for l in 16..32usize {
                            match in_reg_dep(taken_st.v[l - 16]) {
                                Some(false) => {}
                                Some(true) => {
                                    v_ok &= !(1u32 << l);
                                }
                                None => {
                                    v_ok &= !(1u32 << l);
                                    v_dep_ok &= !(1u32 << l);
                                }
                            }
                        }
                    } else if (term_raw & 0x0FFF_F000) == 0x049D_F000 && (term_raw & 0xFFF) >= 4 {
                        // LDR{cond} pc, [sp], #imm
                        let imm = (term_raw & 0xFFF) as i32;
                        let mut adj_st = taken_st;
                        adj_st.sp_delta = taken_st.sp_delta.and_then(|d| d.checked_add(imm));
                        intersect_state(
                            adj_st,
                            &mut g_ok,
                            &mut v_ok,
                            &mut g_dep_ok,
                            &mut v_dep_ok,
                            &mut sp_ok,
                        );
                    } else if (term_raw & 0x0FFF_F000) == 0x059D_F000 {
                        // LDR{cond} pc, [sp, #imm]
                        intersect_state(
                            taken_st,
                            &mut g_ok,
                            &mut v_ok,
                            &mut g_dep_ok,
                            &mut v_dep_ok,
                            &mut sp_ok,
                        );
                    } else {
                        return empty();
                    }
                }
                EdgeKind::IndirectBranch => {
                    // Stack-pop returns (`LDR{cond} pc, [sp], #imm` / `LDR{cond} pc, [sp, #imm]`)
                    // return directly; non-writeback indirect tail jumps (`BX Rm`, `MOV pc, op2`,
                    // `LDR pc, [rn, #±imm]`) are verified against `taken_st` and intersected with
                    // `(ind_g, ind_v)` in the outer greatest fixed-point (`has_ind_tail = true`).
                    let is_bx = term_cond != 0xF && (term_raw & 0x0FFF_FFF0) == 0x012F_FF10;
                    let is_mov_pc = term_cond != 0xF
                        && (term_raw & 0x0C00_0000) == 0
                        && ((term_raw >> 21) & 0xF) == 0xD
                        && ((term_raw >> 12) & 0xF) == 15
                        && (term_raw & (1 << 20)) == 0
                        && ((term_raw & (1 << 25)) != 0 || (term_raw & 0x90) != 0x90);
                    let is_ldr_pc_imm_nowb = term_cond != 0xF
                        && (term_raw & 0x0D70_F000) == 0x0510_F000
                        && ((term_raw >> 16) & 0xF) != 13;
                    if term_cond != 0xF && (term_raw & 0x0FFF_F000) == 0x049D_F000 && (term_raw & 0xFFF) >= 4 {
                        has_exit = true;
                        let imm = (term_raw & 0xFFF) as i32;
                        let mut adj_st = taken_st;
                        adj_st.sp_delta = taken_st.sp_delta.and_then(|d| d.checked_add(imm));
                        intersect_state(
                            adj_st,
                            &mut g_ok,
                            &mut v_ok,
                            &mut g_dep_ok,
                            &mut v_dep_ok,
                            &mut sp_ok,
                        );
                    } else if term_cond != 0xF && (term_raw & 0x0FFF_F000) == 0x059D_F000 {
                        has_exit = true;
                        intersect_state(
                            taken_st,
                            &mut g_ok,
                            &mut v_ok,
                            &mut g_dep_ok,
                            &mut v_dep_ok,
                            &mut sp_ok,
                        );
                    } else if is_bx || is_mov_pc || is_ldr_pc_imm_nowb {
                        has_exit = true;
                        has_ind_tail = true;
                        intersect_state(
                            taken_st,
                            &mut g_ok,
                            &mut v_ok,
                            &mut g_dep_ok,
                            &mut v_dep_ok,
                            &mut sp_ok,
                        );
                    } else {
                        return empty();
                    }
                }
                EdgeKind::Branch | EdgeKind::Fallthrough | EdgeKind::Resume | EdgeKind::SwitchCase => {
                    if matches!(e.kind, EdgeKind::Resume | EdgeKind::Fallthrough) && !propagate_resume {
                        continue;
                    }
                    let Some(t) = e.target else {
                        return empty();
                    };
                    if !pc_to_bi.contains_key(&t) {
                        if matches!(e.kind, EdgeKind::Branch | EdgeKind::Fallthrough)
                            && !external_entries.contains(&t)
                        {
                            if let Some(&ti) = entry_to_idx.get(&t) {
                                if ind_pres_enabled
                                    && asm_entries.contains(&t)
                                    && !returns_entry_lr.contains(&t)
                                {
                                    // Tail call to `force_branch_returns` callee never returns `w0 == 0`.
                                    continue;
                                }
                                has_exit = true;
                                let tail_st = if e.kind == EdgeKind::Fallthrough {
                                    post_term_st
                                } else {
                                    taken_st
                                };
                                intersect_state(
                                    tail_st,
                                    &mut g_ok,
                                    &mut v_ok,
                                    &mut g_dep_ok,
                                    &mut v_dep_ok,
                                    &mut sp_ok,
                                );
                                if !tail_deps.contains(&ti) {
                                    tail_deps.push(ti);
                                }
                                continue;
                            }
                        }
                        return empty();
                    }
                }
                EdgeKind::DirectCall => {
                    if let Some(t) = e.target {
                        if !external_entries.contains(&t) {
                            if let Some(&ci) = entry_to_idx.get(&t) {
                                if !(ind_pres_enabled
                                    && asm_entries.contains(&t)
                                    && !returns_entry_lr.contains(&t))
                                    && !call_deps.contains(&ci)
                                {
                                    call_deps.push(ci);
                                }
                            }
                        }
                    }
                }
                EdgeKind::IndirectCall => {
                    has_ind_call_dep = true;
                }
                EdgeKind::Svc | EdgeKind::Unknown => {}
                _ => return empty(),
            }
        }
    }
    if !has_exit {
        // Every reachable path exits via non-`w0 == 0` flows (unconditional SVC,
        // `force_branch_returns` callee, Unknown, or infinite loop), so preservation on
        // `w0 == 0` returns holds vacuously.
        return StackPreservedInfo {
            gprs: 0x2FF0,
            vfp: 0xFFFF_0000,
            call_dep_gprs: 0x2FF0,
            call_dep_vfp: 0xFFFF_0000,
            tail_deps: Vec::new(),
            has_ind_tail: false,
            call_deps: Vec::new(),
            has_ind_call_dep: false,
        };
    }
    let sp_bit = if sp_ok { 1u16 << 13 } else { 0 };
    StackPreservedInfo {
        gprs: g_ok | sp_bit,
        vfp: v_ok,
        call_dep_gprs: g_dep_ok | sp_bit,
        call_dep_vfp: v_dep_ok,
        tail_deps,
        has_ind_tail,
        call_deps,
        has_ind_call_dep,
    }
}

struct LrVerifyInfo {
    verified: bool,
    tail_deps: Vec<usize>,
}

/// CG1a: Forward dataflow verifier proving that every normal return (`FlowKind::Returned`)
/// of `func` transfers control to the `r14` (`lr`) value present at `func.entry` (assuming
/// compiled tail targets satisfy the same invariant). Handles pure leaves, CTR SVC wrappers,
/// multi-step prologues, shrink-wrapped prologues (`Vec3::normalize`, `memcpy`, DSP reverb),
/// post-`POP {..., lr}` tail work, `STR/LDR lr, [sp, #imm]`, and direct/fallthrough/indirect
/// tail calls.
fn verify_returns_entry_lr(
    func: &IrFunction,
    external_entries: &FxHashSet<u32>,
    entry_to_idx: &FxHashMap<u32, usize>,
) -> LrVerifyInfo {
    let fail = || LrVerifyInfo {
        verified: false,
        tail_deps: Vec::new(),
    };
    if external_entries.contains(&func.entry) || func.blocks.is_empty() {
        return fail();
    }
    let nb = func.blocks.len();
    let mut pc_to_bi: FxHashMap<u32, usize> = fx_map_cap(nb);
    for (bi, blk) in func.blocks.iter().enumerate() {
        pc_to_bi.insert(blk.pc, bi);
    }
    let Some(&entry_bi) = pc_to_bi.get(&func.entry) else {
        return fail();
    };

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum LrState {
        InReg { sp_delta: i32 },
        OnStack { sp_delta: i32, lr_off: i32, lr_in_reg: bool },
        Top,
    }
    fn join(a: LrState, b: LrState) -> LrState {
        if a == b {
            return a;
        }
        match (a, b) {
            (
                LrState::OnStack { sp_delta: d1, lr_off: o1, lr_in_reg: r1 },
                LrState::OnStack { sp_delta: d2, lr_off: o2, lr_in_reg: r2 },
            ) if d1 == d2 && o1 == o2 => LrState::OnStack {
                sp_delta: d1,
                lr_off: o1,
                lr_in_reg: r1 && r2,
            },
            _ => LrState::Top,
        }
    }
    fn has_lr_in_reg(st: LrState) -> bool {
        matches!(st, LrState::InReg { .. } | LrState::OnStack { lr_in_reg: true, .. })
    }
    fn kill_stack_slot(st: LrState) -> LrState {
        match st {
            LrState::OnStack { sp_delta, lr_in_reg: true, .. } => LrState::InReg { sp_delta },
            LrState::OnStack { lr_in_reg: false, .. } => LrState::Top,
            other => other,
        }
    }
    fn kill_lr_reg(st: LrState) -> LrState {
        match st {
            LrState::InReg { .. } => LrState::Top,
            LrState::OnStack { sp_delta, lr_off, .. } => {
                LrState::OnStack { sp_delta, lr_off, lr_in_reg: false }
            }
            LrState::Top => LrState::Top,
        }
    }
    fn step_insn(st: LrState, raw: u32, is_call_or_ctrl_term: bool) -> LrState {
        if st == LrState::Top {
            return LrState::Top;
        }
        let cond = (raw >> 28) & 0xF;
        if cond == 0xF {
            // Unconditional space: PLD/PLDW/PLI/CLREX/DMB/DSB/ISB do not modify SP or LR or stack.
            if is_prefetch(raw)
                || raw == 0xF57F_F01F
                || (raw & 0xFFFF_FFF0) == 0xF57F_F040
                || (raw & 0xFFFF_FFF0) == 0xF57F_F050
                || (raw & 0xFFFF_FFF0) == 0xF57F_F060
            {
                return st;
            }
            return LrState::Top;
        }
        // SVC never modifies sp, lr, or saved stack slots.
        if (raw & 0x0F00_0000) == 0x0F00_0000 {
            return st;
        }
        if cond == 0xE {
            // PUSH {regs} (STMDB sp!, {regs}, pc=0, sp=0)
            if (raw & 0xFFFF_A000) == 0xE92D_0000 && (raw & 0xFFFF) != 0 {
                let rmask = raw & 0xFFFF;
                let cnt = rmask.count_ones() as i32;
                let bytes = cnt * 4;
                return match st {
                    LrState::InReg { sp_delta } => {
                        let new_sp = sp_delta - bytes;
                        if (rmask & (1 << 14)) != 0 {
                            let below = (rmask & ((1 << 14) - 1)).count_ones() as i32;
                            LrState::OnStack {
                                sp_delta: new_sp,
                                lr_off: new_sp + below * 4,
                                lr_in_reg: true,
                            }
                        } else {
                            LrState::InReg { sp_delta: new_sp }
                        }
                    }
                    LrState::OnStack { sp_delta, lr_off, lr_in_reg } => {
                        let new_sp = sp_delta - bytes;
                        if sp_delta <= lr_off {
                            LrState::OnStack { sp_delta: new_sp, lr_off, lr_in_reg }
                        } else if lr_in_reg && (rmask & (1 << 14)) != 0 {
                            let below = (rmask & ((1 << 14) - 1)).count_ones() as i32;
                            LrState::OnStack {
                                sp_delta: new_sp,
                                lr_off: new_sp + below * 4,
                                lr_in_reg: true,
                            }
                        } else if lr_in_reg {
                            LrState::InReg { sp_delta: new_sp }
                        } else {
                            LrState::Top
                        }
                    }
                    LrState::Top => LrState::Top,
                };
            }
            // STR Rt, [sp, #-imm]! (pre-indexed decrement writeback, imm >= 4)
            if (raw & 0xFFFF_0000) == 0xE52D_0000 && (raw & 0xFFF) >= 4 {
                let rt = (raw >> 12) & 0xF;
                let imm = (raw & 0xFFF) as i32;
                return match st {
                    LrState::InReg { sp_delta } => {
                        let new_sp = sp_delta - imm;
                        if rt == 14 {
                            LrState::OnStack { sp_delta: new_sp, lr_off: new_sp, lr_in_reg: true }
                        } else {
                            LrState::InReg { sp_delta: new_sp }
                        }
                    }
                    LrState::OnStack { sp_delta, lr_off, lr_in_reg } => {
                        let new_sp = sp_delta - imm;
                        if sp_delta <= lr_off {
                            LrState::OnStack { sp_delta: new_sp, lr_off, lr_in_reg }
                        } else if lr_in_reg && rt == 14 {
                            LrState::OnStack { sp_delta: new_sp, lr_off: new_sp, lr_in_reg: true }
                        } else if lr_in_reg {
                            LrState::InReg { sp_delta: new_sp }
                        } else {
                            LrState::Top
                        }
                    }
                    LrState::Top => LrState::Top,
                };
            }
            // VPUSH {s/d...}
            if (raw & 0xFFBF_0E00) == 0xED2D_0A00 {
                let words = (raw & 0xFF) as i32;
                if words > 0 {
                    let bytes = words * 4;
                    return match st {
                        LrState::InReg { sp_delta } => LrState::InReg { sp_delta: sp_delta - bytes },
                        LrState::OnStack { sp_delta, lr_off, lr_in_reg } => {
                            let new_sp = sp_delta - bytes;
                            if sp_delta <= lr_off {
                                LrState::OnStack { sp_delta: new_sp, lr_off, lr_in_reg }
                            } else if lr_in_reg {
                                LrState::InReg { sp_delta: new_sp }
                            } else {
                                LrState::Top
                            }
                        }
                        LrState::Top => LrState::Top,
                    };
                }
                return LrState::Top;
            }
            // SUB sp, sp, #imm
            if (raw & 0xFFFF_F000) == 0xE24D_D000 {
                let imm = (raw & 0xFF).rotate_right(((raw >> 8) & 0xF) * 2) as i32;
                return match st {
                    LrState::InReg { sp_delta } => LrState::InReg { sp_delta: sp_delta - imm },
                    LrState::OnStack { sp_delta, lr_off, lr_in_reg } => {
                        LrState::OnStack { sp_delta: sp_delta - imm, lr_off, lr_in_reg }
                    }
                    LrState::Top => LrState::Top,
                };
            }
            // ADD sp, sp, #imm
            if (raw & 0xFFFF_F000) == 0xE28D_D000 {
                let imm = (raw & 0xFF).rotate_right(((raw >> 8) & 0xF) * 2) as i32;
                return match st {
                    LrState::InReg { sp_delta } => LrState::InReg { sp_delta: sp_delta + imm },
                    LrState::OnStack { sp_delta, lr_off, lr_in_reg } => {
                        let new_sp = sp_delta + imm;
                        if new_sp <= lr_off {
                            LrState::OnStack { sp_delta: new_sp, lr_off, lr_in_reg }
                        } else if lr_in_reg {
                            LrState::InReg { sp_delta: new_sp }
                        } else {
                            LrState::Top
                        }
                    }
                    LrState::Top => LrState::Top,
                };
            }
            // POP {regs} without pc (LDMIA sp!, {regs}, pc=0, sp=0)
            if (raw & 0xFFFF_A000) == 0xE8BD_0000 && (raw & 0xFFFF) != 0 {
                let rmask = raw & 0xFFFF;
                let cnt = rmask.count_ones() as i32;
                let bytes = cnt * 4;
                let pops_lr = (rmask & (1 << 14)) != 0;
                return match st {
                    LrState::InReg { sp_delta } => {
                        if pops_lr { LrState::Top } else { LrState::InReg { sp_delta: sp_delta + bytes } }
                    }
                    LrState::OnStack { sp_delta, lr_off, lr_in_reg } => {
                        let new_sp = sp_delta + bytes;
                        let new_lr = if pops_lr {
                            let below = (rmask & ((1 << 14) - 1)).count_ones() as i32;
                            sp_delta + below * 4 == lr_off
                        } else {
                            lr_in_reg
                        };
                        if new_sp <= lr_off {
                            LrState::OnStack { sp_delta: new_sp, lr_off, lr_in_reg: new_lr }
                        } else if new_lr {
                            LrState::InReg { sp_delta: new_sp }
                        } else {
                            LrState::Top
                        }
                    }
                    LrState::Top => LrState::Top,
                };
            }
            // LDR Rt, [sp], #imm (post-indexed increment, rt != pc, rt != sp, imm >= 4)
            if (raw & 0xFFFF_0000) == 0xE49D_0000 && (raw & 0xFFF) >= 4 {
                let rt = (raw >> 12) & 0xF;
                if rt != 13 && rt != 15 {
                    let imm = (raw & 0xFFF) as i32;
                    return match st {
                        LrState::InReg { sp_delta } => {
                            if rt == 14 { LrState::Top } else { LrState::InReg { sp_delta: sp_delta + imm } }
                        }
                        LrState::OnStack { sp_delta, lr_off, lr_in_reg } => {
                            let new_sp = sp_delta + imm;
                            let new_lr = if rt == 14 { sp_delta == lr_off } else { lr_in_reg };
                            if new_sp <= lr_off {
                                LrState::OnStack { sp_delta: new_sp, lr_off, lr_in_reg: new_lr }
                            } else if new_lr {
                                LrState::InReg { sp_delta: new_sp }
                            } else {
                                LrState::Top
                            }
                        }
                        LrState::Top => LrState::Top,
                    };
                }
            }
            // VPOP {s/d...}
            if (raw & 0xFFBF_0E00) == 0xECBD_0A00 {
                let words = (raw & 0xFF) as i32;
                if words > 0 {
                    let bytes = words * 4;
                    return match st {
                        LrState::InReg { sp_delta } => LrState::InReg { sp_delta: sp_delta + bytes },
                        LrState::OnStack { sp_delta, lr_off, lr_in_reg } => {
                            let new_sp = sp_delta + bytes;
                            if new_sp <= lr_off {
                                LrState::OnStack { sp_delta: new_sp, lr_off, lr_in_reg }
                            } else if lr_in_reg {
                                LrState::InReg { sp_delta: new_sp }
                            } else {
                                LrState::Top
                            }
                        }
                        LrState::Top => LrState::Top,
                    };
                }
                return LrState::Top;
            }
            // STR lr, [sp, #imm] (unsigned positive offset)
            if (raw & 0xFFFF_F000) == 0xE58D_E000 {
                let imm = (raw & 0xFFF) as i32;
                if let LrState::InReg { sp_delta } = st {
                    return LrState::OnStack {
                        sp_delta,
                        lr_off: sp_delta + imm,
                        lr_in_reg: true,
                    };
                }
            }
            // LDR lr, [sp, #imm] (unsigned positive offset)
            if (raw & 0xFFFF_F000) == 0xE59D_E000 {
                let imm = (raw & 0xFFF) as i32;
                if let LrState::OnStack { sp_delta, lr_off, .. } = st {
                    return LrState::OnStack {
                        sp_delta,
                        lr_off,
                        lr_in_reg: sp_delta + imm == lr_off,
                    };
                }
            }
        }

        let (igr, igw, _, _, _) = insn_gpr_vfp_rw(raw);
        if (igw & (1 << 13)) != 0 {
            return LrState::Top;
        }
        let mut cur = st;
        if let LrState::OnStack { sp_delta, lr_off, .. } = cur {
            if (igr & (1 << 13)) != 0 && !check_sp_read_against_slot(raw, sp_delta, lr_off) {
                cur = kill_stack_slot(cur);
            }
        }
        if (igw & (1 << 14)) != 0 || is_call_or_ctrl_term {
            // Check if this instruction writes lr (or is a call, which overwrites lr)
            if (igw & (1 << 14)) != 0 {
                cur = kill_lr_reg(cur);
            }
        }
        if !is_call_or_ctrl_term {
            // Reject any non-terminal instruction that writes PC directly (except branches/switches handled as term).
            let top = (raw >> 26) & 3;
            let writes_pc = (raw & 0x0E10_8000) == 0x0810_8000
                || (raw & 0x0C10_F000) == 0x0410_F000
                || (top == 0 && ((raw >> 12) & 0xF) == 15 && !matches!((raw >> 21) & 0xF, 0x8..=0xB));
            if writes_pc {
                return LrState::Top;
            }
        }
        cur
    }

    // Forward dataflow over reachable blocks
    let mut in_state: Vec<Option<LrState>> = vec![None; nb];
    in_state[entry_bi] = Some(LrState::InReg { sp_delta: 0 });
    let mut work: Vec<usize> = vec![entry_bi];
    let mut in_work = vec![false; nb];
    in_work[entry_bi] = true;

    let mut tail_deps: Vec<usize> = Vec::new();
    let mut has_return_or_tail = false;

    while let Some(bi) = work.pop() {
        in_work[bi] = false;
        let blk = &func.blocks[bi];
        let mut st = in_state[bi].unwrap();
        if blk.insns.is_empty() {
            continue;
        }
        let n_insns = blk.insns.len();
        let has_ret = blk.successors.iter().any(|e| e.kind == EdgeKind::Return);
        let has_ind_br = blk.successors.iter().any(|e| e.kind == EdgeKind::IndirectBranch);
        let has_call = blk
            .successors
            .iter()
            .any(|e| matches!(e.kind, EdgeKind::DirectCall | EdgeKind::IndirectCall));
        let has_switch = blk.successors.iter().any(|e| e.kind == EdgeKind::SwitchCase);
        let has_ext_br = blk.successors.iter().any(|e| {
            e.kind == EdgeKind::Branch && e.target.map_or(true, |t| !pc_to_bi.contains_key(&t))
        });
        let term_is_ctrl = has_ret || has_ind_br || has_call || has_switch || has_ext_br
            || blk.successors.iter().any(|e| e.kind == EdgeKind::Branch);

        let body_len = if term_is_ctrl { n_insns - 1 } else { n_insns };
        let term_raw = blk.insns[n_insns - 1].raw;
        let term_cond = (term_raw >> 28) & 0xF;
        // Find the suffix after the last flag-writing instruction in the block:
        // across `[cond_region_start .. body_len]`, `term_cond` is invariant, so
        // ARMCC-interleaved conditional epilogue insns (`addeq sp; vldr; vpopeq; ldreq pc`)
        // execute strictly on the taken path (and inverse-cond insns strictly on fallthrough).
        let cond_region_start = if term_is_ctrl && !has_call && term_cond < 0xE {
            let mut s = body_len;
            while s > 0 && instruction_effects_raw(blk.insns[s - 1].raw).flag_writes == 0 {
                s -= 1;
            }
            s
        } else {
            body_len
        };
        for insn in &blk.insns[..cond_region_start] {
            st = step_insn(st, insn.raw, false);
        }
        let mut fallthrough_base_st = st;
        let mut taken_st = st;
        for insn in &blk.insns[cond_region_start..body_len] {
            let icond = (insn.raw >> 28) & 0xF;
            if icond == term_cond {
                taken_st = step_insn(taken_st, (insn.raw & 0x0FFF_FFFF) | 0xE000_0000, false);
            } else if icond == (term_cond ^ 1) {
                fallthrough_base_st =
                    step_insn(fallthrough_base_st, (insn.raw & 0x0FFF_FFFF) | 0xE000_0000, false);
            } else {
                taken_st = step_insn(taken_st, insn.raw, false);
                fallthrough_base_st = step_insn(fallthrough_base_st, insn.raw, false);
            }
        }

        // State right before terminator (taken_st for taken edges, post_term_st for fallthrough/resume)
        let pre_term_st = taken_st;
        let post_term_st = if !term_is_ctrl {
            fallthrough_base_st
        } else if has_call {
            // Calls overwrite r14; if OnStack with sp_delta <= lr_off, stack slot survives!
            let s0 = match fallthrough_base_st {
                LrState::OnStack { sp_delta, lr_off, .. } if sp_delta <= lr_off => {
                    LrState::OnStack { sp_delta, lr_off, lr_in_reg: false }
                }
                _ => LrState::Top,
            };
            // Conditional call (cond < 0xE) may also skip the call -> join with fallthrough_base_st
            if term_cond < 0xE {
                join(s0, fallthrough_base_st)
            } else {
                s0
            }
        } else {
            // For conditional return/branch, fallthrough skipped the cond_suffix and terminator!
            fallthrough_base_st
        };

        for e in &blk.successors {
            match e.kind {
                EdgeKind::Return => {
                    has_return_or_tail = true;
                    let cond = (term_raw >> 28) & 0xF;
                    if cond == 0xF {
                        return fail();
                    }
                    let ok = if matches!(term_raw & 0x0FFF_FFFF, 0x012F_FF1E | 0x01A0_F00E) {
                        has_lr_in_reg(pre_term_st)
                    } else if (term_raw & 0x0FFF_A000) == 0x08BD_8000 {
                        // POP{cond} {..., pc}
                        if let LrState::OnStack { sp_delta, lr_off, .. } = pre_term_st {
                            let rmask = term_raw & 0xFFFF;
                            let below = (rmask & ((1 << 15) - 1)).count_ones() as i32;
                            sp_delta + below * 4 == lr_off
                        } else {
                            false
                        }
                    } else if (term_raw & 0x0FFF_F000) == 0x049D_F000 && (term_raw & 0xFFF) >= 4 {
                        // LDR{cond} pc, [sp], #imm
                        matches!(pre_term_st, LrState::OnStack { sp_delta, lr_off, .. } if sp_delta == lr_off)
                    } else if (term_raw & 0x0FFF_F000) == 0x059D_F000 {
                        // LDR{cond} pc, [sp, #imm]
                        let imm = (term_raw & 0xFFF) as i32;
                        matches!(pre_term_st, LrState::OnStack { sp_delta, lr_off, .. } if sp_delta + imm == lr_off)
                    } else {
                        false
                    };
                    if !ok {
                        return fail();
                    }
                }
                EdgeKind::IndirectBranch => {
                    // BX Rm / MOV pc, Rm tail jump with r14 == entry_lr, OR `LDR{cond} pc, [sp], #imm`
                    // (which discovery tags as IndirectBranch) popping verified `lr_off`.
                    let cond = (term_raw >> 28) & 0xF;
                    let is_bx = cond != 0xF && (term_raw & 0x0FFF_FFF0) == 0x012F_FF10;
                    let is_mov_pc = cond != 0xF && (term_raw & 0x0FFF_FFF0) == 0x01A0_F000;
                    let is_ldr_pc_pop = cond != 0xF
                        && (term_raw & 0x0FFF_F000) == 0x049D_F000
                        && (term_raw & 0xFFF) >= 4;
                    let ok = if is_ldr_pc_pop {
                        matches!(pre_term_st, LrState::OnStack { sp_delta, lr_off, .. } if sp_delta == lr_off)
                    } else {
                        (is_bx || is_mov_pc) && has_lr_in_reg(pre_term_st)
                    };
                    if !ok {
                        return fail();
                    }
                    has_return_or_tail = true;
                }
                EdgeKind::Branch | EdgeKind::Fallthrough | EdgeKind::Resume | EdgeKind::SwitchCase => {
                    let Some(t) = e.target else {
                        // Unknown branch target -> emitter emits FlowKind::Branch(1), never Returned(0).
                        continue;
                    };
                    if let Some(&tbi) = pc_to_bi.get(&t) {
                        let edge_st = if e.kind == EdgeKind::Resume || e.kind == EdgeKind::Fallthrough {
                            post_term_st
                        } else {
                            pre_term_st
                        };
                        let next_st = match in_state[tbi] {
                            None => edge_st,
                            Some(old) => join(old, edge_st),
                        };
                        if in_state[tbi] != Some(next_st) {
                            in_state[tbi] = Some(next_st);
                            if !in_work[tbi] {
                                in_work[tbi] = true;
                                work.push(tbi);
                            }
                        }
                    } else if matches!(e.kind, EdgeKind::Branch | EdgeKind::Fallthrough) {
                        // External tail branch/fallthrough
                        if external_entries.contains(&t) {
                            // External target emits FlowKind::Branch(1), never Returned(0).
                            continue;
                        }
                        if let Some(&ti) = entry_to_idx.get(&t) {
                            // Compiled tail-call target: must have r14 == entry_lr!
                            let tail_st = if e.kind == EdgeKind::Fallthrough {
                                post_term_st
                            } else {
                                pre_term_st
                            };
                            if !has_lr_in_reg(tail_st) {
                                return fail();
                            }
                            if !tail_deps.contains(&ti) {
                                tail_deps.push(ti);
                            }
                            has_return_or_tail = true;
                        }
                        // Non-compiled target emits FlowKind::Branch(1), never Returned(0).
                    }
                }
                EdgeKind::DirectCall | EdgeKind::IndirectCall | EdgeKind::Svc | EdgeKind::Unknown => {}
                _ => return fail(),
            }
        }
    }

    // Re-verify all Return / external-tail exits after fixed point converged!
    for (bi, blk) in func.blocks.iter().enumerate() {
        let Some(mut st) = in_state[bi] else {
            continue;
        };
        if blk.insns.is_empty() {
            continue;
        }
        let n_insns = blk.insns.len();
        let has_ret = blk.successors.iter().any(|e| e.kind == EdgeKind::Return);
        let has_ind_br = blk.successors.iter().any(|e| e.kind == EdgeKind::IndirectBranch);
        let has_call = blk
            .successors
            .iter()
            .any(|e| matches!(e.kind, EdgeKind::DirectCall | EdgeKind::IndirectCall));
        let has_switch = blk.successors.iter().any(|e| e.kind == EdgeKind::SwitchCase);
        let has_ext_br = blk.successors.iter().any(|e| {
            e.kind == EdgeKind::Branch && e.target.map_or(true, |t| !pc_to_bi.contains_key(&t))
        });
        let term_is_ctrl = has_ret || has_ind_br || has_call || has_switch || has_ext_br
            || blk.successors.iter().any(|e| e.kind == EdgeKind::Branch);
        let body_len = if term_is_ctrl { n_insns - 1 } else { n_insns };
        let term_raw = blk.insns[n_insns - 1].raw;
        let term_cond = (term_raw >> 28) & 0xF;
        let cond_region_start = if term_is_ctrl && !has_call && term_cond < 0xE {
            let mut s = body_len;
            while s > 0 && instruction_effects_raw(blk.insns[s - 1].raw).flag_writes == 0 {
                s -= 1;
            }
            s
        } else {
            body_len
        };
        for insn in &blk.insns[..cond_region_start] {
            st = step_insn(st, insn.raw, false);
        }
        let mut fallthrough_st = st;
        let mut taken_st = st;
        for insn in &blk.insns[cond_region_start..body_len] {
            let icond = (insn.raw >> 28) & 0xF;
            if icond == term_cond {
                taken_st = step_insn(taken_st, (insn.raw & 0x0FFF_FFFF) | 0xE000_0000, false);
            } else if icond == (term_cond ^ 1) {
                fallthrough_st =
                    step_insn(fallthrough_st, (insn.raw & 0x0FFF_FFFF) | 0xE000_0000, false);
            } else {
                taken_st = step_insn(taken_st, insn.raw, false);
                fallthrough_st = step_insn(fallthrough_st, insn.raw, false);
            }
        }
        for e in &blk.successors {
            match e.kind {
                EdgeKind::Return => {
                    let ok = if matches!(term_raw & 0x0FFF_FFFF, 0x012F_FF1E | 0x01A0_F00E) {
                        has_lr_in_reg(taken_st)
                    } else if (term_raw & 0x0FFF_A000) == 0x08BD_8000 {
                        if let LrState::OnStack { sp_delta, lr_off, .. } = taken_st {
                            let rmask = term_raw & 0xFFFF;
                            let below = (rmask & ((1 << 15) - 1)).count_ones() as i32;
                            sp_delta + below * 4 == lr_off
                        } else {
                            false
                        }
                    } else if (term_raw & 0x0FFF_F000) == 0x049D_F000 && (term_raw & 0xFFF) >= 4 {
                        matches!(taken_st, LrState::OnStack { sp_delta, lr_off, .. } if sp_delta == lr_off)
                    } else if (term_raw & 0x0FFF_F000) == 0x059D_F000 {
                        let imm = (term_raw & 0xFFF) as i32;
                        matches!(taken_st, LrState::OnStack { sp_delta, lr_off, .. } if sp_delta + imm == lr_off)
                    } else {
                        false
                    };
                    if !ok {
                        return fail();
                    }
                }
                EdgeKind::IndirectBranch => {
                    let cond = (term_raw >> 28) & 0xF;
                    let is_ldr_pc_pop = cond != 0xF
                        && (term_raw & 0x0FFF_F000) == 0x049D_F000
                        && (term_raw & 0xFFF) >= 4;
                    let ok = if is_ldr_pc_pop {
                        matches!(taken_st, LrState::OnStack { sp_delta, lr_off, .. } if sp_delta == lr_off)
                    } else {
                        has_lr_in_reg(taken_st)
                    };
                    if !ok {
                        return fail();
                    }
                }
                EdgeKind::Branch | EdgeKind::Fallthrough => {
                    if let Some(t) = e.target {
                        let check_st = if e.kind == EdgeKind::Fallthrough { fallthrough_st } else { taken_st };
                        if !pc_to_bi.contains_key(&t)
                            && !external_entries.contains(&t)
                            && entry_to_idx.contains_key(&t)
                            && !has_lr_in_reg(check_st)
                        {
                            return fail();
                        }
                    }
                }
                _ => {}
            }
        }
    }

    LrVerifyInfo {
        verified: has_return_or_tail,
        tail_deps,
    }
}

/// BB3: Conservative check for whether an ARM32 instruction can write guest memory.
/// Used to verify zero-other-write `PUSH {..., lr} ... POP {..., pc}` leaf functions.
fn insn_may_write_memory(raw: u32) -> bool {
    let cond = (raw >> 28) & 0xF;
    if cond == 0xF {
        return true;
    }
    let top = (raw >> 26) & 3;
    match top {
        0 => {
            if (raw & 0x0F00_00F0) == 0x0100_0090 {
                return true; // SWP / SWPB / LDREX* / STREX*
            }
            if (raw & 0x0E00_0090) == 0x0000_0090
                && (raw & 0x60) != 0
                && !matches!(raw & 0x0FF0_0090, 0x0100_0080 | 0x0120_0080 | 0x0140_0080 | 0x0160_0080)
            {
                return (raw & (1 << 20)) == 0 && (raw & 0x60) != 0x40; // STRH / STRD
            }
            false
        }
        1 => {
            if (raw & 0x0200_0010) == 0x0200_0010 {
                return false; // media / sat / pack / rev / divide
            }
            (raw & (1 << 20)) == 0 // STR / STRB
        }
        2 => (raw & 0x0200_0000) == 0 && (raw & (1 << 20)) == 0, // STM*
        _ => {
            if (raw & 0x0E00_0000) == 0x0C00_0000 {
                let core_pair = matches!(raw & 0x0FF0_0FD0, 0x0C40_0B10 | 0x0C50_0B10);
                !core_pair && (raw & (1 << 20)) == 0 // VSTR / VSTM / VPUSH / STC
            } else {
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{IrEdge, IrInsn};

    fn make_fn(entry: u32, blocks: Vec<IrBlock>) -> IrFunction {
        IrFunction {
            name: format!("fn_{entry:08x}"),
            entry,
            symbol: format!("ExecuteFunction_{entry:08X}"),
            blocks,
            dispatch_entries: vec![entry],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        }
    }

    #[test]
    fn test_cu1_forward_dataflow_stack_preserved_regs() {
        // 1. Shrink-wrapped prologue (`CMP r0, #0; BXEQ lr; PUSH {r4, r5, lr}; BLX r3; POP {r4, r5, pc}`):
        //    preserves r4, r5, sp even with BLX; does NOT preserve unsaved r6!
        let f_shrink = make_fn(
            0x0010_0000,
            vec![
                IrBlock {
                    pc: 0x0010_0000,
                    end_pc: 0x0010_0008,
                    insns: vec![
                        IrInsn { pc: 0x0010_0000, raw: 0xE350_0000 }, // cmp r0, #0
                        IrInsn { pc: 0x0010_0004, raw: 0x012F_FF1E }, // bxeq lr
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Return, site: 0x0010_0004, target: None, has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: 0x0010_0004, target: Some(0x0010_0008), has_cond: true },
                    ],
                },
                IrBlock {
                    pc: 0x0010_0008,
                    end_pc: 0x0010_0010,
                    insns: vec![
                        IrInsn { pc: 0x0010_0008, raw: 0xE92D_4030 }, // push {r4, r5, lr}
                        IrInsn { pc: 0x0010_000C, raw: 0xE12F_FF33 }, // blx r3
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::IndirectCall, site: 0x0010_000C, target: None, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: 0x0010_000C, target: Some(0x0010_0010), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: 0x0010_0010,
                    end_pc: 0x0010_0014,
                    insns: vec![
                        IrInsn { pc: 0x0010_0010, raw: 0xE8BD_8030 }, // pop {r4, r5, pc}
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: 0x0010_0010, target: None, has_cond: false }],
                },
            ],
        );

        // 2. Conditional epilogue (`PUSH {r4, lr}; SUB sp, #8; CMP r0, #0; ADDEQ sp, #8; POPEQ {r4, pc}; BLX r3; ADD sp, #8; POP {r4, pc}`)
        let f_condepi = make_fn(
            0x0010_0100,
            vec![
                IrBlock {
                    pc: 0x0010_0100,
                    end_pc: 0x0010_0114,
                    insns: vec![
                        IrInsn { pc: 0x0010_0100, raw: 0xE92D_4010 }, // push {r4, lr}
                        IrInsn { pc: 0x0010_0104, raw: 0xE24D_D008 }, // sub sp, sp, #8
                        IrInsn { pc: 0x0010_0108, raw: 0xE350_0000 }, // cmp r0, #0
                        IrInsn { pc: 0x0010_010C, raw: 0x028D_D008 }, // addeq sp, sp, #8
                        IrInsn { pc: 0x0010_0110, raw: 0x08BD_8010 }, // popeq {r4, pc}
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Return, site: 0x0010_0110, target: None, has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: 0x0010_0110, target: Some(0x0010_0114), has_cond: true },
                    ],
                },
                IrBlock {
                    pc: 0x0010_0114,
                    end_pc: 0x0010_0118,
                    insns: vec![IrInsn { pc: 0x0010_0114, raw: 0xE12F_FF33 }], // blx r3
                    successors: vec![
                        IrEdge { kind: EdgeKind::IndirectCall, site: 0x0010_0114, target: None, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: 0x0010_0114, target: Some(0x0010_0118), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: 0x0010_0118,
                    end_pc: 0x0010_0120,
                    insns: vec![
                        IrInsn { pc: 0x0010_0118, raw: 0xE28D_D008 }, // add sp, sp, #8
                        IrInsn { pc: 0x0010_011C, raw: 0xE8BD_8010 }, // pop {r4, pc}
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: 0x0010_011C, target: None, has_cond: false }],
                },
            ],
        );

        // 3. `LDR pc, [sp], #4` (IndirectBranch) + `STR/LDR [sp, #imm]` + `VSTR/VLDR s16, [sp, #imm]` across `SVC`
        let f_ldr_svc = make_fn(
            0x0010_0200,
            vec![
                IrBlock {
                    pc: 0x0010_0200,
                    end_pc: 0x0010_0214,
                    insns: vec![
                        IrInsn { pc: 0x0010_0200, raw: 0xE52D_E004 }, // str lr, [sp, #-4]!
                        IrInsn { pc: 0x0010_0204, raw: 0xE24D_D008 }, // sub sp, sp, #8
                        IrInsn { pc: 0x0010_0208, raw: 0xE58D_4000 }, // str r4, [sp, #0]
                        IrInsn { pc: 0x0010_020C, raw: 0xED8D_8A01 }, // vstr s16, [sp, #4]
                        IrInsn { pc: 0x0010_0210, raw: 0xEF00_002A }, // svc #0x2A
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Svc, site: 0x0010_0210, target: None, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: 0x0010_0210, target: Some(0x0010_0214), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: 0x0010_0214,
                    end_pc: 0x0010_0224,
                    insns: vec![
                        IrInsn { pc: 0x0010_0214, raw: 0xE59D_4000 }, // ldr r4, [sp, #0]
                        IrInsn { pc: 0x0010_0218, raw: 0xED9D_8A01 }, // vldr s16, [sp, #4]
                        IrInsn { pc: 0x0010_021C, raw: 0xE28D_D008 }, // add sp, sp, #8
                        IrInsn { pc: 0x0010_0220, raw: 0xE49D_F004 }, // ldr pc, [sp], #4
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::IndirectBranch, site: 0x0010_0220, target: None, has_cond: false }],
                },
            ],
        );

        // 4. Arbitrary `BX r3` tail jump MUST fail preservation (0 preserved GPRs)
        let f_bx_tail = make_fn(
            0x0010_0300,
            vec![IrBlock {
                pc: 0x0010_0300,
                end_pc: 0x0010_030C,
                insns: vec![
                    IrInsn { pc: 0x0010_0300, raw: 0xE92D_4010 }, // push {r4, lr}
                    IrInsn { pc: 0x0010_0304, raw: 0xE8BD_4010 }, // pop {r4, lr}
                    IrInsn { pc: 0x0010_0308, raw: 0xE12F_FF13 }, // bx r3
                ],
                successors: vec![IrEdge { kind: EdgeKind::IndirectBranch, site: 0x0010_0308, target: None, has_cond: false }],
            }],
        );

        // 5. Overwriting r4's saved stack slot (`STR r0, [sp, #0]`) kills r4 ONLY, keeping r5 and sp!
        let f_slot_clobber = make_fn(
            0x0010_0400,
            vec![
                IrBlock {
                    pc: 0x0010_0400,
                    end_pc: 0x0010_040C,
                    insns: vec![
                        IrInsn { pc: 0x0010_0400, raw: 0xE92D_4030 }, // push {r4, r5, lr}
                        IrInsn { pc: 0x0010_0404, raw: 0xE58D_0000 }, // str r0, [sp, #0] (clobbers r4 slot!)
                        IrInsn { pc: 0x0010_0408, raw: 0xE12F_FF33 }, // blx r3
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::IndirectCall, site: 0x0010_0408, target: None, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: 0x0010_0408, target: Some(0x0010_040C), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: 0x0010_040C,
                    end_pc: 0x0010_0410,
                    insns: vec![IrInsn { pc: 0x0010_040C, raw: 0xE8BD_8030 }], // pop {r4, r5, pc}
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: 0x0010_040C, target: None, has_cond: false }],
                },
            ],
        );

        // 6. Tail-call dependency split: caller saves r4 then tail-calls clobbering callee -> r4 NOT preserved!
        let f_clobber_callee = make_fn(
            0x0010_0500,
            vec![IrBlock {
                pc: 0x0010_0500,
                end_pc: 0x0010_0508,
                insns: vec![
                    IrInsn { pc: 0x0010_0500, raw: 0xE3A0_4001 }, // mov r4, #1
                    IrInsn { pc: 0x0010_0504, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: 0x0010_0504, target: None, has_cond: false }],
            }],
        );
        let f_tail_caller = make_fn(
            0x0010_0600,
            vec![IrBlock {
                pc: 0x0010_0600,
                end_pc: 0x0010_060C,
                insns: vec![
                    IrInsn { pc: 0x0010_0600, raw: 0xE92D_4030 }, // push {r4, r5, lr}
                    IrInsn { pc: 0x0010_0604, raw: 0xE8BD_4030 }, // pop {r4, r5, lr}
                    IrInsn { pc: 0x0010_0608, raw: 0xEAFF_FFBC }, // b 0x0010_0500
                ],
                successors: vec![IrEdge { kind: EdgeKind::Branch, site: 0x0010_0608, target: Some(0x0010_0500), has_cond: false }],
            }],
        );

        let funcs = vec![
            f_shrink,
            f_condepi,
            f_ldr_svc,
            f_bx_tail,
            f_slot_clobber,
            f_clobber_callee,
            f_tail_caller,
        ];
        let entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext = HashSet::new();
        let pinfo = compute_asm_program_info(&funcs, &ext, entries.clone());

        // f_clobber_callee + f_slot_clobber + f_tail_caller violate full 0x2FF0 and are placed in
        // `indirect_reject_entries`, unlocking full `(0x2FF0, 0xFFFF_0000)` indirect preservation
        // while keeping exact per-callee summaries for direct `BL` callers.
        assert_eq!(pinfo.indirect_preserved_gprs, 0x2FF0);
        assert_eq!(pinfo.indirect_preserved_vfp, 0xFFFF_0000);
        assert!(pinfo.indirect_reject_entries.contains(&0x0010_0400));
        assert!(pinfo.indirect_reject_entries.contains(&0x0010_0500));
        assert!(pinfo.indirect_reject_entries.contains(&0x0010_0600));
        assert!(!pinfo.indirect_reject_entries.contains(&0x0010_0000));
        assert!(!pinfo.indirect_reject_entries.contains(&0x0010_0300));

        let s_shrink = pinfo.callee_summaries[&0x0010_0000];
        assert_eq!(s_shrink.preserved_gprs, 0x2FF0);
        assert_eq!(s_shrink.preserved_vfp, 0xFFFF_0000);

        let s_condepi = pinfo.callee_summaries[&0x0010_0100];
        assert_eq!(s_condepi.preserved_gprs, 0x2FF0);
        assert_eq!(s_condepi.preserved_vfp, 0xFFFF_0000);

        let s_ldr_svc = pinfo.callee_summaries[&0x0010_0200];
        assert_eq!(s_ldr_svc.preserved_gprs, 0x2FF0);
        assert_eq!(s_ldr_svc.preserved_vfp, 0xFFFF_0000);

        let s_bx_tail = pinfo.callee_summaries[&0x0010_0300];
        assert_eq!(s_bx_tail.preserved_gprs, 0x2FF0);
        assert_eq!(s_bx_tail.preserved_vfp, 0xFFFF_0000);

        let s_clob = pinfo.callee_summaries[&0x0010_0400];
        assert_eq!(s_clob.preserved_gprs & (1 << 4), 0, "clobbered r4 stack slot");
        assert_eq!(s_clob.preserved_gprs, 0x2FE0);

        let s_tail = pinfo.callee_summaries[&0x0010_0600];
        assert_eq!(s_tail.preserved_gprs & (1 << 4), 0, "tail callee clobbers r4");
        assert_ne!(s_tail.preserved_gprs & (1 << 5), 0, "tail callee preserves r5");
        assert_ne!(s_tail.preserved_gprs & (1 << 13), 0, "tail callee preserves sp");

        // When `fast_indirect == false`, indirect targets are not closed under compiled entries.
        let pinfo_slow = compute_asm_program_info_ex(&funcs, &ext, &HashMap::new(), entries, false);
        assert_eq!(pinfo_slow.indirect_preserved_gprs, 0);
        assert_eq!(pinfo_slow.indirect_preserved_vfp, 0);
        assert!(pinfo_slow.indirect_reject_entries.is_empty());
        assert_eq!(pinfo_slow.callee_summaries[&0x0010_0300].preserved_gprs, 0);
        assert_eq!(
            pinfo_slow.callee_summaries[&0x0010_0000].preserved_gprs,
            (1 << 4) | (1 << 5) | (1 << 13)
        );
        assert_eq!(pinfo_slow.callee_summaries[&0x0010_0000].preserved_vfp, 0);
    }

    #[test]
    fn test_cy1_indirect_preserved_vfp_and_force_branch_exclusion() {
        let make_fn = |entry: u32, blocks: Vec<IrBlock>| IrFunction {
            entry,
            name: format!("fn_{entry:08x}"),
            symbol: format!("fn_{entry:08x}"),
            blocks,
            direct_calls: vec![],
            dispatch_entries: vec![entry],
            resume_entries: vec![],
            can_be_indirect_target: true,
        };
        // 1. Clean BLX caller pushing r4, lr (touches nothing else)
        let f_blx = make_fn(
            0x0020_0000,
            vec![
                IrBlock {
                    pc: 0x0020_0000,
                    end_pc: 0x0020_0008,
                    insns: vec![
                        IrInsn { pc: 0x0020_0000, raw: 0xE92D_4010 }, // push {r4, lr}
                        IrInsn { pc: 0x0020_0004, raw: 0xE12F_FF33 }, // blx r3
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::IndirectCall, site: 0x0020_0004, target: None, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: 0x0020_0004, target: Some(0x0020_0008), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: 0x0020_0008,
                    end_pc: 0x0020_000C,
                    insns: vec![IrInsn { pc: 0x0020_0008, raw: 0xE8BD_8010 }], // pop {r4, pc}
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: 0x0020_0008, target: None, has_cond: false }],
                },
            ],
        );
        // 2. Clean leaf clobbering ONLY s18 (`vmov.f32 s18, s0; bx lr`)
        let f_clob_s18 = make_fn(
            0x0020_0100,
            vec![IrBlock {
                pc: 0x0020_0100,
                end_pc: 0x0020_0108,
                insns: vec![
                    IrInsn { pc: 0x0020_0100, raw: 0xEEB0_9A40 }, // vmov.f32 s18, s0
                    IrInsn { pc: 0x0020_0104, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: 0x0020_0104, target: None, has_cond: false }],
            }],
        );
        // 3. Non-returns_entry_lr function (`mov r4, #1; mov lr, r0; bx lr`) -> force_branch_returns,
        // so it never returns `w0 == 0` and must NOT taint `indirect_preserved_gprs`.
        let f_non_lr = make_fn(
            0x0020_0200,
            vec![IrBlock {
                pc: 0x0020_0200,
                end_pc: 0x0020_020C,
                insns: vec![
                    IrInsn { pc: 0x0020_0200, raw: 0xE3A0_4001 }, // mov r4, #1
                    IrInsn { pc: 0x0020_0204, raw: 0xE1A0_E000 }, // mov lr, r0
                    IrInsn { pc: 0x0020_0208, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: 0x0020_0208, target: None, has_cond: false }],
            }],
        );
        let funcs = vec![f_blx, f_clob_s18, f_non_lr];
        let entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let pinfo = compute_asm_program_info(&funcs, &HashSet::new(), entries);
        assert!(!pinfo.returns_entry_lr.contains(&0x0020_0200));
        assert!(pinfo.indirect_reject_entries.contains(&0x0020_0100));
        assert!(!pinfo.indirect_reject_entries.contains(&0x0020_0000));
        assert_eq!(pinfo.indirect_preserved_gprs, 0x2FF0);
        assert_eq!(pinfo.indirect_preserved_vfp, 0xFFFF_0000);
        assert_eq!(pinfo.callee_summaries[&0x0020_0000].preserved_gprs, 0x2FF0);
        assert_eq!(pinfo.callee_summaries[&0x0020_0000].preserved_vfp, 0xFFFF_0000);
        assert_eq!(pinfo.callee_summaries[&0x0020_0100].preserved_vfp, 0xFFFF_0000 & !(1u32 << 18));
    }
}

