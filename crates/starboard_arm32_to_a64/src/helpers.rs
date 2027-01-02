//! Direct AArch64 machine-code emitters for:
//! 1. Shard-local cold helpers (`rc_rd8/16/32/64`, `rd8/16/32/64`, `wr8/16/32/64`,
//!    `ldm`, `stm`, `vfp0/1/2`) + hi16 trampolines.
//! 2. Fast-ABI indirect dispatch & outer-loop helpers (`sm3dl_afast_indirect`,
//!    `sm3dl_afast_tail_indirect`, `sm3dl_afast_run_loop`, `sm3dl_afast_call_one`).
//!
//! All emitted directly into `A64ObjectBuilder` with full DWARF `.cfi_*` unwinding.

use std::collections::BTreeMap;

use starboard_a64_elf::fxhash::{fx_map, FxHashMap};

use starboard_a64_elf::builder::{A64ObjectBuilder, LabelId, SymId};
use starboard_a64_elf::elf64::{SHF_ALLOC, SHF_EXECINSTR};
use starboard_a64_elf::encode::ShiftKind;

use crate::abi::*;
use crate::emit_ops::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ShardHelper {
    RcRd8,
    RcRd16,
    RcRd32,
    RcRd64,
    RcRd8Fast,
    RcRd16Fast,
    RcRd32Fast,
    RcRd64Fast,
    TryRd8,
    TryRd16,
    TryRd32,
    TryRd8Fast,
    TryRd16Fast,
    TryRd32Fast,
    TryWr8,
    TryWr16,
    TryWr32,
    Rd8,
    Rd16,
    Rd32,
    Rd64,
    Wr8,
    Wr16,
    Wr32,
    Wr64,
    Ldm,
    Stm,
    Vldm,
    Vstm,
    ZaSqrt,
    ZaMul,
    ZaAdd,
    ZaSub,
    ZaDiv,
    ZaVmla,
    ZaVmls,
    Vfp0,
    Vfp1,
    Vfp2,
    Blim,
    WtlbResolve,
    WtlbResolveStamp,
}

impl ShardHelper {
    fn try_fallback(self) -> Option<ShardHelper> {
        match self {
            Self::TryRd8 | Self::TryRd8Fast => Some(Self::Rd8),
            Self::TryRd16 | Self::TryRd16Fast => Some(Self::Rd16),
            Self::TryRd32 | Self::TryRd32Fast => Some(Self::Rd32),
            Self::TryWr8 => Some(Self::Wr8),
            Self::TryWr16 => Some(Self::Wr16),
            Self::TryWr32 => Some(Self::Wr32),
            _ => None,
        }
    }

    pub const fn short_name(self) -> &'static str {
        match self {
            Self::RcRd8 => "rc_rd8",
            Self::RcRd16 => "rc_rd16",
            Self::RcRd32 => "rc_rd32",
            Self::RcRd64 => "rc_rd64",
            Self::RcRd8Fast => "rc_rd8f",
            Self::RcRd16Fast => "rc_rd16f",
            Self::RcRd32Fast => "rc_rd32f",
            Self::RcRd64Fast => "rc_rd64f",
            Self::TryRd8 => "try_rd8",
            Self::TryRd16 => "try_rd16",
            Self::TryRd32 => "try_rd32",
            Self::TryRd8Fast => "try_rd8f",
            Self::TryRd16Fast => "try_rd16f",
            Self::TryRd32Fast => "try_rd32f",
            Self::TryWr8 => "try_wr8",
            Self::TryWr16 => "try_wr16",
            Self::TryWr32 => "try_wr32",
            Self::Rd8 => "rd8",
            Self::Rd16 => "rd16",
            Self::Rd32 => "rd32",
            Self::Rd64 => "rd64",
            Self::Wr8 => "wr8",
            Self::Wr16 => "wr16",
            Self::Wr32 => "wr32",
            Self::Wr64 => "wr64",
            Self::Ldm => "ldm",
            Self::Stm => "stm",
            Self::Vldm => "vldm",
            Self::Vstm => "vstm",
            Self::ZaSqrt => "za_sqrt",
            Self::ZaMul => "za_mul",
            Self::ZaAdd => "za_add",
            Self::ZaSub => "za_sub",
            Self::ZaDiv => "za_div",
            Self::ZaVmla => "za_vmla",
            Self::ZaVmls => "za_vmls",
            Self::Vfp0 => "vfp0",
            Self::Vfp1 => "vfp1",
            Self::Vfp2 => "vfp2",
            Self::Blim => "blim",
            Self::WtlbResolve => "wtlb",
            Self::WtlbResolveStamp => "wtlb_st",
        }
    }
}

/// Tracks which shard-local helpers (and `(helper, hi16)` PC-prefix stubs) are
/// actually called by functions in the current shard, allocating stable `LabelId`s
/// on first demand.
pub struct ShardHelperTable {
    pub labels: BTreeMap<ShardHelper, LabelId>,
    pub hi16_labels: BTreeMap<(ShardHelper, u16), LabelId>,
    sym_cache: FxHashMap<&'static str, SymId>,
}

impl ShardHelperTable {
    pub fn new() -> Self {
        Self {
            labels: BTreeMap::new(),
            hi16_labels: BTreeMap::new(),
            sym_cache: fx_map(),
        }
    }

    pub fn get_or_alloc(&mut self, b: &mut A64ObjectBuilder, h: ShardHelper) -> LabelId {
        if let Some(fb) = h.try_fallback() {
            let _ = self.labels.entry(fb).or_insert_with(|| b.new_label());
        }
        *self.labels.entry(h).or_insert_with(|| b.new_label())
    }

    pub fn get_or_alloc_hi16(&mut self, b: &mut A64ObjectBuilder, h: ShardHelper, hi16: u16) -> LabelId {
        let _ = self.get_or_alloc(b, h);
        *self.hi16_labels.entry((h, hi16)).or_insert_with(|| b.new_label())
    }

    fn sym(&mut self, b: &mut A64ObjectBuilder, name: &'static str) -> SymId {
        *self.sym_cache.entry(name).or_insert_with(|| b.intern_sym(name))
    }

    /// Emit all referenced shard-local helpers directly into the current `.text` section,
    /// giving every helper and hi16 trampoline a local `STT_FUNC` ELF symbol so `objdump`
    /// and sample profilers attribute helper calls cleanly instead of blaming the last function.
    pub fn emit_all(
        &mut self,
        b: &mut A64ObjectBuilder,
        shard_idx: usize,
        sample_profile: bool,
        abi_version: u32,
    ) {
        if self.labels.is_empty() {
            return;
        }
        let abi_v4 = abi_version >= 4;
        b.align(4);

        let sp = if sample_profile {
            Some(SampleSyms {
                pc: self.sym(b, "gSm3dlAotSamplePc"),
                counts: self.sym(b, "gSm3dlAotHelperCounts"),
                fn_slow: self.sym(b, "gSm3dlAotFnSlow"),
            })
        } else {
            None
        };

        let keys: Vec<(ShardHelper, LabelId)> = self.labels.iter().map(|(&k, &v)| (k, v)).collect();
        let hi16_all: Vec<((ShardHelper, u16), LabelId)> =
            self.hi16_labels.iter().map(|(&k, &v)| (k, v)).collect();

        for (h, lbl) in keys {
            // Emit any hi16 prefix trampolines right before this helper
            for &((hh, hi16), hlbl) in &hi16_all {
                if hh == h {
                    let tsym = b.define_local_func_sym(&format!(
                        "sm3dl_hlp_s{shard_idx:02}_{}_hi{hi16:04x}",
                        h.short_name()
                    ));
                    b.bind(hlbl);
                    b.movk_w(3, hi16 as u32, 16);
                    b.b_lbl(lbl);
                    b.end_sym_size(tsym);
                }
            }
            let hsym = b.define_local_func_sym(&format!(
                "sm3dl_hlp_s{shard_idx:02}_{}",
                h.short_name()
            ));
            match h {
                ShardHelper::RcRd8 => emit_rc_rd(b, lbl, 1, false, sp, abi_v4),
                ShardHelper::RcRd16 => emit_rc_rd(b, lbl, 2, false, sp, abi_v4),
                ShardHelper::RcRd32 => emit_rc_rd(b, lbl, 4, false, sp, abi_v4),
                ShardHelper::RcRd64 => emit_rc_rd(b, lbl, 8, false, sp, abi_v4),
                ShardHelper::RcRd8Fast => emit_rc_rd(b, lbl, 1, true, sp, abi_v4),
                ShardHelper::RcRd16Fast => emit_rc_rd(b, lbl, 2, true, sp, abi_v4),
                ShardHelper::RcRd32Fast => emit_rc_rd(b, lbl, 4, true, sp, abi_v4),
                ShardHelper::RcRd64Fast => emit_rc_rd(b, lbl, 8, true, sp, abi_v4),
                ShardHelper::TryRd8 => emit_try_rd(b, lbl, 1, false, self.labels[&ShardHelper::Rd8], abi_v4),
                ShardHelper::TryRd16 => emit_try_rd(b, lbl, 2, false, self.labels[&ShardHelper::Rd16], abi_v4),
                ShardHelper::TryRd32 => emit_try_rd(b, lbl, 4, false, self.labels[&ShardHelper::Rd32], abi_v4),
                ShardHelper::TryRd8Fast => emit_try_rd(b, lbl, 1, true, self.labels[&ShardHelper::Rd8], abi_v4),
                ShardHelper::TryRd16Fast => emit_try_rd(b, lbl, 2, true, self.labels[&ShardHelper::Rd16], abi_v4),
                ShardHelper::TryRd32Fast => emit_try_rd(b, lbl, 4, true, self.labels[&ShardHelper::Rd32], abi_v4),
                ShardHelper::TryWr8 => emit_try_wr(b, lbl, 1, self.labels[&ShardHelper::Wr8]),
                ShardHelper::TryWr16 => emit_try_wr(b, lbl, 2, self.labels[&ShardHelper::Wr16]),
                ShardHelper::TryWr32 => emit_try_wr(b, lbl, 4, self.labels[&ShardHelper::Wr32]),
                ShardHelper::Rd8 => {
                    let s = self.sym(b, "sm3dl_asm_read8");
                    emit_rd_n(b, lbl, s, sp, abi_v4);
                }
                ShardHelper::Rd16 => {
                    let s = self.sym(b, "sm3dl_asm_read16");
                    emit_rd_n(b, lbl, s, sp, abi_v4);
                }
                ShardHelper::Rd32 => {
                    let s = self.sym(b, "sm3dl_asm_read32");
                    emit_rd_n(b, lbl, s, sp, abi_v4);
                }
                ShardHelper::Rd64 => {
                    let s = self.sym(b, "sm3dl_asm_read64");
                    emit_rd64(b, lbl, s, sp, abi_v4);
                }
                ShardHelper::Wr8 => {
                    let s = self.sym(b, "sm3dl_asm_write8");
                    emit_wr_n(b, lbl, s, sp, abi_v4);
                }
                ShardHelper::Wr16 => {
                    let s = self.sym(b, "sm3dl_asm_write16");
                    emit_wr_n(b, lbl, s, sp, abi_v4);
                }
                ShardHelper::Wr32 => {
                    let s = self.sym(b, "sm3dl_asm_write32");
                    emit_wr_n(b, lbl, s, sp, abi_v4);
                }
                ShardHelper::Wr64 => {
                    let s = self.sym(b, "sm3dl_asm_write64");
                    emit_wr64(b, lbl, s, sp, abi_v4);
                }
                ShardHelper::Ldm => {
                    let s = self.sym(b, "sm3dl_asm_ldm");
                    emit_ldm(b, lbl, s, sp, abi_v4);
                }
                ShardHelper::Stm => {
                    let s = self.sym(b, "sm3dl_asm_stm");
                    emit_stm(b, lbl, s, sp, abi_v4);
                }
                ShardHelper::Vldm => emit_vldm_fast(b, lbl, abi_v4),
                ShardHelper::Vstm => emit_vstm_fast(b, lbl, abi_v4),
                ShardHelper::ZaSqrt => emit_za_sqrt(b, lbl, sp),
                ShardHelper::ZaMul => emit_za_mul(b, lbl, sp),
                ShardHelper::ZaAdd => emit_za_add_sub(b, lbl, true, sp),
                ShardHelper::ZaSub => emit_za_add_sub(b, lbl, false, sp),
                ShardHelper::ZaDiv => emit_za_div(b, lbl, sp),
                ShardHelper::ZaVmla => emit_za_vmla_vmls(b, lbl, true, sp),
                ShardHelper::ZaVmls => emit_za_vmla_vmls(b, lbl, false, sp),
                ShardHelper::Vfp0 => {
                    let s = self.sym(b, if abi_v4 { "sm3dl_asm_v4_exec_vfp" } else { "sm3dl_asm_exec_vfp" });
                    emit_vfp_helper(b, lbl, s, 0, sp, abi_v4);
                }
                ShardHelper::Vfp1 => {
                    let s = self.sym(b, if abi_v4 { "sm3dl_asm_v4_exec_vfp" } else { "sm3dl_asm_exec_vfp" });
                    emit_vfp_helper(b, lbl, s, 1, sp, abi_v4);
                }
                ShardHelper::Vfp2 => {
                    let s = self.sym(b, if abi_v4 { "sm3dl_asm_v4_exec_vfp" } else { "sm3dl_asm_exec_vfp" });
                    emit_vfp_helper(b, lbl, s, 2, sp, abi_v4);
                }
                ShardHelper::Blim => emit_blim_helper(b, lbl, abi_v4),
                ShardHelper::WtlbResolve => emit_wtlb_resolve(b, lbl),
                ShardHelper::WtlbResolveStamp => emit_wtlb_resolve_stamp(b, lbl),
            }
            b.end_sym_size(hsym);
        }
    }
}

#[derive(Clone, Copy)]
struct SampleSyms {
    pc: SymId,
    counts: SymId,
    fn_slow: SymId,
}

fn emit_sp_inc(b: &mut A64ObjectBuilder, counts: SymId, slot: u32, rx: u32, ry: u32) {
    b.adrp_sym(rx, counts);
    b.add_lo12_sym(rx, rx, counts);
    b.ldr_x(ry, rx, slot * 8);
    b.add_x_imm(ry, ry, 1);
    b.str_x(ry, rx, slot * 8);
}

/// Increment `gSm3dlAotFnSlow[(w10 >> 2) & 0x3FFF].Counts[fn_slot]`.
/// Input: `w10` = caller entry PC (zero-extended in `x10`). Clobbers `x9, x11`.
fn emit_sp_fn_inc(b: &mut A64ObjectBuilder, fn_slow: SymId, fn_slot: u32) {
    let hit = b.new_label();
    let skip = b.new_label();
    b.ubfx_x(11, 10, 2, 14);
    b.adrp_sym(9, fn_slow);
    b.add_lo12_sym(9, 9, fn_slow);
    b.add_x_lsl(9, 9, 11, 6);
    b.ldr_w(11, 9, 0);
    b.cbz_lbl(0, 11, hit);
    b.cmp_w(11, 10);
    b.b_cond_lbl(CC_NE, skip);
    b.bind(hit);
    b.str_w(10, 9, 0);
    b.ldr_x(11, 9, 8 + fn_slot * 8);
    b.add_x_imm(11, 11, 1);
    b.str_x(11, 9, 8 + fn_slot * 8);
    b.bind(skip);
}

/// Record slow helper entry: increment global count, save previous `gSm3dlAotSamplePc`
/// to `[sp, #save_off]`, write helper tag, and optionally increment per-function slow count.
/// Clobbers `x9, x10, x11`.
fn emit_sp_enter(
    b: &mut A64ObjectBuilder,
    sp: Option<SampleSyms>,
    slot: u32,
    fn_slot: Option<u32>,
    save_off: u32,
) {
    let Some(s) = sp else {
        return;
    };
    emit_sp_inc(b, s.counts, slot, 9, 10);
    b.adrp_sym(9, s.pc);
    b.add_lo12_sym(9, 9, s.pc);
    b.ldr_w(10, 9, 0);
    b.str_w(10, SP, save_off);
    b.load_u32(11, 0xF000_0000 | (slot + 1));
    b.str_w(11, 9, 0);
    if let Some(fs) = fn_slot {
        emit_sp_fn_inc(b, s.fn_slow, fs);
    }
}

/// Restore previous `gSm3dlAotSamplePc` from `[sp, #save_off]`. Clobbers `x9, x10`.
fn emit_sp_leave(b: &mut A64ObjectBuilder, sp: Option<SampleSyms>, save_off: u32) {
    let Some(s) = sp else {
        return;
    };
    b.adrp_sym(9, s.pc);
    b.add_lo12_sym(9, 9, s.pc);
    b.ldr_w(10, SP, save_off);
    b.str_w(10, 9, 0);
}

/// CL-1b: Shared per-shard BlockLimit exit helper.
/// Input: `x20 = ctx` (v3) or `[x21, #OFF_V4_RUNSTATE_CTX]` (v4), `w3 = bpc`.
/// Output: `x0 = 3 | (bpc << 32)`, `x1 = 0`, `ctx->blocks_rem = 0`,
/// `ctx->stats->block_limit_exits += 1`. Preserves all callee-saved regs.
fn emit_blim_helper(b: &mut A64ObjectBuilder, lbl: LabelId, abi_v4: bool) {
    b.bind(lbl);
    b.cfi_startproc();
    if abi_v4 {
        b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
        b.str_w(WZR, 9, OFF_CTX_BLOCKS_REM);
        b.ldr_x(9, 9, OFF_CTX_STATS);
    } else {
        b.str_w(WZR, 20, OFF_CTX_BLOCKS_REM);
        b.ldr_x(9, 20, OFF_CTX_STATS);
    }
    b.ldr_x(10, 9, OFF_STATS_BLOCK_LIMIT_EXITS);
    b.add_x_imm(10, 10, 1);
    b.str_x(10, 9, OFF_STATS_BLOCK_LIMIT_EXITS);
    b.movz_x(0, 3, 0);
    b.orr_x_lsl(0, 0, 3, 32);
    b.mov_x(1, XZR);
    b.ret();
    b.cfi_endproc();
}

/// CN-2: Shared per-shard leaf writable-page resolver for loop-carried write-page TLB (`wtlb`).
/// Input: `w13 = guest_addr`, `x22 = &mFastPageGroups[0]`.
/// Output: `x12 = write_ptr` (0 if page not directly writable), `x0 = FastPageEntry*` (valid iff `x12 != 0`),
/// `w10 = guest_addr & 0xfff`, `w11 = guest_addr >> 12` (20-bit VPN).
/// Preserves `x1..x9`, `x13..x29`, and all SIMD/FP registers (`v0..v31`).
fn emit_wtlb_resolve(b: &mut A64ObjectBuilder, lbl: LabelId) {
    let miss = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.lsr_w_imm(11, 13, 20);
    b.ldr_x_reg_lsl3(0, 22, 11);
    b.and_w_imm(10, 13, 0xFFF);
    b.cbz_lbl(1, 0, miss);
    b.ubfx_x(11, 13, 12, 8);
    b.add_x_lsl(0, 0, 11, 5);
    b.ldr_x(12, 0, 8);
    b.lsr_w_imm(11, 13, 12);
    b.ret();
    b.bind(miss);
    b.mov_x(12, XZR);
    b.ret();
    b.cfi_endproc();
}

/// CP-2: Resolve writable page + stamp `mRangeGeneration` and `[fp, #0x10]` ONCE on wtlb
/// write-reseed, eliminating per-iteration `add/stur/str` and `fp` register tracking on hot path.
fn emit_wtlb_resolve_stamp(b: &mut A64ObjectBuilder, lbl: LabelId) {
    let miss = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.lsr_w_imm(11, 13, 20);
    b.ldr_x_reg_lsl3(0, 22, 11);
    b.and_w_imm(10, 13, 0xFFF);
    b.cbz_lbl(1, 0, miss);
    b.ubfx_x(11, 13, 12, 8);
    b.add_x_lsl(0, 0, 11, 5);
    b.ldr_x(12, 0, 8);
    b.cbz_lbl(1, 12, miss);
    b.ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
    b.add_x_imm(3, 3, 1);
    b.stur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
    b.str_x(3, 0, 16);
    b.lsr_w_imm(11, 13, 12);
    b.ret();
    b.bind(miss);
    b.mov_x(12, XZR);
    b.ret();
    b.cfi_endproc();
}

/// AH2b + CV-2: Fast single-page flat-read probe used by coalesced cold fallbacks.
/// When `fast_rtab` is true (`fast_abi && rtab_reg == Some(19) && needs_mem_writes`),
/// reads `mFlatRead` directly from pinned `x19` and `mRangeGeneration` from `[x22, #OFF_MEM_REL_RANGE_GEN]`.
/// Preserves w1/w3/w4/w14 untouched when tail-branching to the C++ Rd* helper.
fn emit_try_rd(
    b: &mut A64ObjectBuilder,
    lbl: LabelId,
    size: u32,
    fast_rtab: bool,
    fallback_lbl: LabelId,
    abi_v4: bool,
) {
    b.bind(lbl);
    b.cfi_startproc();
    let rtab = if fast_rtab {
        b.lsr_w_imm(10, 1, 12);
        19u32
    } else {
        if abi_v4 {
            b.ldr_x(13, 21, OFF_V4_RUNSTATE_CTX);
            b.ldr_x(13, 13, OFF_CTX_MEMORY);
        } else {
            b.ldr_x(13, 20, OFF_CTX_MEMORY);
        }
        b.lsr_w_imm(10, 1, 12);
        b.ldr_x(9, 13, OFF_MEM_FLAT_READ as u32);
        9u32
    };
    if abi_v4 {
        if size == 1 {
            b.ldr_x_reg_lsl3(11, rtab, 10);
            b.cmp_x_imm(11, 1);
            b.b_cond_lbl(CC_LS, fallback_lbl);
            b.bic_x_imm(11, 11, 1);
            b.ldrb_uxtw(0, 11, 1);
        } else {
            b.and_w_imm(12, 1, 0xFFF);
            b.ldr_x_reg_lsl3(11, rtab, 10);
            b.cmp_w_imm(12, 4096 - size);
            b.ccmp_x_imm(11, 1, 4, CC_LS);
            b.b_cond_lbl(CC_LS, fallback_lbl);
            b.bic_x_imm(11, 11, 1);
            match size {
                2 => b.ldrh_uxtw(0, 11, 1),
                4 => b.ldr_w_uxtw(0, 11, 1),
                _ => unreachable!(),
            }
        }
    } else if size == 1 {
        b.ldr_x_reg_lsl3(11, rtab, 10);
        b.cbz_lbl(1, 11, fallback_lbl);
        b.ldrb_uxtw(0, 11, 1);
    } else {
        b.and_w_imm(12, 1, 0xFFF);
        b.ldr_x_reg_lsl3(11, rtab, 10);
        b.cmp_w_imm(12, 4096 - size);
        b.ccmp_x_imm(11, 0, 4, CC_LS);
        b.b_cond_lbl(CC_EQ, fallback_lbl);
        match size {
            2 => b.ldrh_uxtw(0, 11, 1),
            4 => b.ldr_w_uxtw(0, 11, 1),
            _ => unreachable!(),
        }
    }
    if fast_rtab {
        b.ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
    } else {
        b.ldr_x(3, 13, OFF_MEM_RANGE_GEN as u32);
    }
    b.mov_w(12, WZR);
    b.movz_w(16, 0x2000, 0);
    b.ret();
    b.cfi_endproc();
}

/// AH2b: Fast single-page writable-page probe used by coalesced cold fallbacks
/// (only called from functions with needs_mem_writes, so x22 == &mFastPageGroups[0]).
/// Preserves w1/w2/w3/w4/w14 untouched when tail-branching to the C++ Wr* helper.
fn emit_try_wr(b: &mut A64ObjectBuilder, lbl: LabelId, size: u32, fallback_lbl: LabelId) {
    let wrap = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.lsr_w_imm(11, 1, 20);
    b.ldr_x_reg_lsl3(0, 22, 11);
    b.and_w_imm(10, 1, 0xFFF);
    if size > 1 {
        b.cmp_w_imm(10, 4096 - size);
        b.ccmp_x_imm(0, 0, 4, CC_LS);
        b.b_cond_lbl(CC_EQ, fallback_lbl);
    } else {
        b.cbz_lbl(1, 0, fallback_lbl);
    }
    b.ubfx_x(11, 1, 12, 8);
    b.add_x_lsl(0, 0, 11, 5);
    b.ldr_x(11, 0, 8);
    b.cbz_lbl(1, 11, fallback_lbl);
    match size {
        1 => b.strb_uxtw(2, 11, 10),
        2 => b.strh_uxtw(2, 11, 10),
        4 => b.str_w_uxtw(2, 11, 10),
        _ => unreachable!(),
    }
    b.ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
    b.add_x_imm(3, 3, 1);
    b.stur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
    b.str_x(3, 0, 16);
    b.cbz_lbl(1, 3, wrap);
    b.mov_w(12, WZR);
    b.ret();
    b.bind(wrap);
    b.stur_b(WZR, 22, OFF_MEM_REL_VERSIONS_VALID);
    b.mov_w(12, WZR);
    b.ret();
    b.cfi_endproc();
}

fn emit_rc_rd(
    b: &mut A64ObjectBuilder,
    lbl: LabelId,
    size: u32,
    fast_rtab: bool,
    sp: Option<SampleSyms>,
    abi_v4: bool,
) {
    let miss = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    if let Some(s) = sp {
        emit_sp_inc(b, s.counts, 4, 9, 10);
        b.adrp_sym(9, s.pc);
        b.add_lo12_sym(9, 9, s.pc);
        b.ldr_w(10, 9, 0);
        emit_sp_fn_inc(b, s.fn_slow, 5);
    }
    let rtab = if fast_rtab {
        b.lsr_w_imm(10, 1, 12);
        19u32
    } else {
        if abi_v4 {
            b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
            b.ldr_x(9, 9, OFF_CTX_MEMORY);
        } else {
            b.ldr_x(9, 20, OFF_CTX_MEMORY);
        }
        b.lsr_w_imm(10, 1, 12);
        b.ldr_x(9, 9, OFF_MEM_FLAT_READ as u32);
        9u32
    };
    if abi_v4 {
        if size == 1 {
            b.ldr_x_reg_lsl3(11, rtab, 10);
            b.cmp_x_imm(11, 1);
            b.b_cond_lbl(CC_LS, miss);
            b.bic_x_imm(11, 11, 1);
            b.ldrb_uxtw(0, 11, 1);
        } else {
            b.and_w_imm(12, 1, 0xFFF);
            b.ldr_x_reg_lsl3(11, rtab, 10);
            b.cmp_w_imm(12, 4096 - size);
            b.ccmp_x_imm(11, 1, 4, CC_LS);
            b.b_cond_lbl(CC_LS, miss);
            b.bic_x_imm(11, 11, 1);
            match size {
                2 => b.ldrh_uxtw(0, 11, 1),
                4 => b.ldr_w_uxtw(0, 11, 1),
                8 => b.ldr_x_uxtw(0, 11, 1),
                _ => unreachable!(),
            }
        }
    } else if size == 1 {
        b.ldr_x_reg_lsl3(11, rtab, 10);
        b.cbz_lbl(1, 11, miss);
        b.ldrb_uxtw(0, 11, 1);
    } else {
        b.and_w_imm(12, 1, 0xFFF);
        b.ldr_x_reg_lsl3(11, rtab, 10);
        b.cmp_w_imm(12, 4096 - size);
        b.ccmp_x_imm(11, 0, 4, CC_LS);
        b.b_cond_lbl(CC_EQ, miss);
        match size {
            2 => b.ldrh_uxtw(0, 11, 1),
            4 => b.ldr_w_uxtw(0, 11, 1),
            8 => b.ldr_x_uxtw(0, 11, 1),
            _ => unreachable!(),
        }
    }
    b.mov_w(12, WZR);
    b.ret();
    b.bind(miss);
    b.movz_w(12, 1, 0);
    b.ret();
    b.cfi_endproc();
}

fn emit_fault_epilogue_block(b: &mut A64ObjectBuilder, done_lbl: LabelId, abi_v4: bool) {
    if abi_v4 {
        b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
        b.ldr_x(9, 9, OFF_CTX_STATS);
    } else {
        b.ldr_x(9, 20, OFF_CTX_STATS);
    }
    b.ldr_x(10, 9, OFF_STATS_MEMORY_FAULTS);
    b.add_x_imm(10, 10, 1);
    b.str_x(10, 9, OFF_STATS_MEMORY_FAULTS);
    b.movz_x(0, 4, 0);
    b.orr_x_lsl(0, 0, 1, 32);
    b.mov_w(1, 2);
    b.movz_w(12, 1, 0);
    b.b_lbl(done_lbl);
}

fn emit_rd_n(
    b: &mut A64ObjectBuilder,
    lbl: LabelId,
    c_sym: SymId,
    sp: Option<SampleSyms>,
    abi_v4: bool,
) {
    let sh_fs: i32 = if sp.is_some() { 48 } else { 32 };
    let ok = b.new_label();
    let done = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.stp_x_pre(FP, LR, SP, -sh_fs);
    b.cfi_def_cfa_offset(sh_fs as u32);
    b.cfi_offset(FP, -sh_fs);
    b.cfi_offset(LR, -(sh_fs - 8));
    b.mov_sp(FP, SP);
    emit_sp_enter(b, sp, 2, Some(0), 32);
    b.stp_w(14, 4, SP, 16);
    b.stp_w(1, 3, SP, 24);
    if abi_v4 {
        b.ldr_x(0, 21, OFF_V4_RUNSTATE_CTX);
        b.ldr_x(0, 0, OFF_CTX_MEMORY);
    } else {
        b.ldr_x(0, 20, OFF_CTX_MEMORY);
    }
    b.bl_sym(c_sym);
    b.tbnz_lbl(0, 32, ok);
    b.ldr_w(4, SP, 20);
    if abi_v4 {
        b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
        b.str_w(4, 9, OFF_CTX_BLOCKS_REM);
    } else {
        b.str_w(4, 20, OFF_CTX_BLOCKS_REM);
    }
    b.ldp_w(2, 1, SP, 24);
    emit_fault_epilogue_block(b, done, abi_v4);
    b.bind(ok);
    b.ldp_w(14, 4, SP, 16);
    if abi_v4 {
        b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
        b.ldr_x(9, 9, OFF_CTX_MEMORY);
    } else {
        b.ldr_x(9, 20, OFF_CTX_MEMORY);
    }
    b.ldr_x(3, 9, OFF_MEM_RANGE_GEN as u32);
    b.mov_w(12, WZR);
    b.movz_w(16, 0x2000, 0);
    b.movz_w(17, 0x2000, 0);
    b.bind(done);
    emit_sp_leave(b, sp, 32);
    b.ldp_x_post(FP, LR, SP, sh_fs);
    b.cfi_def_cfa_offset(0);
    b.ret();
    b.cfi_endproc();
}

fn emit_rd64(
    b: &mut A64ObjectBuilder,
    lbl: LabelId,
    c_sym: SymId,
    sp: Option<SampleSyms>,
    abi_v4: bool,
) {
    let sh_fs: i32 = if sp.is_some() { 48 } else { 32 };
    let ok = b.new_label();
    let done = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    if abi_v4 {
        // ABI-v4 Rank 3 zero-frame boundary-page fast path (handles 64-bit loads on
        // 0x0FFFF000 stack top / primary_tls with zero C++ call!). Preserves w1/w3/w4/w14.
        let cpp = b.new_label();
        b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
        b.ldr_x(13, 9, OFF_CTX_MEMORY);
        b.lsr_w_imm(10, 1, 12);
        b.ldr_x(9, 13, OFF_MEM_FLAT_READ as u32);
        b.and_w_imm(12, 1, 0xFFF);
        b.ldr_x_reg_lsl3(11, 9, 10);
        b.cmp_w_imm(12, 4096 - 8);
        b.ccmp_x_imm(11, 1, 4, CC_LS);
        b.b_cond_lbl(CC_LS, cpp);
        b.bic_x_imm(11, 11, 1);
        b.ldr_x_uxtw(0, 11, 1);
        b.ldr_x(3, 13, OFF_MEM_RANGE_GEN as u32);
        b.mov_w(12, WZR);
        b.movz_w(16, 0x2000, 0);
        b.ret();
        b.bind(cpp);
    }
    b.stp_x_pre(FP, LR, SP, -sh_fs);
    b.cfi_def_cfa_offset(sh_fs as u32);
    b.cfi_offset(FP, -sh_fs);
    b.cfi_offset(LR, -(sh_fs - 8));
    b.mov_sp(FP, SP);
    emit_sp_enter(b, sp, 2, Some(0), 32);
    b.stp_w(14, 3, SP, 16);
    b.str_w(4, SP, 24);
    if abi_v4 {
        b.ldr_x(0, 21, OFF_V4_RUNSTATE_CTX);
        b.ldr_x(0, 0, OFF_CTX_MEMORY);
    } else {
        b.ldr_x(0, 20, OFF_CTX_MEMORY);
    }
    b.bl_sym(c_sym);
    b.cbnz_lbl(0, 1, ok);
    b.lsr_x_imm(2, 1, 32);
    b.ldr_w(4, SP, 24);
    if abi_v4 {
        b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
        b.str_w(4, 9, OFF_CTX_BLOCKS_REM);
    } else {
        b.str_w(4, 20, OFF_CTX_BLOCKS_REM);
    }
    b.ldr_w(1, SP, 20);
    emit_fault_epilogue_block(b, done, abi_v4);
    b.bind(ok);
    b.ldr_w(14, SP, 16);
    b.ldr_w(4, SP, 24);
    if abi_v4 {
        b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
        b.ldr_x(9, 9, OFF_CTX_MEMORY);
    } else {
        b.ldr_x(9, 20, OFF_CTX_MEMORY);
    }
    b.ldr_x(3, 9, OFF_MEM_RANGE_GEN as u32);
    b.mov_w(12, WZR);
    b.movz_w(16, 0x2000, 0);
    b.movz_w(17, 0x2000, 0);
    b.bind(done);
    emit_sp_leave(b, sp, 32);
    b.ldp_x_post(FP, LR, SP, sh_fs);
    b.cfi_def_cfa_offset(0);
    b.ret();
    b.cfi_endproc();
}

fn emit_wr_n(
    b: &mut A64ObjectBuilder,
    lbl: LabelId,
    c_sym: SymId,
    sp: Option<SampleSyms>,
    abi_v4: bool,
) {
    let sh_fs: i32 = if sp.is_some() { 48 } else { 32 };
    let ok = b.new_label();
    let done = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.stp_x_pre(FP, LR, SP, -sh_fs);
    b.cfi_def_cfa_offset(sh_fs as u32);
    b.cfi_offset(FP, -sh_fs);
    b.cfi_offset(LR, -(sh_fs - 8));
    b.mov_sp(FP, SP);
    emit_sp_enter(b, sp, 3, Some(1), 32);
    b.stp_w(14, 4, SP, 16);
    b.stp_w(1, 3, SP, 24);
    if abi_v4 {
        b.ldr_x(0, 21, OFF_V4_RUNSTATE_CTX);
        b.ldr_x(0, 0, OFF_CTX_MEMORY);
    } else {
        b.ldr_x(0, 20, OFF_CTX_MEMORY);
    }
    b.bl_sym(c_sym);
    b.cbnz_lbl(0, 0, ok);
    b.ldr_w(4, SP, 20);
    if abi_v4 {
        b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
        b.str_w(4, 9, OFF_CTX_BLOCKS_REM);
    } else {
        b.str_w(4, 20, OFF_CTX_BLOCKS_REM);
    }
    b.ldp_w(2, 1, SP, 24);
    emit_fault_epilogue_block(b, done, abi_v4);
    b.bind(ok);
    b.ldp_w(14, 4, SP, 16);
    if abi_v4 {
        b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
        b.ldr_x(9, 9, OFF_CTX_MEMORY);
    } else {
        b.ldr_x(9, 20, OFF_CTX_MEMORY);
    }
    b.ldr_x(3, 9, OFF_MEM_RANGE_GEN as u32);
    b.mov_x(11, XZR);
    b.mov_w(12, WZR);
    b.movz_w(16, 0x2000, 0);
    b.movz_w(17, 0x2000, 0);
    b.bind(done);
    emit_sp_leave(b, sp, 32);
    b.ldp_x_post(FP, LR, SP, sh_fs);
    b.cfi_def_cfa_offset(0);
    b.ret();
    b.cfi_endproc();
}

fn emit_wr64(
    b: &mut A64ObjectBuilder,
    lbl: LabelId,
    c_sym: SymId,
    sp: Option<SampleSyms>,
    abi_v4: bool,
) {
    let sh_fs: i32 = if sp.is_some() { 48 } else { 32 };
    let ok = b.new_label();
    let done = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.stp_x_pre(FP, LR, SP, -sh_fs);
    b.cfi_def_cfa_offset(sh_fs as u32);
    b.cfi_offset(FP, -sh_fs);
    b.cfi_offset(LR, -(sh_fs - 8));
    b.mov_sp(FP, SP);
    emit_sp_enter(b, sp, 3, Some(1), 32);
    b.stp_w(14, 3, SP, 16);
    b.str_w(4, SP, 24);
    if abi_v4 {
        b.ldr_x(0, 21, OFF_V4_RUNSTATE_CTX);
        b.ldr_x(0, 0, OFF_CTX_MEMORY);
    } else {
        b.ldr_x(0, 20, OFF_CTX_MEMORY);
    }
    b.bl_sym(c_sym);
    b.tbnz_lbl(0, 32, ok);
    b.mov_w(2, 0);
    b.ldr_w(4, SP, 24);
    if abi_v4 {
        b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
        b.str_w(4, 9, OFF_CTX_BLOCKS_REM);
    } else {
        b.str_w(4, 20, OFF_CTX_BLOCKS_REM);
    }
    b.ldr_w(1, SP, 20);
    emit_fault_epilogue_block(b, done, abi_v4);
    b.bind(ok);
    b.ldr_w(14, SP, 16);
    b.ldr_w(4, SP, 24);
    if abi_v4 {
        b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
        b.ldr_x(9, 9, OFF_CTX_MEMORY);
    } else {
        b.ldr_x(9, 20, OFF_CTX_MEMORY);
    }
    b.ldr_x(3, 9, OFF_MEM_RANGE_GEN as u32);
    b.mov_w(12, WZR);
    b.movz_w(16, 0x2000, 0);
    b.movz_w(17, 0x2000, 0);
    b.bind(done);
    emit_sp_leave(b, sp, 32);
    b.ldp_x_post(FP, LR, SP, sh_fs);
    b.cfi_def_cfa_offset(0);
    b.ret();
    b.cfi_endproc();
}

fn emit_ldm(
    b: &mut A64ObjectBuilder,
    lbl: LabelId,
    c_sym: SymId,
    sp: Option<SampleSyms>,
    abi_v4: bool,
) {
    let sh_fs: i32 = if sp.is_some() { 48 } else { 32 };
    let cpp = b.new_label();
    let loop_lbl = b.new_label();
    let is_pc = b.new_label();
    let next_lbl = b.new_label();
    let ok = b.new_label();
    let done = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    // AH2a: Aligned two-page fast path (zero stack frame, zero C++ call on page-straddle LDM!).
    // Preserves w1/w2/w3/w4/w14 untouched when branching to `cpp`.
    b.tst_w_imm(1, 3);
    b.b_cond_lbl(CC_NE, cpp);
    b.cbz_lbl(0, 2, cpp);
    b.lsr_w_imm(10, 1, 12);
    b.add_w_imm(11, 10, 1);
    b.tbnz_lbl(11, 20, cpp); // p0 == 0xFFFFF => p1 out of bounds / 32-bit wrap
    if abi_v4 {
        let p0_only = b.new_label();
        let cnt_loop = b.new_label();
        let pages_ok = b.new_label();
        b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
        b.ldr_x(9, 9, OFF_CTX_MEMORY);
        b.ldr_x(9, 9, OFF_MEM_FLAT_READ as u32);
        b.ldr_x_reg_lsl3(12, 9, 10);
        b.cmp_x_imm(12, 1);
        b.b_cond_lbl(CC_LS, cpp);
        b.ldr_x_reg_lsl3(13, 9, 11);
        b.cmp_x_imm(13, 1);
        b.b_cond_lbl(CC_LS, p0_only);
        b.bic_x_imm(13, 13, 1);
        b.b_lbl(pages_ok);
        // Single-page boundary LDM (e.g. POP on 0x0FFFF000 stack top where p1 is unmapped):
        // verify `(w1 & 0xfff) + popcount(w2) * 4 <= 4096` before mutating [x21].
        b.bind(p0_only);
        b.mov_w(13, WZR);
        b.mov_w(16, 2);
        b.bind(cnt_loop);
        b.add_w_imm(13, 13, 4);
        b.sub_w_imm(9, 16, 1);
        b.and_w(16, 16, 9);
        b.cbnz_lbl(0, 16, cnt_loop);
        b.and_w_imm(9, 1, 0xFFF);
        b.add_w(9, 9, 13);
        b.cmp_w_imm(9, 4096);
        b.b_cond_lbl(CC_HI, cpp);
        b.bind(pages_ok);
        b.bic_x_imm(12, 12, 1);
    } else {
        b.ldr_x(9, 20, OFF_CTX_MEMORY);
        b.ldr_x(9, 9, OFF_MEM_FLAT_READ as u32);
        b.ldr_x_reg_lsl3(12, 9, 10);
        b.cbz_lbl(1, 12, cpp);
        b.ldr_x_reg_lsl3(13, 9, 11);
        b.cbz_lbl(1, 13, cpp);
    }
    // Both p0 and p1 are fast-readable (or LDM stays strictly inside p0); zero faults possible.
    b.lsl_w_imm(11, 11, 12); // w11 = page1_va
    b.mov_w(15, 1);          // w15 = cur_va
    b.mov_w(16, 2);          // w16 = remaining regMask
    b.mov_w(0, WZR);         // w0 = loadedPc
    b.bind(loop_lbl);
    b.cmp_w(15, 11);
    b.csel_x(9, 12, 13, CC_LO);
    b.ldr_w_uxtw(10, 9, 15);
    b.rbit_w(9, 16);
    b.clz_w(9, 9);
    b.cmp_w_imm(9, 15);
    b.b_cond_lbl(CC_EQ, is_pc);
    b.str_w_uxtw_lsl2(10, 21, 9);
    b.b_lbl(next_lbl);
    b.bind(is_pc);
    b.mov_w(0, 10);
    b.bind(next_lbl);
    b.add_w_imm(15, 15, 4);
    b.sub_w_imm(9, 16, 1);
    b.and_w(16, 16, 9);
    b.cbnz_lbl(0, 16, loop_lbl);
    if abi_v4 {
        b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
        b.ldr_x(9, 9, OFF_CTX_MEMORY);
    } else {
        b.ldr_x(9, 20, OFF_CTX_MEMORY);
    }
    b.ldr_x(3, 9, OFF_MEM_RANGE_GEN as u32);
    b.mov_w(12, WZR);
    b.movz_w(16, 0x2000, 0);
    b.ret();

    b.bind(cpp);
    b.stp_x_pre(FP, LR, SP, -sh_fs);
    b.cfi_def_cfa_offset(sh_fs as u32);
    b.cfi_offset(FP, -sh_fs);
    b.cfi_offset(LR, -(sh_fs - 8));
    b.mov_sp(FP, SP);
    emit_sp_enter(b, sp, 5, Some(2), 32);
    b.stp_w(14, 3, SP, 16);
    b.str_w(4, SP, 24);
    if abi_v4 {
        b.ldr_x(0, 21, OFF_V4_RUNSTATE_CTX);
        b.ldr_x(0, 0, OFF_CTX_MEMORY);
    } else {
        b.ldr_x(0, 20, OFF_CTX_MEMORY);
    }
    b.mov_x(3, 21);
    b.bl_sym(c_sym);
    b.tbnz_lbl(0, 32, ok);
    b.mov_w(2, 0);
    b.ldr_w(4, SP, 24);
    if abi_v4 {
        b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
        b.str_w(4, 9, OFF_CTX_BLOCKS_REM);
    } else {
        b.str_w(4, 20, OFF_CTX_BLOCKS_REM);
    }
    b.ldr_w(1, SP, 20);
    emit_fault_epilogue_block(b, done, abi_v4);
    b.bind(ok);
    b.ldr_w(14, SP, 16);
    b.ldr_w(4, SP, 24);
    if abi_v4 {
        b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
        b.ldr_x(9, 9, OFF_CTX_MEMORY);
    } else {
        b.ldr_x(9, 20, OFF_CTX_MEMORY);
    }
    b.ldr_x(3, 9, OFF_MEM_RANGE_GEN as u32);
    b.mov_w(12, WZR);
    b.movz_w(16, 0x2000, 0);
    b.movz_w(17, 0x2000, 0);
    b.bind(done);
    emit_sp_leave(b, sp, 32);
    b.ldp_x_post(FP, LR, SP, sh_fs);
    b.cfi_def_cfa_offset(0);
    b.ret();
    b.cfi_endproc();
}

fn emit_stm(
    b: &mut A64ObjectBuilder,
    lbl: LabelId,
    c_sym: SymId,
    sp: Option<SampleSyms>,
    abi_v4: bool,
) {
    let sh_fs: i32 = if sp.is_some() { 48 } else { 32 };
    let cpp = b.new_label();
    let loop_lbl = b.new_label();
    let p1_lbl = b.new_label();
    let next_lbl = b.new_label();
    let gen_done = b.new_label();
    let wrap1 = b.new_label();
    let wrap2 = b.new_label();
    let ok = b.new_label();
    let done = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    // AH2a: Aligned two-page fast path (zero stack frame, zero C++ call on page-straddle STM!).
    // Only called from functions with needs_mem_writes, so x22 == &mFastPageGroups[0].
    // Preserves w1/w2/w3/w4/w14 untouched when branching to `cpp`.
    b.tst_w_imm(1, 3);
    b.b_cond_lbl(CC_NE, cpp);
    b.cbz_lbl(0, 2, cpp);
    b.tbnz_lbl(2, 15, cpp); // rare STM storing PC -> C++
    b.lsr_w_imm(10, 1, 12);
    b.add_w_imm(11, 10, 1);
    b.tbnz_lbl(11, 20, cpp); // p0 == 0xFFFFF => p1 out of bounds / 32-bit wrap
    // Lookup fp0 (x12) and Write ptr0 (x13) for p0
    b.lsr_w_imm(9, 1, 20);
    b.ldr_x_reg_lsl3(12, 22, 9);
    b.cbz_lbl(1, 12, cpp);
    b.ubfx_x(9, 1, 12, 8);
    b.add_x_lsl(12, 12, 9, 5);
    b.ldr_x(13, 12, 8);
    b.cbz_lbl(1, 13, cpp);
    // Lookup fp1 (x15) and Write ptr1 (x16) for p1 = p0 + 1 (w11)
    b.lsr_w_imm(9, 11, 8);
    b.ldr_x_reg_lsl3(15, 22, 9);
    b.cbz_lbl(1, 15, cpp);
    b.and_w_imm(9, 11, 0xFF);
    b.add_x_lsl(15, 15, 9, 5);
    b.ldr_x(16, 15, 8);
    b.cbz_lbl(1, 16, cpp);
    // Both p0 and p1 are fast-writable (not RO, observed, trapped, or deferred); zero faults possible!
    b.and_w_imm(9, 1, 0xFFF);
    b.add_x_uxtw(13, 13, 9, 0); // x13 = ptr into p0
    b.movz_w(11, 4096, 0);
    b.sub_w(11, 11, 9);
    b.lsr_w_imm(11, 11, 2);     // w11 = words remaining on p0 (1..1024)
    b.mov_w(0, WZR);            // w0 (x0) = k1 words written to p0
    b.mov_w(10, WZR);           // w10 (x10) = k2 words written to p1
    b.bind(loop_lbl);
    b.rbit_w(9, 2);
    b.clz_w(9, 9);
    b.ldr_w_uxtw_lsl2(9, 21, 9);
    b.cbz_lbl(0, 11, p1_lbl);
    b.str_w(9, 13, 0);
    b.add_x_imm(13, 13, 4);
    b.sub_w_imm(11, 11, 1);
    b.add_w_imm(0, 0, 1);
    b.b_lbl(next_lbl);
    b.bind(p1_lbl);
    b.str_w(9, 16, 0);
    b.add_x_imm(16, 16, 4);
    b.add_w_imm(10, 10, 1);
    b.bind(next_lbl);
    b.sub_w_imm(9, 2, 1);
    b.and_w(2, 2, 9);
    b.cbnz_lbl(0, 2, loop_lbl);
    // Update mRangeGeneration & per-page WriteGeneration in x3 (restores hoisted x3 for free!).
    b.ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
    b.adds_x(3, 3, 0);
    b.b_cond_lbl(CC_CS, wrap1);
    b.str_x(3, 12, 16);
    b.cbz_lbl(0, 10, gen_done);
    b.adds_x(3, 3, 10);
    b.b_cond_lbl(CC_CS, wrap2);
    b.str_x(3, 15, 16);
    b.bind(gen_done);
    b.stur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
    b.mov_w(12, WZR);
    b.movz_w(16, 0x2000, 0);
    b.ret();
    b.bind(wrap1);
    b.str_x(3, 12, 16);
    b.stur_b(WZR, 22, OFF_MEM_REL_VERSIONS_VALID);
    b.cbz_lbl(0, 10, gen_done);
    b.add_x(3, 3, 10);
    b.str_x(3, 15, 16);
    b.b_lbl(gen_done);
    b.bind(wrap2);
    b.str_x(3, 15, 16);
    b.stur_b(WZR, 22, OFF_MEM_REL_VERSIONS_VALID);
    b.b_lbl(gen_done);

    b.bind(cpp);
    b.stp_x_pre(FP, LR, SP, -sh_fs);
    b.cfi_def_cfa_offset(sh_fs as u32);
    b.cfi_offset(FP, -sh_fs);
    b.cfi_offset(LR, -(sh_fs - 8));
    b.mov_sp(FP, SP);
    emit_sp_enter(b, sp, 6, Some(3), 32);
    b.stp_w(14, 3, SP, 16);
    b.str_w(4, SP, 24);
    if abi_v4 {
        b.ldr_x(0, 21, OFF_V4_RUNSTATE_CTX);
        b.ldr_x(0, 0, OFF_CTX_MEMORY);
    } else {
        b.ldr_x(0, 20, OFF_CTX_MEMORY);
    }
    b.add_w_imm(3, 3, 8);
    b.mov_x(4, 21);
    b.bl_sym(c_sym);
    b.tbnz_lbl(0, 32, ok);
    b.mov_w(2, 0);
    b.ldr_w(4, SP, 24);
    if abi_v4 {
        b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
        b.str_w(4, 9, OFF_CTX_BLOCKS_REM);
    } else {
        b.str_w(4, 20, OFF_CTX_BLOCKS_REM);
    }
    b.ldr_w(1, SP, 20);
    emit_fault_epilogue_block(b, done, abi_v4);
    b.bind(ok);
    b.ldr_w(14, SP, 16);
    b.ldr_w(4, SP, 24);
    if abi_v4 {
        b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
        b.ldr_x(9, 9, OFF_CTX_MEMORY);
    } else {
        b.ldr_x(9, 20, OFF_CTX_MEMORY);
    }
    b.ldr_x(3, 9, OFF_MEM_RANGE_GEN as u32);
    b.mov_w(12, WZR);
    b.movz_w(16, 0x2000, 0);
    b.movz_w(17, 0x2000, 0);
    b.bind(done);
    emit_sp_leave(b, sp, 32);
    b.ldp_x_post(FP, LR, SP, sh_fs);
    b.cfi_def_cfa_offset(0);
    b.ret();
    b.cfi_endproc();
}

fn emit_vfp_helper(
    b: &mut A64ObjectBuilder,
    lbl: LabelId,
    c_sym: SymId,
    mode: u32,
    sp: Option<SampleSyms>,
    abi_v4: bool,
) {
    // AZ2 + BH2: Allocate 96 bytes:
    //   [sp, #0..16]  = saved FP/LR
    //   [sp, #16..24] = temporary Sm3dlWholeAotFrame{Guest = x23} (v3 only)
    //   [sp, #24..32] = optional sampler previous-PC slot
    //   [sp, #32..96] = saved caller-saved cache regs (x5, x6, x7, x8, x15, x16, x17) + raw insn (x0)
    // VFP Data Processing (`(raw & 0x0F00_0E10) == 0x0E00_0A00 && (raw >> 28) != 0xF`) never
    // modifies guest RAM or GPRs, so preserving `(x5..x8, x15..x17)` avoids poisoning `rcache`
    // and `wcache` across zero/subnormal/F64 slow-path fallbacks.
    let vfp_fs: i32 = 96;
    let poison_lbl = b.new_label();
    let keep_lbl = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.stp_x_pre(FP, LR, SP, -vfp_fs);
    b.cfi_def_cfa_offset(vfp_fs as u32);
    b.cfi_offset(FP, -vfp_fs);
    b.cfi_offset(LR, -(vfp_fs - 8));
    b.mov_sp(FP, SP);
    b.stp_x(5, 6, SP, 32);
    b.stp_x(7, 8, SP, 48);
    b.stp_x(15, 16, SP, 64);
    b.stp_x(17, 0, SP, 80);
    emit_sp_enter(b, sp, 0, Some(4), 24);
    if abi_v4 {
        b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
        b.str_w(4, 9, OFF_CTX_BLOCKS_REM);
        b.mov_x(2, 21);
        if mode == 0 {
            b.mov_w(3, WZR);
        } else {
            b.movz_w(3, mode, 0);
        }
    } else {
        b.str_x(23, SP, 16);
        b.add_x_imm(2, SP, 16);
        b.str_w(4, 20, OFF_CTX_BLOCKS_REM);
        b.mov_x(3, 20);
        b.mov_x(4, 21);
        if mode == 0 {
            b.mov_w(5, WZR);
        } else {
            b.movz_w(5, mode, 0);
        }
    }
    b.bl_sym(c_sym);
    b.and_x_imm(0, 0, 0xFFFF_FFFF_0000_00FF);
    if abi_v4 {
        b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
        b.ldr_x(9, 9, OFF_CTX_MEMORY);
    } else {
        b.ldr_x(9, 20, OFF_CTX_MEMORY);
    }
    b.ldr_x(3, 9, OFF_MEM_RANGE_GEN as u32);
    b.ldp_x(5, 6, SP, 32);
    b.ldp_x(7, 8, SP, 48);
    b.ldp_x(15, 16, SP, 64);
    b.ldp_x(17, 9, SP, 80); // w9 = original guest ARM32 `raw`
    b.movz_w(10, 0x0E10, 0);
    b.movk_w(10, 0x0F00, 16);
    b.and_w(10, 9, 10);
    b.movz_w(11, 0x0A00, 0);
    b.movk_w(11, 0x0E00, 16);
    b.cmp_w(10, 11);
    b.b_cond_lbl(CC_NE, poison_lbl);
    b.lsr_w_imm(10, 9, 28);
    b.cmp_w_imm(10, 0xF);
    b.b_cond_lbl(CC_NE, keep_lbl);
    b.bind(poison_lbl);
    b.movz_w(16, 0x2000, 0);
    b.movz_w(17, 0x2000, 0);
    b.bind(keep_lbl);
    emit_sp_leave(b, sp, 24);
    b.ldp_x_post(FP, LR, SP, vfp_fs);
    b.cfi_def_cfa_offset(0);
    b.ret();
    b.cfi_endproc();
}

/// AI2: Aligned two-page VLDM/VPOP leaf fast path (zero stack frame, zero C++ call).
/// Inputs: `w1` = guest addr, `w2` = word count (1..=32), `w10` = `OFF_GUEST_VFP + first*4`,
/// v3: `x20` = context, `x23` = GuestState; v4: `x21` = Sm3dlAotRunState.
/// Preserves `x3, w4, w14, x20..x24, s0..s31`. Returns `w12 = 0` on success, `1` on bailout
/// (with zero GuestState modifications on bailout).
fn emit_vldm_fast(b: &mut A64ObjectBuilder, lbl: LabelId, abi_v4: bool) {
    let bail = b.new_label();
    let loop_lbl = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.tst_w_imm(1, 3);
    b.b_cond_lbl(CC_NE, bail);
    b.lsr_w_imm(9, 1, 12);
    b.add_w_imm(11, 9, 1);
    b.tbnz_lbl(11, 20, bail); // p0 == 0xFFFFF => wrap/OOB
    if abi_v4 {
        let p0_only = b.new_label();
        let pages_ok = b.new_label();
        b.ldr_x(15, 21, OFF_V4_RUNSTATE_CTX);
        b.ldr_x(15, 15, OFF_CTX_MEMORY);
        b.ldr_x(16, 15, OFF_MEM_FLAT_READ as u32);
        b.ldr_x_reg_lsl3(12, 16, 9);
        b.cmp_x_imm(12, 1);
        b.b_cond_lbl(CC_LS, bail);
        b.ldr_x_reg_lsl3(13, 16, 11);
        b.cmp_x_imm(13, 1);
        b.b_cond_lbl(CC_LS, p0_only);
        b.bic_x_imm(13, 13, 1);
        b.b_lbl(pages_ok);
        // Single-page boundary VLDM/VPOP (e.g. 0x0FFFF000 stack top where p1 is unmapped).
        b.bind(p0_only);
        b.and_w_imm(9, 1, 0xFFF);
        b.add_w_sh(9, 9, 2, ShiftKind::Lsl, 2);
        b.cmp_w_imm(9, 4096);
        b.b_cond_lbl(CC_HI, bail);
        b.bind(pages_ok);
        b.bic_x_imm(12, 12, 1);
    } else {
        b.ldr_x(15, 20, OFF_CTX_MEMORY);
        b.ldr_x(16, 15, OFF_MEM_FLAT_READ as u32);
        b.ldr_x_reg_lsl3(12, 16, 9);
        b.cbz_lbl(1, 12, bail);
        b.ldr_x_reg_lsl3(13, 16, 11);
        b.cbz_lbl(1, 13, bail);
    }
    // Both p0 and p1 are fast-readable (or VLDM stays inside p0); zero faults possible.
    b.lsl_w_imm(11, 11, 12);                              // w11 = page1_va
    b.add_x_uxtw(16, if abi_v4 { 21 } else { 23 }, 10, 0); // x16 = &GuestState.vfp[first]
    b.mov_w(10, 1);                                       // w10 = cur_va
    b.bind(loop_lbl);
    b.cmp_w(10, 11);
    b.csel_x(9, 12, 13, CC_LO);
    b.ldr_w_uxtw(0, 9, 10);
    b.str_w(0, 16, 0);
    b.add_x_imm(16, 16, 4);
    b.add_w_imm(10, 10, 4);
    b.subs_w_imm(2, 2, 1);
    b.b_cond_lbl(CC_NE, loop_lbl);
    b.mov_w(12, WZR);
    b.movz_w(16, 0x2000, 0);
    b.ret();
    b.bind(bail);
    b.movz_w(12, 1, 0);
    b.movz_w(16, 0x2000, 0);
    b.ret();
    b.cfi_endproc();
}

/// AI2: Aligned two-page VSTM/VPUSH leaf fast path (zero stack frame, zero C++ call).
/// Inputs: `w1` = guest addr, `w2` = word count (1..=32), `w10` = `OFF_GUEST_VFP + first*4`,
/// `x22` = `&mFastPageGroups[0]`, v3: `x23` = GuestState, v4: `x21` = Sm3dlAotRunState.
/// Preserves `w4, w14, x20..x24, s0..s31` (and `x3` on bailout; updates `mRangeGeneration`
/// + per-page `WriteGeneration` and restores hoisted `x3` on success).
/// Returns `w12 = 0` on success, `1` on bailout (zero guest memory written on bailout).
fn emit_vstm_fast(b: &mut A64ObjectBuilder, lbl: LabelId, abi_v4: bool) {
    let bail = b.new_label();
    let loop_lbl = b.new_label();
    let p1_lbl = b.new_label();
    let next_lbl = b.new_label();
    let gen_done = b.new_label();
    let wrap1 = b.new_label();
    let wrap2 = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.tst_w_imm(1, 3);
    b.b_cond_lbl(CC_NE, bail);
    b.lsr_w_imm(9, 1, 12);
    b.add_w_imm(11, 9, 1);
    b.tbnz_lbl(11, 20, bail); // p0 == 0xFFFFF => wrap/OOB
    // Lookup fp0 (x12) and Write ptr0 (x13) for p0
    b.lsr_w_imm(9, 1, 20);
    b.ldr_x_reg_lsl3(12, 22, 9);
    b.cbz_lbl(1, 12, bail);
    b.ubfx_x(9, 1, 12, 8);
    b.add_x_lsl(12, 12, 9, 5);
    b.ldr_x(13, 12, 8);
    b.cbz_lbl(1, 13, bail);
    // Lookup fp1 (x15) and Write ptr1 (x16) for p1 = p0 + 1 (w11)
    b.lsr_w_imm(9, 11, 8);
    b.ldr_x_reg_lsl3(15, 22, 9);
    b.cbz_lbl(1, 15, bail);
    b.and_w_imm(9, 11, 0xFF);
    b.add_x_lsl(15, 15, 9, 5);
    b.ldr_x(16, 15, 8);
    b.cbz_lbl(1, 16, bail);
    // Both p0 and p1 are fast-writable (not RO, observed, trapped, or deferred).
    b.and_w_imm(9, 1, 0xFFF);
    b.add_x_uxtw(13, 13, 9, 0);  // x13 = ptr into p0
    b.movz_w(11, 4096, 0);
    b.sub_w(11, 11, 9);
    b.lsr_w_imm(11, 11, 2);      // w11 = words remaining on p0 (1..1024)
    b.add_x_uxtw(1, if abi_v4 { 21 } else { 23 }, 10, 0); // x1 = &GuestState.vfp[first]
    b.mov_w(0, WZR);             // x0 = k1 words written to p0
    b.mov_w(10, WZR);            // x10 = k2 words written to p1
    b.bind(loop_lbl);
    b.ldr_w(9, 1, 0);
    b.add_x_imm(1, 1, 4);
    b.cbz_lbl(0, 11, p1_lbl);
    b.str_w(9, 13, 0);
    b.add_x_imm(13, 13, 4);
    b.sub_w_imm(11, 11, 1);
    b.add_w_imm(0, 0, 1);
    b.b_lbl(next_lbl);
    b.bind(p1_lbl);
    b.str_w(9, 16, 0);
    b.add_x_imm(16, 16, 4);
    b.add_w_imm(10, 10, 1);
    b.bind(next_lbl);
    b.subs_w_imm(2, 2, 1);
    b.b_cond_lbl(CC_NE, loop_lbl);
    // Update mRangeGeneration & per-page WriteGeneration in x3 (restores hoisted x3).
    b.ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
    b.adds_x(3, 3, 0);
    b.b_cond_lbl(CC_CS, wrap1);
    b.str_x(3, 12, 16);
    b.cbz_lbl(0, 10, gen_done);
    b.adds_x(3, 3, 10);
    b.b_cond_lbl(CC_CS, wrap2);
    b.str_x(3, 15, 16);
    b.bind(gen_done);
    b.stur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
    b.mov_w(12, WZR);
    b.movz_w(16, 0x2000, 0);
    b.ret();
    b.bind(wrap1);
    b.str_x(3, 12, 16);
    b.stur_b(WZR, 22, OFF_MEM_REL_VERSIONS_VALID);
    b.cbz_lbl(0, 10, gen_done);
    b.add_x(3, 3, 10);
    b.str_x(3, 15, 16);
    b.b_lbl(gen_done);
    b.bind(wrap2);
    b.str_x(3, 15, 16);
    b.stur_b(WZR, 22, OFF_MEM_REL_VERSIONS_VALID);
    b.b_lbl(gen_done);
    b.bind(bail);
    b.movz_w(12, 1, 0);
    b.movz_w(16, 0x2000, 0);
    b.ret();
    b.cfi_endproc();
}

/// AI1: Common ok/slow epilogue for leaf zero-aware VFP helpers.
/// Increments sampler `za_hit` (slot 1) on ok when `sample_profile=true`.
fn emit_za_ret(b: &mut A64ObjectBuilder, ok_lbl: LabelId, slow_lbl: LabelId, sp: Option<SampleSyms>) {
    b.bind(ok_lbl);
    if let Some(s) = sp {
        emit_sp_inc(b, s.counts, 1, 9, 10);
    }
    b.mov_w(10, WZR);
    b.ret();
    b.bind(slow_lbl);
    b.movz_w(10, 1, 0);
    b.ret();
    b.cfi_endproc();
}

/// AI1: Leaf zero-aware guard for `VSQRT.F32` (`w9` = result bits, `w10` = input bits).
/// Clobbers only `w9, w10`; returns `w10 = 0` (exact ±0) or `1` (must run slow path).
fn emit_za_sqrt(b: &mut A64ObjectBuilder, lbl: LabelId, sp: Option<SampleSyms>) {
    let ok = b.new_label();
    let slow = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.tst_w_imm(9, 0x7FFF_FFFF);
    b.b_cond_lbl(CC_NE, slow);
    b.tst_w_imm(10, 0x7FFF_FFFF);
    b.b_cond_lbl(CC_NE, slow);
    emit_za_ret(b, ok, slow, sp);
}

/// AI1: Leaf zero-aware guard for `VMUL`/`VNMUL` (`w9` = res, `w10` = lhs, `w11` = rhs).
/// Clobbers only `w9..w12`; returns `w10 = 0` (exact ±0) or `1` (slow path).
fn emit_za_mul(b: &mut A64ObjectBuilder, lbl: LabelId, sp: Option<SampleSyms>) {
    let ok = b.new_label();
    let slow = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.tst_w_imm(9, 0x7FFF_FFFF);
    b.b_cond_lbl(CC_NE, slow);
    b.ands_w_imm(10, 10, 0x7FFF_FFFF);
    b.and_w_imm(11, 11, 0x7FFF_FFFF);
    b.ccmp_w_imm(11, 0, 4, CC_NE);
    b.b_cond_lbl(CC_NE, slow);
    b.orr_w(12, 10, 11);
    b.cbz_lbl(0, 12, ok);
    b.tst_w_imm(12, 0x7F80_0000);
    b.b_cond_lbl(CC_EQ, slow);
    emit_za_ret(b, ok, slow, sp);
}

/// AI1: Leaf zero-aware guard for `VADD`/`VSUB` (`w9` = res, `w10` = lhs, `w11` = rhs).
/// Clobbers only `w9..w12`; returns `w10 = 0` (exact ±0) or `1` (slow path).
fn emit_za_add_sub(b: &mut A64ObjectBuilder, lbl: LabelId, is_add: bool, sp: Option<SampleSyms>) {
    let ok = b.new_label();
    let slow = b.new_label();
    let cancel = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.tst_w_imm(9, 0x7FFF_FFFF);
    b.b_cond_lbl(CC_NE, slow);
    b.eor_w(12, 10, 11);
    if is_add {
        b.eor_w_imm(12, 12, 0x8000_0000);
    }
    b.cbz_lbl(0, 12, cancel);
    b.orr_w(12, 10, 11);
    b.tst_w_imm(12, 0x7FFF_FFFF);
    b.b_cond_lbl(CC_NE, slow);
    b.b_lbl(ok);
    b.bind(cancel);
    b.and_w_imm(12, 10, 0x7FFF_FFFF);
    b.cbz_lbl(0, 12, ok);
    b.tst_w_imm(12, 0x7F80_0000);
    b.b_cond_lbl(CC_EQ, slow);
    emit_za_ret(b, ok, slow, sp);
}

/// AI1: Leaf zero-aware guard for `VDIV` (`w9` = res, `w10` = lhs, `w11` = rhs).
/// Clobbers only `w9..w12`; returns `w10 = 0` (exact ±0) or `1` (slow path).
fn emit_za_div(b: &mut A64ObjectBuilder, lbl: LabelId, sp: Option<SampleSyms>) {
    let ok = b.new_label();
    let slow = b.new_label();
    let inf_lbl = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.tst_w_imm(9, 0x7FFF_FFFF);
    b.b_cond_lbl(CC_NE, slow);
    b.and_w_imm(10, 10, 0x7FFF_FFFF);
    b.and_w_imm(11, 11, 0x7FFF_FFFF);
    b.cbnz_lbl(0, 10, inf_lbl);
    b.cmp_w_imm(11, 0x0080_0000);
    b.b_cond_lbl(CC_LO, slow);
    b.b_lbl(ok);
    b.bind(inf_lbl);
    b.movz_w(12, 0x7F80, 16);
    b.cmp_w(11, 12);
    b.b_cond_lbl(CC_NE, slow);
    b.tst_w_imm(10, 0x7F80_0000);
    b.b_cond_lbl(CC_EQ, slow);
    emit_za_ret(b, ok, slow, sp);
}

/// AI1: Leaf zero-aware guard for `VMLA`/`VMLS`/`VNMLA`/`VNMLS`.
/// Inputs: `w9` = res, `w10` = acc (`za_s2`), `w11` = prod (`s3`), `w12` = lhs (`za_s0`), `w13` = rhs (`za_s1`).
/// Clobbers only `w9..w13`; returns `w10 = 0` (exact ±0) or `1` (slow path).
fn emit_za_vmla_vmls(b: &mut A64ObjectBuilder, lbl: LabelId, is_vmla: bool, sp: Option<SampleSyms>) {
    let ok = b.new_label();
    let slow = b.new_label();
    let cancel = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.tst_w_imm(9, 0x7FFF_FFFF);
    b.b_cond_lbl(CC_NE, slow);
    b.orr_w(9, 10, 11);
    b.tst_w_imm(9, 0x7FFF_FFFF);
    b.b_cond_lbl(CC_NE, cancel);
    b.ands_w_imm(12, 12, 0x7FFF_FFFF);
    b.and_w_imm(13, 13, 0x7FFF_FFFF);
    b.ccmp_w_imm(13, 0, 4, CC_NE);
    b.b_cond_lbl(CC_NE, slow);
    b.orr_w(9, 12, 13);
    b.cbz_lbl(0, 9, ok);
    b.tst_w_imm(9, 0x7F80_0000);
    b.b_cond_lbl(CC_EQ, slow);
    b.b_lbl(ok);
    b.bind(cancel);
    b.eor_w(9, 10, 11);
    if is_vmla {
        b.eor_w_imm(9, 9, 0x8000_0000);
    }
    b.cbnz_lbl(0, 9, slow);
    b.tst_w_imm(10, 0x7F80_0000);
    b.b_cond_lbl(CC_EQ, slow);
    emit_za_ret(b, ok, slow, sp);
}

/// Emit shard-0 fast-ABI indirect dispatch & outer-loop helpers:
/// `sm3dl_afast_indirect`, `sm3dl_afast_tail_indirect`, `sm3dl_afast_run_loop`, `sm3dl_afast_call_one`.
pub fn emit_fast_dispatch_helpers(b: &mut A64ObjectBuilder, sample_profile: bool, abi_version: u32) {
    let abi_v4 = abi_version >= 4;
    let sym_fcache = b.intern_sym("gSm3dlAotFastEntryCache");
    let sym_find = b.intern_sym("sm3dl_afast_find_entry");
    let sym_ext = b.intern_sym(if abi_v4 {
        "sm3dl_asm_v4_call_external"
    } else {
        "sm3dl_asm_call_external"
    });
    let sp = if sample_profile {
        Some(SampleSyms {
            pc: b.intern_sym("gSm3dlAotSamplePc"),
            counts: b.intern_sym("gSm3dlAotHelperCounts"),
            fn_slow: b.intern_sym("gSm3dlAotFnSlow"),
        })
    } else {
        None
    };

    b.switch_section(".text.sm3dl_afast_dispatch", SHF_ALLOC | SHF_EXECINSTR, 4);

    // 1. sm3dl_afast_indirect
    // AZ2 + CY-1: Zero `x0` input; only dispatches compiled main entries (`w0 = 0`).
    // Mid-function resume targets (`(w11 & 1) != 0` or `entry->OwnerEntry != pc`) return
    // `Branch(w3)`, and external C++ calls returning `Returned(0)` are converted to `Branch(1)`,
    // guaranteeing that any `w0 == 0` return to a `BLX`/indirect-call site exclusively executed
    // compiled main entries in `asm_entries ∩ returns_entry_lr`.
    {
        let dispatch = b.new_label();
        let miss_or_ext = b.new_label();
        let branch_ret = b.new_label();
        let miss = b.new_label();
        let ext = b.new_label();
        let ext_done = b.new_label();
        b.align(4);
        let sym = b.define_func_sym("sm3dl_afast_indirect", true);
        b.cfi_startproc();
        if let Some(s) = sp {
            emit_sp_inc(b, s.counts, 7, 9, 10);
        }
        // AX3 + BI4a + CV-3 + CY-1: All callers write 32-bit `w3` (zero-extending `x3[63:32]==0`).
        // Collapse tag-match + non-resume (`(w11 & 1) == 0`) + non-zero offset into one branch so
        // hot compiled main-entry hits take a single branch and always enter with `w0 = 0`.
        b.eor_w_sh(9, 3, 3, ShiftKind::Lsr, 11);
        b.ubfx_w(9, 9, 2, 11);
        b.adrp_sym(10, sym_fcache);
        b.add_x_lsl(13, 10, 9, 4);
        b.ldp_x(11, 12, 13, 0);
        b.cmp_x_sh(3, 11, ShiftKind::Lsr, 32);
        b.csel_x(11, 11, 12, CC_EQ);
        b.eor_x_sh(9, 3, 11, ShiftKind::Lsr, 32);
        b.adds_x_lsl(9, 9, 11, 63);
        b.ccmp_w_imm(11, 0, 4, CC_EQ);
        b.b_cond_lbl(CC_EQ, miss_or_ext);
        b.mov_w(0, WZR);
        b.add_x_sxtw(16, 10, 11, 0);
        b.br(16);
        b.bind(dispatch);
        b.ldr_w(12, 11, 4);
        b.ldr_x(16, 11, 8);
        b.cmp_w(12, 3);
        b.b_cond_lbl(CC_NE, branch_ret);
        b.mov_w(0, WZR);
        b.br(16);
        b.bind(miss_or_ext);
        b.cmp_x_sh(3, 11, ShiftKind::Lsr, 32);
        b.b_cond_lbl(CC_NE, miss);
        b.cbz_lbl(0, 11, ext);
        b.bind(branch_ret);
        b.mov_w(9, 3);
        b.movz_x(0, 1, 0);
        b.orr_x_lsl(0, 0, 9, 32);
        b.ret();
        b.bind(miss);
        b.cfi_remember_state();
        b.stp_x_pre(FP, LR, SP, -32);
        b.cfi_def_cfa_offset(32);
        b.cfi_offset(FP, -32);
        b.cfi_offset(LR, -24);
        b.mov_sp(FP, SP);
        b.stp_w(3, 4, SP, 16);
        b.mov_w(0, 3);
        b.bl_sym(sym_find);
        b.mov_x(11, 0);
        b.ldp_w(3, 4, SP, 16);
        b.ldp_x_post(FP, LR, SP, 32);
        b.cfi_def_cfa_offset(0);
        b.cbnz_lbl(1, 11, dispatch);
        b.cfi_restore_state();
        b.bind(ext);
        let ext_fs: i32 = 32;
        b.cfi_remember_state();
        b.stp_x_pre(FP, LR, SP, -ext_fs);
        b.cfi_def_cfa_offset(ext_fs as u32);
        b.cfi_offset(FP, -ext_fs);
        b.cfi_offset(LR, -(ext_fs - 8));
        b.mov_sp(FP, SP);
        emit_sp_enter(b, sp, 12, None, 24);
        if abi_v4 {
            b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
            b.str_w(4, 9, OFF_CTX_BLOCKS_REM);
            b.mov_w(1, 3);
            b.mov_x(0, 21);
        } else {
            b.str_x(23, SP, 16);
            b.add_x_imm(2, SP, 16);
            b.str_w(4, 20, OFF_CTX_BLOCKS_REM);
            b.mov_w(1, 3);
            b.mov_x(0, 20);
            b.mov_x(3, 21);
        }
        b.bl_sym(sym_ext);
        b.and_x_imm(0, 0, 0xFFFF_FFFF_0000_00FF);
        b.cbnz_lbl(0, 0, ext_done);
        b.orr_x_imm(0, 0, 1);
        b.bind(ext_done);
        if abi_v4 {
            b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
            b.ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
        } else {
            b.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
        }
        emit_sp_leave(b, sp, 24);
        b.ldp_x_post(FP, LR, SP, ext_fs);
        b.cfi_def_cfa_offset(0);
        b.ret();
        b.cfi_restore_state();
        b.cfi_endproc();
        b.end_sym_size(sym);
    }

    // 2. sm3dl_afast_tail_indirect
    // AZ2 + BE1c: Zero `x0` input; sets `w0 = 0` (main entry) or `1` (resume entry) before
    // tail-jumping to callee so mid-function / resume tail-indirect jumps never bounce to outer_loop.
    {
        let dispatch = b.new_label();
        let miss_or_ret = b.new_label();
        let miss = b.new_label();
        let branch_ret = b.new_label();
        b.align(4);
        let sym = b.define_func_sym("sm3dl_afast_tail_indirect", true);
        b.cfi_startproc();
        if let Some(s) = sp {
            emit_sp_inc(b, s.counts, 8, 9, 10);
        }
        // CV-3: Collapse tag-match + non-resume (`(w11 & 1) == 0`) + non-zero offset (`w11 != 0`)
        // into one `eor + adds + ccmp + b.eq` so hot tail-indirect hits take a single branch.
        b.eor_w_sh(9, 3, 3, ShiftKind::Lsr, 11);
        b.ubfx_w(9, 9, 2, 11);
        b.adrp_sym(10, sym_fcache);
        b.add_x_lsl(13, 10, 9, 4);
        b.ldp_x(11, 12, 13, 0);
        b.cmp_x_sh(3, 11, ShiftKind::Lsr, 32);
        b.csel_x(11, 11, 12, CC_EQ);
        b.eor_x_sh(9, 3, 11, ShiftKind::Lsr, 32);
        b.adds_x_lsl(9, 9, 11, 63);
        b.ccmp_w_imm(11, 0, 4, CC_EQ);
        b.b_cond_lbl(CC_EQ, miss_or_ret);
        b.mov_w(0, WZR);
        b.add_x_sxtw(16, 10, 11, 0);
        b.br(16);
        b.bind(dispatch);
        b.ldr_w(12, 11, 4);
        b.ldr_x(16, 11, 8);
        b.cmp_w(12, 3);
        b.b_cond_lbl(CC_NE, branch_ret);
        b.mov_w(0, WZR);
        b.br(16);
        b.bind(miss_or_ret);
        b.cmp_x_sh(3, 11, ShiftKind::Lsr, 32);
        b.b_cond_lbl(CC_EQ, branch_ret);
        b.bind(miss);
        b.cfi_remember_state();
        b.stp_x_pre(FP, LR, SP, -32);
        b.cfi_def_cfa_offset(32);
        b.cfi_offset(FP, -32);
        b.cfi_offset(LR, -24);
        b.mov_sp(FP, SP);
        b.stp_w(3, 4, SP, 16);
        b.mov_w(0, 3);
        b.bl_sym(sym_find);
        b.mov_x(11, 0);
        b.ldp_w(3, 4, SP, 16);
        b.ldp_x_post(FP, LR, SP, 32);
        b.cfi_def_cfa_offset(0);
        b.cbnz_lbl(1, 11, dispatch);
        b.cfi_restore_state();
        b.bind(branch_ret);
        b.mov_w(9, 3);
        b.movz_x(0, 1, 0);
        b.orr_x_lsl(0, 0, 9, 32);
        b.ret();
        b.cfi_endproc();
        b.end_sym_size(sym);
    }

    // 3. sm3dl_afast_run_loop
    {
        let run_call_entry = b.new_label();
        let do_blr = b.new_label();
        let miss_or_done = b.new_label();
        let miss = b.new_label();
        let done_zero_x1 = b.new_label();
        let done = b.new_label();
        let got_x0 = b.new_label();
        b.align(4);
        let sym = b.define_func_sym("sm3dl_afast_run_loop", true);
        b.cfi_startproc();
        let (rl_fs, miss_x0_off, miss_w3_off) = if abi_v4 {
            // ABI-v4 Rank 4: x20 and x23 are free callee-saved GPRs (not clobbered here).
            // Pin x19 = flat_read_table, x21 = &runState, x22 = runState->WriteTableBase,
            // hold stop_pc in w26 across loop iterations.
            b.stp_x_pre(FP, LR, SP, -80);
            b.cfi_def_cfa_offset(80);
            b.cfi_offset(FP, -80);
            b.cfi_offset(LR, -72);
            b.mov_sp(FP, SP);
            b.stp_x(19, 21, SP, 16);
            b.cfi_offset(19, -64);
            b.cfi_offset(21, -56);
            b.stp_x(22, 26, SP, 32);
            b.cfi_offset(22, -48);
            b.cfi_offset(26, -40);
            b.mov_x(21, 2);
            b.mov_w(26, 4);
            b.mov_x(11, 5);
            b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
            b.ldr_x(10, 9, OFF_CTX_MEMORY);
            b.ldr_x(19, 10, OFF_MEM_FLAT_READ as u32);
            b.ldr_x(22, 21, OFF_V4_RUNSTATE_WRITE_TABLE);
            b.ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
            (80i32, 48i32, 64i32)
        } else {
            // AY1/AZ2: Pin x19 = flat_read_table, x22 = memory + OFF_MEM_FAST_GROUPS, x23 = frame->guest
            // once at outer entry; hold stop_pc in w26 across loop iterations (no frame register needed!).
            b.stp_x_pre(FP, LR, SP, -96);
            b.cfi_def_cfa_offset(96);
            b.cfi_offset(FP, -96);
            b.cfi_offset(LR, -88);
            b.mov_sp(FP, SP);
            b.stp_x(19, 20, SP, 16);
            b.cfi_offset(19, -80);
            b.cfi_offset(20, -72);
            b.stp_x(21, 22, SP, 32);
            b.cfi_offset(21, -64);
            b.cfi_offset(22, -56);
            b.stp_x(23, 26, SP, 48);
            b.cfi_offset(23, -48);
            b.cfi_offset(26, -40);
            b.mov_x(20, 1);
            b.mov_x(21, 2);
            b.mov_w(26, 4);
            b.mov_x(11, 5);
            b.ldr_x(23, 0, 0);
            b.ldr_x(9, 20, OFF_CTX_MEMORY);
            b.ldr_x(19, 9, OFF_MEM_FLAT_READ as u32);
            b.add_x_imm(22, 9, OFF_MEM_FAST_GROUPS as u32);
            b.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
            (96i32, 64i32, 80i32)
        };
        b.bind(run_call_entry);
        b.ldr_w(12, 11, 4);
        b.ldr_x(16, 11, 8);
        b.cmp_w(12, 3);
        b.cset_w(0, CC_NE);
        b.bind(do_blr);
        b.blr(16);
        // CH1: Expand compact `x0 == 0` normal leaf return (`pc == state.r[14]`) before loop dispatch.
        b.cbnz_lbl(1, 0, got_x0);
        b.ldr_w(3, 21, OFF_STATE_R + 14 * 4);
        b.lsl_x_imm(0, 3, 32);
        b.bind(got_x0);
        b.and_w_imm(9, 0, 0xFF);
        b.cmp_w_imm(9, 1);
        b.b_cond_lbl(CC_HI, done);
        b.cbz_lbl(0, 4, done_zero_x1);
        b.lsr_x_imm(3, 0, 32);
        b.cmp_w(3, 26);
        b.b_cond_lbl(CC_EQ, done_zero_x1);
        if let Some(s) = sp {
            emit_sp_inc(b, s.counts, 13, 9, 10);
        }
        b.eor_w_sh(9, 3, 3, ShiftKind::Lsr, 11);
        b.ubfx_w(9, 9, 2, 11);
        b.adrp_sym(10, sym_fcache);
        b.add_x_lsl(13, 10, 9, 4);
        b.ldp_x(11, 12, 13, 0);
        b.cmp_x_sh(3, 11, ShiftKind::Lsr, 32);
        b.csel_x(11, 11, 12, CC_EQ);
        b.cmp_x_sh(3, 11, ShiftKind::Lsr, 32);
        b.ccmp_w_imm(11, 0, 4, CC_EQ);
        b.b_cond_lbl(CC_EQ, miss_or_done);
        b.and_w_imm(0, 11, 1);
        b.and_w_imm(11, 11, 0xFFFF_FFFE);
        b.add_x_sxtw(16, 10, 11, 0);
        b.b_lbl(do_blr);
        b.bind(miss_or_done);
        b.cmp_x_sh(3, 11, ShiftKind::Lsr, 32);
        b.b_cond_lbl(CC_EQ, done_zero_x1);
        b.bind(miss);
        b.stp_x(0, 1, SP, miss_x0_off);
        b.stp_w(3, 4, SP, miss_w3_off);
        b.mov_w(0, 3);
        b.bl_sym(sym_find);
        b.mov_x(11, 0);
        b.ldp_x(0, 1, SP, miss_x0_off);
        b.ldp_w(3, 4, SP, miss_w3_off);
        b.cbnz_lbl(1, 11, run_call_entry);
        b.bind(done_zero_x1);
        b.mov_x(1, XZR);
        b.bind(done);
        if let Some(s) = sp {
            b.adrp_sym(9, s.pc);
            b.add_lo12_sym(9, 9, s.pc);
            b.str_w(WZR, 9, 0);
        }
        if abi_v4 {
            b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
            b.str_w(4, 9, OFF_CTX_BLOCKS_REM);
            b.ldp_x(22, 26, SP, 32);
            b.ldp_x(19, 21, SP, 16);
        } else {
            b.str_w(4, 20, OFF_CTX_BLOCKS_REM);
            b.ldp_x(23, 26, SP, 48);
            b.ldp_x(21, 22, SP, 32);
            b.ldp_x(19, 20, SP, 16);
        }
        b.ldp_x_post(FP, LR, SP, rl_fs);
        b.cfi_def_cfa_offset(0);
        b.ret();
        b.cfi_endproc();
        b.end_sym_size(sym);
    }

    // 4. sm3dl_afast_call_one
    {
        b.align(4);
        let sym = b.define_func_sym("sm3dl_afast_call_one", true);
        b.cfi_startproc();
        let co_fs = if abi_v4 {
            b.stp_x_pre(FP, LR, SP, -48);
            b.cfi_def_cfa_offset(48);
            b.cfi_offset(FP, -48);
            b.cfi_offset(LR, -40);
            b.mov_sp(FP, SP);
            b.stp_x(19, 21, SP, 16);
            b.cfi_offset(19, -32);
            b.cfi_offset(21, -24);
            b.str_x(22, SP, 32);
            b.cfi_offset(22, -16);
            b.mov_x(21, 2);
            b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
            b.ldr_x(10, 9, OFF_CTX_MEMORY);
            b.ldr_x(19, 10, OFF_MEM_FLAT_READ as u32);
            b.ldr_x(22, 21, OFF_V4_RUNSTATE_WRITE_TABLE);
            b.ldr_w(12, 4, 4);
            b.ldr_x(16, 4, 8);
            b.cmp_w(12, 3);
            b.cset_w(0, CC_NE);
            b.ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
            48i32
        } else {
            b.stp_x_pre(FP, LR, SP, -64);
            b.cfi_def_cfa_offset(64);
            b.cfi_offset(FP, -64);
            b.cfi_offset(LR, -56);
            b.mov_sp(FP, SP);
            b.stp_x(19, 20, SP, 16);
            b.cfi_offset(19, -48);
            b.cfi_offset(20, -40);
            b.stp_x(21, 22, SP, 32);
            b.cfi_offset(21, -32);
            b.cfi_offset(22, -24);
            b.str_x(23, SP, 48);
            b.cfi_offset(23, -16);
            b.mov_x(20, 1);
            b.mov_x(21, 2);
            b.ldr_x(23, 0, 0);
            b.ldr_x(9, 20, OFF_CTX_MEMORY);
            b.ldr_x(19, 9, OFF_MEM_FLAT_READ as u32);
            b.add_x_imm(22, 9, OFF_MEM_FAST_GROUPS as u32);
            b.ldr_w(12, 4, 4);
            b.ldr_x(16, 4, 8);
            b.cmp_w(12, 3);
            b.cset_w(0, CC_NE);
            b.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
            64i32
        };
        b.blr(16);
        // CH1: Expand compact `x0 == 0` normal leaf return and zero `x1` for `kind <= 1`.
        let got_x0 = b.new_label();
        b.cbnz_lbl(1, 0, got_x0);
        b.ldr_w(9, 21, OFF_STATE_R + 14 * 4);
        b.lsl_x_imm(0, 9, 32);
        b.bind(got_x0);
        b.and_w_imm(9, 0, 0xFF);
        b.cmp_w_imm(9, 1);
        b.csel_x(1, XZR, 1, CC_LS);
        if abi_v4 {
            b.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
            b.str_w(4, 9, OFF_CTX_BLOCKS_REM);
            b.ldr_x(22, SP, 32);
            b.ldp_x(19, 21, SP, 16);
        } else {
            b.str_w(4, 20, OFF_CTX_BLOCKS_REM);
            b.ldr_x(23, SP, 48);
            b.ldp_x(21, 22, SP, 32);
            b.ldp_x(19, 20, SP, 16);
        }
        b.ldp_x_post(FP, LR, SP, co_fs);
        b.cfi_def_cfa_offset(0);
        b.ret();
        b.cfi_endproc();
        b.end_sym_size(sym);
    }
}
