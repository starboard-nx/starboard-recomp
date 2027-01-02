//! ARM32 VFP register moves, VMRS/VMSR, VLDR/VSTR, VPUSH/VPOP/VLDM/VSTM,
//! native AArch64 binary32 arithmetic with zero-aware fast paths, fused VCMP+VMRS,
//! and coalesced VFP runs.

use starboard_a64_elf::builder::LabelId;

use crate::abi::*;
use crate::emit_ops::*;
use crate::emitter::FnEmitter;
use crate::helpers::ShardHelper;
use crate::ir::IrInsn;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ZaKind {
    Mul,
    Add,
    Sub,
    Sqrt,
    Div,
    Vmla,
    Vmls,
}

/// Classify an unconditional VFP instruction for `try_emit_coalesced_vfp_run`:
/// - `0`: ineligible (breaks a coalesced run)
/// - `1`: guarded VFP op (F32 or F64) with `require_fz = false`
/// - `2`: guarded VFP op (F32 or F64) with `require_fz = true`
/// - `3`: zero-flag VFP register move (`VMOV`) that safely bridges guarded ops
pub fn vfp_coalesce_kind(raw: u32) -> u8 {
    if (raw >> 28) != 0xE {
        return 0;
    }
    // Bridging zero-flag VMOVs (never modify FPSCR, never fault, handled by sm3dl_asm_exec_vfp).
    if matches!(raw & 0x0FF0_0F7F, 0x0E00_0A10 | 0x0E10_0A10) {
        let core = (raw >> 12) & 0xF;
        if core < 15 {
            return 3;
        }
        return 0;
    }
    if (raw & 0x0FBF_0ED0) == 0x0EB0_0A40 {
        if (raw & (1 << 8)) == 0 || (raw & ((1 << 22) | (1 << 5))) == 0 {
            return 3;
        }
        return 0;
    }
    if matches!(raw & 0x0FF0_0FD0, 0x0C40_0B10 | 0x0C50_0B10) {
        let first_core = (raw >> 12) & 0xF;
        let second_core = (raw >> 16) & 0xF;
        let dbl_reg = (raw & 0xF) + (((raw >> 5) & 1) * 16);
        if first_core != 15 && second_core != 15 && dbl_reg < 16 {
            return 3;
        }
        return 0;
    }
    if (raw & 0x0F00_0E10) != 0x0E00_0A00 {
        return 0;
    }
    if is_vfp_binary64_supported(raw) {
        let unary = raw & 0x0FBF_0FD0;
        if matches!(
            unary,
            0x0EB0_0BC0 // VABS.F64
                | 0x0EB1_0B40 // VNEG.F64
                | 0x0EB8_0B40 // VCVT.F64.U32
                | 0x0EB8_0BC0 // VCVT.F64.S32
                | 0x0EBD_0BC0 // VCVT.S32.F64
                | 0x0EBC_0BC0 // VCVT.U32.F64
                | 0x0EB7_0AC0 // VCVT.F64.F32
        ) {
            return 1;
        }
        if matches!(unary, 0x0EB4_0B40 | 0x0EB4_0BC0) {
            return 0; // VCMP.F64 writes FPSCR NZCV / often fuses with VMRS
        }
        return 2; // VADD/VSUB/VMUL/VDIV/VMLA/VMLS/VSQRT.F64, VCVT.F32.F64
    }
    if (raw & 0x0F00_0F10) != 0x0E00_0A00 {
        return 0;
    }
    let unary = raw & 0x0FBF_0FD0;
    if matches!(
        unary,
        0x0EB0_0AC0 // VABS
            | 0x0EB1_0A40 // VNEG
            | 0x0EB8_0AC0 // VCVT.F32.S32
            | 0x0EB8_0A40 // VCVT.F32.U32
            | 0x0EBC_0AC0 // VCVT.U32.F32
            | 0x0EBD_0AC0 // VCVT.S32.F32
    ) {
        return 1;
    }
    if unary == 0x0EB1_0AC0 {
        return 2; // VSQRT
    }
    if matches!(
        raw & 0x0FB0_0F50,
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
        return 2;
    }
    0
}

impl<'a, 'b> FnEmitter<'a, 'b> {
    /// BR1: Compute compact `fpscr_bad = ((fpscr >> 8) & 0x1FFFF) - 0x10000` in 3 insns
    /// (`ldr; ubfx #8,#17; sub #0x10, lsl #12`) instead of 5 (`ldr; eor; mov; movk; and`).
    /// Zero iff `FZ=1`, `RMode=RN(0)`, `Stride=0`, `Len=0`, exception enables=0, RAZ bits=0
    /// (strictly implies `(fpscr ^ 0x0100_0000) & 0x0137_9F00 == 0` while preserving `DN` bit 25,
    /// `NZCV` bits 31..28, and cumulative exception flags bits 7..0; non-zero routes safely to `slow_lbl`).
    pub fn emit_refresh_fpscr_cache(&mut self, to_cold: bool) {
        if !self.plan.use_fpscr_cache {
            return;
        }
        let greg = self.guest_base_reg();
        if let Some(reg) = self.plan.fpscr_bad_reg {
            let reg = reg as u32;
            if to_cold {
                self.scratch.cold.ldr_w(10, greg, OFF_GUEST_FPSCR);
                self.scratch.cold.ubfx_w(10, 10, 8, 17);
                self.scratch.cold.sub_w_imm(reg, 10, 0x10000);
            } else {
                self.hot().ldr_w(10, greg, OFF_GUEST_FPSCR);
                self.hot().ubfx_w(10, 10, 8, 17);
                self.hot().sub_w_imm(reg, 10, 0x10000);
            }
        } else if to_cold {
            self.scratch.cold.ldr_w(8, greg, OFF_GUEST_FPSCR);
            self.scratch.cold.ubfx_w(8, 8, 8, 17);
            self.scratch.cold.sub_w_imm(8, 8, 0x10000);
            self.scratch.cold.str_w(8, SP, self.fpscr_spill_off as u32);
        } else {
            let foff = self.fpscr_spill_off as u32;
            self.hot().ldr_w(8, greg, OFF_GUEST_FPSCR);
            self.hot().ubfx_w(8, 8, 8, 17);
            self.hot().sub_w_imm(8, 8, 0x10000);
            self.hot().str_w(8, SP, foff);
            self.w8_has_fpscr_bad = self.in_cond_depth == 0;
        }
    }

    pub fn emit_vfp_fpscr_mode_guard(&mut self, slow_lbl: LabelId, require_fz: bool) {
        self.emit_vfp_fpscr_mode_guard_ex(slow_lbl, require_fz, false);
    }

    pub fn emit_vfp_fpscr_mode_guard_ex(
        &mut self,
        slow_lbl: LabelId,
        require_fz: bool,
        preserve_nzcv: bool,
    ) {
        if self.skip_vfp_fpscr_guard {
            return;
        }
        if self.plan.use_fpscr_cache {
            let foff = self.fpscr_spill_off as u32;
            let reg = if let Some(r) = self.plan.fpscr_bad_reg {
                r as u32
            } else {
                if !self.w8_has_fpscr_bad {
                    self.hot().ldr_w(8, SP, foff);
                    if self.in_cond_depth == 0 {
                        self.w8_has_fpscr_bad = true;
                    }
                }
                8
            };
            let _ = require_fz;
            // AT2 + BR1: `reg == 0` in standard FZ=1/RN mode; `cbnz reg, slow_lbl` routes
            // any non-standard mode (including FZ=0) bit-exactly to `slow_lbl`.
            if preserve_nzcv {
                self.emit_cold_cbnz_preserve_nzcv(0, reg, slow_lbl);
            } else {
                self.emit_cold_cbnz(0, reg, slow_lbl);
            }
            return;
        }
        // BR1: Uncached guard in 4 insns (require_fz) or 3 insns (!require_fz), zero NZCV clobber!
        let greg = self.guest_base_reg();
        self.hot().ldr_w(13, greg, OFF_GUEST_FPSCR);
        if require_fz {
            self.hot().ubfx_w(10, 13, 8, 17);
            self.hot().sub_w_imm(10, 10, 0x10000);
            if preserve_nzcv {
                self.emit_cold_cbnz_preserve_nzcv(0, 10, slow_lbl);
            } else {
                self.emit_cold_cbnz(0, 10, slow_lbl);
            }
        } else {
            self.hot().ubfx_w(10, 13, 8, 16);
            if preserve_nzcv {
                self.emit_cold_cbnz_preserve_nzcv(0, 10, slow_lbl);
            } else {
                self.emit_cold_cbnz(0, 10, slow_lbl);
            }
        }
    }

    pub fn emit_vfp_slow_call(&mut self, raw: u32, pc: u32) {
        self.uses_vfp_slow = true;
        self.scratch.cold.load_u32(0, raw);
        if ((pc >> 16) & 0xFFFF) == ((self.func.entry >> 16) & 0xFFFF) {
            self.scratch.cold.movz_w(1, pc & 0xFFFF, 0);
            self.scratch.cold.bl_lbl(self.vfp_slow_lbl);
        } else {
            self.scratch.cold.load_u32(1, pc);
            self.scratch.cold.bl_lbl(self.vfp_slow_raw_lbl);
        }
    }

    pub fn emit_vfp_slow_tail_preserve_nzcv(
        &mut self,
        slow_lbl: LabelId,
        done_lbl: LabelId,
        raw: u32,
        pc: u32,
        saved_nzcv: Option<crate::emitter::ColdNzcvSave>,
    ) {
        if let Some(sn) = saved_nzcv {
            debug_assert!(self.hw_nzcv_valid);
            self.bind_cold_done_preserve_nzcv(done_lbl, sn);
        } else {
            self.hot().bind(done_lbl);
        }
        self.scratch.cold.bind(slow_lbl);
        self.emit_cold_nzcv_entry(saved_nzcv);
        self.emit_vfp_slow_call(raw, pc);
        self.emit_cold_nzcv_exit(saved_nzcv);
        self.scratch.cold.b_lbl(done_lbl);
    }

    pub fn emit_vfp_slow_tail_recent_preserve_nzcv(
        &mut self,
        slow_lbl: LabelId,
        done_lbl: LabelId,
        raw: u32,
        pc: u32,
        recent_lane: Option<(usize, u32)>,
        saved_nzcv: Option<crate::emitter::ColdNzcvSave>,
    ) {
        if let Some(sn) = saved_nzcv {
            debug_assert!(self.hw_nzcv_valid);
            self.bind_cold_done_preserve_nzcv(done_lbl, sn);
        } else {
            self.hot().bind(done_lbl);
        }
        self.scratch.cold.bind(slow_lbl);
        self.emit_cold_nzcv_entry(saved_nzcv);
        self.emit_vfp_slow_call(raw, pc);
        let greg = self.guest_base_reg();
        if let Some((lane, sreg)) = recent_lane {
            if self.in_cond_depth == 0 && self.vfp_recent_useful_pcs.contains(&pc) {
                self.scratch.cold.ldr_s(sreg, greg, OFF_GUEST_VFP + (lane as u32) * 4);
                self.recent_vfp[lane] = sreg as u8;
            }
        }
        self.emit_cold_nzcv_exit(saved_nzcv);
        self.scratch.cold.b_lbl(done_lbl);
    }

    pub fn emit_vfp_slow_tail(&mut self, slow_lbl: LabelId, done_lbl: LabelId, raw: u32, pc: u32) {
        self.hot().bind(done_lbl);
        self.scratch.cold.bind(slow_lbl);
        self.emit_vfp_slow_call(raw, pc);
        self.scratch.cold.b_lbl(done_lbl);
    }

    /// CS-1: Slow tail that reloads unpromoted `lane` into `sreg` on the cold fallback only when
    /// `vfp_recent_useful_pcs` confirms a downstream consumer will hit `self.recent_vfp[lane]`
    /// (zero wasted `.cold` instructions!).
    pub fn emit_vfp_slow_tail_recent(
        &mut self,
        slow_lbl: LabelId,
        done_lbl: LabelId,
        raw: u32,
        pc: u32,
        recent_lane: Option<(usize, u32)>,
    ) {
        self.hot().bind(done_lbl);
        self.scratch.cold.bind(slow_lbl);
        self.emit_vfp_slow_call(raw, pc);
        let greg = self.guest_base_reg();
        if let Some((lane, sreg)) = recent_lane {
            if self.in_cond_depth == 0 && self.vfp_recent_useful_pcs.contains(&pc) {
                self.scratch.cold.ldr_s(sreg, greg, OFF_GUEST_VFP + (lane as u32) * 4);
                self.recent_vfp[lane] = sreg as u8;
            }
        }
        self.scratch.cold.b_lbl(done_lbl);
    }

    pub fn emit_vfp(&mut self, raw: u32, pc: u32) {
        let greg = self.guest_base_reg();
        // 1. Zero-flag VFP register moves
        if (raw & 0x0FF0_0F7F) == 0x0E00_0A10 {
            let core = ((raw >> 12) & 0xF) as u8;
            let lane = ((((raw >> 16) & 0xF) * 2) + ((raw >> 7) & 1)) as u8;
            let src_w = self.reg_or_load_ro(9, core, pc);
            if let Some(s) = self.plan.vfp_map[lane as usize] {
                self.hot().fmov_s_w(s as u32, src_w);
            } else if self.in_cond_depth == 0 && self.vfp_recent_useful_pcs.contains(&pc) {
                // CV-4: Keep `VMOV sN, rT` hot in `s0`/`s1` when a following VFP consumer reads it,
                // avoiding an int->FP cross-domain store-to-load stall on Cortex-A57.
                let scratch_s = if self.recent_vfp.iter().any(|&v| v == 0)
                    && !self.recent_vfp.iter().any(|&v| v == 1)
                {
                    1u32
                } else {
                    0u32
                };
                self.hot().fmov_s_w(scratch_s, src_w);
                self.hot().str_s(scratch_s, greg, OFF_GUEST_VFP + (lane as u32) * 4);
            } else {
                self.hot().str_w(src_w, greg, OFF_GUEST_VFP + (lane as u32) * 4);
            }
            return;
        }
        if (raw & 0x0FF0_0F7F) == 0x0E10_0A10 {
            let core = ((raw >> 12) & 0xF) as u8;
            let lane = ((((raw >> 16) & 0xF) * 2) + ((raw >> 7) & 1)) as u8;
            if core < 15 {
                let dst_w = self.dst_reg(9, core);
                if let Some(s) = self.plan.vfp_map[lane as usize] {
                    self.hot().fmov_w_s(dst_w, s as u32);
                } else {
                    let prev = self.recent_vfp[lane as usize];
                    if prev != 0xFF {
                        self.hot().fmov_w_s(dst_w, prev as u32);
                    } else {
                        self.hot().ldr_w(dst_w, greg, OFF_GUEST_VFP + (lane as u32) * 4);
                    }
                }
                self.commit_dst(dst_w, core);
            }
            return;
        }
        if (raw & 0x0FBF_0ED0) == 0x0EB0_0A40 {
            if (raw & (1 << 8)) != 0 {
                if (raw & ((1 << 22) | (1 << 5))) == 0 {
                    let dst = (((raw >> 12) & 0xF) * 2) as u32;
                    let src = ((raw & 0xF) * 2) as u32;
                    self.hot().ldur_x(9, greg, (OFF_GUEST_VFP + src * 4) as i32);
                    self.hot().stur_x(9, greg, (OFF_GUEST_VFP + dst * 4) as i32);
                    return;
                }
            } else {
                let dst = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as usize;
                let src = (((raw & 0xF) * 2) + ((raw >> 5) & 1)) as usize;
                if dst == src {
                    return;
                }
                let src_s = self.plan.vfp_map[src];
                let dst_s = self.plan.vfp_map[dst];
                match (src_s, dst_s) {
                    (Some(ss), Some(ds)) => self.hot().mov_v16b(ds as u32, ss as u32),
                    (Some(ss), None) => {
                        self.hot().str_s(ss as u32, greg, OFF_GUEST_VFP + (dst as u32) * 4);
                        if self.in_cond_depth == 0 {
                            self.recent_vfp[dst] = ss;
                        }
                    }
                    (None, Some(ds)) => {
                        let prev = self.recent_vfp[src];
                        if prev != 0xFF {
                            self.hot().mov_v16b(ds as u32, prev as u32);
                        } else {
                            self.hot().ldr_s(ds as u32, greg, OFF_GUEST_VFP + (src as u32) * 4);
                        }
                    }
                    (None, None) => {
                        let prev = self.recent_vfp[src];
                        let sreg = if prev != 0xFF {
                            prev as u32
                        } else {
                            self.hot().ldr_s(0, greg, OFF_GUEST_VFP + (src as u32) * 4);
                            0
                        };
                        self.hot().str_s(sreg, greg, OFF_GUEST_VFP + (dst as u32) * 4);
                        if self.in_cond_depth == 0 {
                            self.recent_vfp[dst] = sreg as u8;
                            self.recent_vfp[src] = sreg as u8;
                        }
                    }
                }
                return;
            }
        }
        if matches!(raw & 0x0FF0_0FD0, 0x0C40_0B10 | 0x0C50_0B10) {
            let to_core = (raw & (1 << 20)) != 0;
            let first_core = ((raw >> 12) & 0xF) as u8;
            let second_core = ((raw >> 16) & 0xF) as u8;
            let dbl_reg = (raw & 0xF) + (((raw >> 5) & 1) * 16);
            if first_core != 15 && second_core != 15 && dbl_reg < 16 {
                let first_lane = dbl_reg * 2;
                let off = (OFF_GUEST_VFP + first_lane * 4) as i32;
                if to_core {
                    self.hot().ldp_w(9, 10, greg, off);
                    self.emit_store_guest_reg(9, first_core);
                    self.emit_store_guest_reg(10, second_core);
                } else {
                    let lo_w = self.reg_or_load_ro(9, first_core, pc);
                    let hi_w = self.reg_or_load_ro(10, second_core, pc);
                    self.hot().stp_w(lo_w, hi_w, greg, off);
                }
                return;
            }
        }

        // 2. VMRS / VMSR
        if (raw & 0x0FFF_0FFF) == 0x0EF1_0A10 {
            let core = ((raw >> 12) & 0xF) as u8;
            if core == 15 {
                if !self.uses_flags || !self.flags_needed(pc) {
                    return;
                }
                if self.in_cond_depth == 0 {
                    self.nzcv_in_hw_only = false;
                } else {
                    self.emit_materialize_nzcv();
                }
                self.touched_w24 = true;
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
                self.hot().ldr_w(24, greg, OFF_GUEST_FPSCR);
                self.hot().and_w_imm(24, 24, 0xF000_0000);
                return;
            }
            let dst_w = self.dst_reg(9, core);
            if self.ctx.cfg.vfp_mode != 0 {
                self.hot().mrs_fpsr(9);
                self.hot().movz_w(11, 0x9F, 0);
                self.hot().and_w(9, 9, 11);
                self.hot().ldr_w(10, greg, OFF_GUEST_FPSCR);
                self.hot().orr_w(dst_w, 10, 9);
                self.hot().str_w(dst_w, greg, OFF_GUEST_FPSCR);
            } else {
                self.hot().ldr_w(dst_w, greg, OFF_GUEST_FPSCR);
            }
            self.commit_dst(dst_w, core);
            return;
        }
        if (raw & 0x0FFF_0FFF) == 0x0EE1_0A10 {
            let core = ((raw >> 12) & 0xF) as u8;
            if core != 15 {
                let src_w = self.reg_or_load_ro(9, core, pc);
                self.hot().str_w(src_w, greg, OFF_GUEST_FPSCR);
                if self.ctx.cfg.vfp_mode != 0 {
                    let same_lbl = self.new_label();
                    self.hot().mrs_fpcr(10);
                    self.hot().eor_w(11, 10, src_w);
                    self.hot().and_w_imm(11, 11, 0x03C0_0000);
                    self.hot().cbz_lbl(0, 11, same_lbl);
                    self.hot().and_x_imm(10, 10, 0xFFFF_FFFF_FC3F_FFFF);
                    self.hot().and_w_imm(11, src_w, 0x03C0_0000);
                    self.hot().orr_x(10, 10, 11);
                    self.hot().msr_fpcr(10);
                    self.hot().bind(same_lbl);
                    self.hot().msr_fpsr(XZR);
                    self.emit_refresh_fpscr_cache(false);
                }
                return;
            }
        }

        // 3. Direct VLDR/VSTR (.32 and .64)
        if matches!(raw & 0x0F30_0E00, 0x0D00_0A00 | 0x0D10_0A00) {
            let load = (raw & (1 << 20)) != 0;
            let add_offset = (raw & (1 << 23)) != 0;
            let is_double = (raw & (1 << 8)) != 0;
            let rn = ((raw >> 16) & 0xF) as u8;
            if (!is_double || (raw & (1 << 22)) == 0) && (load || rn != 15) {
                let lane = if is_double {
                    (((raw >> 12) & 0xF) * 2) as usize
                } else {
                    ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as usize
                };
                let offset = (raw & 0xFF) * 4;
                let lane_off = OFF_GUEST_VFP + (lane as u32) * 4;
                let addr_w = if rn == 15 {
                    let base_pc = pc.wrapping_add(8) & !3;
                    let addr = if add_offset {
                        base_pc.wrapping_add(offset)
                    } else {
                        base_pc.wrapping_sub(offset)
                    };
                    if let Some(lit_img) = self.ctx.literal_image {
                        if self.ctx.cfg.fold_literals && load {
                            let size = if is_double { 8 } else { 4 };
                            if let Some(literal) = lit_img.word(addr, size) {
                                self.scratch.folded_literals.insert(addr);
                                if is_double {
                                    let lo = literal as u32;
                                    let hi = (literal >> 32) as u32;
                                    let lo_w = if lo == 0 {
                                        WZR
                                    } else {
                                        self.hot().load_u32(9, lo);
                                        9
                                    };
                                    let hi_w = if hi == 0 {
                                        WZR
                                    } else {
                                        self.hot().load_u32(10, hi);
                                        10
                                    };
                                    self.hot().stp_w(lo_w, hi_w, greg, lane_off as i32);
                                } else if let Some(ds) = self.plan.vfp_map[lane] {
                                    let lit32 = literal as u32;
                                    if lit32 == 0 {
                                        self.hot().fmov_s_w(ds as u32, WZR);
                                    } else if let Some(imm8) = encode_a64_fmov_s_imm(lit32) {
                                        self.hot().fmov_s_imm(ds as u32, imm8);
                                    } else {
                                        self.hot().load_u32(9, lit32);
                                        self.hot().fmov_s_w(ds as u32, 9);
                                    }
                                } else {
                                    let lit32 = literal as u32;
                                    let keep_hot = self.in_cond_depth == 0
                                        && self.vfp_recent_useful_pcs.contains(&pc);
                                    if lit32 == 0 {
                                        if keep_hot {
                                            let scratch_s = if self.recent_vfp.iter().any(|&v| v == 0)
                                                && !self.recent_vfp.iter().any(|&v| v == 1)
                                            {
                                                1u32
                                            } else {
                                                0u32
                                            };
                                            self.hot().fmov_s_w(scratch_s, WZR);
                                            self.hot().str_s(scratch_s, greg, lane_off);
                                        } else {
                                            self.hot().str_w(WZR, greg, lane_off);
                                        }
                                    } else if let Some(imm8) = encode_a64_fmov_s_imm(lit32) {
                                        if keep_hot {
                                            let scratch_s = if self.recent_vfp.iter().any(|&v| v == 0)
                                                && !self.recent_vfp.iter().any(|&v| v == 1)
                                            {
                                                1u32
                                            } else {
                                                0u32
                                            };
                                            self.hot().fmov_s_imm(scratch_s, imm8);
                                            self.hot().str_s(scratch_s, greg, lane_off);
                                        } else {
                                            self.hot().load_u32(9, lit32);
                                            self.hot().str_w(9, greg, lane_off);
                                        }
                                    } else {
                                        self.hot().load_u32(9, lit32);
                                        self.hot().str_w(9, greg, lane_off);
                                    }
                                }
                                return;
                            }
                        }
                    }
                    self.hot().load_u32(13, addr);
                    13
                } else {
                    {
                        let signed_off = if add_offset { offset as i32 } else { -(offset as i32) };
                        // BS4b: Apply affine `MOV`/`ADD`/`SUB #imm` alias when total offset fits 12-bit imm.
                        let (cache_rn, cache_off) = self
                            .cache_alias_base
                            .get(&pc)
                            .copied()
                            .filter(|&(_, d)| (-4095..=4095).contains(&(signed_off + d)))
                            .map_or((rn, signed_off), |(ar, d)| (ar, signed_off + d));
                        if load {
                            if is_double {
                                if self.try_emit_cached_read(8, pc, cache_rn, cache_off, 0, None, false) {
                                    self.hot().stur_x(0, greg, lane_off as i32);
                                    return;
                                }
                            } else {
                                let dst_s = self.plan.vfp_map[lane].map_or(0u32, |s| s as u32);
                                if self.try_emit_cached_read(4, pc, cache_rn, cache_off, 0, Some(dst_s), false) {
                                    if self.plan.vfp_map[lane].is_none() {
                                        self.hot().str_s(0, greg, lane_off);
                                        if self.in_cond_depth == 0 {
                                            self.recent_vfp[lane] = 0;
                                        }
                                    }
                                    return;
                                }
                            }
                        } else if is_double {
                            if self.can_hit_wcache(8, cache_rn, cache_off) {
                                self.hot().ldur_x(2, greg, lane_off as i32);
                                if self.try_emit_cached_write(8, pc, cache_rn, cache_off, 2, None) {
                                    return;
                                }
                            }
                        } else if self.can_hit_wcache(4, cache_rn, cache_off) {
                            let src_s = if let Some(sr) = self.plan.vfp_map[lane] {
                                sr as u32
                            } else if self.recent_vfp[lane] != 0xFF {
                                self.recent_vfp[lane] as u32
                            } else {
                                self.hot().ldr_s(0, greg, lane_off);
                                0
                            };
                            if self.try_emit_cached_write(4, pc, cache_rn, cache_off, 2, Some(src_s)) {
                                return;
                            }
                        }
                    }
                    if offset == 0 {
                        if load {
                            self.reg_or_load_ro(13, rn, pc)
                        } else {
                            self.reg_or_load_ro_w14(13, rn, pc)
                        }
                    } else if add_offset {
                        let base = self.reg_or_load_ro(9, rn, pc);
                        self.hot().add_w_imm(13, base, offset);
                        13
                    } else {
                        let base = self.reg_or_load_ro(9, rn, pc);
                        self.hot().sub_w_imm(13, base, offset);
                        13
                    }
                };
                let seed_rcache = if load
                    && rn != 15
                    && self.in_cond_depth == 0
                    && self.rcache_seed_pcs.contains(&pc)
                {
                    let signed_off = if add_offset { offset as i32 } else { -(offset as i32) };
                    Some((rn, signed_off))
                } else {
                    None
                };
                let seed_wcache = if !load
                    && rn != 15
                    && self.in_cond_depth == 0
                    && self.plan.wcache_fp_reg.is_some()
                    && self.wcache_seed_pcs.contains(&pc)
                {
                    let signed_off = if add_offset { offset as i32 } else { -(offset as i32) };
                    Some((rn, signed_off))
                } else {
                    None
                };
                if is_double {
                    if load {
                        self.emit_fast_read64(pc, addr_w, seed_rcache);
                        self.hot().stur_x(0, greg, lane_off as i32);
                    } else {
                        self.hot().ldur_x(2, greg, lane_off as i32);
                        self.emit_fast_write64(pc, addr_w, seed_wcache);
                    }
                } else if load {
                    let dst_s = self.plan.vfp_map[lane].map_or(0u32, |s| s as u32);
                    self.emit_fast_read(4, pc, addr_w, 0, Some(dst_s), seed_rcache, false);
                    if self.plan.vfp_map[lane].is_none() {
                        self.hot().str_s(0, greg, lane_off);
                        if self.in_cond_depth == 0 {
                            self.recent_vfp[lane] = 0;
                        }
                    }
                } else if let Some(sr) = self.plan.vfp_map[lane] {
                    self.emit_fast_write(4, pc, addr_w, 2, Some(sr as u32), seed_wcache);
                } else {
                    let src_s = if self.recent_vfp[lane] != 0xFF {
                        self.recent_vfp[lane] as u32
                    } else {
                        self.hot().ldr_s(0, greg, lane_off);
                        0
                    };
                    self.emit_fast_write(4, pc, addr_w, 2, Some(src_s), seed_wcache);
                }
                return;
            }
        }

        // 3b. Direct VPUSH / VPOP / VLDMIA / VSTMIA single-page fast path
        let is_vpush = (raw & 0x0FBF_0E00) == 0x0D2D_0A00;
        let is_vpop = (raw & 0x0FBF_0E00) == 0x0CBD_0A00;
        let is_vldm = (raw & 0x0F90_0E00) == 0x0C90_0A00;
        let is_vstm = (raw & 0x0F90_0E00) == 0x0C80_0A00;
        if is_vpush || is_vpop || is_vldm || is_vstm {
            let rn = if is_vpush || is_vpop {
                13u8
            } else {
                ((raw >> 16) & 0xF) as u8
            };
            let words = (raw & 0xFF) as usize;
            let is_double = (raw & (1 << 8)) != 0;
            let high_bit = (raw & (1 << 22)) != 0;
            let first = (((raw >> 12) & 0xF) * 2
                + if is_double { 0 } else if high_bit { 1 } else { 0 }) as usize;
            let valid = rn != 15
                && words > 0
                && (!is_double || (!high_bit && (words & 1) == 0))
                && first + words <= 32;
            if valid {
                debug_assert!(self.needs_memory_reg);
                let saved_rc = self.rcache;
                let saved_wc = self.wcache;
                let saved_wc_stamped = self.wcache_gen_stamped;
                let had_w8 = self.w8_has_fpscr_bad;
                let load = is_vpop || is_vldm;
                let writeback = is_vpush || is_vpop || (raw & (1 << 21)) != 0;
                let byte_count = (words * 4) as u32;
                let start_off: i32 = if is_vpush { -(byte_count as i32) } else { 0 };
                let post_shift: i32 = if is_vpush {
                    -(byte_count as i32)
                } else if writeback {
                    byte_count as i32
                } else {
                    0
                };
                let post_cache_off: i32 = start_off - post_shift;
                let (addr_w, upd_w) = if is_vpush {
                    let base = self.reg_or_load(9, rn, pc);
                    self.hot().sub_w_imm(14, base, byte_count);
                    (14u32, 14u32)
                } else {
                    let base = self.reg_or_load(13, rn, pc);
                    let aw = if base == 9 {
                        self.hot().mov_w(13, 9);
                        13
                    } else {
                        base
                    };
                    if writeback {
                        self.hot().add_w_imm(14, aw, byte_count);
                    }
                    (aw, 14u32)
                };
                let slow_lbl = self.new_label();
                let done_lbl = self.new_label();
                let vfp_map = self.plan.vfp_map;
                let has_q = words >= 4
                    && (0..=words - 4)
                        .step_by(4)
                        .any(|k| (0..4).all(|j| vfp_map[first + k + j].is_none()));
                let mut reuse_wcache = false;
                let mut seed_wcache = false;
                if load {
                    debug_assert!(self.plan.needs_mem_reads);
                    let vldm_rc_eligible = self.in_cond_depth == 0;
                    let mut reuse_rcache = false;
                    let mut reuse_wcache_read = false;
                    let mut cache_base_off = 0i32;
                    // BS4b: Allow non-writeback `VLDM` to hit `rcache`/`wcache` through `ADD/SUB #imm` alias.
                    let (eff_rn, alias_off) = if !writeback {
                        self.cache_alias_base.get(&pc).copied().unwrap_or((rn, 0))
                    } else {
                        (rn, 0)
                    };
                    if vldm_rc_eligible {
                        if let Some((rc_rn, c_off)) = saved_rc {
                            if rc_rn == eff_rn {
                                let adj_c_off = c_off - alias_off;
                                let d_min = -adj_c_off;
                                let d_max = (byte_count as i32) - adj_c_off;
                                let pos_ok = d_min >= 0 && d_max <= 4096 && d_min <= 512;
                                let neg_ok = d_min < 0 && (-d_min) <= 512 && byte_count <= 4096;
                                if pos_ok || neg_ok {
                                    reuse_rcache = true;
                                    cache_base_off = adj_c_off;
                                }
                            }
                        }
                        if !reuse_rcache && self.plan.wcache_ptr_reg.is_some() {
                            if let Some((wc_rn, c_off)) = saved_wc {
                                if wc_rn == eff_rn {
                                    let adj_c_off = c_off - alias_off;
                                    let d_min = -adj_c_off;
                                    let d_max = (byte_count as i32) - adj_c_off;
                                    let pos_ok = d_min >= 0 && d_max <= 4096 && d_min <= 512;
                                    let neg_ok = d_min < 0 && (-d_min) <= 512 && byte_count <= 4096;
                                    if pos_ok || neg_ok {
                                        reuse_wcache_read = true;
                                        cache_base_off = adj_c_off;
                                    }
                                }
                            }
                        }
                    }
                    let seed_rcache = !reuse_rcache
                        && !reuse_wcache_read
                        && vldm_rc_eligible
                        && (-4095..=4095).contains(&post_cache_off)
                        && self.rcache_seed_pcs.contains(&pc);
                    let (base_ptr, off_bias): (u32, i32) = if reuse_rcache || reuse_wcache_read {
                        self.emit_materialize_nzcv();
                        self.hw_nzcv_valid = false;
                        self.hw_nz_valid = false;
                        let (off_reg, ptr_reg) = if reuse_rcache {
                            (16u32, 15u32)
                        } else {
                            (17u32, self.plan.wcache_ptr_reg.unwrap() as u32)
                        };
                        let d_min_i = -cache_base_off;
                        if d_min_i >= 0 {
                            let d_min = d_min_i as u32;
                            let d_max = ((byte_count as i32) - cache_base_off) as u32;
                            self.hot().cmp_w_imm(off_reg, 4096 - d_max);
                            self.emit_cold_b(CC_HI, slow_lbl);
                            if d_min == 0 {
                                (ptr_reg, 0)
                            } else if (d_min & 3) == 0
                                && d_min + byte_count <= 256
                                && (!has_q || (d_min & 15) == 0)
                            {
                                (ptr_reg, d_min as i32)
                            } else {
                                self.hot().add_x_imm(12, ptr_reg, d_min);
                                (12u32, 0)
                            }
                        } else {
                            let lo = (-d_min_i) as u32;
                            self.hot().sub_w_imm(9, off_reg, lo);
                            self.hot().cmp_w_imm(9, 4096 - byte_count);
                            self.emit_cold_b(CC_HI, slow_lbl);
                            self.hot().sub_x_imm(12, ptr_reg, lo);
                            (12u32, 0)
                        }
                    } else if seed_rcache {
                        self.emit_fast_read_check(addr_w, byte_count, slow_lbl, 16);
                        self.hot().add_x_uxtw(15, 11, addr_w, 0);
                        (15u32, 0)
                    } else {
                        self.emit_fast_read_check(addr_w, byte_count, slow_lbl, 12);
                        self.hot().add_x_uxtw(12, 11, addr_w, 0);
                        (12u32, 0)
                    };
                    if has_q {
                        self.hot().add_x_imm(10, greg, OFF_GUEST_VFP + (first as u32) * 4);
                    }
                    let mut idx = 0usize;
                    while idx + 1 < words {
                        let mem_off = off_bias + (idx * 4) as i32;
                        if has_q
                            && (idx & 3) == 0
                            && (mem_off & 15) == 0
                            && idx + 7 < words
                            && (0..8).all(|j| vfp_map[first + idx + j].is_none())
                        {
                            self.hot().ldp_q(0, 1, base_ptr, mem_off);
                            self.hot().stp_q(0, 1, 10, (idx * 4) as i32);
                            idx += 8;
                            continue;
                        }
                        if has_q
                            && (idx & 3) == 0
                            && (mem_off & 15) == 0
                            && idx + 3 < words
                            && (0..4).all(|j| vfp_map[first + idx + j].is_none())
                        {
                            self.hot().ldr_q(0, base_ptr, mem_off as u32);
                            self.hot().str_q(0, 10, (idx * 4) as u32);
                            idx += 4;
                            continue;
                        }
                        let l0 = first + idx;
                        let l1 = l0 + 1;
                        let d0 = vfp_map[l0].map_or(0u32, |s| s as u32);
                        let d1 = vfp_map[l1].map_or(1u32, |s| s as u32);
                        self.hot().ldp_s(d0, d1, base_ptr, mem_off);
                        if vfp_map[l0].is_none() && vfp_map[l1].is_none() {
                            self.hot().stp_s(0, 1, greg, (OFF_GUEST_VFP + (l0 as u32) * 4) as i32);
                        } else {
                            if vfp_map[l0].is_none() {
                                self.hot().str_s(0, greg, OFF_GUEST_VFP + (l0 as u32) * 4);
                            }
                            if vfp_map[l1].is_none() {
                                self.hot().str_s(1, greg, OFF_GUEST_VFP + (l1 as u32) * 4);
                            }
                        }
                        idx += 2;
                    }
                    if idx < words {
                        let l0 = first + idx;
                        let d0 = vfp_map[l0].map_or(0u32, |s| s as u32);
                        self.hot().ldr_s(d0, base_ptr, (off_bias + (idx * 4) as i32) as u32);
                        if vfp_map[l0].is_none() {
                            self.hot().str_s(0, greg, OFF_GUEST_VFP + (l0 as u32) * 4);
                        }
                    }
                    if writeback {
                        self.emit_store_guest_reg(upd_w, rn);
                    }
                    self.hot().bind(done_lbl);
                    if self.in_cond_depth == 0 {
                        self.rcache = saved_rc;
                        self.wcache = saved_wc;
                        self.wcache_gen_stamped = saved_wc_stamped;
                        if post_shift != 0 {
                            self.shift_caches_on_rn_delta(rn, post_shift);
                        }
                        if seed_rcache {
                            self.rcache = Some((rn, post_cache_off));
                        }
                    } else {
                        self.clear_mem_caches();
                    }
                } else {
                    debug_assert!(self.plan.needs_mem_writes);
                    let vstm_wc_eligible = self.in_cond_depth == 0 && self.plan.wcache_fp_reg.is_some();
                    let mut wcache_base_off = start_off;
                    let (eff_rn, alias_off) = if !writeback {
                        self.cache_alias_base.get(&pc).copied().unwrap_or((rn, 0))
                    } else {
                        (rn, 0)
                    };
                    if vstm_wc_eligible {
                        if let Some((wc_rn, c_off)) = saved_wc {
                            if wc_rn == eff_rn {
                                let adj_c_off = c_off - alias_off;
                                let d_min = start_off - adj_c_off;
                                let d_max = (start_off + byte_count as i32) - adj_c_off;
                                let pos_ok = d_min >= 0 && d_max <= 4096 && d_min <= 512;
                                let neg_ok = d_min < 0 && (-d_min) <= 512 && byte_count <= 4096;
                                if pos_ok || neg_ok {
                                    reuse_wcache = true;
                                    wcache_base_off = adj_c_off;
                                }
                            }
                        }
                    }
                    seed_wcache = !reuse_wcache
                        && vstm_wc_eligible
                        && (-4095..=4095).contains(&post_cache_off)
                        && self.wcache_seed_pcs.contains(&pc);
                    let seed_rcache_from_vstm = !reuse_wcache
                        && !seed_wcache
                        && self.in_cond_depth == 0
                        && self.plan.needs_mem_reads
                        && (-4095..=4095).contains(&post_cache_off)
                        && self.rcache_seed_pcs.contains(&pc);
                    let (fp_reg, base_ptr, off_bias): (u32, u32, i32) = if reuse_wcache {
                        self.emit_materialize_nzcv();
                        self.hw_nzcv_valid = false;
                        self.hw_nz_valid = false;
                        let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
                        let d_min_i = start_off - wcache_base_off;
                        let (bp, ob) = if d_min_i >= 0 {
                            let d_min = d_min_i as u32;
                            let d_max = ((start_off + byte_count as i32) - wcache_base_off) as u32;
                            self.hot().cmp_w_imm(17, 4096 - d_max);
                            self.emit_cold_b(CC_HI, slow_lbl);
                            if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                                if d_min == 0 {
                                    (ptr_c as u32, 0)
                                } else if (d_min & 3) == 0
                                    && d_min + byte_count <= 256
                                    && (!has_q || (d_min & 15) == 0)
                                {
                                    (ptr_c as u32, d_min as i32)
                                } else {
                                    self.hot().add_x_imm(12, ptr_c as u32, d_min);
                                    (12u32, 0)
                                }
                            } else {
                                self.hot().ldr_x(12, fp_c, 8);
                                if d_min == 0 {
                                    self.hot().add_x_uxtw(12, 12, 17, 0);
                                } else {
                                    self.hot().add_w_imm(9, 17, d_min);
                                    self.hot().add_x_uxtw(12, 12, 9, 0);
                                }
                                (12u32, 0)
                            }
                        } else {
                            let lo = (-d_min_i) as u32;
                            self.hot().sub_w_imm(9, 17, lo);
                            self.hot().cmp_w_imm(9, 4096 - byte_count);
                            self.emit_cold_b(CC_HI, slow_lbl);
                            if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                                self.hot().sub_x_imm(12, ptr_c as u32, lo);
                                (12u32, 0)
                            } else {
                                self.hot().ldr_x(12, fp_c, 8);
                                self.hot().add_x_uxtw(12, 12, 9, 0);
                                (12u32, 0)
                            }
                        };
                        if !self.x3_gen_valid {
                            self.hot().ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
                            self.x3_gen_valid = true;
                        }
                        (fp_c, bp, ob)
                    } else if seed_wcache {
                        let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
                        let (fp_r, ptr_r) =
                            self.emit_write_page_resolve_into(addr_w, byte_count, slow_lbl, fp_c, 17);
                        let bp = if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                            self.hot().add_x_uxtw(ptr_c as u32, ptr_r, 17, 0);
                            ptr_c as u32
                        } else {
                            self.hot().add_x_uxtw(12, ptr_r, 17, 0);
                            12u32
                        };
                        (fp_r, bp, 0)
                    } else if seed_rcache_from_vstm {
                        let (fp_r, ptr_r) =
                            self.emit_write_page_resolve_into(addr_w, byte_count, slow_lbl, 0, 16);
                        self.hot().add_x_uxtw(15, ptr_r, 16, 0);
                        (fp_r, 15u32, 0)
                    } else {
                        let (fp_r, ptr_r) = self.emit_write_page_resolve(addr_w, byte_count, slow_lbl, 0);
                        self.hot().add_x_uxtw(12, ptr_r, 10, 0);
                        (fp_r, 12u32, 0)
                    };
                    if has_q {
                        self.hot().add_x_imm(10, greg, OFF_GUEST_VFP + (first as u32) * 4);
                    }
                    let mut idx = 0usize;
                    while idx + 1 < words {
                        let mem_off = off_bias + (idx * 4) as i32;
                        if has_q
                            && (idx & 3) == 0
                            && (mem_off & 15) == 0
                            && idx + 7 < words
                            && (0..8).all(|j| vfp_map[first + idx + j].is_none())
                        {
                            self.hot().ldp_q(0, 1, 10, (idx * 4) as i32);
                            self.hot().stp_q(0, 1, base_ptr, mem_off);
                            idx += 8;
                            continue;
                        }
                        if has_q
                            && (idx & 3) == 0
                            && (mem_off & 15) == 0
                            && idx + 3 < words
                            && (0..4).all(|j| vfp_map[first + idx + j].is_none())
                        {
                            self.hot().ldr_q(0, 10, (idx * 4) as u32);
                            self.hot().str_q(0, base_ptr, mem_off as u32);
                            idx += 4;
                            continue;
                        }
                        let l0 = first + idx;
                        let l1 = l0 + 1;
                        if vfp_map[l0].is_none() && vfp_map[l1].is_none() {
                            self.hot().ldp_s(0, 1, greg, (OFF_GUEST_VFP + (l0 as u32) * 4) as i32);
                            self.hot().stp_s(0, 1, base_ptr, mem_off);
                        } else {
                            let s0 = if let Some(s) = vfp_map[l0] {
                                s as u32
                            } else {
                                self.hot().ldr_s(0, greg, OFF_GUEST_VFP + (l0 as u32) * 4);
                                0
                            };
                            let s1 = if let Some(s) = vfp_map[l1] {
                                s as u32
                            } else {
                                self.hot().ldr_s(1, greg, OFF_GUEST_VFP + (l1 as u32) * 4);
                                1
                            };
                            self.hot().stp_s(s0, s1, base_ptr, mem_off);
                        }
                        idx += 2;
                    }
                    if idx < words {
                        let l0 = first + idx;
                        let s0 = if let Some(s) = vfp_map[l0] {
                            s as u32
                        } else {
                            self.hot().ldr_s(0, greg, OFF_GUEST_VFP + (l0 as u32) * 4);
                            0
                        };
                        self.hot().str_s(s0, base_ptr, (off_bias + (idx * 4) as i32) as u32);
                    }
                    if writeback {
                        self.emit_store_guest_reg(upd_w, rn);
                    }
                    if reuse_wcache {
                        self.emit_wcache_hit_write_gen_update(fp_reg, words as u32, done_lbl, true);
                    } else {
                        self.emit_write_gen_update(fp_reg, words as u32, done_lbl, true);
                    }
                    let post_wc_stamped = self.wcache_gen_stamped;
                    if self.in_cond_depth == 0 {
                        self.rcache = saved_rc;
                        self.wcache = saved_wc;
                        self.wcache_gen_stamped = if reuse_wcache { post_wc_stamped } else { saved_wc_stamped };
                        if post_shift != 0 {
                            self.shift_caches_on_rn_delta(rn, post_shift);
                        }
                        if seed_wcache {
                            self.wcache = Some((rn, post_cache_off));
                            self.wcache_gen_stamped = true;
                        } else if seed_rcache_from_vstm {
                            self.rcache = Some((rn, post_cache_off));
                        }
                    } else {
                        self.clear_mem_caches();
                    }
                }

                let cpp_slow_lbl = self.new_label();
                let range_mask = if words == 32 {
                    u32::MAX
                } else {
                    ((1u32 << words) - 1) << first
                };
                self.scratch.cold.bind(slow_lbl);
                if load {
                    let vldm_lbl = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Vldm);
                    let vfp_range_r = self.flush_promoted_vfp_items(range_mask);
                    self.scratch.cold.mov_w(1, addr_w);
                    self.scratch.cold.movz_w(2, words as u32, 0);
                    self.scratch.cold.movz_w(10, OFF_GUEST_VFP + (first as u32) * 4, 0);
                    self.scratch.cold.bl_lbl(vldm_lbl);
                    self.emit_cold_cbnz_to_cold(0, 12, cpp_slow_lbl);
                    Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_range_r, true, greg);
                } else {
                    let vstm_lbl = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Vstm);
                    let vfp_range_f = self.flush_promoted_vfp_items(range_mask & self.written_promoted_vfp);
                    Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_range_f, false, greg);
                    self.scratch.cold.mov_w(1, addr_w);
                    self.scratch.cold.movz_w(2, words as u32, 0);
                    self.scratch.cold.movz_w(10, OFF_GUEST_VFP + (first as u32) * 4, 0);
                    self.scratch.cold.bl_lbl(vstm_lbl);
                    self.emit_cold_cbnz_to_cold(0, 12, cpp_slow_lbl);
                }
                if writeback {
                    if let Some(h) = self.plan.reg_map[rn as usize] {
                        self.scratch.cold.mov_w(h as u32, upd_w);
                    } else {
                        self.scratch.cold.str_w(upd_w, 21, OFF_STATE_R + (rn as u32) * 4);
                    }
                }
                if (!load && (reuse_wcache || seed_wcache)) || self.plan.wcache_ptr_reg == Some(15) {
                    self.scratch.cold.movz_w(17, 0x2000, 0);
                }
                self.scratch.cold.b_lbl(done_lbl);

                let vfp_h = match self.ctx.cfg.vfp_mode {
                    0 => ShardHelper::Vfp0,
                    1 => ShardHelper::Vfp1,
                    _ => ShardHelper::Vfp2,
                };
                let sh_lbl = self.scratch.helpers.get_or_alloc(self.obj, vfp_h);
                let fault_epi = self.fault_epilogue_label();
                let gpr_f = self.flush_promoted_gpr_items(self.written_promoted_gprs);
                let vfp_f = self.flush_promoted_vfp_items(self.written_promoted_vfp);
                let gpr_r = self.reload_promoted_gpr_items(0x7FFF);
                let vfp_r = self.flush_promoted_vfp_items(0xFFFF_FFFF);
                self.scratch.cold.bind(cpp_slow_lbl);
                Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_f, false);
                Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_f, false, greg);
                self.scratch.cold.load_u32(0, raw);
                self.scratch.cold.load_u32(1, pc);
                self.scratch.cold.bl_lbl(sh_lbl);
                if self.is_abi_v4() {
                    self.scratch.cold.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    self.scratch.cold.ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
                } else {
                    self.scratch.cold.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
                }
                Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_r, true);
                if load {
                    Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_r, true, greg);
                } else {
                    self.emit_csvfp_reload_call_to(true);
                }
                if had_w8 {
                    self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
                }
                self.scratch.cold.tst_w_imm(0, 0xFF);
                self.emit_cold_b_to_cold(CC_EQ, done_lbl);
                self.scratch.cold.b_lbl(fault_epi);
                return;
            }
        }

        // 3b. AO3: Native AArch64 scalar binary64 VFP data processing
        if is_vfp_binary64_supported(raw) {
            let unary = raw & 0x0FBF_0FD0;
            let d_dst = ((raw >> 12) & 0xF) as usize;
            let d_left = ((raw >> 16) & 0xF) as usize;
            let d_right = (raw & 0xF) as usize;
            let dst_off = (OFF_GUEST_VFP + (d_dst as u32) * 8) as i32;
            let left_off = (OFF_GUEST_VFP + (d_left as u32) * 8) as i32;
            let right_off = (OFF_GUEST_VFP + (d_right as u32) * 8) as i32;

            // VABS.F64 / VNEG.F64 Dd, Dm (pure sign-bit ops, exact in all vfp_modes)
            if matches!(unary, 0x0EB0_0BC0 | 0x0EB1_0B40) {
                debug_assert!(self.plan.vfp_map[d_dst * 2].is_none() && self.plan.vfp_map[d_dst * 2 + 1].is_none());
                debug_assert!(self.plan.vfp_map[d_right * 2].is_none() && self.plan.vfp_map[d_right * 2 + 1].is_none());
                let slow_done = if !self.skip_vfp_fpscr_guard {
                    let slow_lbl = self.new_label();
                    let done_lbl = self.new_label();
                    let sn = self.snapshot_nzcv_for_cold();
                    self.emit_vfp_fpscr_mode_guard_ex(slow_lbl, false, sn.is_some());
                    Some((slow_lbl, done_lbl, sn))
                } else {
                    None
                };
                self.hot().ldur_x(9, greg, right_off);
                if unary == 0x0EB0_0BC0 {
                    self.hot().and_x_imm(9, 9, 0x7FFF_FFFF_FFFF_FFFF);
                } else {
                    self.hot().eor_x_imm(9, 9, 0x8000_0000_0000_0000);
                }
                self.hot().stur_x(9, greg, dst_off);
                if let Some((slow_lbl, done_lbl, sn)) = slow_done {
                    self.emit_vfp_slow_tail_preserve_nzcv(slow_lbl, done_lbl, raw, pc, sn);
                }
                return;
            }

            if self.ctx.cfg.vfp_mode != 0 {
                // VCVT.F64.{S32,U32} Dd, Sm (exact for all 2^32 ints, 0 flags)
                if matches!(unary, 0x0EB8_0B40 | 0x0EB8_0BC0) {
                    debug_assert!(self.plan.vfp_map[d_dst * 2].is_none() && self.plan.vfp_map[d_dst * 2 + 1].is_none());
                    let right_s = (((raw & 0xF) * 2) + ((raw >> 5) & 1)) as usize;
                    let slow_done = if !self.skip_vfp_fpscr_guard {
                        let slow_lbl = self.new_label();
                        let done_lbl = self.new_label();
                        let sn = self.snapshot_nzcv_for_cold();
                        self.emit_vfp_fpscr_mode_guard_ex(slow_lbl, false, sn.is_some());
                        Some((slow_lbl, done_lbl, sn))
                    } else {
                        None
                    };
                    if let Some(sp) = self.plan.vfp_map[right_s] {
                        self.hot().fmov_w_s(9, sp as u32);
                    } else {
                        self.hot().ldr_w(9, greg, OFF_GUEST_VFP + (right_s as u32) * 4);
                    }
                    if unary == 0x0EB8_0B40 {
                        self.hot().ucvtf_d_w(0, 9);
                    } else {
                        self.hot().scvtf_d_w(0, 9);
                    }
                    self.hot().stur_d(0, greg, dst_off);
                    if let Some((slow_lbl, done_lbl, sn)) = slow_done {
                        self.emit_vfp_slow_tail_preserve_nzcv(slow_lbl, done_lbl, raw, pc, sn);
                    }
                    return;
                }

                // VCVT.S32.F64 / VCVT.U32.F64 Sd, Dm (round toward zero; matches ARMv8 FCVTZS/FCVTZU)
                if matches!(unary, 0x0EBD_0BC0 | 0x0EBC_0BC0) {
                    debug_assert!(self.plan.vfp_map[d_right * 2].is_none() && self.plan.vfp_map[d_right * 2 + 1].is_none());
                    let dst_s = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as usize;
                    let slow_done = if !self.skip_vfp_fpscr_guard {
                        let slow_lbl = self.new_label();
                        let done_lbl = self.new_label();
                        let sn = self.snapshot_nzcv_for_cold();
                        self.emit_vfp_fpscr_mode_guard_ex(slow_lbl, false, sn.is_some());
                        Some((slow_lbl, done_lbl, sn))
                    } else {
                        None
                    };
                    self.hot().ldur_d(0, greg, right_off);
                    if unary == 0x0EBD_0BC0 {
                        self.hot().fcvtzs_w_d(9, 0);
                    } else {
                        self.hot().fcvtzu_w_d(9, 0);
                    }
                    if let Some(dp) = self.plan.vfp_map[dst_s] {
                        self.hot().fmov_s_w(dp as u32, 9);
                    } else {
                        self.hot().str_w(9, greg, OFF_GUEST_VFP + (dst_s as u32) * 4);
                    }
                    if let Some((slow_lbl, done_lbl, sn)) = slow_done {
                        self.emit_vfp_slow_tail_preserve_nzcv(slow_lbl, done_lbl, raw, pc, sn);
                    }
                    return;
                }

                // VCVT.F64.F32 Dd, Sm (exact for normal f32 and ±0.0f; subnormal/Inf/NaN -> slow)
                if unary == 0x0EB7_0AC0 {
                    debug_assert!(self.plan.vfp_map[d_dst * 2].is_none() && self.plan.vfp_map[d_dst * 2 + 1].is_none());
                    let right_s = (((raw & 0xF) * 2) + ((raw >> 5) & 1)) as usize;
                    let slow_lbl = self.new_label();
                    let done_lbl = self.new_label();
                    self.emit_vfp_fpscr_mode_guard(slow_lbl, false);
                    let src_p = self.plan.vfp_map[right_s];
                    if let Some(sp) = src_p {
                        self.hot().fmov_w_s(9, sp as u32);
                    } else {
                        self.hot().ldr_w(9, greg, OFF_GUEST_VFP + (right_s as u32) * 4);
                    }
                    // AS4b + CJ1: Branch-free ccmn guard — normal and ±0.0f fall straight through (0 taken branches, -1 insn).
                    self.hot().add_w_imm(10, 9, 0x0080_0000);
                    self.hot().tst_w_imm(10, 0x7F00_0000);
                    self.hot().ccmn_w_reg(9, 9, 4, CC_EQ);
                    self.emit_cold_b(CC_NE, slow_lbl);
                    let s_src = if let Some(sp) = src_p {
                        sp as u32
                    } else {
                        self.hot().fmov_s_w(0, 9);
                        0
                    };
                    self.hot().fcvt_d_s(0, s_src);
                    self.hot().stur_d(0, greg, dst_off);
                    self.emit_vfp_slow_tail(slow_lbl, done_lbl, raw, pc);
                    return;
                }

                // VCVT.F32.F64 Sd, Dm (require FZ=1; pre-check input |d| in [2^-126, 2^127) or ±0.0
                // so before-rounding tininess, overflow, subnormals, Inf, and NaN all route to slow
                // cleanly before executing `fcvt s, d` — bit-exact on both ARMv8 and x86_64 emulators)
                if unary == 0x0EB7_0BC0 {
                    debug_assert!(self.plan.vfp_map[d_right * 2].is_none() && self.plan.vfp_map[d_right * 2 + 1].is_none());
                    let dst_s = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as usize;
                    let slow_lbl = self.new_label();
                    let done_lbl = self.new_label();
                    self.emit_vfp_fpscr_mode_guard(slow_lbl, true);
                    self.hot().ldur_x(11, greg, right_off);
                    // AS4b + CJ1: Branch-free ccmn guard — normal in-range double and ±0.0 fall straight through (-1 insn).
                    self.hot().ubfx_x(10, 11, 52, 11);
                    self.hot().sub_w_imm(10, 10, 897);
                    self.hot().cmp_w_imm(10, 253);
                    self.hot().ccmn_x_reg(11, 11, 4, CC_HS);
                    self.emit_cold_b(CC_NE, slow_lbl);
                    self.hot().fmov_d_x(0, 11);
                    let dst_reg = self.plan.vfp_map[dst_s].map_or(1u32, |dp| dp as u32);
                    self.hot().fcvt_s_d(dst_reg, 0);
                    if self.plan.vfp_map[dst_s].is_none() {
                        self.hot().str_s(1, greg, OFF_GUEST_VFP + (dst_s as u32) * 4);
                    }
                    self.emit_vfp_slow_tail(slow_lbl, done_lbl, raw, pc);
                    return;
                }

                // VCMP.F64 / VCMPE.F64 Dd, Dm
                if matches!(unary, 0x0EB4_0B40 | 0x0EB4_0BC0) {
                    debug_assert!(self.plan.vfp_map[d_dst * 2].is_none() && self.plan.vfp_map[d_dst * 2 + 1].is_none());
                    debug_assert!(self.plan.vfp_map[d_right * 2].is_none() && self.plan.vfp_map[d_right * 2 + 1].is_none());
                    let slow_lbl = self.new_label();
                    let done_lbl = self.new_label();
                    self.emit_vfp_fpscr_mode_guard(slow_lbl, false);
                    self.hot().ldur_x(9, greg, dst_off);
                    if d_right != d_dst {
                        self.hot().ldur_x(10, greg, right_off);
                    }
                    self.hot().orr_x_imm(11, XZR, 0x000F_FFFF_FFFF_FFFF);
                    self.hot().and_x_imm(12, 9, 0x7FFF_FFFF_FFFF_FFFF);
                    self.hot().sub_x_imm(12, 12, 1);
                    self.hot().cmp_x(12, 11);
                    if d_right != d_dst {
                        self.hot().and_x_imm(12, 10, 0x7FFF_FFFF_FFFF_FFFF);
                        self.hot().sub_x_imm(12, 12, 1);
                        self.hot().ccmp_x_reg(12, 11, 0, CC_HS);
                    }
                    self.emit_cold_b(CC_LO, slow_lbl);
                    self.hot().fmov_d_x(0, 9);
                    let rhs_d = if d_right == d_dst {
                        0
                    } else {
                        self.hot().fmov_d_x(1, 10);
                        1
                    };
                    if unary == 0x0EB4_0BC0 {
                        self.hot().fcmpe_d(0, rhs_d);
                    } else {
                        self.hot().fcmp_d(0, rhs_d);
                    }
                    self.hot().mrs_nzcv(12);
                    if self.plan.use_fpscr_cache {
                        self.hot().ldr_w(10, greg, OFF_GUEST_FPSCR);
                        self.hot().and_w_imm(10, 10, 0x0FFF_FFFF);
                        self.hot().orr_w(10, 10, 12);
                        self.hot().str_w(10, greg, OFF_GUEST_FPSCR);
                    } else {
                        self.hot().and_w_imm(13, 13, 0x0FFF_FFFF);
                        self.hot().orr_w(13, 13, 12);
                        self.hot().str_w(13, greg, OFF_GUEST_FPSCR);
                    }
                    self.emit_vfp_slow_tail(slow_lbl, done_lbl, raw, pc);
                    return;
                }

                // Native AArch64 binary64 arithmetic & VSQRT.F64 (normal result fast path under FZ=1)
                let ternary = raw & 0x0FB0_0F50;
                let is_arith64 = unary == 0x0EB1_0BC0
                    || matches!(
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
                if is_arith64 {
                    debug_assert!(self.plan.vfp_map[d_dst * 2].is_none() && self.plan.vfp_map[d_dst * 2 + 1].is_none());
                    debug_assert!(self.plan.vfp_map[d_right * 2].is_none() && self.plan.vfp_map[d_right * 2 + 1].is_none());
                    let slow_lbl = self.new_label();
                    let done_lbl = self.new_label();
                    self.emit_vfp_fpscr_mode_guard(slow_lbl, true);
                    if unary == 0x0EB1_0BC0 {
                        self.hot().ldur_d(0, greg, right_off);
                        self.hot().fsqrt_d(2, 0);
                    } else {
                        debug_assert!(self.plan.vfp_map[d_left * 2].is_none() && self.plan.vfp_map[d_left * 2 + 1].is_none());
                        self.hot().ldur_d(0, greg, left_off);
                        let rhs_d = if d_right == d_left {
                            0
                        } else {
                            self.hot().ldur_d(1, greg, right_off);
                            1
                        };
                        match ternary {
                            0x0E30_0B00 => self.hot().fadd_d(2, 0, rhs_d),
                            0x0E30_0B40 => self.hot().fsub_d(2, 0, rhs_d),
                            0x0E20_0B00 => self.hot().fmul_d(2, 0, rhs_d),
                            0x0E20_0B40 => self.hot().fnmul_d(2, 0, rhs_d),
                            0x0E80_0B00 => self.hot().fdiv_d(2, 0, rhs_d),
                            0x0E00_0B00 => {
                                self.hot().fmul_d(3, 0, rhs_d);
                                self.hot().ldur_d(2, greg, dst_off);
                                self.hot().fadd_d(2, 2, 3);
                            }
                            0x0E00_0B40 => {
                                // VMLS.F64: Dd = Dd - Dn * Dm
                                self.hot().fmul_d(3, 0, rhs_d);
                                self.hot().ldur_d(2, greg, dst_off);
                                self.hot().fsub_d(2, 2, 3);
                            }
                            0x0E10_0B40 => {
                                // VNMLA.F64: Dd = -Dd - Dn * Dm
                                self.hot().fmul_d(3, 0, rhs_d);
                                self.hot().ldur_d(2, greg, dst_off);
                                self.hot().fneg_d(2, 2);
                                self.hot().fsub_d(2, 2, 3);
                            }
                            _ => {
                                // 0x0E10_0B00 VNMLS.F64: Dd = -Dd + Dn * Dm
                                self.hot().fmul_d(3, 0, rhs_d);
                                self.hot().ldur_d(2, greg, dst_off);
                                self.hot().fsub_d(2, 3, 2);
                            }
                        }
                    }
                    // Verify normal finite double exponent (1..=2046); for VADD/VSQRT in vfp_mode 2
                    // a +0.0 result also falls straight through via `ccmp x9, #0, #4, eq` (CJ1): the
                    // reference model flushes to +0, so a host +0 is its result, a host -0 may not be
                    // (see `za_zero_result_exact_f64`); VSUB/VMUL zeros keep the slow path.
                    self.hot().fmov_x_d(9, 2);
                    self.hot().ubfx_x(10, 9, 52, 11);
                    self.hot().add_w_imm(10, 10, 1);
                    self.hot().tst_w_imm(10, 0x7FE);
                    let f64_zero_exact = self.ctx.cfg.vfp_mode == 2
                        && (unary == 0x0EB1_0BC0 || ternary == 0x0E30_0B00);
                    if f64_zero_exact {
                        self.hot().ccmp_x_imm(9, 0, 4, CC_EQ);
                        self.emit_cold_b(CC_NE, slow_lbl);
                    } else {
                        self.emit_cold_b(CC_EQ, slow_lbl);
                    }
                    self.hot().stur_d(2, greg, dst_off);
                    self.emit_vfp_slow_tail(slow_lbl, done_lbl, raw, pc);
                    return;
                }
            }
        }

        // 4. Scalar binary32 VFP data processing
        if (raw & 0x0F00_0F10) == 0x0E00_0A00 {
            let dst = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as u8;
            let left = ((((raw >> 16) & 0xF) * 2) + ((raw >> 7) & 1)) as u8;
            let right = (((raw & 0xF) * 2) + ((raw >> 5) & 1)) as u8;
            let dst_off = OFF_GUEST_VFP + (dst as u32) * 4;
            let unary = raw & 0x0FBF_0FD0;

            if matches!(unary, 0x0EB0_0AC0 | 0x0EB1_0A40) {
                let src_s = self.vfp_or_load_ro(0, right);
                let dst_s = self.plan.vfp_map[dst as usize].map_or(0u32, |s| s as u32);
                if self.skip_vfp_fpscr_guard {
                    if unary == 0x0EB0_0AC0 {
                        self.hot().fabs_s(dst_s, src_s);
                    } else {
                        self.hot().fneg_s(dst_s, src_s);
                    }
                    if self.plan.vfp_map[dst as usize].is_none() {
                        self.hot().str_s(0, greg, dst_off);
                        if self.in_cond_depth == 0 {
                            self.recent_vfp[dst as usize] = 0;
                        }
                    }
                } else {
                    let slow_lbl = self.new_label();
                    let done_lbl = self.new_label();
                    let sn = self.snapshot_nzcv_for_cold();
                    self.emit_vfp_fpscr_mode_guard_ex(slow_lbl, false, sn.is_some());
                    if unary == 0x0EB0_0AC0 {
                        self.hot().fabs_s(dst_s, src_s);
                    } else {
                        self.hot().fneg_s(dst_s, src_s);
                    }
                    let recent_dst = if self.plan.vfp_map[dst as usize].is_none() {
                        self.hot().str_s(0, greg, dst_off);
                        Some((dst as usize, 0u32))
                    } else {
                        None
                    };
                    self.emit_vfp_slow_tail_recent_preserve_nzcv(
                        slow_lbl,
                        done_lbl,
                        raw,
                        pc,
                        recent_dst,
                        sn,
                    );
                }
                return;
            }

            if self.ctx.cfg.vfp_mode != 0 {
                if matches!(unary, 0x0EB8_0AC0 | 0x0EB8_0A40 | 0x0EBC_0AC0 | 0x0EBD_0AC0) {
                    let slow_done = if !self.skip_vfp_fpscr_guard {
                        let slow_lbl = self.new_label();
                        let done_lbl = self.new_label();
                        let sn = self.snapshot_nzcv_for_cold();
                        self.emit_vfp_fpscr_mode_guard_ex(slow_lbl, false, sn.is_some());
                        Some((slow_lbl, done_lbl, sn))
                    } else {
                        None
                    };
                    let src_s = self.vfp_or_load_ro(0, right);
                    let dst_s = self.plan.vfp_map[dst as usize].map_or(0u32, |s| s as u32);
                    match unary {
                        0x0EB8_0AC0 => self.hot().scvtf_s_s(dst_s, src_s),
                        0x0EB8_0A40 => self.hot().ucvtf_s_s(dst_s, src_s),
                        0x0EBC_0AC0 => self.hot().fcvtzu_s_s(dst_s, src_s),
                        _ => self.hot().fcvtzs_s_s(dst_s, src_s),
                    }
                    let recent_dst = if self.plan.vfp_map[dst as usize].is_none() {
                        self.hot().str_s(0, greg, dst_off);
                        Some((dst as usize, 0u32))
                    } else {
                        None
                    };
                    if let Some((slow_lbl, done_lbl, sn)) = slow_done {
                        self.emit_vfp_slow_tail_recent_preserve_nzcv(
                            slow_lbl,
                            done_lbl,
                            raw,
                            pc,
                            recent_dst,
                            sn,
                        );
                    } else if let Some((lane, sreg)) = recent_dst {
                        if self.in_cond_depth == 0 {
                            self.recent_vfp[lane] = sreg as u8;
                        }
                    }
                    return;
                }

                // VCMP.F32 / VCMPE.F32
                if matches!(unary, 0x0EB4_0A40 | 0x0EB4_0AC0) {
                    let slow_lbl = self.new_label();
                    let done_lbl = self.new_label();
                    self.emit_vfp_fpscr_mode_guard(slow_lbl, false);
                    self.emit_vcmp32_exact(dst as usize, right as usize, unary == 0x0EB4_0AC0, slow_lbl);
                    self.hot().mrs_nzcv(12);
                    if self.plan.use_fpscr_cache {
                        self.hot().ldr_w(10, greg, OFF_GUEST_FPSCR);
                        self.hot().and_w_imm(10, 10, 0x0FFF_FFFF);
                        self.hot().orr_w(10, 10, 12);
                        self.hot().str_w(10, greg, OFF_GUEST_FPSCR);
                    } else {
                        self.hot().and_w_imm(13, 13, 0x0FFF_FFFF);
                        self.hot().orr_w(13, 13, 12);
                        self.hot().str_w(13, greg, OFF_GUEST_FPSCR);
                    }
                    self.emit_vfp_slow_tail(slow_lbl, done_lbl, raw, pc);
                    return;
                }

                // Native AArch64 binary32 arithmetic & VSQRT
                let ternary = raw & 0x0FB0_0F50;
                let is_arith = matches!(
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
                ) || unary == 0x0EB1_0AC0;
                if is_arith {
                    let slow_lbl = self.new_label();
                    let done_lbl = self.new_label();
                    let use_za = self.ctx.cfg.vfp_mode == 2;
                    self.emit_vfp_fpscr_mode_guard(slow_lbl, true);
                    let dst_p = self.plan.vfp_map[dst as usize];
                    let (res_s, za_kind, za_s0, za_s1, za_s2) = if unary == 0x0EB1_0AC0 {
                        let r_s = self.vfp_or_load(0, right);
                        let rs = match dst_p {
                            Some(dp) if dp as u32 != r_s => dp as u32,
                            _ => 2u32,
                        };
                        self.hot().fsqrt_s(rs, r_s);
                        (rs, ZaKind::Sqrt, r_s, 0u32, 0u32)
                    } else {
                        let (l_s, r_s) = self.vfp_load_pair(left, right);
                        let direct_s = match dst_p {
                            Some(dp) if dp as u32 != l_s && dp as u32 != r_s => dp as u32,
                            _ => 2u32,
                        };
                        match ternary {
                            0x0E30_0A00 => {
                                self.hot().fadd_s(direct_s, l_s, r_s);
                                (direct_s, ZaKind::Add, l_s, r_s, 0)
                            }
                            0x0E30_0A40 => {
                                self.hot().fsub_s(direct_s, l_s, r_s);
                                (direct_s, ZaKind::Sub, l_s, r_s, 0)
                            }
                            0x0E20_0A00 => {
                                self.hot().fmul_s(direct_s, l_s, r_s);
                                (direct_s, ZaKind::Mul, l_s, r_s, 0)
                            }
                            0x0E20_0A40 => {
                                self.hot().fnmul_s(direct_s, l_s, r_s);
                                (direct_s, ZaKind::Mul, l_s, r_s, 0)
                            }
                            0x0E80_0A00 => {
                                self.hot().fdiv_s(direct_s, l_s, r_s);
                                (direct_s, ZaKind::Div, l_s, r_s, 0)
                            }
                            0x0E00_0A00 => {
                                self.hot().fmul_s(3, l_s, r_s);
                                let acc_s = self.vfp_or_load(2, dst);
                                self.hot().fadd_s(4, acc_s, 3);
                                (4, ZaKind::Vmla, l_s, r_s, acc_s)
                            }
                            0x0E00_0A40 => {
                                self.hot().fmul_s(3, l_s, r_s);
                                let acc_s = self.vfp_or_load(2, dst);
                                self.hot().fsub_s(4, acc_s, 3);
                                (4, ZaKind::Vmls, l_s, r_s, acc_s)
                            }
                            0x0E10_0A40 => {
                                self.hot().fmul_s(3, l_s, r_s);
                                let acc_in = self.vfp_or_load(2, dst);
                                self.hot().fneg_s(2, acc_in);
                                self.hot().fsub_s(4, 2, 3);
                                (4, ZaKind::Vmls, l_s, r_s, 2)
                            }
                            _ => {
                                self.hot().fmul_s(3, l_s, r_s);
                                let acc_s = self.vfp_or_load(2, dst);
                                self.hot().fsub_s(4, 3, acc_s);
                                (4, ZaKind::Vmls, l_s, r_s, acc_s)
                            }
                        }
                    };
                    self.hot().fmov_w_s(9, res_s);
                    self.hot().add_w_imm(10, 9, 0x0080_0000);
                    self.hot().tst_w_imm(10, 0x7F00_0000);
                    // CJ1: a +0.0 from FADD/VSQRT is the reference model's result whatever the
                    // operands (it flushes denormal operands and tiny results to +0; see
                    // `za_zero_result_exact`): `ccmp w9, #0, #4, eq` lets it through with normal
                    // results. -0.0 and FSUB/FMUL/FNMUL zeros keep the operand checks below
                    // (-0 - (-denormal) is +0 on the host, -0 in the reference).
                    let plus_zero_exact = matches!(za_kind, ZaKind::Add | ZaKind::Sqrt);
                    if use_za {
                        // BG1 (B59 settled on native ARM64): Outline zero-aware checks to `.cold` by
                        // default so `.hot` stays 5 straight-line insns with 0 taken branches on
                        // non-zero floats (~3x better I-cache density on Switch Cortex-A57 & Apple Silicon).
                        // Inside loops, emit the ZA check inline in `.cold` (no BL/RET overhead on 0.0f);
                        // outside loops, call the compact shared `Za*` shard helper. `--no-za-outline`
                        // keeps the full ZA check inline in `.hot`.
                        let ok_lbl = self.new_label();
                        if !self.ctx.cfg.enable_za_outline {
                            if plus_zero_exact {
                                self.hot().ccmp_w_imm(9, 0, 4, CC_EQ);
                                self.hot().b_cond_lbl(CC_EQ, ok_lbl);
                            } else {
                                self.hot().b_cond_lbl(CC_NE, ok_lbl);
                            }
                            self.hot().tst_w_imm(9, 0x7FFF_FFFF);
                            self.emit_cold_b(CC_NE, slow_lbl);
                            match za_kind {
                                ZaKind::Sqrt => {
                                    self.hot().fmov_w_s(10, za_s0);
                                    self.hot().tst_w_imm(10, 0x7FFF_FFFF);
                                    self.emit_cold_b(CC_NE, slow_lbl);
                                }
                                ZaKind::Mul => {
                                    self.hot().fmov_w_s(10, za_s0);
                                    self.hot().fmov_w_s(11, za_s1);
                                    self.hot().ands_w_imm(10, 10, 0x7FFF_FFFF);
                                    self.hot().and_w_imm(11, 11, 0x7FFF_FFFF);
                                    self.hot().ccmp_w_imm(11, 0, 4, CC_NE);
                                    self.emit_cold_b(CC_NE, slow_lbl);
                                    self.hot().orr_w(12, 10, 11);
                                    // AU3: bit 31 is 0; w12==0 wraps to 0xFFFF_FFFF (ok),
                                    // subnormals & 0x0080_0000 map to 0..=0x7F_FFFF (slow).
                                    self.hot().sub_w_imm(12, 12, 1);
                                    self.hot().tst_w_imm(12, 0xFF80_0000);
                                    self.emit_cold_b(CC_EQ, slow_lbl);
                                }
                                ZaKind::Add | ZaKind::Sub => {
                                    let cancel_lbl = self.new_label();
                                    self.hot().fmov_w_s(10, za_s0);
                                    self.hot().fmov_w_s(11, za_s1);
                                    self.hot().eor_w(12, 10, 11);
                                    if za_kind == ZaKind::Add {
                                        self.hot().eor_w_imm(12, 12, 0x8000_0000);
                                    }
                                    self.hot().cbz_lbl(0, 12, cancel_lbl);
                                    self.hot().orr_w(12, 10, 11);
                                    self.hot().tst_w_imm(12, 0x7FFF_FFFF);
                                    self.emit_cold_b(CC_NE, slow_lbl);
                                    self.hot().b_lbl(ok_lbl);
                                    self.hot().bind(cancel_lbl);
                                    self.hot().and_w_imm(12, 10, 0x7FFF_FFFF);
                                    self.hot().sub_w_imm(12, 12, 1);
                                    self.hot().tst_w_imm(12, 0xFF80_0000);
                                    self.emit_cold_b(CC_EQ, slow_lbl);
                                }
                                ZaKind::Div => {
                                    let inf_lbl = self.new_label();
                                    self.hot().fmov_w_s(10, za_s0);
                                    self.hot().fmov_w_s(11, za_s1);
                                    self.hot().and_w_imm(10, 10, 0x7FFF_FFFF);
                                    self.hot().and_w_imm(11, 11, 0x7FFF_FFFF);
                                    self.hot().cbnz_lbl(0, 10, inf_lbl);
                                    self.hot().cmp_w_imm(11, 0x0080_0000);
                                    self.emit_cold_b(CC_LO, slow_lbl);
                                    self.hot().b_lbl(ok_lbl);
                                    self.hot().bind(inf_lbl);
                                    self.hot().movz_w(12, 0x7F80, 16);
                                    self.hot().cmp_w(11, 12);
                                    self.emit_cold_b(CC_NE, slow_lbl);
                                    self.hot().tst_w_imm(10, 0x7F80_0000);
                                    self.emit_cold_b(CC_EQ, slow_lbl);
                                }
                                ZaKind::Vmla | ZaKind::Vmls => {
                                    let cancel_lbl = self.new_label();
                                    self.hot().fmov_w_s(10, za_s2);
                                    self.hot().fmov_w_s(11, 3);
                                    self.hot().orr_w(12, 10, 11);
                                    self.hot().tst_w_imm(12, 0x7FFF_FFFF);
                                    self.hot().b_cond_lbl(CC_NE, cancel_lbl);
                                    self.hot().fmov_w_s(10, za_s0);
                                    self.hot().fmov_w_s(11, za_s1);
                                    self.hot().ands_w_imm(10, 10, 0x7FFF_FFFF);
                                    self.hot().and_w_imm(11, 11, 0x7FFF_FFFF);
                                    self.hot().ccmp_w_imm(11, 0, 4, CC_NE);
                                    self.emit_cold_b(CC_NE, slow_lbl);
                                    self.hot().orr_w(12, 10, 11);
                                    self.hot().sub_w_imm(12, 12, 1);
                                    self.hot().tst_w_imm(12, 0xFF80_0000);
                                    self.emit_cold_b(CC_EQ, slow_lbl);
                                    self.hot().b_lbl(ok_lbl);
                                    self.hot().bind(cancel_lbl);
                                    self.hot().eor_w(12, 10, 11);
                                    if za_kind == ZaKind::Vmla {
                                        self.hot().eor_w_imm(12, 12, 0x8000_0000);
                                    }
                                    self.emit_cold_cbnz(0, 12, slow_lbl);
                                    self.hot().tst_w_imm(10, 0x7F80_0000);
                                    self.emit_cold_b(CC_EQ, slow_lbl);
                                }
                            }
                            self.hot().bind(ok_lbl);
                            if let Some(dp) = dst_p {
                                if res_s != dp as u32 {
                                    self.hot().mov_v16b(dp as u32, res_s);
                                }
                            } else {
                                self.hot().str_s(res_s, greg, dst_off);
                            }
                        } else {
                            let za_lbl = self.new_label();
                            if plus_zero_exact {
                                self.hot().ccmp_w_imm(9, 0, 4, CC_EQ);
                                self.emit_cold_b(CC_NE, za_lbl);
                            } else {
                                self.emit_cold_b(CC_EQ, za_lbl);
                            }
                            self.hot().bind(ok_lbl);
                            if let Some(dp) = dst_p {
                                if res_s != dp as u32 {
                                    self.hot().mov_v16b(dp as u32, res_s);
                                }
                            } else {
                                self.hot().str_s(res_s, greg, dst_off);
                            }
                            self.scratch.cold.bind(za_lbl);
                            // BI3: Always inline the zero-aware check directly in `.cold` (keeping `.hot`
                            // identical at 5 straight-line insns while eliminating ~50M far `bl`/`ret`
                            // calls to `sm3dl_hlp_sXX_za_*` on non-loop VFP ops like Vec3f math).
                            self.scratch.cold.tst_w_imm(9, 0x7FFF_FFFF);
                            self.emit_cold_b_to_cold(CC_NE, slow_lbl);
                            match za_kind {
                                ZaKind::Sqrt => {
                                    self.scratch.cold.fmov_w_s(10, za_s0);
                                    self.scratch.cold.tst_w_imm(10, 0x7FFF_FFFF);
                                    self.emit_cold_b_to_cold(CC_NE, slow_lbl);
                                }
                                ZaKind::Mul => {
                                    self.scratch.cold.fmov_w_s(10, za_s0);
                                    self.scratch.cold.fmov_w_s(11, za_s1);
                                    self.scratch.cold.ands_w_imm(10, 10, 0x7FFF_FFFF);
                                    self.scratch.cold.and_w_imm(11, 11, 0x7FFF_FFFF);
                                    self.scratch.cold.ccmp_w_imm(11, 0, 4, CC_NE);
                                    self.emit_cold_b_to_cold(CC_NE, slow_lbl);
                                    self.scratch.cold.orr_w(12, 10, 11);
                                    self.scratch.cold.sub_w_imm(12, 12, 1);
                                    self.scratch.cold.tst_w_imm(12, 0xFF80_0000);
                                    self.emit_cold_b_to_cold(CC_EQ, slow_lbl);
                                }
                                ZaKind::Add | ZaKind::Sub => {
                                    let cancel_lbl = self.new_label();
                                    self.scratch.cold.fmov_w_s(10, za_s0);
                                    self.scratch.cold.fmov_w_s(11, za_s1);
                                    self.scratch.cold.eor_w(12, 10, 11);
                                    if za_kind == ZaKind::Add {
                                        self.scratch.cold.eor_w_imm(12, 12, 0x8000_0000);
                                    }
                                    self.scratch.cold.cbz_lbl(0, 12, cancel_lbl);
                                    self.scratch.cold.orr_w(12, 10, 11);
                                    self.scratch.cold.tst_w_imm(12, 0x7FFF_FFFF);
                                    self.emit_cold_b_to_cold(CC_NE, slow_lbl);
                                    self.scratch.cold.b_lbl(ok_lbl);
                                    self.scratch.cold.bind(cancel_lbl);
                                    self.scratch.cold.and_w_imm(12, 10, 0x7FFF_FFFF);
                                    self.scratch.cold.sub_w_imm(12, 12, 1);
                                    self.scratch.cold.tst_w_imm(12, 0xFF80_0000);
                                    self.emit_cold_b_to_cold(CC_EQ, slow_lbl);
                                }
                                ZaKind::Div => {
                                    let inf_lbl = self.new_label();
                                    self.scratch.cold.fmov_w_s(10, za_s0);
                                    self.scratch.cold.fmov_w_s(11, za_s1);
                                    self.scratch.cold.and_w_imm(10, 10, 0x7FFF_FFFF);
                                    self.scratch.cold.and_w_imm(11, 11, 0x7FFF_FFFF);
                                    self.scratch.cold.cbnz_lbl(0, 10, inf_lbl);
                                    self.scratch.cold.cmp_w_imm(11, 0x0080_0000);
                                    self.emit_cold_b_to_cold(CC_LO, slow_lbl);
                                    self.scratch.cold.b_lbl(ok_lbl);
                                    self.scratch.cold.bind(inf_lbl);
                                    self.scratch.cold.movz_w(12, 0x7F80, 16);
                                    self.scratch.cold.cmp_w(11, 12);
                                    self.emit_cold_b_to_cold(CC_NE, slow_lbl);
                                    self.scratch.cold.tst_w_imm(10, 0x7F80_0000);
                                    self.emit_cold_b_to_cold(CC_EQ, slow_lbl);
                                }
                                ZaKind::Vmla | ZaKind::Vmls => {
                                    let cancel_lbl = self.new_label();
                                    self.scratch.cold.fmov_w_s(10, za_s2);
                                    self.scratch.cold.fmov_w_s(11, 3);
                                    self.scratch.cold.orr_w(12, 10, 11);
                                    self.scratch.cold.tst_w_imm(12, 0x7FFF_FFFF);
                                    self.scratch.cold.b_cond_lbl(CC_NE, cancel_lbl);
                                    self.scratch.cold.fmov_w_s(10, za_s0);
                                    self.scratch.cold.fmov_w_s(11, za_s1);
                                    self.scratch.cold.ands_w_imm(10, 10, 0x7FFF_FFFF);
                                    self.scratch.cold.and_w_imm(11, 11, 0x7FFF_FFFF);
                                    self.scratch.cold.ccmp_w_imm(11, 0, 4, CC_NE);
                                    self.emit_cold_b_to_cold(CC_NE, slow_lbl);
                                    self.scratch.cold.orr_w(12, 10, 11);
                                    self.scratch.cold.sub_w_imm(12, 12, 1);
                                    self.scratch.cold.tst_w_imm(12, 0xFF80_0000);
                                    self.emit_cold_b_to_cold(CC_EQ, slow_lbl);
                                    self.scratch.cold.b_lbl(ok_lbl);
                                    self.scratch.cold.bind(cancel_lbl);
                                    self.scratch.cold.eor_w(12, 10, 11);
                                    if za_kind == ZaKind::Vmla {
                                        self.scratch.cold.eor_w_imm(12, 12, 0x8000_0000);
                                    }
                                    self.emit_cold_cbnz_to_cold(0, 12, slow_lbl);
                                    self.scratch.cold.tst_w_imm(10, 0x7F80_0000);
                                    self.emit_cold_b_to_cold(CC_EQ, slow_lbl);
                                }
                            }
                            self.scratch.cold.b_lbl(ok_lbl);
                        }
                        let recent_dst = if dst_p.is_none() { Some((dst as usize, res_s)) } else { None };
                        self.emit_vfp_slow_tail_recent(slow_lbl, done_lbl, raw, pc, recent_dst);
                        return;
                    }
                    self.emit_cold_b(CC_EQ, slow_lbl);
                    let recent_dst = if let Some(dp) = dst_p {
                        if res_s != dp as u32 {
                            self.hot().mov_v16b(dp as u32, res_s);
                        }
                        None
                    } else {
                        self.hot().str_s(res_s, greg, dst_off);
                        Some((dst as usize, res_s))
                    };
                    self.emit_vfp_slow_tail_recent(slow_lbl, done_lbl, raw, pc, recent_dst);
                    return;
                }
            }
        }

        self.emit_exec_helper("sm3dl_asm_exec_vfp", raw, pc, false, false, true);
        self.emit_refresh_fpscr_cache(false);
    }

    /// `FCMP(E)` of guest `s{dst}` with `s{right}`, exact against the reference model, which
    /// never flushes VCMP operands while the host flushes them under FPCR.FZ. Flushing can
    /// only turn an order into equality, so only an EQ result needs a look: identical bits,
    /// or two zeros, are equal in the reference too; anything else had a denormal and goes to
    /// `slow_lbl`. The checks run in `.cold`, which redoes the compare and comes back.
    /// Leaves the host NZCV of the compare; uses s0, s1 and w9-w12 as scratch.
    fn emit_vcmp32_exact(&mut self, dst: usize, right: usize, is_vcmpe: bool, slow_lbl: LabelId) {
        let greg = self.guest_base_reg();
        let dst_off = OFF_GUEST_VFP + (dst as u32) * 4;
        let right_off = OFF_GUEST_VFP + (right as u32) * 4;
        let dst_p = self.plan.vfp_map[dst].map(u32::from);
        let rhs_p = self.plan.vfp_map[right].map(u32::from);
        let dst_rec = if dst_p.is_none() && self.recent_vfp[dst] != 0xFF {
            Some(self.recent_vfp[dst] as u32)
        } else {
            None
        };
        let rhs_rec = if rhs_p.is_none() && self.recent_vfp[right] != 0xFF {
            Some(self.recent_vfp[right] as u32)
        } else {
            None
        };
        let dst_ready = dst_p.or(dst_rec);
        let rhs_ready = rhs_p.or(rhs_rec);
        let (s_dst, s_rhs) = match (dst_ready, rhs_ready) {
            _ if right == dst => {
                let s = dst_ready.unwrap_or_else(|| {
                    self.hot().ldr_s(0, greg, dst_off);
                    0
                });
                (s, s)
            }
            (None, None) if right == dst + 1 => {
                self.hot().ldp_s(0, 1, greg, dst_off as i32);
                (0, 1)
            }
            (None, None) if dst == right + 1 => {
                self.hot().ldp_s(1, 0, greg, right_off as i32);
                (0, 1)
            }
            (Some(sd), Some(sr)) => (sd, sr),
            (Some(sd), None) => {
                let sr = if sd == 1 { 0 } else { 1 };
                self.hot().ldr_s(sr, greg, right_off);
                (sd, sr)
            }
            (None, Some(sr)) => {
                let sd = if sr == 0 { 1 } else { 0 };
                self.hot().ldr_s(sd, greg, dst_off);
                (sd, sr)
            }
            (None, None) => {
                self.hot().ldr_s(0, greg, dst_off);
                self.hot().ldr_s(1, greg, right_off);
                (0, 1)
            }
        };
        // Directly into body so the hardware NZCV of the compare stays live after it.
        if is_vcmpe {
            self.scratch.body.fcmpe_s(s_dst, s_rhs);
        } else {
            self.scratch.body.fcmp_s(s_dst, s_rhs);
        }
        if right == dst {
            return; // x == x holds in both models, denormal or not
        }
        let eq_lbl = self.new_label();
        let same_lbl = self.new_label();
        let back_lbl = self.new_label();
        if self.small_function {
            self.scratch.body.b_cond_lbl(CC_EQ, eq_lbl);
        } else {
            self.scratch.body.b_cond_lbl(CC_NE, back_lbl);
            self.scratch.body.b_lbl(eq_lbl);
        }
        self.scratch.body.bind(back_lbl);
        self.clear_recent();
        self.scratch.cold.bind(eq_lbl);
        self.scratch.cold.fmov_w_s(9, s_dst);
        self.scratch.cold.fmov_w_s(10, s_rhs);
        self.scratch.cold.cmp_w(9, 10);
        self.scratch.cold.b_cond_lbl(CC_EQ, same_lbl);
        self.scratch.cold.orr_w(12, 9, 10);
        self.scratch.cold.tst_w_imm(12, 0x7FFF_FFFF);
        self.emit_cold_b_to_cold(CC_NE, slow_lbl);
        self.scratch.cold.bind(same_lbl);
        if is_vcmpe {
            self.scratch.cold.fcmpe_s(s_dst, s_rhs);
        } else {
            self.scratch.cold.fcmp_s(s_dst, s_rhs);
        }
        self.scratch.cold.b_lbl(back_lbl);
    }

    pub fn emit_fused_vcmp_vmrs(&mut self, vcmp_raw: u32, vcmp_pc: u32, fpscr_nzcv_dead: bool) {
        let greg = self.guest_base_reg();
        let dst = ((((vcmp_raw >> 12) & 0xF) * 2) + ((vcmp_raw >> 22) & 1)) as usize;
        let right = (((vcmp_raw & 0xF) * 2) + ((vcmp_raw >> 5) & 1)) as usize;
        let is_vcmpe = (vcmp_raw & 0x0FBF_0FD0) == 0x0EB4_0AC0;
        let slow_lbl = self.new_label();
        let done_lbl = self.new_label();
        let elide_fpscr = fpscr_nzcv_dead && !self.ctx.cfg.block_entry_hooks;
        if elide_fpscr {
            // CD3: Unconditional `VCMP+VMRS` overwrites all 4 APSR flags, so any pending
            // `nzcv_in_hw_only` is killed without needing `mrs x24, NZCV`.
            self.nzcv_in_hw_only = false;
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            self.hw_cond_test = None;
        } else {
            self.emit_materialize_nzcv();
        }
        self.emit_vfp_fpscr_mode_guard(slow_lbl, false);
        self.emit_vcmp32_exact(dst, right, is_vcmpe, slow_lbl);
        if !elide_fpscr {
            let nzcv_w = if self.uses_flags {
                self.touched_w24 = true;
                self.scratch.body.mrs_nzcv(24);
                24
            } else {
                self.scratch.body.mrs_nzcv(12);
                12
            };
            if self.plan.use_fpscr_cache {
                self.scratch.body.ldr_w(10, greg, OFF_GUEST_FPSCR);
                self.scratch.body.and_w_imm(10, 10, 0x0FFF_FFFF);
                self.scratch.body.orr_w(10, 10, nzcv_w);
                self.scratch.body.str_w(10, greg, OFF_GUEST_FPSCR);
            } else {
                self.scratch.body.and_w_imm(13, 13, 0x0FFF_FFFF);
                self.scratch.body.orr_w(13, 13, nzcv_w);
                self.scratch.body.str_w(13, greg, OFF_GUEST_FPSCR);
            }
        }
        self.scratch.body.bind(done_lbl);
        self.clear_recent();

        self.scratch.cold.bind(slow_lbl);
        self.emit_vfp_slow_call(vcmp_raw, vcmp_pc);
        if elide_fpscr || !self.uses_flags {
            self.scratch.cold.ldr_w(12, greg, OFF_GUEST_FPSCR);
            self.scratch.cold.msr_nzcv(12);
            self.scratch.cold.b_lbl(done_lbl);
            self.hw_nzcv_valid = true;
            self.hw_nz_valid = false;
            self.nzcv_in_hw_only = true;
        } else {
            self.scratch.cold.ldr_w(12, greg, OFF_GUEST_FPSCR);
            self.scratch.cold.and_w_imm(24, 12, 0xF000_0000);
            self.scratch.cold.msr_nzcv(24);
            self.scratch.cold.b_lbl(done_lbl);
            self.hw_nzcv_valid = true;
            self.hw_nz_valid = false;
            self.nzcv_in_hw_only = false;
        }
    }

    /// AO3: Fused `VCMP(E).F64 Dd, Dm` + `VMRS APSR_nzcv, FPSCR`.
    pub fn emit_fused_vcmp64_vmrs(&mut self, vcmp_raw: u32, vcmp_pc: u32, fpscr_nzcv_dead: bool) {
        let greg = self.guest_base_reg();
        let d_dst = ((vcmp_raw >> 12) & 0xF) as usize;
        let d_right = (vcmp_raw & 0xF) as usize;
        let dst_off = (OFF_GUEST_VFP + (d_dst as u32) * 8) as i32;
        let right_off = (OFF_GUEST_VFP + (d_right as u32) * 8) as i32;
        let is_vcmpe = (vcmp_raw & 0x0FBF_0FD0) == 0x0EB4_0BC0;
        debug_assert!(self.plan.vfp_map[d_dst * 2].is_none() && self.plan.vfp_map[d_dst * 2 + 1].is_none());
        debug_assert!(self.plan.vfp_map[d_right * 2].is_none() && self.plan.vfp_map[d_right * 2 + 1].is_none());
        let slow_lbl = self.new_label();
        let done_lbl = self.new_label();
        let elide_fpscr = fpscr_nzcv_dead && !self.ctx.cfg.block_entry_hooks;
        if elide_fpscr {
            self.nzcv_in_hw_only = false;
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            self.hw_cond_test = None;
        } else {
            self.emit_materialize_nzcv();
        }
        self.emit_vfp_fpscr_mode_guard(slow_lbl, false);
        self.hot().ldur_x(9, greg, dst_off);
        if d_right != d_dst {
            self.hot().ldur_x(10, greg, right_off);
        }
        self.hot().orr_x_imm(11, XZR, 0x000F_FFFF_FFFF_FFFF);
        self.hot().and_x_imm(12, 9, 0x7FFF_FFFF_FFFF_FFFF);
        self.hot().sub_x_imm(12, 12, 1);
        self.hot().cmp_x(12, 11);
        if d_right != d_dst {
            self.hot().and_x_imm(12, 10, 0x7FFF_FFFF_FFFF_FFFF);
            self.hot().sub_x_imm(12, 12, 1);
            self.hot().ccmp_x_reg(12, 11, 0, CC_HS);
        }
        self.emit_cold_b(CC_LO, slow_lbl);
        self.hot().fmov_d_x(0, 9);
        let rhs_d = if d_right == d_dst {
            0
        } else {
            self.hot().fmov_d_x(1, 10);
            1
        };
        if is_vcmpe {
            self.scratch.body.fcmpe_d(0, rhs_d);
        } else {
            self.scratch.body.fcmp_d(0, rhs_d);
        }
        if !elide_fpscr {
            let nzcv_w = if self.uses_flags {
                self.touched_w24 = true;
                self.scratch.body.mrs_nzcv(24);
                24
            } else {
                self.scratch.body.mrs_nzcv(12);
                12
            };
            if self.plan.use_fpscr_cache {
                self.scratch.body.ldr_w(10, greg, OFF_GUEST_FPSCR);
                self.scratch.body.and_w_imm(10, 10, 0x0FFF_FFFF);
                self.scratch.body.orr_w(10, 10, nzcv_w);
                self.scratch.body.str_w(10, greg, OFF_GUEST_FPSCR);
            } else {
                self.scratch.body.and_w_imm(13, 13, 0x0FFF_FFFF);
                self.scratch.body.orr_w(13, 13, nzcv_w);
                self.scratch.body.str_w(13, greg, OFF_GUEST_FPSCR);
            }
        }
        self.scratch.body.bind(done_lbl);
        self.clear_recent();

        self.scratch.cold.bind(slow_lbl);
        self.emit_vfp_slow_call(vcmp_raw, vcmp_pc);
        if elide_fpscr || !self.uses_flags {
            self.scratch.cold.ldr_w(12, greg, OFF_GUEST_FPSCR);
            self.scratch.cold.msr_nzcv(12);
            self.scratch.cold.b_lbl(done_lbl);
            self.hw_nzcv_valid = true;
            self.hw_nz_valid = false;
            self.nzcv_in_hw_only = true;
        } else {
            self.scratch.cold.ldr_w(12, greg, OFF_GUEST_FPSCR);
            self.scratch.cold.and_w_imm(24, 12, 0xF000_0000);
            self.scratch.cold.msr_nzcv(24);
            self.scratch.cold.b_lbl(done_lbl);
            self.hw_nzcv_valid = true;
            self.hw_nz_valid = false;
            self.nzcv_in_hw_only = false;
        }
    }

    /// AO4: Emit a zero-flag bridging `VMOV` natively into the cold stream so coalesced VFP
    /// slow paths preserve promoted callee-saved GPRs and avoid redundant C++ `vfp_slow` calls.
    fn emit_vfp_vmov_cold(&mut self, raw: u32) {
        let greg = self.guest_base_reg();
        if (raw & 0x0FF0_0F7F) == 0x0E00_0A10 {
            let core = ((raw >> 12) & 0xF) as usize;
            let lane = ((((raw >> 16) & 0xF) * 2) + ((raw >> 7) & 1)) as usize;
            let src_w = if let Some(r) = self.plan.reg_map[core] {
                r as u32
            } else {
                self.scratch.cold.ldr_w(9, 21, (core as u32) * 4);
                9
            };
            if let Some(s) = self.plan.vfp_map[lane] {
                self.scratch.cold.fmov_s_w(s as u32, src_w);
            } else {
                self.scratch.cold.str_w(src_w, greg, OFF_GUEST_VFP + (lane as u32) * 4);
            }
            return;
        }
        if (raw & 0x0FF0_0F7F) == 0x0E10_0A10 {
            let core = ((raw >> 12) & 0xF) as usize;
            let lane = ((((raw >> 16) & 0xF) * 2) + ((raw >> 7) & 1)) as usize;
            let dst_w = self.plan.reg_map[core].map_or(9u32, |r| r as u32);
            if let Some(s) = self.plan.vfp_map[lane] {
                self.scratch.cold.fmov_w_s(dst_w, s as u32);
            } else {
                self.scratch.cold.ldr_w(dst_w, greg, OFF_GUEST_VFP + (lane as u32) * 4);
            }
            if self.plan.reg_map[core].is_none() {
                self.scratch.cold.str_w(9, 21, (core as u32) * 4);
            }
            return;
        }
        if (raw & 0x0FBF_0ED0) == 0x0EB0_0A40 {
            if (raw & (1 << 8)) != 0 {
                let d_dst = ((raw >> 12) & 0xF) as u32;
                let d_src = (raw & 0xF) as u32;
                if d_dst != d_src {
                    self.scratch.cold.ldur_x(9, greg, (OFF_GUEST_VFP + d_src * 8) as i32);
                    self.scratch.cold.stur_x(9, greg, (OFF_GUEST_VFP + d_dst * 8) as i32);
                }
            } else {
                let dst = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as usize;
                let src = (((raw & 0xF) * 2) + ((raw >> 5) & 1)) as usize;
                if dst != src {
                    match (self.plan.vfp_map[src], self.plan.vfp_map[dst]) {
                        (Some(ss), Some(ds)) => self.scratch.cold.mov_v16b(ds as u32, ss as u32),
                        (Some(ss), None) => {
                            self.scratch.cold.str_s(ss as u32, greg, OFF_GUEST_VFP + (dst as u32) * 4);
                        }
                        (None, Some(ds)) => {
                            self.scratch.cold.ldr_s(ds as u32, greg, OFF_GUEST_VFP + (src as u32) * 4);
                        }
                        (None, None) => {
                            self.scratch.cold.ldr_w(9, greg, OFF_GUEST_VFP + (src as u32) * 4);
                            self.scratch.cold.str_w(9, greg, OFF_GUEST_VFP + (dst as u32) * 4);
                        }
                    }
                }
            }
            return;
        }
        if matches!(raw & 0x0FF0_0FD0, 0x0C40_0B10 | 0x0C50_0B10) {
            let to_core = (raw & (1 << 20)) != 0;
            let first_core = ((raw >> 12) & 0xF) as usize;
            let second_core = ((raw >> 16) & 0xF) as usize;
            let dbl_reg = (raw & 0xF) + (((raw >> 5) & 1) * 16);
            let off = (OFF_GUEST_VFP + dbl_reg * 8) as i32;
            if to_core {
                self.scratch.cold.ldp_w(9, 10, greg, off);
                if let Some(r) = self.plan.reg_map[first_core] {
                    self.scratch.cold.mov_w(r as u32, 9);
                } else {
                    self.scratch.cold.str_w(9, 21, (first_core as u32) * 4);
                }
                if let Some(r) = self.plan.reg_map[second_core] {
                    self.scratch.cold.mov_w(r as u32, 10);
                } else {
                    self.scratch.cold.str_w(10, 21, (second_core as u32) * 4);
                }
            } else {
                let lo_w = if let Some(r) = self.plan.reg_map[first_core] {
                    r as u32
                } else {
                    self.scratch.cold.ldr_w(9, 21, (first_core as u32) * 4);
                    9
                };
                let hi_w = if let Some(r) = self.plan.reg_map[second_core] {
                    r as u32
                } else {
                    self.scratch.cold.ldr_w(10, 21, (second_core as u32) * 4);
                    10
                };
                self.scratch.cold.stp_w(lo_w, hi_w, greg, off);
            }
        }
    }

    /// CO-1: Match unconditional `VMOV sN, rT` followed by `VCVT.F32.{S32,U32} sD, sN`.
    #[inline]
    fn match_vmov_to_vcvt_f32(raw0: u32, raw1: u32) -> Option<(u8, usize, usize, bool)> {
        if (raw0 >> 28) != 0xE || (raw1 >> 28) != 0xE {
            return None;
        }
        if (raw0 & 0x0FF0_0F7F) != 0x0E00_0A10 {
            return None;
        }
        let core = ((raw0 >> 12) & 0xF) as u8;
        if core >= 15 {
            return None;
        }
        let lane = ((((raw0 >> 16) & 0xF) * 2) + ((raw0 >> 7) & 1)) as usize;
        let unary1 = raw1 & 0x0FBF_0FD0;
        let is_signed = match unary1 {
            0x0EB8_0AC0 => true,
            0x0EB8_0A40 => false,
            _ => return None,
        };
        let src1 = (((raw1 & 0xF) * 2) + ((raw1 >> 5) & 1)) as usize;
        if src1 != lane {
            return None;
        }
        let dst1 = ((((raw1 >> 12) & 0xF) * 2) + ((raw1 >> 22) & 1)) as usize;
        Some((core, lane, dst1, is_signed))
    }

    /// CO-1: Match unconditional `VCVT.{S32,U32}.F32 sD, sM` followed by `VMOV rT, sD`.
    #[inline]
    fn match_vcvt_f32_to_vmov(raw0: u32, raw1: u32) -> Option<(u8, usize, u8, bool)> {
        if (raw0 >> 28) != 0xE || (raw1 >> 28) != 0xE {
            return None;
        }
        let unary0 = raw0 & 0x0FBF_0FD0;
        let is_signed = match unary0 {
            0x0EBD_0AC0 => true,
            0x0EBC_0AC0 => false,
            _ => return None,
        };
        if (raw1 & 0x0FF0_0F7F) != 0x0E10_0A10 {
            return None;
        }
        let core = ((raw1 >> 12) & 0xF) as u8;
        if core >= 15 {
            return None;
        }
        let dst0 = ((((raw0 >> 12) & 0xF) * 2) + ((raw0 >> 22) & 1)) as usize;
        let lane1 = ((((raw1 >> 16) & 0xF) * 2) + ((raw1 >> 7) & 1)) as usize;
        if lane1 != dst0 {
            return None;
        }
        let right0 = (((raw0 & 0xF) * 2) + ((raw0 >> 5) & 1)) as u8;
        Some((core, dst0, right0, is_signed))
    }

    /// CO-1: Fuse `VMOV sN, rT; VCVT.F32.{S32,U32} sD, sN` -> `scvtf/ucvtf sD, wT` and
    /// `VCVT.{S32,U32}.F32 sD, sM; VMOV rT, sD` -> `fcvtzs/fcvtzu wT, sM`, eliminating
    /// `[x23]` int<->FP store-to-load stalls and skipping dead intermediate VFP writes.
    pub fn try_emit_fused_vmov_vcvt(
        &mut self,
        insns: &[IrInsn],
        start: usize,
        limit: usize,
    ) -> usize {
        if self.ctx.cfg.vfp_mode == 0 || self.in_cond_depth != 0 || start + 1 >= limit {
            return 0;
        }
        let greg = self.guest_base_reg();
        let raw0 = insns[start].raw;
        let pc0 = insns[start].pc;
        let raw1 = insns[start + 1].raw;
        let pc1 = insns[start + 1].pc;

        if let Some((core, lane, dst1, is_signed)) = Self::match_vmov_to_vcvt_f32(raw0, raw1) {
            let slow_done = if !self.skip_vfp_fpscr_guard {
                let slow_lbl = self.new_label();
                let done_lbl = self.new_label();
                let sn = self.snapshot_nzcv_for_cold();
                self.emit_vfp_fpscr_mode_guard_ex(slow_lbl, false, sn.is_some());
                Some((slow_lbl, done_lbl, sn))
            } else {
                None
            };
            let src_w = self.reg_or_load_ro(9, core, pc0);
            if dst1 != lane {
                let live_after = self.block_copy_live_after(insns, start + 2);
                if (live_after & (1u64 << (16 + lane))) != 0 {
                    if let Some(ls) = self.plan.vfp_map[lane] {
                        self.hot().fmov_s_w(ls as u32, src_w);
                    } else {
                        self.hot().str_w(src_w, greg, OFF_GUEST_VFP + (lane as u32) * 4);
                    }
                }
            }
            let dst_s = self.plan.vfp_map[dst1].map_or(0u32, |s| s as u32);
            if is_signed {
                self.hot().scvtf_s_w(dst_s, src_w);
            } else {
                self.hot().ucvtf_s_w(dst_s, src_w);
            }
            if self.plan.vfp_map[dst1].is_none() {
                self.hot().str_s(0, greg, OFF_GUEST_VFP + (dst1 as u32) * 4);
            }
            if let Some((slow_lbl, done_lbl, sn)) = slow_done {
                let keep_recent = self.in_cond_depth == 0
                    && self.plan.vfp_map[dst1].is_none()
                    && self.vfp_recent_useful_pcs.contains(&pc1);
                if let Some(s) = sn {
                    debug_assert!(self.hw_nzcv_valid);
                    self.bind_cold_done_preserve_nzcv(done_lbl, s);
                } else {
                    self.hot().bind(done_lbl);
                }
                self.scratch.cold.bind(slow_lbl);
                self.emit_cold_nzcv_entry(sn);
                self.emit_vfp_vmov_cold(raw0);
                self.emit_vfp_slow_call(raw1, pc1);
                if keep_recent {
                    self.scratch.cold.ldr_s(0, greg, OFF_GUEST_VFP + (dst1 as u32) * 4);
                    self.recent_vfp[dst1] = 0;
                }
                self.emit_cold_nzcv_exit(sn);
                self.scratch.cold.b_lbl(done_lbl);
            } else if self.plan.vfp_map[dst1].is_none() && self.in_cond_depth == 0 {
                self.recent_vfp[dst1] = 0;
            }
            return 2;
        }

        if let Some((core, dst0, right0, is_signed)) = Self::match_vcvt_f32_to_vmov(raw0, raw1) {
            let slow_done = if !self.skip_vfp_fpscr_guard {
                let slow_lbl = self.new_label();
                let done_lbl = self.new_label();
                let sn = self.snapshot_nzcv_for_cold();
                self.emit_vfp_fpscr_mode_guard_ex(slow_lbl, false, sn.is_some());
                Some((slow_lbl, done_lbl, sn))
            } else {
                None
            };
            let src_s = self.vfp_or_load_ro(0, right0);
            let dst_w = self.dst_reg(9, core);
            if is_signed {
                self.hot().fcvtzs_w_s(dst_w, src_s);
            } else {
                self.hot().fcvtzu_w_s(dst_w, src_s);
            }
            let live_after = self.block_copy_live_after(insns, start + 2);
            if (live_after & (1u64 << (16 + dst0))) != 0 {
                if let Some(ds) = self.plan.vfp_map[dst0] {
                    self.hot().fmov_s_w(ds as u32, dst_w);
                } else {
                    self.hot().str_w(dst_w, greg, OFF_GUEST_VFP + (dst0 as u32) * 4);
                }
            }
            self.commit_dst(dst_w, core);
            if let Some((slow_lbl, done_lbl, sn)) = slow_done {
                if let Some(s) = sn {
                    debug_assert!(self.hw_nzcv_valid);
                    self.bind_cold_done_preserve_nzcv(done_lbl, s);
                } else {
                    self.hot().bind(done_lbl);
                }
                self.scratch.cold.bind(slow_lbl);
                self.emit_cold_nzcv_entry(sn);
                self.emit_vfp_slow_call(raw0, pc0);
                self.emit_vfp_vmov_cold(raw1);
                self.emit_cold_nzcv_exit(sn);
                self.scratch.cold.b_lbl(done_lbl);
            }
            return 2;
        }

        0
    }

    pub fn try_emit_coalesced_vfp_run(
        &mut self,
        insns: &[IrInsn],
        start: usize,
        limit: usize,
    ) -> usize {
        if self.in_cond_depth != 0 {
            return 0;
        }
        let kind0 = vfp_coalesce_kind(insns[start].raw);
        let leading_vmov_vcvt = kind0 == 3
            && start + 1 < limit
            && Self::match_vmov_to_vcvt_f32(insns[start].raw, insns[start + 1].raw).is_some();
        if kind0 != 1 && kind0 != 2 && !leading_vmov_vcvt {
            return 0;
        }
        let mut req_fz = kind0 == 2;
        let mut guarded_count = if leading_vmov_vcvt { 0usize } else { 1usize };
        let mut last_guarded_end = start + 1;
        let mut end = start + 1;
        let cap = limit.min(start + 24);
        while end < cap {
            let k = vfp_coalesce_kind(insns[end].raw);
            if k == 0 {
                break;
            }
            if k == 1 || k == 2 {
                if k == 2 {
                    req_fz = true;
                }
                guarded_count += 1;
                last_guarded_end = end + 1;
            }
            end += 1;
        }
        // Trim any trailing bridging VMOVs except a trailing `VMOV rT, sD` fused with `VCVT`.
        end = last_guarded_end;
        if end < limit
            && end > start
            && Self::match_vcvt_f32_to_vmov(insns[end - 1].raw, insns[end].raw).is_some()
        {
            end += 1;
        }
        let min_count = if self.cur_in_loop || !self.plan.use_fpscr_cache { 2 } else { 3 };
        if guarded_count < min_count {
            return 0;
        }
        let count = end - start;
        let run_slow = self.new_label();
        let run_done = self.new_label();
        self.emit_materialize_nzcv();
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;
        self.emit_vfp_fpscr_mode_guard(run_slow, req_fz);
        self.skip_vfp_fpscr_guard = true;
        let mut idx = start;
        while idx < end {
            let fused = self.try_emit_fused_vmov_vcvt(insns, idx, end);
            if fused > 0 {
                idx += fused;
            } else {
                self.emit_vfp(insns[idx].raw, insns[idx].pc);
                idx += 1;
            }
        }
        self.skip_vfp_fpscr_guard = false;
        self.hot().bind(run_done);
        self.scratch.cold.bind(run_slow);
        for insn in &insns[start..end] {
            if vfp_coalesce_kind(insn.raw) == 3 {
                self.emit_vfp_vmov_cold(insn.raw);
            } else {
                self.emit_vfp_slow_call(insn.raw, insn.pc);
            }
        }
        self.scratch.cold.b_lbl(run_done);
        count
    }
}

#[cfg(test)]
mod tests {
    // In the mode the fast paths guard (FPSCR.FZ=1, round to nearest) the host
    // runs with the same FZ in FPCR. ARMv8 flushes a denormal operand or result
    // to a zero OF ITS SIGN; the reference model the native code must match bit
    // for bit (starboard-ctr upstream/recomp/a32_vfp_scalar.cpp and
    // a32_vfp_binary64.cpp, the VFP11 behaviour) flushes both to +0.
    fn host_flush(x: f32) -> f32 {
        if x.is_subnormal() {
            if x.is_sign_negative() { -0.0 } else { 0.0 }
        } else {
            x
        }
    }

    fn reference_flush(x: f32) -> f32 {
        if x.is_subnormal() { 0.0 } else { x }
    }

    fn host(a: f32, b: f32, op: fn(f32, f32) -> f32) -> f32 {
        host_flush(op(host_flush(a), host_flush(b)))
    }

    fn reference(a: f32, b: f32, op: fn(f32, f32) -> f32) -> f32 {
        reference_flush(op(reference_flush(a), reference_flush(b)))
    }

    // The emitted operand checks for a zero result (`.cold` / in-line ZA arms).
    fn mul_zero_accepted(a: f32, b: f32) -> bool {
        let (x, y) = (a.to_bits() & 0x7FFF_FFFF, b.to_bits() & 0x7FFF_FFFF);
        (x == 0 || y == 0) && ((x | y).wrapping_sub(1) & 0xFF80_0000) != 0
    }

    fn add_sub_zero_accepted(a: f32, b: f32, add: bool) -> bool {
        let sign = if add { 0x8000_0000 } else { 0 };
        if (a.to_bits() ^ b.to_bits() ^ sign) == 0 {
            ((a.to_bits() & 0x7FFF_FFFF).wrapping_sub(1) & 0xFF80_0000) != 0
        } else {
            ((a.to_bits() | b.to_bits()) & 0x7FFF_FFFF) == 0
        }
    }

    fn values() -> Vec<f32> {
        let mut values: Vec<f32> = vec![
            0.0, -0.0, 1.0, -1.0, 0.5, 3.0, -3.0, 3.0e-39, -3.0e-39, 1.0e-45, -1.0e-45, 1.0e-40,
            f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 1.5 * f32::MIN_POSITIVE, -1.5 * f32::MIN_POSITIVE,
            1.0e-20, -1.0e-20, 1.0e-30, -1.0e-30, 2.0e-26, 1.0e20, f32::MAX,
        ];
        for bits in [0x0000_0001u32, 0x0040_0000, 0x007F_FFFF, 0x0080_0000, 0x0080_0001, 0x0100_0000] {
            values.push(f32::from_bits(bits));
            values.push(f32::from_bits(bits | 0x8000_0000));
        }
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..1500 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let x = f32::from_bits(state as u32);
            if x.is_finite() {
                values.push(x);
                values.push(-x);
            }
        }
        values
    }

    /// A host +0 from FADD or VSQRT is the reference's result whatever the
    /// operands, so `ccmp w9, #0` lets it through; every other zero the fast path
    /// accepts passes the operand checks, which make it the reference's result too.
    #[test]
    fn za_zero_result_exact() {
        let add: fn(f32, f32) -> f32 = |a, b| a + b;
        let sub: fn(f32, f32) -> f32 = |a, b| a - b;
        let mul: fn(f32, f32) -> f32 = |a, b| a * b;
        let nmul: fn(f32, f32) -> f32 = |a, b| -(a * b);
        let values = values();
        let (mut plus_zeros, mut checked_zeros) = (0usize, 0usize);
        for &a in &values {
            for &b in values.iter().step_by(7).chain([a, -a].iter()) {
                for (name, op, plus_zero_exact) in
                    [("add", add, true), ("sub", sub, false), ("mul", mul, false), ("nmul", nmul, false)]
                {
                    let h = host(a, b, op);
                    if h.to_bits() & 0x7FFF_FFFF != 0 {
                        continue;
                    }
                    let accepted = if plus_zero_exact && h.to_bits() == 0 {
                        plus_zeros += 1;
                        true
                    } else {
                        match name {
                            "add" => add_sub_zero_accepted(a, b, true),
                            "sub" => add_sub_zero_accepted(a, b, false),
                            _ => mul_zero_accepted(a, b),
                        }
                    };
                    if !accepted {
                        continue;
                    }
                    checked_zeros += 1;
                    let want = reference(a, b, op);
                    assert_eq!(
                        h.to_bits(),
                        want.to_bits(),
                        "{name}({:#010x}, {:#010x}): host {:#010x} reference {:#010x}",
                        a.to_bits(),
                        b.to_bits(),
                        h.to_bits(),
                        want.to_bits()
                    );
                }
            }
            // VSQRT.F32: +0 directly, -0 only from an exact -0 input.
            let h = host_flush(host_flush(a).sqrt());
            if h.to_bits() & 0x7FFF_FFFF == 0 && (h.to_bits() == 0 || a.to_bits() & 0x7FFF_FFFF == 0) {
                assert_eq!(h.to_bits(), reference_flush(reference_flush(a).sqrt()).to_bits());
            }
        }
        assert!(plus_zeros > 1_000 && checked_zeros > 5_000, "too few zeros: {plus_zeros} {checked_zeros}");

        // Why -0 and FMUL zeros keep their checks: the two flushes differ there.
        let neg_tiny = f32::from_bits(0x8000_0001);
        assert_eq!(host(neg_tiny, -3.0, mul).to_bits(), 0);
        assert_eq!(reference(neg_tiny, -3.0, mul).to_bits(), 0x8000_0000);
        assert!(!mul_zero_accepted(neg_tiny, -3.0));
        assert_eq!(host(neg_tiny, neg_tiny, add).to_bits(), 0x8000_0000);
        assert_eq!(reference(neg_tiny, neg_tiny, add).to_bits(), 0);
        assert!(!add_sub_zero_accepted(neg_tiny, neg_tiny, true));
        assert_eq!(host(-0.0, neg_tiny, sub).to_bits(), 0);
        assert_eq!(reference(-0.0, neg_tiny, sub).to_bits(), 0x8000_0000);
        assert!(!add_sub_zero_accepted(-0.0, neg_tiny, false));
        let (m, m15) = (f32::MIN_POSITIVE, 1.5 * f32::MIN_POSITIVE);
        assert_eq!(host(m, m15, sub).to_bits(), 0x8000_0000);
        assert_eq!(reference(m, m15, sub).to_bits(), 0);
        assert_eq!(host_flush(host_flush(neg_tiny).sqrt()).to_bits(), 0x8000_0000);
        assert_eq!(reference_flush(reference_flush(neg_tiny).sqrt()).to_bits(), 0);

        // Control: FDIV keeps its operand test (0 / denormal is +0 on an IEEE host, NaN here).
        let div: fn(f32, f32) -> f32 = |a, b| a / b;
        assert_eq!(div(0.0, f32::from_bits(1)).to_bits(), 0);
        assert!(reference(0.0, f32::from_bits(1), div).is_nan());
    }

    /// Binary64 VADD/VSQRT: the same +0 rule (VSUB.F64/VMUL.F64 zeros take the slow path).
    #[test]
    fn za_zero_result_exact_f64() {
        let host_flush = |x: f64| -> f64 {
            if x.is_subnormal() {
                if x.is_sign_negative() { -0.0 } else { 0.0 }
            } else {
                x
            }
        };
        let reference_flush = |x: f64| -> f64 { if x.is_subnormal() { 0.0 } else { x } };
        let mut dvals: Vec<f64> = vec![
            0.0, -0.0, 1.0, -1.0, 3.0, -3.0, f64::from_bits(1), f64::from_bits(1 | (1u64 << 63)),
            f64::from_bits(0x000F_FFFF_FFFF_FFFF), f64::from_bits(0x800F_FFFF_FFFF_FFFF),
            f64::MIN_POSITIVE, -f64::MIN_POSITIVE, 1.5 * f64::MIN_POSITIVE, -1.5 * f64::MIN_POSITIVE,
            1e-200, -1e-200, 1e-160, -1e-160,
        ];
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..400 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let x = f64::from_bits(state);
            if x.is_finite() {
                dvals.push(x);
                dvals.push(-x);
            }
        }
        let dops: [fn(f64, f64) -> f64; 1] = [|a, b| a + b];
        let mut plus_zeros = 0usize;
        for &a in &dvals {
            let hs = host_flush(host_flush(a).sqrt());
            if hs.to_bits() == 0 {
                assert_eq!(reference_flush(reference_flush(a).sqrt()).to_bits(), 0);
            }
            for &b in &dvals {
                for op in dops {
                    if host_flush(op(host_flush(a), host_flush(b))).to_bits() == 0 {
                        plus_zeros += 1;
                        assert_eq!(reference_flush(op(reference_flush(a), reference_flush(b))).to_bits(), 0);
                    }
                }
            }
        }
        assert!(plus_zeros > 100, "too few +0 results: {plus_zeros}");
        let neg_tiny = f64::from_bits(1 | (1u64 << 63));
        assert_eq!(host_flush(host_flush(neg_tiny) * -3.0).to_bits(), 0);
        assert_eq!(reference_flush(reference_flush(neg_tiny) * -3.0).to_bits(), 1u64 << 63);
        assert_eq!(host_flush(-0.0 - host_flush(neg_tiny)).to_bits(), 0);
        assert_eq!((-0.0 - reference_flush(neg_tiny)).to_bits(), 1u64 << 63);
    }
}
