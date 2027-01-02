//! ARM32 ALU, shift, multiply, saturating, media, exclusive, and non-control
//! instruction emission for `FnEmitter`.

use starboard_a64_elf::builder::LabelId;
use starboard_a64_elf::encode::{ExtendKind, ShiftKind};

use crate::abi::*;
use crate::emit_ops::*;
use crate::emitter::{inv_gpr, FnEmitter};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CarryMode {
    Old,
    Const0,
    Const1,
    Reg,
}

#[derive(Debug, Clone, Copy)]
pub struct CondToken {
    pub skip: LabelId,
    pub saved: Option<(bool, bool)>,
    pub clear_caches_on_end: bool,
}

#[inline]
pub fn is_prefetch(raw: u32) -> bool {
    (raw & 0xFF30_F000) == 0xF510_F000
        || (raw & 0xFF30_F010) == 0xF710_F000
        || (raw & 0xFF70_F000) == 0xF450_F000
        || (raw & 0xFF70_F010) == 0xF650_F000
}

/// Register operands the ARM architecture calls UNPREDICTABLE and this emitter has no guest
/// register for: r15 as a writeback base, a register offset or a data destination, LDRD/STRD
/// with an odd or r14 first register, LDREXD/STREXD likewise, a long multiply with RdHi = RdLo,
/// and LDM/STM with an r15 base or no registers. Also any word of the unconditional space
/// (condition 0xF) but CLREX, the hints, the barriers and BLX: no other one there is the
/// instruction its low bits spell (0xF10AEBD1 is no LDRD). A compiler never emits them
/// (SM3DL has none); data that discovery takes for code may. The runtime executes them, as
/// it does other instructions this emitter does not translate.
pub fn has_unpredictable_operands(raw: u32) -> bool {
    if (raw >> 28) == 0xF {
        return !(raw == 0xF57F_F01F
            || is_prefetch(raw)
            || matches!(raw & 0xFFFF_FFF0, 0xF57F_F040 | 0xF57F_F050 | 0xF57F_F060)
            || (raw & 0x0E00_0000) == 0x0A00_0000);
    }
    let rn = (raw >> 16) & 0xF;
    let rd = (raw >> 12) & 0xF;
    let rs = (raw >> 8) & 0xF;
    let rm = raw & 0xF;
    let writeback = (raw & (1 << 24)) == 0 || (raw & (1 << 21)) != 0;
    match (raw >> 25) & 7 {
        // LDR/STR/LDRB/STRB, immediate offset (LDRB/STRB with Rt = 15 too)
        0b010 => (writeback && rn == 15) || ((raw & (1 << 22)) != 0 && rd == 15),
        // LDR/STR/LDRB/STRB, register offset
        0b011 if (raw & 0x10) == 0 => {
            (writeback && rn == 15) || rm == 15 || ((raw & (1 << 22)) != 0 && rd == 15)
        }
        // Media instructions
        0b011 => {
            let pc_in = |r: u32| r == 15;
            match (raw >> 23) & 3 {
                // Parallel add/subtract
                0 => pc_in(rd) || pc_in(rn) || pc_in(rm),
                // Packing, extension, saturation, reversal, select (Rn = 15 in SXTAB is SXTB)
                1 => pc_in(rd) || pc_in(rm),
                // SMLAD/SMLSD/SMUAD/SMUSD, SMLALD/SMLSLD, SMMUL/SMMLA/SMMLS (Ra = 15: no accumulator)
                2 => {
                    let long = (raw & 0x0070_0000) == 0x0040_0000;
                    pc_in(rn) || pc_in(rs) || pc_in(rm) || (long && (pc_in(rd) || rd == rn))
                }
                // USAD8/USADA8, then SBFX/UBFX/BFI/BFC (Rn = 15 in BFI is BFC)
                _ => {
                    if (raw & 0x0070_0000) == 0 {
                        pc_in(rn) || pc_in(rs) || pc_in(rm)
                    } else {
                        let extract = (raw & 0x0020_0000) != 0;
                        pc_in(rd) || (extract && pc_in(rm))
                    }
                }
            }
        }
        // LDM/STM
        0b100 => rn == 15 || (raw & 0xFFFF) == 0,
        0b000 if (raw & 0x90) == 0x90 && (raw & 0x60) != 0 => {
            // LDRH/STRH/LDRSB/LDRSH/LDRD/STRD
            let dual = (raw & (1 << 20)) == 0 && (raw & 0x40) != 0;
            let reg_offset = (raw & (1 << 22)) == 0;
            (writeback && rn == 15)
                || (reg_offset && rm == 15)
                || if dual { rd & 1 == 1 || rd == 14 } else { rd == 15 }
        }
        0b000 if (raw & 0x0F00_00F0) == 0x0000_0090 => {
            // MUL/MLA/MLS, UMAAL, UMULL/UMLAL/SMULL/SMLAL (MUL has no accumulator)
            let op = (raw >> 21) & 7;
            let two_results = op == 2 || op >= 4;
            rn == 15 || rs == 15 || rm == 15 || (op != 0 && rd == 15) || (two_results && rd == rn)
        }
        0b000 if (raw & 0x0FB0_0FF0) == 0x0100_0090 => {
            // SWP/SWPB
            rn == 15 || rd == 15 || rm == 15
        }
        0b000 if (raw & 0x0F80_0FF0) == 0x0180_0F90 => {
            // LDREX/STREX (B/H/D): Rd is the status register of a store
            let load = (raw & (1 << 20)) != 0;
            let dual = (raw & 0x0060_0000) == 0x0020_0000;
            let rt = if load { rd } else { rm };
            rn == 15 || rd == 15 || rt == 15 || (dual && (rt & 1 == 1 || rt == 14))
        }
        0b000 if (raw & 0x0F90_0090) == 0x0100_0080 => {
            // SMLA<x><y>, SMLAW<y>/SMULW<y>, SMLAL<x><y>, SMUL<x><y>
            let op = (raw >> 21) & 3;
            let accumulates = op == 0 || (op == 1 && (raw & 0x20) == 0) || op == 2;
            rn == 15 || rs == 15 || rm == 15 || (accumulates && rd == 15) || (op == 2 && rd == rn)
        }
        0b000 if (raw & 0x0F90_00F0) == 0x0100_0050 => {
            // QADD/QSUB/QDADD/QDSUB
            rn == 15 || rd == 15 || rm == 15
        }
        0b000 if (raw & 0x0FFF_0FF0) == 0x016F_0F10 => rd == 15 || rm == 15, // CLZ
        0b000 if (raw & 0x0FBF_0FFF) == 0x010F_0000 => rd == 15,             // MRS
        _ => false,
    }
}

impl<'a, 'b> FnEmitter<'a, 'b> {
    pub fn emit_shifted_register(
        &mut self,
        raw: u32,
        pc: u32,
        dst_w: u32,
        carry_w: Option<u32>,
    ) -> CarryMode {
        let rm = (raw & 0xF) as u8;
        let shift_type = (raw >> 5) & 0x3;
        if (raw & (1 << 4)) != 0 {
            let rs = ((raw >> 8) & 0xF) as u8;
            if let Some(cw) = carry_w {
                self.emit_materialize_nzcv();
                self.touched_w24 = true;
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
                let rm_w = self.reg_or_load(12, rm, pc);
                let rs_w = self.reg_or_load(14, rs, pc);
                self.hot().and_w_imm(13, rs_w, 0xFF);
                match shift_type {
                    3 => {
                        self.hot().ror_w_reg(dst_w, rm_w, 13);
                        self.hot().lsr_w_imm(14, dst_w, 31);
                        self.hot().ubfx_w(cw, 24, 29, 1);
                        self.hot().cmp_w_imm(13, 0);
                        self.hot().csel_w(cw, cw, 14, CC_EQ);
                    }
                    0 => {
                        self.hot().mov_w(12, rm_w);
                        self.hot().lsl_x_reg(12, 12, 13);
                        self.hot().cmp_w_imm(13, 32);
                        self.hot().csel_w(dst_w, WZR, 12, CC_HI);
                        self.hot().ubfx_x(14, 12, 32, 1);
                        self.hot().csel_w(14, WZR, 14, CC_HI);
                        self.hot().ubfx_w(cw, 24, 29, 1);
                        self.hot().cmp_w_imm(13, 0);
                        self.hot().csel_w(cw, cw, 14, CC_EQ);
                    }
                    1 => {
                        self.hot().lsl_x_imm(12, rm_w, 32);
                        self.hot().lsr_x_reg(12, 12, 13);
                        self.hot().lsr_x_imm(14, 12, 32);
                        self.hot().cmp_w_imm(13, 32);
                        self.hot().csel_w(dst_w, WZR, 14, CC_HI);
                        self.hot().lsr_w_imm(14, 12, 31);
                        self.hot().csel_w(14, WZR, 14, CC_HI);
                        self.hot().ubfx_w(cw, 24, 29, 1);
                        self.hot().cmp_w_imm(13, 0);
                        self.hot().csel_w(cw, cw, 14, CC_EQ);
                    }
                    _ => {
                        self.hot().movz_w(14, 32, 0);
                        self.hot().cmp_w_imm(13, 32);
                        self.hot().csel_w(14, 14, 13, CC_HS);
                        self.hot().lsl_x_imm(12, rm_w, 32);
                        self.hot().asr_x_reg(12, 12, 14);
                        self.hot().lsr_x_imm(dst_w, 12, 32);
                        self.hot().lsr_w_imm(14, 12, 31);
                        self.hot().ubfx_w(cw, 24, 29, 1);
                        self.hot().cmp_w_imm(13, 0);
                        self.hot().csel_w(cw, cw, 14, CC_EQ);
                    }
                }
                return CarryMode::Reg;
            }
            let rm_w = self.reg_or_load_ro(12, rm, pc);
            let rs_w = self.reg_or_load_ro(13, rs, pc);
            let known_u5 = rs < 15 && (self.known_u5_regs & (1u16 << rs)) != 0;
            match shift_type {
                3 => self.hot().ror_w_reg(dst_w, rm_w, rs_w),
                0 if known_u5 => self.hot().lsl_w_reg(dst_w, rm_w, rs_w),
                1 if known_u5 => self.hot().lsr_w_reg(dst_w, rm_w, rs_w),
                2 if known_u5 => self.hot().asr_w_reg(dst_w, rm_w, rs_w),
                0 => {
                    self.hot().tst_w_imm(rs_w, 0xE0);
                    self.hot().lsl_w_reg(12, rm_w, rs_w);
                    self.hot().csel_w(dst_w, WZR, 12, CC_NE);
                }
                1 => {
                    self.hot().tst_w_imm(rs_w, 0xE0);
                    self.hot().lsr_w_reg(12, rm_w, rs_w);
                    self.hot().csel_w(dst_w, WZR, 12, CC_NE);
                }
                _ => {
                    self.hot().tst_w_imm(rs_w, 0xE0);
                    self.hot().asr_w_reg(12, rm_w, rs_w);
                    self.hot().asr_w_imm(14, rm_w, 31);
                    self.hot().csel_w(dst_w, 14, 12, CC_NE);
                }
            }
            return CarryMode::Old;
        }

        let amount = (raw >> 7) & 0x1F;
        if shift_type == 1 && amount == 0 && carry_w.is_none() {
            self.hot().mov_w(dst_w, WZR);
            return CarryMode::Old;
        }
        let src_w = self.reg_or_load_ro(dst_w, rm, pc);
        match shift_type {
            0 => {
                if amount == 0 {
                    if src_w != dst_w {
                        self.hot().mov_w(dst_w, src_w);
                    }
                    return CarryMode::Old;
                }
                if let Some(cw) = carry_w {
                    self.hot().ubfx_w(cw, src_w, 32 - amount, 1);
                }
                self.hot().lsl_w_imm(dst_w, src_w, amount);
                if carry_w.is_some() { CarryMode::Reg } else { CarryMode::Old }
            }
            1 => {
                if amount == 0 {
                    if let Some(cw) = carry_w {
                        self.hot().lsr_w_imm(cw, src_w, 31);
                    }
                    self.hot().mov_w(dst_w, WZR);
                } else {
                    if let Some(cw) = carry_w {
                        self.hot().ubfx_w(cw, src_w, amount - 1, 1);
                    }
                    self.hot().lsr_w_imm(dst_w, src_w, amount);
                }
                if carry_w.is_some() { CarryMode::Reg } else { CarryMode::Old }
            }
            2 => {
                if amount == 0 {
                    if let Some(cw) = carry_w {
                        self.hot().lsr_w_imm(cw, src_w, 31);
                    }
                    self.hot().asr_w_imm(dst_w, src_w, 31);
                } else {
                    if let Some(cw) = carry_w {
                        self.hot().ubfx_w(cw, src_w, amount - 1, 1);
                    }
                    self.hot().asr_w_imm(dst_w, src_w, amount);
                }
                if carry_w.is_some() { CarryMode::Reg } else { CarryMode::Old }
            }
            _ => {
                if amount == 0 {
                    // RRX: reads C flag from w24
                    if let Some(cw) = carry_w {
                        self.hot().and_w_imm(cw, src_w, 1);
                    }
                    self.hot().lsr_w_imm(dst_w, src_w, 1);
                    self.emit_materialize_nzcv();
                    self.touched_w24 = true;
                    self.hw_nzcv_valid = false;
                    self.hw_nz_valid = false;
                    self.hot().ubfx_w(13, 24, 29, 1);
                    self.hot().orr_w_lsl(dst_w, dst_w, 13, 31);
                    if carry_w.is_some() { CarryMode::Reg } else { CarryMode::Old }
                } else {
                    self.hot().ror_w_imm(dst_w, src_w, amount);
                    if let Some(cw) = carry_w {
                        self.hot().lsr_w_imm(cw, dst_w, 31);
                        CarryMode::Reg
                    } else {
                        CarryMode::Old
                    }
                }
            }
        }
    }

    pub fn emit_operand2(
        &mut self,
        raw: u32,
        pc: u32,
        dst_w: u32,
        carry_w: Option<u32>,
    ) -> CarryMode {
        if (raw & (1 << 25)) != 0 {
            let imm = raw & 0xFF;
            let rot = ((raw >> 8) & 0xF) * 2;
            let val = imm.rotate_right(rot);
            self.hot().load_u32(dst_w, val);
            if carry_w.is_none() || rot == 0 {
                return CarryMode::Old;
            }
            if (val & 0x8000_0000) != 0 {
                CarryMode::Const1
            } else {
                CarryMode::Const0
            }
        } else {
            self.emit_shifted_register(raw, pc, dst_w, carry_w)
        }
    }

    pub fn emit_set_logical_flags(
        &mut self,
        res_w: Option<u32>,
        carry_mode: CarryMode,
        carry_w: u32,
        req_flags: u8,
        hw_nz_set: bool,
        pc: u32,
    ) {
        let need_n = (req_flags & crate::liveness::FLAG_N) != 0;
        let need_z = (req_flags & crate::liveness::FLAG_Z) != 0;
        let need_c = carry_mode != CarryMode::Old && (req_flags & crate::liveness::FLAG_C) != 0;
        if !(need_n || need_z || need_c) {
            return;
        }
        if !need_c
            && self.in_cond_depth == 0
            && self.nz_only_hw_pcs.contains(&pc)
        {
            if !hw_nz_set {
                let rw = res_w.unwrap();
                debug_assert_ne!(rw, WZR);
                self.hot_overwrite_nzcv().cmp_w_imm(rw, 0);
            }
            self.emit_capture_hw_nzcv();
            return;
        }
        // BH1a: Ephemeral N/Z-only flags (dead at block exit or killed in-block; all consumers
        // read HW NZ directly). Preserve C/V in w24 and skip all w24 bit-packing.
        if !need_c
            && self.in_cond_depth == 0
            && self.nz_ephemeral_hw_pcs.contains(&pc)
        {
            self.emit_materialize_nzcv();
            if !hw_nz_set {
                let rw = res_w.unwrap();
                debug_assert_ne!(rw, WZR);
                self.hot().cmp_w_imm(rw, 0);
            }
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = true;
            self.nzcv_in_hw_only = false;
            self.hw_cond_test = None;
            return;
        }
        // Preserve C/V from hw NZCV if not yet materialized in w24.
        self.emit_materialize_nzcv();
        self.touched_w24 = true;
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;

        // w24 keeps the flags in bits 31..28 and must be zero below them: the flush
        // (`rbit; mul #0x204081; and #0x01010101`) carries any low bit into the flag
        // bytes. A function whose flags were not live at entry never loaded w24, so a
        // partial update must clear the host bits it still holds (the caller's x24).
        match (need_n, need_z, need_c) {
            (true, true, true) => self.hot().and_w_imm(24, 24, 0x1000_0000),
            (true, true, false) => self.hot().and_w_imm(24, 24, 0x3000_0000),
            (false, true, true) => {
                self.hot().and_w_imm(24, 24, 0xF000_0000);
                self.hot().and_w_imm(24, 24, 0x9FFF_FFFF);
            }
            (true, false, true) => {
                self.hot().and_w_imm(24, 24, 0x7000_0000);
                self.hot().and_w_imm(24, 24, 0xDFFF_FFFF);
            }
            (true, false, false) => self.hot().and_w_imm(24, 24, 0x7000_0000),
            (false, true, false) => {
                self.hot().and_w_imm(24, 24, 0xF000_0000);
                self.hot().and_w_imm(24, 24, 0xBFFF_FFFF);
            }
            (false, false, true) => {
                self.hot().and_w_imm(24, 24, 0xF000_0000);
                self.hot().and_w_imm(24, 24, 0xDFFF_FFFF);
            }
            (false, false, false) => unreachable!(),
        }

        let tmp_w = if res_w != Some(13) && carry_w != 13 {
            13
        } else if res_w != Some(14) && carry_w != 14 {
            14
        } else {
            12
        };
        let mut hw_nz_now = hw_nz_set;
        if need_n {
            if hw_nz_set && res_w.is_none() {
                self.hot().cset_w(tmp_w, CC_MI);
                self.hot().orr_w_lsl(24, 24, tmp_w, 31);
            } else {
                let rw = res_w.unwrap();
                self.hot().and_w_imm(tmp_w, rw, 0x8000_0000);
                self.hot().orr_w(24, 24, tmp_w);
            }
        }
        if need_z {
            if !hw_nz_set {
                self.hot().cmp_w_imm(res_w.unwrap(), 0);
                hw_nz_now = true;
            }
            self.hot().cset_w(tmp_w, CC_EQ);
            self.hot().orr_w_lsl(24, 24, tmp_w, 30);
        }
        if need_c {
            match carry_mode {
                CarryMode::Const1 => self.hot().orr_w_imm(24, 24, 0x2000_0000),
                CarryMode::Reg => self.hot().orr_w_lsl(24, 24, carry_w, 29),
                CarryMode::Const0 | CarryMode::Old => {}
            }
        }
        if hw_nz_now && self.in_cond_depth == 0 {
            self.hw_nz_valid = true;
        }
    }

    pub fn emit_set_nz32(&mut self, res_w: u32, pc: u32) {
        if self.in_cond_depth == 0 && self.nz_only_hw_pcs.contains(&pc) {
            debug_assert_ne!(res_w, WZR);
            self.hot_overwrite_nzcv().cmp_w_imm(res_w, 0);
            self.emit_capture_hw_nzcv();
            return;
        }
        if self.in_cond_depth == 0 && self.nz_ephemeral_hw_pcs.contains(&pc) {
            debug_assert_ne!(res_w, WZR);
            self.emit_materialize_nzcv();
            self.hot().cmp_w_imm(res_w, 0);
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = true;
            self.nzcv_in_hw_only = false;
            self.hw_cond_test = None;
            return;
        }
        self.emit_materialize_nzcv();
        self.touched_w24 = true;
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;
        let tmp_w = if res_w != 13 { 13 } else { 14 };
        self.hot().and_w_imm(24, 24, 0x3000_0000);
        self.hot().and_w_imm(tmp_w, res_w, 0x8000_0000);
        self.hot().orr_w(24, 24, tmp_w);
        self.hot().cmp_w_imm(res_w, 0);
        self.hot().cset_w(tmp_w, CC_EQ);
        self.hot().orr_w_lsl(24, 24, tmp_w, 30);
        if self.in_cond_depth == 0 {
            self.hw_nz_valid = true;
        }
    }

    pub fn emit_set_nz64(&mut self, res_x: u32) {
        self.emit_materialize_nzcv();
        self.touched_w24 = true;
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;
        let tmp = if res_x != 13 { 13 } else { 14 };
        self.hot().and_w_imm(24, 24, 0x3000_0000);
        self.hot().lsr_x_imm(tmp, res_x, 63);
        self.hot().orr_w_lsl(24, 24, tmp, 31);
        self.hot().cmp_x_imm(res_x, 0);
        self.hot().cset_w(tmp, CC_EQ);
        self.hot().orr_w_lsl(24, 24, tmp, 30);
        if self.in_cond_depth == 0 {
            self.hw_nz_valid = true;
        }
    }

    /// DA-7c: True when a predicated single GPR/extra/VFP load or store is guaranteed to
    /// preserve live HW-only NZCV across `begin_cond`/`end_cond` via DA-5's flag-free fast
    /// paths and `.cold` `mrs`/`msr NZCV` save/restore (eliminating `mrs x24, NZCV` + `w24`
    /// unpacks on patterns like `CMP r12, #0; LDRGT r3, [r6, #40]; MOV r0, r9; BLE`).
    pub fn cond_mem_preserves_nzcv(&self, raw: u32, pc: u32) -> bool {
        if !self.uses_flags
            || !self.hw_nzcv_valid
            || !self.nzcv_in_hw_only
            || !self.needs_memory_reg
            || has_unpredictable_operands(raw)
        {
            return false;
        }
        let cache_delta_ok = |size: u32, is_load: bool, rn: u8, off: i32| -> bool {
            let (cache_rn, cache_off) = self
                .cache_alias_base
                .get(&pc)
                .copied()
                .filter(|&(_, d)| (-4095..=4095).contains(&(off + d)))
                .map_or((rn, off), |(ar, d)| (ar, off + d));
            if is_load {
                if let Some((rc_rn, rc_off)) = self.rcache {
                    if rc_rn == cache_rn {
                        let delta = cache_off - rc_off;
                        if crate::emitter::rcache_delta_ok(size, delta)
                            && delta < 0
                            && ((-delta) as u32) < size - 1
                        {
                            return false;
                        }
                    }
                }
            } else if self.can_hit_wcache(size, cache_rn, cache_off) {
                let delta = cache_off - self.wcache.unwrap().1;
                if delta < 0 && ((-delta) as u32) < size - 1 {
                    return false;
                }
            }
            true
        };
        let op26 = (raw >> 26) & 3;
        if op26 == 1 {
            let reg_offset = (raw & (1 << 25)) != 0;
            let pre_index = (raw & (1 << 24)) != 0;
            let add_offset = (raw & (1 << 23)) != 0;
            let byte_xfer = (raw & (1 << 22)) != 0;
            let writeback = (raw & (1 << 21)) != 0 || !pre_index;
            let load = (raw & (1 << 20)) != 0;
            let rn = ((raw >> 16) & 0xF) as u8;
            let rd = ((raw >> 12) & 0xF) as u8;
            if rd == 15 || (!pre_index && (raw & (1 << 21)) != 0) {
                return false;
            }
            if reg_offset {
                let shift_type = (raw >> 5) & 0x3;
                let amount = (raw >> 7) & 0x1F;
                if (raw & (1 << 4)) != 0
                    || !(shift_type == 0 || ((shift_type == 1 || shift_type == 2) && amount != 0))
                {
                    return false;
                }
                return true;
            }
            if pre_index && !writeback && rn != 15 && !byte_xfer {
                let imm = (raw & 0xFFF) as i32;
                let off = if add_offset { imm } else { -imm };
                return cache_delta_ok(4, load, rn, off);
            }
            return true;
        }
        if op26 == 0
            && (raw & 0x0200_0000) == 0
            && (raw & 0x0E00_0090) == 0x0000_0090
            && (raw & 0x0000_0060) != 0
        {
            let op8 = (raw >> 20) & 0xFF;
            if (0x18..=0x1F).contains(&op8) && (raw & 0x0000_0FF0) == 0x0000_0F90 {
                return false;
            }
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
            if rd == 15 || (dbl && (rd >= 14 || (rd & 1) != 0)) {
                return false;
            }
            if immediate && pre_index && !writeback && rn != 15 && load {
                let imm = (((raw >> 4) & 0xF0) | (raw & 0xF)) as i32;
                let off = if add_offset { imm } else { -imm };
                let size = if dbl { 8 } else if op == 2 { 1 } else { 2 };
                return cache_delta_ok(size, true, rn, off);
            }
            return true;
        }
        if op26 == 3
            && self.plan.needs_guest
            && matches!(raw & 0x0F30_0E00, 0x0D00_0A00 | 0x0D10_0A00)
        {
            let load = (raw & (1 << 20)) != 0;
            let add_offset = (raw & (1 << 23)) != 0;
            let is_double = (raw & (1 << 8)) != 0;
            let rn = ((raw >> 16) & 0xF) as u8;
            if (is_double && (raw & (1 << 22)) != 0) || (!load && rn == 15) {
                return false;
            }
            if rn != 15 {
                let offset = ((raw & 0xFF) * 4) as i32;
                let signed_off = if add_offset { offset } else { -offset };
                return cache_delta_ok(if is_double { 8 } else { 4 }, load, rn, signed_off);
            }
            return true;
        }
        false
    }

    pub fn begin_cond(&mut self, raw: u32, allow_preserve: bool) -> Option<CondToken> {
        let cond = (raw >> 28) & 0xF;
        if cond == 0xE {
            return None;
        }
        let clear_caches_on_end = if crate::emitter::cond_body_preserves_caches(raw) {
            let (_, gw, _, _, _) = crate::program_info::insn_gpr_vfp_rw(raw);
            if gw != 0 {
                for r in 0..15u8 {
                    if (gw & (1u16 << r)) != 0 {
                        self.invalidate_rcache_reg(r);
                    }
                }
            }
            false
        } else {
            true
        };
        if !crate::emitter::cond_body_preserves_w8(raw, self.ctx.cfg.vfp_mode) {
            self.w8_has_fpscr_bad = false;
        }
        if !self.hoist_x3_gen {
            self.x3_gen_valid = false;
        }
        let skip = self.new_label();
        if cond == 0xF {
            self.hot().b_lbl(skip);
            self.in_cond_depth += 1;
            return Some(CondToken { skip, saved: None, clear_caches_on_end });
        }
        let inv = invert_cond(cond);
        if allow_preserve && self.hw_nzcv_valid {
            let saved = (self.hw_nzcv_valid, self.nzcv_in_hw_only);
            self.scratch.body.b_cond_lbl(inv, skip);
            self.clear_recent();
            self.in_cond_depth += 1;
            return Some(CondToken { skip, saved: Some(saved), clear_caches_on_end });
        }
        self.emit_materialize_nzcv();
        if self.hw_nzcv_valid {
            self.scratch.body.b_cond_lbl(inv, skip);
            self.clear_recent();
        } else if self.hw_nz_valid && matches!(cond, 0 | 1 | 4 | 5) {
            self.hw_nz_valid = false;
            self.scratch.body.b_cond_lbl(inv, skip);
            self.clear_recent();
        } else if let Some((cached_pair, even_cc, odd_cc)) = self.hw_cond_test {
            if cached_pair == (cond >> 1) {
                let inv_cc = if (cond & 1) == 0 { odd_cc } else { even_cc };
                self.hw_nz_valid = false;
                self.scratch.body.b_cond_lbl(inv_cc, skip);
                self.clear_recent();
            } else {
                self.hw_nz_valid = false;
                self.emit_branch_w24_cond(cond, skip, true, true);
            }
        } else {
            self.hw_nz_valid = false;
            self.emit_branch_w24_cond(cond, skip, true, true);
        }
        self.in_cond_depth += 1;
        Some(CondToken { skip, saved: None, clear_caches_on_end })
    }

    /// CA3: Conditional branch wrapper when outgoing flags are dead on BOTH taken and not-taken
    /// paths (e.g. `CMP r0, #0; BLNE foo` with `live_after == 0` and `!callee_reads_flags`),
    /// avoiding a redundant `mrs x24, NZCV` before `b.<inv_cond> skip`.
    pub fn begin_cond_dead_flags(&mut self, raw: u32) -> Option<CondToken> {
        let cond = (raw >> 28) & 0xF;
        if cond == 0xE {
            return None;
        }
        if cond < 0xE
            && self.uses_flags
            && !self.ctx.cfg.block_entry_hooks
            && self.nzcv_in_hw_only
            && self.hw_nzcv_valid
        {
            self.clear_mem_caches();
            self.w8_has_fpscr_bad = false;
            if !self.hoist_x3_gen {
                self.x3_gen_valid = false;
            }
            let skip = self.new_label();
            self.scratch.body.b_cond_lbl(invert_cond(cond), skip);
            self.nzcv_in_hw_only = false;
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            self.hw_cond_test = None;
            self.clear_recent();
            self.in_cond_depth += 1;
            return Some(CondToken { skip, saved: None, clear_caches_on_end: true });
        }
        self.begin_cond(raw, false)
    }

    pub fn end_cond(&mut self, token: Option<CondToken>) {
        let Some(tok) = token else { return };
        self.in_cond_depth -= 1;
        if let Some((saved_valid, saved_hw_only)) = tok.saved {
            debug_assert_eq!(self.hw_nzcv_valid, saved_valid);
            debug_assert_eq!(self.nzcv_in_hw_only, saved_hw_only);
            self.scratch.body.bind(tok.skip);
            self.clear_recent();
        } else {
            self.hot().bind(tok.skip);
        }
        if tok.clear_caches_on_end {
            self.clear_mem_caches();
        }
    }

    pub fn try_emit_predicated_dp_csel(&mut self, raw: u32, pc: u32, cond: u32) -> bool {
        if cond >= 0xE {
            return false;
        }
        // Predicated VMOV{cond}.F32 Sd, Sm -> branch-free bitwise fcsel
        if (raw & 0x0FBF_0FD0) == 0x0EB0_0A40 && self.plan.needs_guest {
            let dst = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as u8;
            let src = (((raw & 0xF) * 2) + ((raw >> 5) & 1)) as u8;
            if dst == src {
                return true;
            }
            let (a64_cond, _) = self.emit_cond_to_hw_cc(cond);
            let src_s = self.vfp_or_load(0, src);
            let greg = self.guest_base_reg();
            if let Some(dp) = self.plan.vfp_map[dst as usize] {
                self.hot().fcsel_s(dp as u32, src_s, dp as u32, a64_cond);
            } else {
                let dst_off = OFF_GUEST_VFP + (dst as u32) * 4;
                self.hot().ldr_s(1, greg, dst_off);
                self.hot().fcsel_s(1, src_s, 1, a64_cond);
                self.hot().str_s(1, greg, dst_off);
            }
            return true;
        }
        // AQ3: Predicated VMOV{cond}.F64 Dd, Dm -> branch-free 64-bit csel
        if (raw & 0x0FBF_0FD0) == 0x0EB0_0B40
            && (raw & ((1 << 22) | (1 << 5))) == 0
            && self.plan.needs_guest
        {
            let d_dst = ((raw >> 12) & 0xF) as usize;
            let d_src = (raw & 0xF) as usize;
            if d_dst == d_src {
                return true;
            }
            debug_assert!(self.plan.vfp_map[d_dst * 2].is_none() && self.plan.vfp_map[d_dst * 2 + 1].is_none());
            debug_assert!(self.plan.vfp_map[d_src * 2].is_none() && self.plan.vfp_map[d_src * 2 + 1].is_none());
            let (a64_cond, _) = self.emit_cond_to_hw_cc(cond);
            let greg = self.guest_base_reg();
            let src_off = (OFF_GUEST_VFP + (d_src as u32) * 8) as i32;
            let dst_off = (OFF_GUEST_VFP + (d_dst as u32) * 8) as i32;
            self.hot().ldur_x(9, greg, src_off);
            self.hot().ldur_x(10, greg, dst_off);
            self.hot().csel_x(10, 9, 10, a64_cond);
            self.hot().stur_x(10, greg, dst_off);
            return true;
        }
        // AQ3: Predicated VMOV{cond} Sn, Rt -> branch-free fcsel/csel
        if (raw & 0x0FF0_0F7F) == 0x0E00_0A10 && self.plan.needs_guest {
            let core = ((raw >> 12) & 0xF) as u8;
            if core < 15 {
                let lane = ((((raw >> 16) & 0xF) * 2) + ((raw >> 7) & 1)) as u8;
                let (a64_cond, _) = self.emit_cond_to_hw_cc(cond);
                let src_w = self.reg_or_load(9, core, pc);
                let greg = self.guest_base_reg();
                if let Some(sp) = self.plan.vfp_map[lane as usize] {
                    self.hot().fmov_s_w(0, src_w);
                    self.hot().fcsel_s(sp as u32, 0, sp as u32, a64_cond);
                } else {
                    let dst_off = OFF_GUEST_VFP + (lane as u32) * 4;
                    self.hot().ldr_w(10, greg, dst_off);
                    self.hot().csel_w(10, src_w, 10, a64_cond);
                    self.hot().str_w(10, greg, dst_off);
                }
                return true;
            }
        }
        // AQ3: Predicated VMOV{cond} Rt, Sn -> branch-free csel
        if (raw & 0x0FF0_0F7F) == 0x0E10_0A10 && self.plan.needs_guest {
            let core = ((raw >> 12) & 0xF) as u8;
            if core < 15 {
                self.invalidate_rcache_reg(core);
                let lane = ((((raw >> 16) & 0xF) * 2) + ((raw >> 7) & 1)) as u8;
                let (a64_cond, _) = self.emit_cond_to_hw_cc(cond);
                let greg = self.guest_base_reg();
                if let Some(sp) = self.plan.vfp_map[lane as usize] {
                    self.hot().fmov_w_s(9, sp as u32);
                } else {
                    self.hot().ldr_w(9, greg, OFF_GUEST_VFP + (lane as u32) * 4);
                }
                if let Some(wp) = self.plan.reg_map[core as usize] {
                    let wp = wp as u32;
                    self.hot().csel_w(wp, 9, wp, a64_cond);
                } else {
                    let old_rd = self.reg_or_load(11, core, pc);
                    self.hot().csel_w(12, 9, old_rd, a64_cond);
                    self.hot().str_w(12, 21, OFF_STATE_R + (core as u32) * 4);
                }
                return true;
            }
        }
        // AR4: Predicated REV / REV16 / REVSH -> branch-free csel
        let rev_op = raw & 0x0FFF_0FF0;
        if matches!(rev_op, 0x06BF_0F30 | 0x06BF_0FB0 | 0x06FF_0FB0) {
            let rd = ((raw >> 12) & 0xF) as u8;
            let rm = (raw & 0xF) as u8;
            if rd < 15 && rm < 15 {
                self.invalidate_rcache_reg(rd);
                let (a64_cond, _) = self.emit_cond_to_hw_cc(cond);
                if let Some(wp) = self.plan.reg_map[rd as usize] {
                    let wp = wp as u32;
                    let rm_w = self.reg_or_load(9, rm, pc);
                    if rev_op == 0x06BF_0F30 {
                        self.hot().rev_w(12, rm_w);
                    } else if rev_op == 0x06BF_0FB0 {
                        self.hot().rev16_w(12, rm_w);
                    } else {
                        self.hot().rev16_w(12, rm_w);
                        self.hot().sxth_w(12, 12);
                    }
                    self.hot().csel_w(wp, 12, wp, a64_cond);
                } else {
                    let (old_rd, cand) = if self.recent_gpr[rd as usize] == 12 {
                        (12u32, 11u32)
                    } else {
                        (self.reg_or_load(11, rd, pc), 12u32)
                    };
                    let rm_w = if rm == rd { old_rd } else { self.reg_or_load(9, rm, pc) };
                    if rev_op == 0x06BF_0F30 {
                        self.hot().rev_w(cand, rm_w);
                    } else if rev_op == 0x06BF_0FB0 {
                        self.hot().rev16_w(cand, rm_w);
                    } else {
                        self.hot().rev16_w(cand, rm_w);
                        self.hot().sxth_w(cand, cand);
                    }
                    self.hot().csel_w(12, cand, old_rd, a64_cond);
                    self.hot().str_w(12, 21, OFF_STATE_R + (rd as u32) * 4);
                }
                return true;
            }
        }
        // AR4: Predicated SXTB / SXTH / UXTB / UXTH and SXTAB / SXTAH / UXTAB / UXTAH -> branch-free csel
        let ext_op = raw & 0x0FF0_00F0;
        if matches!(ext_op, 0x06A0_0070 | 0x06B0_0070 | 0x06E0_0070 | 0x06F0_0070) {
            let rd = ((raw >> 12) & 0xF) as u8;
            let rn = ((raw >> 16) & 0xF) as u8;
            let rm = (raw & 0xF) as u8;
            if rd < 15 && rm < 15 {
                self.invalidate_rcache_reg(rd);
                let rot = ((raw >> 10) & 3) * 8;
                let (a64_cond, _) = self.emit_cond_to_hw_cc(cond);
                let unprom = self.plan.reg_map[rd as usize].is_none();
                let (old_rd, cand) = if unprom {
                    if self.recent_gpr[rd as usize] == 12 {
                        (12u32, 11u32)
                    } else {
                        (self.reg_or_load(11, rd, pc), 12u32)
                    }
                } else {
                    (0u32, 12u32)
                };
                let mut src_w = if unprom && rm == rd {
                    old_rd
                } else {
                    self.reg_or_load(9, rm, pc)
                };
                if rot != 0 {
                    self.hot().ror_w_imm(9, src_w, rot);
                    src_w = 9;
                }
                if rn != 15 {
                    let rn_w = if unprom && rn == rd {
                        old_rd
                    } else {
                        self.reg_or_load(10, rn, pc)
                    };
                    let ext_kind = match ext_op {
                        0x06A0_0070 => ExtendKind::Sxtb,
                        0x06B0_0070 => ExtendKind::Sxth,
                        0x06E0_0070 => ExtendKind::Uxtb,
                        _ => ExtendKind::Uxth,
                    };
                    self.hot().add_w_ext(cand, rn_w, src_w, ext_kind, 0);
                } else {
                    match ext_op {
                        0x06A0_0070 => self.hot().sxtb_w(cand, src_w),
                        0x06B0_0070 => self.hot().sxth_w(cand, src_w),
                        0x06E0_0070 => self.hot().uxtb_w(cand, src_w),
                        _ => self.hot().uxth_w(cand, src_w),
                    }
                }
                if let Some(wp) = self.plan.reg_map[rd as usize] {
                    let wp = wp as u32;
                    self.hot().csel_w(wp, cand, wp, a64_cond);
                } else {
                    self.hot().csel_w(12, cand, old_rd, a64_cond);
                    self.hot().str_w(12, 21, OFF_STATE_R + (rd as u32) * 4);
                }
                return true;
            }
        }
        if (raw & 0x0C00_0000) != 0 {
            return false;
        }
        let rd = ((raw >> 12) & 0xF) as u8;
        if rd == 15 {
            return false;
        }

        // Predicated MOVW rd, #imm16
        if (raw & 0x0FF0_0000) == 0x0300_0000 {
            self.invalidate_rcache_reg(rd);
            let imm16 = ((raw >> 4) & 0xF000) | (raw & 0xFFF);
            let (a64_cond, inv_cond) = self.emit_cond_to_hw_cc(cond);
            if let Some(wp) = self.plan.reg_map[rd as usize] {
                let wp = wp as u32;
                if imm16 == 0 {
                    self.hot().csel_w(wp, WZR, wp, a64_cond);
                } else if imm16 == 1 {
                    self.hot().csinc_w(wp, wp, WZR, inv_cond);
                } else {
                    self.hot().movz_w(12, imm16, 0);
                    self.hot().csel_w(wp, 12, wp, a64_cond);
                }
            } else {
                let (old_rd, cand) = if self.recent_gpr[rd as usize] == 12 {
                    (12u32, 11u32)
                } else {
                    (self.reg_or_load(11, rd, pc), 12u32)
                };
                if imm16 == 0 {
                    self.hot().csel_w(12, WZR, old_rd, a64_cond);
                } else if imm16 == 1 {
                    self.hot().csinc_w(12, old_rd, WZR, inv_cond);
                } else {
                    self.hot().movz_w(cand, imm16, 0);
                    self.hot().csel_w(12, cand, old_rd, a64_cond);
                }
                self.hot().str_w(12, 21, OFF_STATE_R + (rd as u32) * 4);
            }
            return true;
        }
        // AR4: Predicated MOVT rd, #imm16 -> branch-free mov+movk+csel
        if (raw & 0x0FF0_0000) == 0x0340_0000 {
            self.invalidate_rcache_reg(rd);
            let imm16 = ((raw >> 4) & 0xF000) | (raw & 0xFFF);
            let (a64_cond, _) = self.emit_cond_to_hw_cc(cond);
            if let Some(wp) = self.plan.reg_map[rd as usize] {
                let wp = wp as u32;
                self.hot().mov_w(12, wp);
                self.hot().movk_w(12, imm16, 16);
                self.hot().csel_w(wp, 12, wp, a64_cond);
            } else {
                let (old_rd, cand) = if self.recent_gpr[rd as usize] == 12 {
                    (12u32, 11u32)
                } else {
                    (self.reg_or_load(11, rd, pc), 12u32)
                };
                self.hot().mov_w(cand, old_rd);
                self.hot().movk_w(cand, imm16, 16);
                self.hot().csel_w(12, cand, old_rd, a64_cond);
                self.hot().str_w(12, 21, OFF_STATE_R + (rd as u32) * 4);
            }
            return true;
        }
        // AR4: Predicated CLZ rd, rm -> branch-free clz+csel
        if (raw & 0x0FFF_0FF0) == 0x016F_0F10 {
            let rm = (raw & 0xF) as u8;
            if rm < 15 {
                self.invalidate_rcache_reg(rd);
                let (a64_cond, _) = self.emit_cond_to_hw_cc(cond);
                if let Some(wp) = self.plan.reg_map[rd as usize] {
                    let wp = wp as u32;
                    let rm_w = self.reg_or_load(9, rm, pc);
                    self.hot().clz_w(12, rm_w);
                    self.hot().csel_w(wp, 12, wp, a64_cond);
                } else {
                    let (old_rd, cand) = if self.recent_gpr[rd as usize] == 12 {
                        (12u32, 11u32)
                    } else {
                        (self.reg_or_load(11, rd, pc), 12u32)
                    };
                    let rm_w = if rm == rd { old_rd } else { self.reg_or_load(9, rm, pc) };
                    self.hot().clz_w(cand, rm_w);
                    self.hot().csel_w(12, cand, old_rd, a64_cond);
                    self.hot().str_w(12, 21, OFF_STATE_R + (rd as u32) * 4);
                }
                return true;
            }
        }

        if (raw & (1 << 20)) != 0 {
            return false;
        }
        let opcode = (raw >> 21) & 0xF;
        if !matches!(opcode, 0x0 | 0x1 | 0x2 | 0x3 | 0x4 | 0xC | 0xD | 0xE | 0xF) {
            return false;
        }
        let is_imm = (raw & (1 << 25)) != 0;
        let is_logical = matches!(opcode, 0x0 | 0x1 | 0xC | 0xD | 0xE | 0xF);
        let (shift_type, amount) = if !is_imm {
            if (raw & (1 << 4)) != 0 {
                return false;
            }
            let st = (raw >> 5) & 0x3;
            let amt = (raw >> 7) & 0x1F;
            let can_fuse = st == 0
                || ((st == 1 || st == 2) && amt != 0)
                || (st == 3 && amt != 0 && is_logical);
            if !can_fuse {
                return false;
            }
            (st, amt)
        } else {
            (0, 0)
        };

        self.invalidate_rcache_reg(rd);
        let rn = ((raw >> 16) & 0xF) as u8;
        let (a64_cond, inv_cond) = self.emit_cond_to_hw_cc(cond);

        if is_imm {
            let imm_val = (raw & 0xFF).rotate_right(((raw >> 8) & 0xF) * 2);
            if let Some(wp) = self.plan.reg_map[rd as usize] {
                let wp = wp as u32;
                if opcode == 0xD {
                    if imm_val == 0 {
                        self.hot().csel_w(wp, WZR, wp, a64_cond);
                        return true;
                    }
                    if imm_val == 1 {
                        self.hot().csinc_w(wp, wp, WZR, inv_cond);
                        return true;
                    }
                } else if opcode == 0xF && imm_val == 0 {
                    self.hot().csinv_w(wp, wp, WZR, inv_cond);
                    return true;
                } else if opcode == 0x4 && rn < 15 && imm_val == 1 {
                    let src_rn = self.reg_or_load(9, rn, pc);
                    self.hot().csinc_w(wp, wp, src_rn, inv_cond);
                    return true;
                } else if opcode == 0x3 && rn < 15 && imm_val == 0 {
                    let src_rn = self.reg_or_load(9, rn, pc);
                    self.hot().csneg_w(wp, wp, src_rn, inv_cond);
                    return true;
                }
            }
            if self.plan.reg_map[rd as usize].is_none() {
                if opcode == 0x4 && rn < 15 && imm_val == 1 {
                    let src_rn = self.reg_or_load(9, rn, pc);
                    let old_rd = if rn == rd { src_rn } else { self.reg_or_load(11, rd, pc) };
                    self.hot().csinc_w(12, old_rd, src_rn, inv_cond);
                    self.hot().str_w(12, 21, OFF_STATE_R + (rd as u32) * 4);
                    return true;
                }
                if opcode == 0x3 && rn < 15 && imm_val == 0 {
                    let src_rn = self.reg_or_load(9, rn, pc);
                    let old_rd = if rn == rd { src_rn } else { self.reg_or_load(11, rd, pc) };
                    self.hot().csneg_w(12, old_rd, src_rn, inv_cond);
                    self.hot().str_w(12, 21, OFF_STATE_R + (rd as u32) * 4);
                    return true;
                }
            }
            let (old_rd_unprom, cand_dst) = if self.plan.reg_map[rd as usize].is_none() {
                if self.recent_gpr[rd as usize] == 12 {
                    (12u32, 11u32)
                } else {
                    (self.reg_or_load(11, rd, pc), 12u32)
                }
            } else {
                (0u32, 12u32)
            };
            if self.plan.reg_map[rd as usize].is_none() {
                if opcode == 0xD && imm_val == 0 {
                    self.hot().csel_w(12, WZR, old_rd_unprom, a64_cond);
                    self.hot().str_w(12, 21, OFF_STATE_R + (rd as u32) * 4);
                    return true;
                }
                if opcode == 0xD && imm_val == 1 {
                    self.hot().csinc_w(12, old_rd_unprom, WZR, inv_cond);
                    self.hot().str_w(12, 21, OFF_STATE_R + (rd as u32) * 4);
                    return true;
                }
                if opcode == 0xF && imm_val == 0 {
                    self.hot().csinv_w(12, old_rd_unprom, WZR, inv_cond);
                    self.hot().str_w(12, 21, OFF_STATE_R + (rd as u32) * 4);
                    return true;
                }
            }
            if opcode == 0xD {
                self.hot().load_u32(cand_dst, imm_val);
            } else if opcode == 0xF {
                self.hot().load_u32(cand_dst, !imm_val);
            } else if rn == 15 {
                let base = pc.wrapping_add(8);
                let val = match opcode {
                    0x0 => base & imm_val,
                    0x1 => base ^ imm_val,
                    0x2 => base.wrapping_sub(imm_val),
                    0x3 => imm_val.wrapping_sub(base),
                    0x4 => base.wrapping_add(imm_val),
                    0xC => base | imm_val,
                    _ => base & !imm_val,
                };
                self.hot().load_u32(cand_dst, val);
            } else {
                let src_rn = self.reg_or_load(9, rn, pc);
                let neg_imm = 0u32.wrapping_sub(imm_val);
                if opcode == 0x2 && is_a64_addsub_imm(imm_val) {
                    self.hot().sub_w_imm(cand_dst, src_rn, imm_val);
                } else if opcode == 0x4 && is_a64_addsub_imm(imm_val) {
                    self.hot().add_w_imm(cand_dst, src_rn, imm_val);
                } else if opcode == 0x2 && is_a64_addsub_imm(neg_imm) {
                    self.hot().add_w_imm(cand_dst, src_rn, neg_imm);
                } else if opcode == 0x4 && is_a64_addsub_imm(neg_imm) {
                    self.hot().sub_w_imm(cand_dst, src_rn, neg_imm);
                } else if opcode == 0x3 && imm_val == 0 {
                    self.hot().sub_w(cand_dst, WZR, src_rn);
                } else if matches!(opcode, 0x0 | 0x1 | 0xC) && is_a64_bitmask_imm32(imm_val) {
                    match opcode {
                        0x0 => self.hot().and_w_imm(cand_dst, src_rn, imm_val),
                        0x1 => self.hot().eor_w_imm(cand_dst, src_rn, imm_val),
                        _ => self.hot().orr_w_imm(cand_dst, src_rn, imm_val),
                    }
                } else if opcode == 0xE && is_a64_bitmask_imm32(!imm_val) {
                    self.hot().and_w_imm(cand_dst, src_rn, !imm_val);
                } else {
                    self.hot().load_u32(10, imm_val);
                    match opcode {
                        0x0 => self.hot().and_w(cand_dst, src_rn, 10),
                        0x1 => self.hot().eor_w(cand_dst, src_rn, 10),
                        0x2 => self.hot().sub_w(cand_dst, src_rn, 10),
                        0x3 => self.hot().sub_w(cand_dst, 10, src_rn),
                        0x4 => self.hot().add_w(cand_dst, src_rn, 10),
                        0xC => self.hot().orr_w(cand_dst, src_rn, 10),
                        _ => self.hot().bic_w(cand_dst, src_rn, 10),
                    }
                }
            }
            if let Some(wp) = self.plan.reg_map[rd as usize] {
                let wp = wp as u32;
                self.hot().csel_w(wp, cand_dst, wp, a64_cond);
            } else {
                self.hot().csel_w(12, cand_dst, old_rd_unprom, a64_cond);
                self.hot().str_w(12, 21, OFF_STATE_R + (rd as u32) * 4);
            }
            return true;
        }

        let rm = (raw & 0xF) as u8;
        let unshifted = shift_type == 0 && amount == 0;
        if unshifted {
            if let Some(wp) = self.plan.reg_map[rd as usize] {
                let wp = wp as u32;
                if opcode == 0xD {
                    let wm = self.reg_or_load_store_src(10, rm, pc, true, false, true);
                    self.hot().csel_w(wp, wm, wp, a64_cond);
                    return true;
                }
                if opcode == 0xF {
                    let wm = self.reg_or_load_store_src(10, rm, pc, true, false, true);
                    self.hot().csinv_w(wp, wp, wm, inv_cond);
                    return true;
                }
            } else if opcode == 0xF {
                let src_rm = self.reg_or_load_store_src(10, rm, pc, true, false, true);
                let old_rd = if rm == rd {
                    src_rm
                } else {
                    self.reg_or_load_store_src(11, rd, pc, true, false, true)
                };
                self.hot().csinv_w(12, old_rd, src_rm, inv_cond);
                self.hot().str_w(12, 21, OFF_STATE_R + (rd as u32) * 4);
                return true;
            }
        }
        let (old_rd_unprom, cand_dst) = if self.plan.reg_map[rd as usize].is_none() {
            if self.recent_gpr[rd as usize] == 12 {
                (12u32, 11u32)
            } else if self.recent_gpr[rd as usize] == 31 {
                (WZR, 12u32)
            } else {
                (self.reg_or_load(11, rd, pc), 12u32)
            }
        } else {
            (0u32, 12u32)
        };
        let src_rm = if opcode == 0xD && unshifted {
            self.reg_or_load_store_src(10, rm, pc, true, false, true)
        } else {
            self.reg_or_load(10, rm, pc)
        };
        let sh = shift_from_u32(shift_type);
        let cand = if opcode == 0xD {
            if unshifted {
                src_rm
            } else {
                match shift_type {
                    0 => self.hot().lsl_w_imm(cand_dst, src_rm, amount),
                    1 => self.hot().lsr_w_imm(cand_dst, src_rm, amount),
                    2 => self.hot().asr_w_imm(cand_dst, src_rm, amount),
                    _ => self.hot().ror_w_imm(cand_dst, src_rm, amount),
                }
                cand_dst
            }
        } else if opcode == 0xF {
            self.hot().mvn_w_sh(cand_dst, src_rm, sh, amount);
            cand_dst
        } else {
            let src_rn = self.reg_or_load(9, rn, pc);
            match opcode {
                0x0 => self.hot().and_w_sh(cand_dst, src_rn, src_rm, sh, amount),
                0x1 => self.hot().eor_w_sh(cand_dst, src_rn, src_rm, sh, amount),
                0x2 => self.hot().sub_w_sh(cand_dst, src_rn, src_rm, sh, amount),
                0x3 => {
                    if unshifted {
                        self.hot().sub_w(cand_dst, src_rm, src_rn);
                    } else {
                        match shift_type {
                            0 => self.hot().lsl_w_imm(10, src_rm, amount),
                            1 => self.hot().lsr_w_imm(10, src_rm, amount),
                            2 => self.hot().asr_w_imm(10, src_rm, amount),
                            _ => self.hot().ror_w_imm(10, src_rm, amount),
                        }
                        self.hot().sub_w(cand_dst, 10, src_rn);
                    }
                }
                0x4 => self.hot().add_w_sh(cand_dst, src_rn, src_rm, sh, amount),
                0xC => self.hot().orr_w_sh(cand_dst, src_rn, src_rm, sh, amount),
                _ => self.hot().bic_w_sh(cand_dst, src_rn, src_rm, sh, amount),
            }
            cand_dst
        };

        if let Some(wp) = self.plan.reg_map[rd as usize] {
            let wp = wp as u32;
            self.hot().csel_w(wp, cand, wp, a64_cond);
        } else {
            self.hot().csel_w(12, cand, old_rd_unprom, a64_cond);
            self.hot().str_w(12, 21, OFF_STATE_R + (rd as u32) * 4);
        }
        true
    }

    /// AV2: Fuse complementary predicated DP pairs `op<cc> rd, ...; op<!cc> rd, ...` writing
    /// the same `rd < 15` (neither sets flags, neither reads `pc`/carry) into independent
    /// candidate evaluations + single `csel` (or 1-insn `cset` for `mov #1` / `mov #0`),
    /// eliminating old-`rd` loads, duplicate stores, and serial `csel` chains.
    pub fn try_emit_complementary_pred_dp_pair(
        &mut self,
        raw0: u32,
        pc0: u32,
        raw1: u32,
        pc1: u32,
    ) -> bool {
        #[derive(Clone, Copy)]
        enum Op2 {
            Imm(u32),
            Reg { rm: u8, sh_ty: u32, amt: u32 },
        }
        #[derive(Clone, Copy)]
        struct SimplePredDp {
            cond: u32,
            op: u32,
            rn: u8,
            rd: u8,
            op2: Op2,
        }
        fn decode(raw: u32) -> Option<SimplePredDp> {
            let cond = (raw >> 28) & 0xF;
            if cond >= 0xE || ((raw >> 26) & 3) != 0 || (raw & (1 << 20)) != 0 {
                return None;
            }
            let op = (raw >> 21) & 0xF;
            if !matches!(op, 0x0 | 0x1 | 0x2 | 0x3 | 0x4 | 0xC | 0xD | 0xE | 0xF) {
                return None;
            }
            let rd = ((raw >> 12) & 0xF) as u8;
            let rn = ((raw >> 16) & 0xF) as u8;
            if rd >= 15 || (!matches!(op, 0xD | 0xF) && rn >= 15) {
                return None;
            }
            let op2 = if (raw & (1 << 25)) != 0 {
                Op2::Imm((raw & 0xFF).rotate_right(((raw >> 8) & 0xF) * 2))
            } else {
                if (raw & (1 << 4)) != 0 {
                    return None;
                }
                let rm = (raw & 0xF) as u8;
                let sh_ty = (raw >> 5) & 3;
                let amt = (raw >> 7) & 0x1F;
                if rm >= 15 || (sh_ty != 0 && amt == 0) {
                    return None;
                }
                if sh_ty == 3 && !matches!(op, 0x0 | 0x1 | 0xC | 0xD | 0xE | 0xF) {
                    return None;
                }
                Op2::Reg { rm, sh_ty, amt }
            };
            Some(SimplePredDp { cond, op, rn, rd, op2 })
        }

        let Some(d0) = decode(raw0) else { return false };
        let Some(d1) = decode(raw1) else { return false };
        if d1.cond != invert_cond(d0.cond) || d0.rd != d1.rd {
            return false;
        }
        let rd = d0.rd;
        let (a64_cond0, _) = self.emit_cond_to_hw_cc(d0.cond);

        // Ultra-fast constant-pair paths (`mov<cc> rd, #A; mov<!cc> rd, #B`).
        let const_val = |d: SimplePredDp| -> Option<u32> {
            match (d.op, d.op2) {
                (0xD, Op2::Imm(v)) => Some(v),
                (0xF, Op2::Imm(v)) => Some(!v),
                _ => None,
            }
        };
        if let (Some(v0), Some(v1)) = (const_val(d0), const_val(d1)) {
            let dst_w = self.dst_reg(12, rd);
            if v0 == v1 {
                if v0 == 0 && self.plan.reg_map[rd as usize].is_none() {
                    self.emit_store_guest_reg(WZR, rd);
                    return true;
                }
                self.hot().load_u32(dst_w, v0);
            } else if v0 == 1 && v1 == 0 {
                self.hot().cset_w(dst_w, a64_cond0);
            } else if v0 == 0 && v1 == 1 {
                self.hot().cset_w(dst_w, invert_cond(a64_cond0));
            } else if v0 == 0xFFFF_FFFF && v1 == 0 {
                self.hot().csinv_w(dst_w, WZR, WZR, invert_cond(a64_cond0));
            } else if v0 == 0 && v1 == 0xFFFF_FFFF {
                self.hot().csinv_w(dst_w, WZR, WZR, a64_cond0);
            } else {
                let c0 = if v0 == 0 {
                    WZR
                } else {
                    self.hot().load_u32(12, v0);
                    12
                };
                let c1 = if v1 == 0 {
                    WZR
                } else {
                    self.hot().load_u32(13, v1);
                    13
                };
                self.hot().csel_w(dst_w, c0, c1, a64_cond0);
            }
            self.commit_dst(dst_w, rd);
            return true;
        }

        // Compute candidate value using ONLY scratch regs `w9, w10` + `out_w` (12 or 13),
        // never clobbering `w12` when `out_w == 13` and never modifying NZCV.
        let emit_cand = |this: &mut Self, d: SimplePredDp, pc: u32, out_w: u32| -> u32 {
            match d.op2 {
                Op2::Imm(imm) => {
                    if d.op == 0xD {
                        if imm == 0 { return WZR; }
                        this.hot().load_u32(out_w, imm);
                        return out_w;
                    }
                    if d.op == 0xF {
                        let v = !imm;
                        if v == 0 { return WZR; }
                        this.hot().load_u32(out_w, v);
                        return out_w;
                    }
                    let src_rn = this.reg_or_load_ro(9, d.rn, pc);
                    match d.op {
                        0x4 if is_a64_addsub_imm(imm) => {
                            if imm == 0 && this.plan.reg_map[d.rn as usize].is_some() {
                                return src_rn;
                            }
                            this.hot().add_w_imm(out_w, src_rn, imm);
                        }
                        0x2 if is_a64_addsub_imm(imm) => {
                            if imm == 0 && this.plan.reg_map[d.rn as usize].is_some() {
                                return src_rn;
                            }
                            this.hot().sub_w_imm(out_w, src_rn, imm);
                        }
                        0x3 if imm == 0 => {
                            this.hot().neg_w(out_w, src_rn);
                        }
                        0x0 if is_a64_bitmask_imm32(imm) => {
                            this.hot().and_w_imm(out_w, src_rn, imm);
                        }
                        0x1 if is_a64_bitmask_imm32(imm) => {
                            this.hot().eor_w_imm(out_w, src_rn, imm);
                        }
                        0xC if is_a64_bitmask_imm32(imm) => {
                            this.hot().orr_w_imm(out_w, src_rn, imm);
                        }
                        0xE if is_a64_bitmask_imm32(!imm) => {
                            this.hot().and_w_imm(out_w, src_rn, !imm);
                        }
                        _ => {
                            this.hot().load_u32(10, imm);
                            match d.op {
                                0x0 => this.hot().and_w(out_w, src_rn, 10),
                                0x1 => this.hot().eor_w(out_w, src_rn, 10),
                                0x2 => this.hot().sub_w(out_w, src_rn, 10),
                                0x3 => this.hot().sub_w(out_w, 10, src_rn),
                                0x4 => this.hot().add_w(out_w, src_rn, 10),
                                0xC => this.hot().orr_w(out_w, src_rn, 10),
                                _ => this.hot().bic_w(out_w, src_rn, 10),
                            }
                        }
                    }
                    out_w
                }
                Op2::Reg { rm, sh_ty, amt } => {
                    let unshifted = sh_ty == 0 && amt == 0;
                    if d.op == 0xD && unshifted {
                        if let Some(h) = this.plan.reg_map[rm as usize] {
                            return h as u32;
                        }
                        if rm < 15 && this.recent_gpr[rm as usize] == 31 {
                            return WZR;
                        }
                        let src_rm = this.reg_or_load_ro(out_w, rm, pc);
                        if src_rm != out_w {
                            this.hot().mov_w(out_w, src_rm);
                        }
                        return out_w;
                    }
                    let src_rm = this.reg_or_load_ro(10, rm, pc);
                    let sh = shift_from_u32(sh_ty);
                    if d.op == 0xD {
                        match sh_ty {
                            0 => this.hot().lsl_w_imm(out_w, src_rm, amt),
                            1 => this.hot().lsr_w_imm(out_w, src_rm, amt),
                            2 => this.hot().asr_w_imm(out_w, src_rm, amt),
                            _ => this.hot().ror_w_imm(out_w, src_rm, amt),
                        }
                        return out_w;
                    }
                    if d.op == 0xF {
                        this.hot().mvn_w_sh(out_w, src_rm, sh, amt);
                        return out_w;
                    }
                    let src_rn = this.reg_or_load_ro(9, d.rn, pc);
                    match d.op {
                        0x0 => this.hot().and_w_sh(out_w, src_rn, src_rm, sh, amt),
                        0x1 => this.hot().eor_w_sh(out_w, src_rn, src_rm, sh, amt),
                        0x2 => this.hot().sub_w_sh(out_w, src_rn, src_rm, sh, amt),
                        0x3 => {
                            if unshifted {
                                this.hot().sub_w(out_w, src_rm, src_rn);
                            } else {
                                match sh_ty {
                                    0 => this.hot().lsl_w_imm(10, src_rm, amt),
                                    1 => this.hot().lsr_w_imm(10, src_rm, amt),
                                    2 => this.hot().asr_w_imm(10, src_rm, amt),
                                    _ => this.hot().ror_w_imm(10, src_rm, amt),
                                }
                                this.hot().sub_w(out_w, 10, src_rn);
                            }
                        }
                        0x4 => this.hot().add_w_sh(out_w, src_rn, src_rm, sh, amt),
                        0xC => this.hot().orr_w_sh(out_w, src_rn, src_rm, sh, amt),
                        _ => this.hot().bic_w_sh(out_w, src_rn, src_rm, sh, amt),
                    }
                    out_w
                }
            }
        };

        let cand0 = emit_cand(self, d0, pc0, 12);
        let cand1 = emit_cand(self, d1, pc1, 13);
        let dst_w = self.dst_reg(12, rd);
        self.hot().csel_w(dst_w, cand0, cand1, a64_cond0);
        self.commit_dst(dst_w, rd);
        true
    }

    pub fn emit_data_processing(&mut self, raw: u32, pc: u32) {
        let opcode = (raw >> 21) & 0xF;
        let is_logical = matches!(opcode, 0x0 | 0x1 | 0x8 | 0x9 | 0xC | 0xD | 0xE | 0xF);
        let is_imm = (raw & (1 << 25)) != 0;
        let shifter_sets_carry = if is_imm {
            ((raw >> 8) & 0xF) != 0
        } else {
            (raw & (1 << 4)) != 0 || ((raw >> 5) & 0x7F) != 0
        };
        let req_flags = self.required_flags_by_pc.get(&pc).copied().unwrap_or(0xF);
        let setflags = (raw & (1 << 20)) != 0
            && (req_flags
                & if !is_logical {
                    crate::liveness::FLAG_NZCV
                } else if shifter_sets_carry {
                    crate::liveness::FLAG_NZC
                } else {
                    crate::liveness::FLAG_NZ
                })
                != 0;
        if matches!(opcode, 0x8 | 0x9 | 0xA | 0xB) && !setflags {
            return;
        }
        let rn = ((raw >> 16) & 0xF) as u8;
        let rd = ((raw >> 12) & 0xF) as u8;
        let need_carry = is_logical
            && setflags
            && shifter_sets_carry
            && (req_flags & crate::liveness::FLAG_C) != 0;
        let uncond_ow = self.in_cond_depth == 0;
        let nz_ow = uncond_ow && self.nz_only_hw_pcs.contains(&pc);

        if is_imm {
            let imm_val = (raw & 0xFF).rotate_right(((raw >> 8) & 0xF) * 2);
            // AN1: Compile-time constant fold for non-flag-setting PC-relative DP imm (e.g. ADR).
            if !setflags
                && rn == 15
                && rd < 15
                && matches!(opcode, 0x0 | 0x1 | 0x2 | 0x3 | 0x4 | 0xC | 0xE)
            {
                let base = pc.wrapping_add(8);
                let val = match opcode {
                    0x0 => base & imm_val,
                    0x1 => base ^ imm_val,
                    0x2 => base.wrapping_sub(imm_val),
                    0x3 => imm_val.wrapping_sub(base),
                    0x4 => base.wrapping_add(imm_val),
                    0xC => base | imm_val,
                    _ => base & !imm_val,
                };
                if val == 0 && self.plan.reg_map[rd as usize].is_none() {
                    self.emit_store_guest_reg(WZR, rd);
                } else {
                    let dst = self.dst_reg(10, rd);
                    self.hot().load_u32(dst, val);
                    self.commit_dst(dst, rd);
                }
                return;
            }
            // AN1: Shifted-12-bit imm (`LSL #12`) + negated-imm ADD<->SUB flip (when !setflags).
            let addsub_fast = if matches!(opcode, 0x2 | 0x4 | 0xA | 0xB) && is_a64_addsub_imm(imm_val) {
                Some((opcode, imm_val))
            } else if !setflags && matches!(opcode, 0x2 | 0x4) {
                let neg = 0u32.wrapping_sub(imm_val);
                if is_a64_addsub_imm(neg) {
                    Some((if opcode == 0x2 { 0x4 } else { 0x2 }, neg))
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((eff_op, eff_imm)) = addsub_fast {
                if !setflags && eff_imm == 0 && matches!(eff_op, 0x2 | 0x4) && rd < 15 {
                    if rd != rn {
                        let src_rn = self.reg_or_load_ro_w12(9, rn, pc);
                        self.emit_store_guest_reg(src_rn, rd);
                    }
                    return;
                }
                let src_rn = self.reg_or_load_ro_w12(9, rn, pc);
                match eff_op {
                    0x2 => {
                        let (shifted_rc, shifted_wc) = if uncond_ow && rd == rn && eff_imm <= 4095 {
                            let rc = match self.rcache {
                                Some((rc_rn, rc_off)) if rc_rn == rn => {
                                    let noff = rc_off + eff_imm as i32;
                                    if (-4095..=4095).contains(&noff) { Some((rn, noff)) } else { None }
                                }
                                _ => None,
                            };
                            let wc = match self.wcache {
                                Some((wc_rn, wc_off)) if wc_rn == rn => {
                                    let noff = wc_off + eff_imm as i32;
                                    if (-4095..=4095).contains(&noff) { Some((rn, noff)) } else { None }
                                }
                                _ => None,
                            };
                            (rc, wc)
                        } else {
                            (None, None)
                        };
                        let pre_wc_stamped = self.wcache_gen_stamped;
                        let dst = self.dst_reg(12, rd);
                        if setflags {
                            if uncond_ow {
                                self.hot_overwrite_nzcv().subs_w_imm(dst, src_rn, eff_imm);
                            } else {
                                self.hot().subs_w_imm(dst, src_rn, eff_imm);
                            }
                            self.emit_capture_hw_nzcv();
                        } else {
                            self.hot().sub_w_imm(dst, src_rn, eff_imm);
                        }
                        self.commit_dst(dst, rd);
                        if let Some(rc) = shifted_rc {
                            self.rcache = Some(rc);
                        }
                        if let Some(wc) = shifted_wc {
                            self.wcache = Some(wc);
                            self.wcache_gen_stamped = pre_wc_stamped;
                        }
                    }
                    0x4 => {
                        let (shifted_rc, shifted_wc) = if uncond_ow && rd == rn && eff_imm <= 4095 {
                            let rc = match self.rcache {
                                Some((rc_rn, rc_off)) if rc_rn == rn => {
                                    let noff = rc_off - eff_imm as i32;
                                    if (-4095..=4095).contains(&noff) { Some((rn, noff)) } else { None }
                                }
                                _ => None,
                            };
                            let wc = match self.wcache {
                                Some((wc_rn, wc_off)) if wc_rn == rn => {
                                    let noff = wc_off - eff_imm as i32;
                                    if (-4095..=4095).contains(&noff) { Some((rn, noff)) } else { None }
                                }
                                _ => None,
                            };
                            (rc, wc)
                        } else {
                            (None, None)
                        };
                        let pre_wc_stamped = self.wcache_gen_stamped;
                        let dst = self.dst_reg(12, rd);
                        if setflags {
                            if uncond_ow {
                                self.hot_overwrite_nzcv().adds_w_imm(dst, src_rn, eff_imm);
                            } else {
                                self.hot().adds_w_imm(dst, src_rn, eff_imm);
                            }
                            self.emit_capture_hw_nzcv();
                        } else {
                            self.hot().add_w_imm(dst, src_rn, eff_imm);
                        }
                        self.commit_dst(dst, rd);
                        if let Some(rc) = shifted_rc {
                            self.rcache = Some(rc);
                        }
                        if let Some(wc) = shifted_wc {
                            self.wcache = Some(wc);
                            self.wcache_gen_stamped = pre_wc_stamped;
                        }
                    }
                    0xA => {
                        if uncond_ow {
                            self.hot_overwrite_nzcv().subs_w_imm(WZR, src_rn, eff_imm);
                        } else {
                            self.hot().subs_w_imm(WZR, src_rn, eff_imm);
                        }
                        self.emit_capture_hw_nzcv();
                    }
                    _ => {
                        if uncond_ow {
                            self.hot_overwrite_nzcv().adds_w_imm(WZR, src_rn, eff_imm);
                        } else {
                            self.hot().adds_w_imm(WZR, src_rn, eff_imm);
                        }
                        self.emit_capture_hw_nzcv();
                    }
                }
                return;
            }
            // AN2: RSB/RSBS Rd, Rn, #0 -> single NEG/NEGS (bit-exact including NZCV).
            if opcode == 0x3 && imm_val == 0 {
                let src_rn = self.reg_or_load_ro_w12(9, rn, pc);
                let dst = self.dst_reg(12, rd);
                if setflags {
                    if uncond_ow {
                        self.hot_overwrite_nzcv().negs_w(dst, src_rn);
                    } else {
                        self.hot().negs_w(dst, src_rn);
                    }
                    self.emit_capture_hw_nzcv();
                } else {
                    self.hot().neg_w(dst, src_rn);
                }
                self.commit_dst(dst, rd);
                return;
            }
            if !need_carry {
                if opcode == 0x8 && is_a64_bitmask_imm32(imm_val) {
                    let src_rn = self.reg_or_load_ro_w12(9, rn, pc);
                    if nz_ow {
                        self.hot_overwrite_nzcv().tst_w_imm(src_rn, imm_val);
                    } else {
                        self.hot().tst_w_imm(src_rn, imm_val);
                    }
                    self.emit_set_logical_flags(None, CarryMode::Old, 11, req_flags, true, pc);
                    return;
                }
                if opcode == 0x9 && (imm_val == 0 || is_a64_bitmask_imm32(imm_val)) {
                    let src_rn = self.reg_or_load_ro_w12(9, rn, pc);
                    let res = if imm_val == 0 {
                        src_rn
                    } else {
                        self.hot().eor_w_imm(12, src_rn, imm_val);
                        12
                    };
                    self.emit_set_logical_flags(Some(res), CarryMode::Old, 11, req_flags, false, pc);
                    return;
                }
                if matches!(opcode, 0x0 | 0x1 | 0xC) && is_a64_bitmask_imm32(imm_val) {
                    let src_rn = self.reg_or_load_ro_w12(9, rn, pc);
                    let dst = self.dst_reg(12, rd);
                    if opcode == 0x0 && setflags {
                        if nz_ow {
                            self.hot_overwrite_nzcv().ands_w_imm(dst, src_rn, imm_val);
                        } else {
                            self.hot().ands_w_imm(dst, src_rn, imm_val);
                        }
                        self.commit_dst(dst, rd);
                        self.emit_set_logical_flags(Some(dst), CarryMode::Old, 11, req_flags, true, pc);
                    } else {
                        match opcode {
                            0x0 => self.hot().and_w_imm(dst, src_rn, imm_val),
                            0x1 => self.hot().eor_w_imm(dst, src_rn, imm_val),
                            _ => self.hot().orr_w_imm(dst, src_rn, imm_val),
                        }
                        self.commit_dst(dst, rd);
                        if setflags {
                            self.emit_set_logical_flags(Some(dst), CarryMode::Old, 11, req_flags, false, pc);
                        }
                    }
                    return;
                }
                if opcode == 0xE {
                    let inv_imm = !imm_val;
                    if is_a64_bitmask_imm32(inv_imm) {
                        let src_rn = self.reg_or_load_ro_w12(9, rn, pc);
                        let dst = self.dst_reg(12, rd);
                        if setflags {
                            if nz_ow {
                                self.hot_overwrite_nzcv().ands_w_imm(dst, src_rn, inv_imm);
                            } else {
                                self.hot().ands_w_imm(dst, src_rn, inv_imm);
                            }
                            self.commit_dst(dst, rd);
                            self.emit_set_logical_flags(Some(dst), CarryMode::Old, 11, req_flags, true, pc);
                        } else {
                            self.hot().and_w_imm(dst, src_rn, inv_imm);
                            self.commit_dst(dst, rd);
                        }
                        return;
                    }
                }
                // AN3: MOV/MOVS/MVN/MVNS #imm fast path (direct WZR store for unpromoted 0).
                if matches!(opcode, 0xD | 0xF) {
                    let val = if opcode == 0xD { imm_val } else { !imm_val };
                    if !setflags && val == 0 && rd < 15 && self.plan.reg_map[rd as usize].is_none() {
                        self.emit_store_guest_reg(WZR, rd);
                        return;
                    }
                    let dst = self.dst_reg(10, rd);
                    self.hot().load_u32(dst, val);
                    self.commit_dst(dst, rd);
                    if setflags {
                        self.emit_set_logical_flags(Some(dst), CarryMode::Old, 11, req_flags, false, pc);
                    }
                    return;
                }
            }
        }

        // Shifted-register operand fusion
        if !is_imm && (raw & (1 << 4)) == 0 && !need_carry {
            let rm = (raw & 0xF) as u8;
            let shift_type = (raw >> 5) & 0x3;
            let amount = (raw >> 7) & 0x1F;
            let can_fuse = shift_type == 0
                || ((shift_type == 1 || shift_type == 2) && amount != 0)
                || (shift_type == 3 && amount != 0 && is_logical);
            if can_fuse
                && (matches!(
                    opcode,
                    0x0 | 0x1 | 0x2 | 0x4 | 0x8 | 0x9 | 0xA | 0xB | 0xC | 0xD | 0xE | 0xF
                ) || (opcode == 0x3 && shift_type == 0 && amount == 0))
            {
                if opcode == 0xD
                    && shift_type == 0
                    && amount == 0
                    && rd < 15
                    && self.plan.reg_map[rd as usize].is_some()
                    && (rm >= 15 || self.plan.reg_map[rm as usize].is_none())
                {
                    self.invalidate_rcache_reg(rd);
                    let dst_h = self.plan.reg_map[rd as usize].unwrap() as u32;
                    self.reg_or_load(dst_h, rm, pc);
                    if setflags {
                        self.emit_set_logical_flags(Some(dst_h), CarryMode::Old, 11, req_flags, false, pc);
                    }
                    return;
                }
                let sh = shift_from_u32(shift_type);
                if opcode == 0xD {
                    if shift_type == 0 && amount == 0 {
                        let src_rm = if !setflags {
                            self.reg_or_load_store_src(10, rm, pc, true, true, true)
                        } else {
                            self.reg_or_load_ro_w12(10, rm, pc)
                        };
                        self.emit_store_guest_reg(src_rm, rd);
                        if setflags {
                            self.emit_set_logical_flags(Some(src_rm), CarryMode::Old, 11, req_flags, false, pc);
                        }
                    } else {
                        let src_rm = self.reg_or_load_ro_w12(10, rm, pc);
                        let dst = self.dst_reg(12, rd);
                        match shift_type {
                            0 => self.hot().lsl_w_imm(dst, src_rm, amount),
                            1 => self.hot().lsr_w_imm(dst, src_rm, amount),
                            2 => self.hot().asr_w_imm(dst, src_rm, amount),
                            _ => self.hot().ror_w_imm(dst, src_rm, amount),
                        }
                        self.commit_dst(dst, rd);
                        if setflags {
                            self.emit_set_logical_flags(Some(dst), CarryMode::Old, 11, req_flags, false, pc);
                        }
                    }
                    return;
                }
                if opcode == 0xF {
                    let src_rm = self.reg_or_load_ro_w12(10, rm, pc);
                    let dst = self.dst_reg(12, rd);
                    self.hot().mvn_w_sh(dst, src_rm, sh, amount);
                    self.commit_dst(dst, rd);
                    if setflags {
                        self.emit_set_logical_flags(Some(dst), CarryMode::Old, 11, req_flags, false, pc);
                    }
                    return;
                }
                let (src_rm, src_rn) = self.reg_or_load_ro2(10, rm, 9, rn, true, pc);
                match opcode {
                    0x8 => {
                        if nz_ow {
                            self.hot_overwrite_nzcv().tst_w_sh(src_rn, src_rm, sh, amount);
                        } else {
                            self.hot().tst_w_sh(src_rn, src_rm, sh, amount);
                        }
                        self.emit_set_logical_flags(None, CarryMode::Old, 11, req_flags, true, pc);
                    }
                    0x9 => {
                        self.hot().eor_w_sh(12, src_rn, src_rm, sh, amount);
                        self.emit_set_logical_flags(Some(12), CarryMode::Old, 11, req_flags, false, pc);
                    }
                    0xA => {
                        if uncond_ow {
                            self.hot_overwrite_nzcv().subs_w_sh(WZR, src_rn, src_rm, sh, amount);
                        } else {
                            self.hot().subs_w_sh(WZR, src_rn, src_rm, sh, amount);
                        }
                        self.emit_capture_hw_nzcv();
                    }
                    0xB => {
                        if uncond_ow {
                            self.hot_overwrite_nzcv().adds_w_sh(WZR, src_rn, src_rm, sh, amount);
                        } else {
                            self.hot().adds_w_sh(WZR, src_rn, src_rm, sh, amount);
                        }
                        self.emit_capture_hw_nzcv();
                    }
                    0x2 => {
                        let dst = self.dst_reg(12, rd);
                        if setflags {
                            if uncond_ow {
                                self.hot_overwrite_nzcv().subs_w_sh(dst, src_rn, src_rm, sh, amount);
                            } else {
                                self.hot().subs_w_sh(dst, src_rn, src_rm, sh, amount);
                            }
                            self.emit_capture_hw_nzcv();
                        } else {
                            self.hot().sub_w_sh(dst, src_rn, src_rm, sh, amount);
                        }
                        self.commit_dst(dst, rd);
                    }
                    0x3 => {
                        let dst = self.dst_reg(12, rd);
                        if setflags {
                            if uncond_ow {
                                self.hot_overwrite_nzcv().subs_w(dst, src_rm, src_rn);
                            } else {
                                self.hot().subs_w(dst, src_rm, src_rn);
                            }
                            self.emit_capture_hw_nzcv();
                        } else {
                            self.hot().sub_w(dst, src_rm, src_rn);
                        }
                        self.commit_dst(dst, rd);
                    }
                    0x4 => {
                        let dst = self.dst_reg(12, rd);
                        if setflags {
                            if uncond_ow {
                                self.hot_overwrite_nzcv().adds_w_sh(dst, src_rn, src_rm, sh, amount);
                            } else {
                                self.hot().adds_w_sh(dst, src_rn, src_rm, sh, amount);
                            }
                            self.emit_capture_hw_nzcv();
                        } else {
                            self.hot().add_w_sh(dst, src_rn, src_rm, sh, amount);
                        }
                        self.commit_dst(dst, rd);
                    }
                    0x0 | 0xE if setflags => {
                        let dst = self.dst_reg(12, rd);
                        if opcode == 0x0 {
                            if nz_ow {
                                self.hot_overwrite_nzcv().ands_w_sh(dst, src_rn, src_rm, sh, amount);
                            } else {
                                self.hot().ands_w_sh(dst, src_rn, src_rm, sh, amount);
                            }
                        } else if nz_ow {
                            self.hot_overwrite_nzcv().bics_w_sh(dst, src_rn, src_rm, sh, amount);
                        } else {
                            self.hot().bics_w_sh(dst, src_rn, src_rm, sh, amount);
                        }
                        self.commit_dst(dst, rd);
                        self.emit_set_logical_flags(Some(dst), CarryMode::Old, 11, req_flags, true, pc);
                    }
                    _ => {
                        let dst = self.dst_reg(12, rd);
                        match opcode {
                            0x0 => self.hot().and_w_sh(dst, src_rn, src_rm, sh, amount),
                            0x1 => self.hot().eor_w_sh(dst, src_rn, src_rm, sh, amount),
                            0xC => self.hot().orr_w_sh(dst, src_rn, src_rm, sh, amount),
                            _ => self.hot().bic_w_sh(dst, src_rn, src_rm, sh, amount),
                        }
                        self.commit_dst(dst, rd);
                        if setflags {
                            self.emit_set_logical_flags(Some(dst), CarryMode::Old, 11, req_flags, false, pc);
                        }
                    }
                }
                return;
            }
        }

        let op2_dst = if opcode == 0xD { self.dst_reg(10, rd) } else { 10 };
        let carry_mode = self.emit_operand2(raw, pc, op2_dst, if need_carry { Some(11) } else { None });
        let src_rn = if matches!(opcode, 0xD | 0xF) {
            9
        } else {
            self.reg_or_load_ro(9, rn, pc)
        };
        let nz_ow_old = nz_ow && carry_mode == CarryMode::Old;

        match opcode {
            0x0 => {
                let dst = self.dst_reg(12, rd);
                if setflags {
                    if nz_ow_old {
                        self.hot_overwrite_nzcv().ands_w(dst, src_rn, 10);
                    } else {
                        self.hot().ands_w(dst, src_rn, 10);
                    }
                    self.commit_dst(dst, rd);
                    self.emit_set_logical_flags(Some(dst), carry_mode, 11, req_flags, true, pc);
                } else {
                    self.hot().and_w(dst, src_rn, 10);
                    self.commit_dst(dst, rd);
                }
            }
            0x1 => {
                let dst = self.dst_reg(12, rd);
                self.hot().eor_w(dst, src_rn, 10);
                self.commit_dst(dst, rd);
                if setflags {
                    self.emit_set_logical_flags(Some(dst), carry_mode, 11, req_flags, false, pc);
                }
            }
            0x2 => {
                let dst = self.dst_reg(12, rd);
                if setflags {
                    if uncond_ow {
                        self.hot_overwrite_nzcv().subs_w(dst, src_rn, 10);
                    } else {
                        self.hot().subs_w(dst, src_rn, 10);
                    }
                    self.emit_capture_hw_nzcv();
                } else {
                    self.hot().sub_w(dst, src_rn, 10);
                }
                self.commit_dst(dst, rd);
            }
            0x3 => {
                let dst = self.dst_reg(12, rd);
                if setflags {
                    if uncond_ow {
                        self.hot_overwrite_nzcv().subs_w(dst, 10, src_rn);
                    } else {
                        self.hot().subs_w(dst, 10, src_rn);
                    }
                    self.emit_capture_hw_nzcv();
                } else {
                    self.hot().sub_w(dst, 10, src_rn);
                }
                self.commit_dst(dst, rd);
            }
            0x4 => {
                let dst = self.dst_reg(12, rd);
                if setflags {
                    if uncond_ow {
                        self.hot_overwrite_nzcv().adds_w(dst, src_rn, 10);
                    } else {
                        self.hot().adds_w(dst, src_rn, 10);
                    }
                    self.emit_capture_hw_nzcv();
                } else {
                    self.hot().add_w(dst, src_rn, 10);
                }
                self.commit_dst(dst, rd);
            }
            0x5 => {
                let dst = self.dst_reg(12, rd);
                self.emit_sync_hw_nzcv();
                if setflags {
                    if uncond_ow {
                        self.hot_overwrite_nzcv().adcs_w(dst, src_rn, 10);
                    } else {
                        self.hot().adcs_w(dst, src_rn, 10);
                    }
                    self.emit_capture_hw_nzcv();
                } else {
                    self.hot().adc_w(dst, src_rn, 10);
                }
                self.commit_dst(dst, rd);
            }
            0x6 => {
                let dst = self.dst_reg(12, rd);
                self.emit_sync_hw_nzcv();
                if setflags {
                    if uncond_ow {
                        self.hot_overwrite_nzcv().sbcs_w(dst, src_rn, 10);
                    } else {
                        self.hot().sbcs_w(dst, src_rn, 10);
                    }
                    self.emit_capture_hw_nzcv();
                } else {
                    self.hot().sbc_w(dst, src_rn, 10);
                }
                self.commit_dst(dst, rd);
            }
            0x7 => {
                let dst = self.dst_reg(12, rd);
                self.emit_sync_hw_nzcv();
                if setflags {
                    if uncond_ow {
                        self.hot_overwrite_nzcv().sbcs_w(dst, 10, src_rn);
                    } else {
                        self.hot().sbcs_w(dst, 10, src_rn);
                    }
                    self.emit_capture_hw_nzcv();
                } else {
                    self.hot().sbc_w(dst, 10, src_rn);
                }
                self.commit_dst(dst, rd);
            }
            0x8 => {
                if nz_ow_old {
                    self.hot_overwrite_nzcv().tst_w(src_rn, 10);
                } else {
                    self.hot().tst_w(src_rn, 10);
                }
                self.emit_set_logical_flags(None, carry_mode, 11, req_flags, true, pc);
            }
            0x9 => {
                self.hot().eor_w(12, src_rn, 10);
                self.emit_set_logical_flags(Some(12), carry_mode, 11, req_flags, false, pc);
            }
            0xA => {
                if uncond_ow {
                    self.hot_overwrite_nzcv().subs_w(WZR, src_rn, 10);
                } else {
                    self.hot().subs_w(WZR, src_rn, 10);
                }
                self.emit_capture_hw_nzcv();
            }
            0xB => {
                if uncond_ow {
                    self.hot_overwrite_nzcv().adds_w(WZR, src_rn, 10);
                } else {
                    self.hot().adds_w(WZR, src_rn, 10);
                }
                self.emit_capture_hw_nzcv();
            }
            0xC => {
                let dst = self.dst_reg(12, rd);
                self.hot().orr_w(dst, src_rn, 10);
                self.commit_dst(dst, rd);
                if setflags {
                    self.emit_set_logical_flags(Some(dst), carry_mode, 11, req_flags, false, pc);
                }
            }
            0xD => {
                self.commit_dst(op2_dst, rd);
                if setflags {
                    self.emit_set_logical_flags(Some(op2_dst), carry_mode, 11, req_flags, false, pc);
                }
            }
            0xE => {
                let dst = self.dst_reg(12, rd);
                if setflags {
                    if nz_ow_old {
                        self.hot_overwrite_nzcv().bics_w(dst, src_rn, 10);
                    } else {
                        self.hot().bics_w(dst, src_rn, 10);
                    }
                    self.commit_dst(dst, rd);
                    self.emit_set_logical_flags(Some(dst), carry_mode, 11, req_flags, true, pc);
                } else {
                    self.hot().bic_w(dst, src_rn, 10);
                    self.commit_dst(dst, rd);
                }
            }
            _ => {
                let dst = self.dst_reg(12, rd);
                self.hot().mvn_w(dst, 10);
                self.commit_dst(dst, rd);
                if setflags {
                    self.emit_set_logical_flags(Some(dst), carry_mode, 11, req_flags, false, pc);
                }
            }
        }
    }

    pub fn emit_non_control(&mut self, raw: u32, pc: u32) {
        if raw >= 0xF000_0000 {
            if raw == 0xF57F_F01F {
                let greg = self.guest_base_reg();
                self.hot().str_w(WZR, greg, OFF_GUEST_EXCL_ADDR);
                self.hot().str_x(XZR, greg, OFF_GUEST_EXCL_TOKEN);
                self.hot().strb(WZR, greg, OFF_GUEST_EXCL_SIZE);
                self.hot().strb(WZR, greg, OFF_GUEST_EXCL_VALID);
                return;
            }
            if is_prefetch(raw)
                || matches!(raw & 0xFFFF_FFF0, 0xF57F_F040 | 0xF57F_F050 | 0xF57F_F060)
            {
                return;
            }
        }
        if (raw & 0x0FFF_FFFF) == 0x0320_F000 {
            return;
        }

        let cond = (raw >> 28) & 0xF;
        if cond == 0xF && has_unpredictable_operands(raw) {
            // Not a "never" condition: the unconditional space, which the runtime runs.
            self.emit_exec_helper("sm3dl_asm_exec_misc", raw, pc, true, true, false);
            return;
        }
        if cond < 0xE && self.try_emit_predicated_dp_csel(raw, pc, cond) {
            return;
        }
        let skip = if cond == 0xE {
            None
        } else {
            self.begin_cond(
                raw,
                cond_body_preserves_nzcv(raw)
                    || self.is_folded_literal_load(raw, pc)
                    || self.cond_mem_preserves_nzcv(raw, pc),
            )
        };

        if has_unpredictable_operands(raw) {
            self.emit_exec_helper("sm3dl_asm_exec_misc", raw, pc, true, true, false);
            self.end_cond(skip);
            return;
        }

        let op26 = (raw >> 26) & 3;
        if op26 == 0 {
            if (raw & 0x0200_0000) != 0 {
                if matches!(raw & 0x0FF0_0000, 0x0300_0000 | 0x0340_0000) {
                    let rd = ((raw >> 12) & 0xF) as u8;
                    let imm16 = ((raw >> 4) & 0xF000) | (raw & 0xFFF);
                    let dst_w = self.dst_reg(9, rd);
                    if (raw & (1 << 22)) != 0 {
                        if dst_w == 9 {
                            self.reg_or_load(9, rd, pc);
                        }
                        self.hot().movk_w(dst_w, imm16, 16);
                        self.commit_dst(dst_w, rd);
                    } else if imm16 == 0 && rd < 15 && self.plan.reg_map[rd as usize].is_none() {
                        self.emit_store_guest_reg(WZR, rd);
                    } else {
                        self.hot().movz_w(dst_w, imm16, 0);
                        self.commit_dst(dst_w, rd);
                    }
                } else {
                    self.emit_data_processing(raw, pc);
                }
                self.end_cond(skip);
                return;
            }

            if (raw & 0x90) != 0x90 && (raw & 0x0190_0000) != 0x0100_0000 {
                self.emit_data_processing(raw, pc);
                self.end_cond(skip);
                return;
            }

            let op8 = (raw >> 20) & 0xFF;
            if cond != 0xF && (0x18..=0x1F).contains(&op8) && (raw & 0x0000_0FF0) == 0x0000_0F90 {
                let ex_load = (op8 & 1) != 0;
                let ex_size = if op8 <= 0x19 {
                    4
                } else if op8 <= 0x1B {
                    8
                } else if op8 <= 0x1D {
                    1
                } else {
                    2
                };
                if ex_size == 8 {
                    self.emit_exec_helper("sm3dl_asm_exec_misc", raw, pc, false, false, false);
                } else if ex_load {
                    let rn = ((raw >> 16) & 0xF) as u8;
                    let rt = ((raw >> 12) & 0xF) as u8;
                    self.clear_mem_caches();
                    self.emit_load_guest_reg(14, rn, pc);
                    self.emit_fast_read(ex_size, pc, 14, 0, None, None, false);
                    self.emit_store_guest_reg(0, rt);
                    // Per-page FastPage::WriteGeneration token matching
                    // NativeA32Memory::LoadExclusive so intervening stack spills
                    // (e.g. LDREX [r4]; STR [sp]; BLX; LDR [sp]; STREX [r4]) on
                    // an unrelated page do not break the exclusive reservation.
                    let base_x: u32 = if self.plan.needs_mem_writes {
                        22
                    } else if self.is_abi_v4() {
                        self.hot().ldr_x(12, 21, OFF_V4_RUNSTATE_WRITE_TABLE);
                        12
                    } else {
                        self.hot().ldr_x(12, 20, OFF_CTX_MEMORY);
                        self.hot().add_x_imm(12, 12, OFF_MEM_FAST_GROUPS as u32);
                        12
                    };
                    let fb_lbl = self.new_label();
                    let sub_lbl = self.new_label();
                    let greg = self.guest_base_reg();
                    self.hot().ldur_b(10, base_x, OFF_MEM_REL_VERSIONS_VALID);
                    self.hot().cbz_lbl(0, 10, fb_lbl);
                    self.hot().lsr_w_imm(10, 14, 20);
                    self.hot().ldr_x_reg_lsl3(11, base_x, 10);
                    self.hot().cbz_lbl(1, 11, fb_lbl);
                    self.hot().ubfx_x(10, 14, 12, 8);
                    self.hot().add_x_lsl(11, 11, 10, 5);
                    self.hot().ldr_x(9, 11, 16);
                    self.hot().cbz_lbl(1, 9, fb_lbl);
                    self.hot().ldur_x(10, base_x, OFF_MEM_REL_RANGE_GEN + 8);
                    self.hot().b_lbl(sub_lbl);
                    self.hot().bind(fb_lbl);
                    self.hot().ldp_x(9, 10, base_x, OFF_MEM_REL_RANGE_GEN);
                    self.hot().bind(sub_lbl);
                    self.hot().sub_x(9, 9, 10);
                    self.hot().str_w(14, greg, OFF_GUEST_EXCL_ADDR);
                    self.hot().str_x(9, greg, OFF_GUEST_EXCL_TOKEN);
                    self.hot().movz_w(9, 0x0100 | ex_size, 0);
                    self.hot().strh(9, greg, OFF_GUEST_EXCL_SIZE);
                } else {
                    let rn = ((raw >> 16) & 0xF) as u8;
                    let rd = ((raw >> 12) & 0xF) as u8;
                    let rt = (raw & 0xF) as u8;
                    self.clear_mem_caches();
                    let pre_x3 = self.x3_gen_valid;
                    if !self.hoist_x3_gen {
                        self.x3_gen_valid = false;
                    }
                    self.emit_load_guest_reg(13, rn, pc);
                    self.emit_load_guest_reg(2, rt, pc);
                    // Read per-page FastPage::WriteGeneration - bias into x0
                    // (matching NativeA32Memory::ExclusiveTokenForAddress)
                    // before loading the reservation metadata in w9/w10/x11.
                    debug_assert!(self.plan.needs_mem_writes);
                    let fb_lbl = self.new_label();
                    let sub_lbl = self.new_label();
                    let greg = self.guest_base_reg();
                    self.hot().ldur_b(10, 22, OFF_MEM_REL_VERSIONS_VALID);
                    self.hot().cbz_lbl(0, 10, fb_lbl);
                    self.hot().lsr_w_imm(10, 13, 20);
                    self.hot().ldr_x_reg_lsl3(11, 22, 10);
                    self.hot().cbz_lbl(1, 11, fb_lbl);
                    self.hot().ubfx_x(10, 13, 12, 8);
                    self.hot().add_x_lsl(11, 11, 10, 5);
                    self.hot().ldr_x(0, 11, 16);
                    self.hot().cbz_lbl(1, 0, fb_lbl);
                    self.hot().ldur_x(10, 22, OFF_MEM_REL_RANGE_GEN + 8);
                    self.hot().b_lbl(sub_lbl);
                    self.hot().bind(fb_lbl);
                    self.hot().ldp_x(0, 10, 22, OFF_MEM_REL_RANGE_GEN);
                    self.hot().bind(sub_lbl);
                    self.hot().sub_x(0, 0, 10);
                    self.hot().ldrh(9, greg, OFF_GUEST_EXCL_SIZE);
                    self.hot().ldr_w(10, greg, OFF_GUEST_EXCL_ADDR);
                    self.hot().ldr_x(11, greg, OFF_GUEST_EXCL_TOKEN);
                    self.hot().cmp_w_imm(9, 0x0100 | ex_size);
                    self.hot().ccmp_w_reg(10, 13, 0, CC_EQ);
                    self.hot().ccmp_x_reg(11, 0, 0, CC_EQ);
                    let fail_lbl = self.new_label();
                    let done_lbl = self.new_label();
                    self.hot().b_cond_lbl(CC_NE, fail_lbl);
                    self.emit_fast_write(ex_size, pc, 13, 2, None, None);
                    self.hot().mov_w(9, WZR);
                    self.hot().b_lbl(done_lbl);
                    self.hot().bind(fail_lbl);
                    self.hot().movz_w(9, 1, 0);
                    self.hot().bind(done_lbl);
                    self.x3_gen_valid = if self.hoist_x3_gen { pre_x3 } else { false };
                    self.hot().str_w(WZR, greg, OFF_GUEST_EXCL_ADDR);
                    self.hot().str_x(XZR, greg, OFF_GUEST_EXCL_TOKEN);
                    self.hot().strh(WZR, greg, OFF_GUEST_EXCL_SIZE);
                    self.emit_store_guest_reg(9, rd);
                }
            } else if (raw & 0x0FBF_0FFF) == 0x010F_0000 {
                self.emit_exec_helper("sm3dl_asm_exec_misc", raw, pc, true, false, false);
            } else if (raw & 0x0FB0_FFF0) == 0x0120_F000 {
                self.emit_exec_helper("sm3dl_asm_exec_misc", raw, pc, true, true, false);
            } else if matches!(raw & 0x0FF0_00F0, 0x0100_0050 | 0x0120_0050 | 0x0140_0050 | 0x0160_0050) {
                let form = raw & 0x0FF0_00F0;
                let rn = ((raw >> 16) & 0xF) as u8;
                let rd = ((raw >> 12) & 0xF) as u8;
                let rm = (raw & 0xF) as u8;
                let double_right = matches!(form, 0x0140_0050 | 0x0160_0050);
                let subtract = matches!(form, 0x0120_0050 | 0x0160_0050);
                let (rm_w, rn_w) = self.reg_or_load_ro2(9, rm, 10, rn, false, pc);
                let dst_w = self.dst_reg(11, rd);
                if double_right {
                    let sat1 = self.new_label();
                    let ok1 = self.new_label();
                    self.hot().adds_w(12, rn_w, rn_w);
                    self.emit_cold_b(CC_VS, sat1);
                    self.hot().bind(ok1);
                    inv_gpr(&mut self.recent_gpr, 12);
                    inv_gpr(&mut self.recent_gpr, 13);
                    self.scratch.cold.bind(sat1);
                    self.scratch.cold.asr_w_imm(12, 12, 31);
                    self.scratch.cold.eor_w_imm(12, 12, 0x8000_0000);
                    // BC2: Use w13 (not w14!) for sat1 Q-flag update so rm_w == w14 survives to adds/subs!
                    let cpsr_off = self.preserved_cpsr_off();
                    self.scratch.cold.ldr_w(13, 21, cpsr_off);
                    self.scratch.cold.orr_w_imm(13, 13, 0x0800_0000);
                    self.scratch.cold.str_w(13, 21, cpsr_off);
                    self.scratch.cold.b_lbl(ok1);
                    if subtract {
                        self.hot().subs_w(dst_w, rm_w, 12);
                    } else {
                        self.hot().adds_w(dst_w, rm_w, 12);
                    }
                } else if subtract {
                    self.hot().subs_w(dst_w, rm_w, rn_w);
                } else {
                    self.hot().adds_w(dst_w, rm_w, rn_w);
                }
                let sat2 = self.new_label();
                let ok2 = self.new_label();
                self.emit_cold_b(CC_VS, sat2);
                self.hot().bind(ok2);
                inv_gpr(&mut self.recent_gpr, 14);
                inv_gpr(&mut self.recent_gpr, dst_w);
                self.commit_dst(dst_w, rd);
                self.scratch.cold.bind(sat2);
                self.scratch.cold.asr_w_imm(dst_w, dst_w, 31);
                self.scratch.cold.eor_w_imm(dst_w, dst_w, 0x8000_0000);
                let cpsr_off = self.preserved_cpsr_off();
                self.scratch.cold.ldr_w(14, 21, cpsr_off);
                self.scratch.cold.orr_w_imm(14, 14, 0x0800_0000);
                self.scratch.cold.str_w(14, 21, cpsr_off);
                self.scratch.cold.b_lbl(ok2);
            } else if (raw & 0x0FFF_0FF0) == 0x016F_0F10 {
                let rd = ((raw >> 12) & 0xF) as u8;
                let rm = (raw & 0xF) as u8;
                let rm_w = self.reg_or_load_ro_w12(9, rm, pc);
                let dst_w = self.dst_reg(9, rd);
                self.hot().clz_w(dst_w, rm_w);
                self.commit_dst(dst_w, rd);
            } else if (raw & 0x0FF0_00F0) == 0x0060_0090 {
                let rd = ((raw >> 16) & 0xF) as u8;
                let ra = ((raw >> 12) & 0xF) as u8;
                let rs = ((raw >> 8) & 0xF) as u8;
                let rm = (raw & 0xF) as u8;
                let (rm_w, rs_w, ra_w) = self.reg_or_load_ro3(9, rm, 10, rs, 11, ra, true, pc);
                let dst_w = self.dst_reg(12, rd);
                self.hot().msub_w(dst_w, rm_w, rs_w, ra_w);
                self.commit_dst(dst_w, rd);
            } else if (raw & 0x0FF0_00F0) == 0x0040_0090 {
                let rd_hi = ((raw >> 16) & 0xF) as u8;
                let rd_lo = ((raw >> 12) & 0xF) as u8;
                let rs = ((raw >> 8) & 0xF) as u8;
                let rm = (raw & 0xF) as u8;
                let (rm_w, rs_w) = self.reg_or_load_ro2(9, rm, 10, rs, false, pc);
                self.emit_load_guest_reg(11, rd_lo, pc);
                self.emit_load_guest_reg(12, rd_hi, pc);
                self.hot().umaddl_x(9, rm_w, rs_w, 11);
                self.hot().add_x(9, 9, 12);
                self.emit_store_guest_reg(9, rd_lo);
                self.hot().lsr_x_imm(10, 9, 32);
                self.emit_store_guest_reg(10, rd_hi);
            } else if matches!(raw & 0x0FE0_00F0, 0x0080_0090 | 0x00A0_0090 | 0x00C0_0090 | 0x00E0_0090) {
                let rd_hi = ((raw >> 16) & 0xF) as u8;
                let rd_lo = ((raw >> 12) & 0xF) as u8;
                let rs = ((raw >> 8) & 0xF) as u8;
                let rm = (raw & 0xF) as u8;
                let signed_mul = (raw & (1 << 22)) != 0;
                let acc = (raw & (1 << 21)) != 0;
                let setflags = (raw & (1 << 20)) != 0 && self.flags_needed(pc);
                let (rm_w, rs_w) = self.reg_or_load_ro2(9, rm, 10, rs, false, pc);
                if acc {
                    self.emit_load_guest_reg(11, rd_lo, pc);
                    self.emit_load_guest_reg(12, rd_hi, pc);
                    self.hot().orr_x_lsl(11, 11, 12, 32);
                    if signed_mul {
                        self.hot().smaddl_x(12, rm_w, rs_w, 11);
                    } else {
                        self.hot().umaddl_x(12, rm_w, rs_w, 11);
                    }
                } else if signed_mul {
                    self.hot().smull_x(12, rm_w, rs_w);
                } else {
                    self.hot().umull_x(12, rm_w, rs_w);
                }
                self.emit_store_guest_reg(12, rd_lo);
                self.hot().lsr_x_imm(13, 12, 32);
                self.emit_store_guest_reg(13, rd_hi);
                if setflags {
                    self.emit_set_nz64(12);
                }
            } else if (raw & 0x0FC0_00F0) == 0x0000_0090 {
                let acc = (raw & (1 << 21)) != 0;
                let setflags = (raw & (1 << 20)) != 0 && self.flags_needed(pc);
                let rd = ((raw >> 16) & 0xF) as u8;
                let ra = ((raw >> 12) & 0xF) as u8;
                let rs = ((raw >> 8) & 0xF) as u8;
                let rm = (raw & 0xF) as u8;
                let dst_w = self.dst_reg(12, rd);
                if acc {
                    let (rm_w, rs_w, ra_w) = self.reg_or_load_ro3(9, rm, 10, rs, 11, ra, true, pc);
                    self.hot().madd_w(dst_w, rm_w, rs_w, ra_w);
                } else {
                    let (rm_w, rs_w) = self.reg_or_load_ro2(9, rm, 10, rs, true, pc);
                    self.hot().mul_w(dst_w, rm_w, rs_w);
                }
                self.commit_dst(dst_w, rd);
                if setflags {
                    self.emit_set_nz32(dst_w, pc);
                }
            } else if (raw & 0x0FF0_0090) == 0x0160_0080 {
                let rd = ((raw >> 16) & 0xF) as u8;
                let rs = ((raw >> 8) & 0xF) as u8;
                let rm = (raw & 0xF) as u8;
                let (rm_w, rs_w) = self.reg_or_load_ro2(9, rm, 10, rs, true, pc);
                if (raw & (1 << 5)) != 0 {
                    self.hot().asr_w_imm(9, rm_w, 16);
                } else {
                    self.hot().sxth_w(9, rm_w);
                }
                if (raw & (1 << 6)) != 0 {
                    self.hot().asr_w_imm(10, rs_w, 16);
                } else {
                    self.hot().sxth_w(10, rs_w);
                }
                let dst_w = self.dst_reg(12, rd);
                self.hot().mul_w(dst_w, 9, 10);
                self.commit_dst(dst_w, rd);
            } else if (raw & 0x0FF0_0090) == 0x0100_0080 {
                let rd = ((raw >> 16) & 0xF) as u8;
                let ra = ((raw >> 12) & 0xF) as u8;
                let rs = ((raw >> 8) & 0xF) as u8;
                let rm = (raw & 0xF) as u8;
                let (rm_w, rs_w, ra_w) = self.reg_or_load_ro3(9, rm, 10, rs, 11, ra, true, pc);
                if (raw & (1 << 5)) != 0 {
                    self.hot().asr_w_imm(9, rm_w, 16);
                } else {
                    self.hot().sxth_w(9, rm_w);
                }
                if (raw & (1 << 6)) != 0 {
                    self.hot().asr_w_imm(10, rs_w, 16);
                } else {
                    self.hot().sxth_w(10, rs_w);
                }
                // BA3: 16x16 signed product fits in [-0x3FFF_8000, +0x4000_0000] (exact i32),
                // so `adds_w` sets hardware V iff the 64-bit sum overflows signed 32-bit!
                self.hot().mul_w(9, 9, 10);
                let dst_w = self.dst_reg(12, rd);
                self.hot().adds_w(dst_w, 9, ra_w);
                self.commit_dst(dst_w, rd);
                self.emit_set_q_flag_cold(CC_VC);
            } else if (raw & 0x0FF0_0090) == 0x0120_0080 {
                // BA3: SMLAWy (bit 5 == 0) / SMULWy (bit 5 == 1)
                let rd = ((raw >> 16) & 0xF) as u8;
                let ra = ((raw >> 12) & 0xF) as u8;
                let rs = ((raw >> 8) & 0xF) as u8;
                let rm = (raw & 0xF) as u8;
                let is_smulw = (raw & (1 << 5)) != 0;
                let (rm_w, rs_w, ra_w) = if is_smulw {
                    let (a, b) = self.reg_or_load_ro2(9, rm, 10, rs, true, pc);
                    (a, b, 0)
                } else {
                    self.reg_or_load_ro3(9, rm, 10, rs, 11, ra, true, pc)
                };
                if (raw & (1 << 6)) != 0 {
                    self.hot().asr_w_imm(10, rs_w, 16);
                } else {
                    self.hot().sxth_w(10, rs_w);
                }
                self.hot().smull_x(9, rm_w, 10);
                let dst_w = self.dst_reg(12, rd);
                if is_smulw {
                    self.hot().ubfx_x(dst_w, 9, 16, 32);
                    self.commit_dst(dst_w, rd);
                } else {
                    // `(i64(rm) * i64(rs_y)) >> 16` is in [-0x3FFF_8000, +0x4000_0000] (exact i32),
                    // so 32-bit `adds_w` sets V iff the sum overflows signed 32-bit!
                    self.hot().asr_x_imm(9, 9, 16);
                    self.hot().adds_w(dst_w, 9, ra_w);
                    self.commit_dst(dst_w, rd);
                    self.emit_set_q_flag_cold(CC_VC);
                }
            } else if (raw & 0x0FF0_0090) == 0x0140_0080 {
                let rd_hi = ((raw >> 16) & 0xF) as u8;
                let rd_lo = ((raw >> 12) & 0xF) as u8;
                let rs = ((raw >> 8) & 0xF) as u8;
                let rm = (raw & 0xF) as u8;
                let (rm_w, rs_w) = self.reg_or_load_ro2(9, rm, 10, rs, false, pc);
                if (raw & (1 << 5)) != 0 {
                    self.hot().asr_w_imm(9, rm_w, 16);
                } else {
                    self.hot().sxth_w(9, rm_w);
                }
                if (raw & (1 << 6)) != 0 {
                    self.hot().asr_w_imm(10, rs_w, 16);
                } else {
                    self.hot().sxth_w(10, rs_w);
                }
                self.emit_load_guest_reg(11, rd_lo, pc);
                self.emit_load_guest_reg(12, rd_hi, pc);
                self.hot().orr_x_lsl(11, 11, 12, 32);
                self.hot().smaddl_x(11, 9, 10, 11);
                self.emit_store_guest_reg(11, rd_lo);
                self.hot().lsr_x_imm(12, 11, 32);
                self.emit_store_guest_reg(12, rd_hi);
            } else if (raw & 0x0E00_0090) == 0x0000_0090 {
                self.emit_extra_memory(raw, pc);
            } else {
                self.emit_data_processing(raw, pc);
            }
            self.end_cond(skip);
            return;
        }

        if op26 == 1 {
            if (raw & 0x0200_0010) == 0x0200_0010 {
                if matches!(raw & 0x0FF0_00D0, 0x0700_0010 | 0x0700_0050) {
                    let rd = ((raw >> 16) & 0xF) as u8;
                    let ra = ((raw >> 12) & 0xF) as u8;
                    let rm = ((raw >> 8) & 0xF) as u8;
                    let rn = (raw & 0xF) as u8;
                    let exchange = (raw & (1 << 5)) != 0;
                    let sub = (raw & (1 << 6)) != 0;
                    let (left_w, mut right_w) = self.reg_or_load_ro2(9, rn, 10, rm, false, pc);
                    if exchange {
                        self.hot().ror_w_imm(10, right_w, 16);
                        right_w = 10;
                    }
                    self.hot().sxth_w(11, left_w);
                    self.hot().sxth_w(12, right_w);
                    self.hot().smull_x(11, 11, 12);
                    self.hot().asr_w_imm(12, left_w, 16);
                    self.hot().asr_w_imm(13, right_w, 16);
                    if sub {
                        self.hot().smsubl_x(11, 12, 13, 11);
                    } else {
                        self.hot().smaddl_x(11, 12, 13, 11);
                    }
                    if ra != 15 {
                        let ra_w = self.reg_or_load_ro(12, ra, pc);
                        self.hot().add_x_sxtw(11, 11, ra_w, 0);
                    }
                    self.emit_store_guest_reg(11, rd);
                    self.hot().cmp_x_sxtw(11, 11);
                    self.emit_set_q_flag_cold(CC_EQ);
                    self.end_cond(skip);
                    return;
                }
                if matches!(raw & 0x0FF0_00D0, 0x0740_0010 | 0x0740_0050) {
                    let rd_hi = ((raw >> 16) & 0xF) as u8;
                    let rd_lo = ((raw >> 12) & 0xF) as u8;
                    let rs = ((raw >> 8) & 0xF) as u8;
                    let rm = (raw & 0xF) as u8;
                    let exchange = (raw & (1 << 5)) != 0;
                    let sub = (raw & 0x0FF0_00D0) == 0x0740_0050;
                    let (left_w, mut right_w) = self.reg_or_load_ro2(9, rm, 10, rs, false, pc);
                    if exchange {
                        self.hot().ror_w_imm(10, right_w, 16);
                        right_w = 10;
                    }
                    self.hot().sxth_w(11, left_w);
                    self.hot().sxth_w(12, right_w);
                    self.hot().smull_x(11, 11, 12);
                    self.hot().asr_w_imm(12, left_w, 16);
                    self.hot().asr_w_imm(13, right_w, 16);
                    if sub {
                        self.hot().smsubl_x(11, 12, 13, 11);
                    } else {
                        self.hot().smaddl_x(11, 12, 13, 11);
                    }
                    self.emit_load_guest_reg(12, rd_lo, pc);
                    self.emit_load_guest_reg(13, rd_hi, pc);
                    self.hot().orr_x_lsl(12, 12, 13, 32);
                    self.hot().add_x(12, 12, 11);
                    self.emit_store_guest_reg(12, rd_lo);
                    self.hot().lsr_x_imm(13, 12, 32);
                    self.emit_store_guest_reg(13, rd_hi);
                    self.end_cond(skip);
                    return;
                }
                if matches!(raw & 0x0FF0_00D0, 0x0750_0010 | 0x0750_00D0) && !((raw & 0xC0) == 0xC0 && (raw >> 12) & 0xF == 15) {
                    // SMMUL / SMMLA / SMMLS (bit 5 rounds): the top word of (ra << 32) +/- rn * rm.
                    let rd = ((raw >> 16) & 0xF) as u8;
                    let ra = ((raw >> 12) & 0xF) as u8;
                    let rm = ((raw >> 8) & 0xF) as u8;
                    let rn = (raw & 0xF) as u8;
                    let (n_w, m_w) = self.reg_or_load_ro2(9, rn, 10, rm, false, pc);
                    if ra == 15 {
                        self.hot().smull_x(11, n_w, m_w);
                    } else {
                        let ra_w = self.reg_or_load_ro(12, ra, pc);
                        self.hot().lsl_x_imm(12, ra_w, 32);
                        if (raw & 0xC0) == 0xC0 {
                            self.hot().smsubl_x(11, n_w, m_w, 12);
                        } else {
                            self.hot().smaddl_x(11, n_w, m_w, 12);
                        }
                    }
                    if (raw & (1 << 5)) != 0 {
                        self.hot().movz_x(13, 0x8000, 16);
                        self.hot().add_x(11, 11, 13);
                    }
                    self.hot().lsr_x_imm(11, 11, 32);
                    self.emit_store_guest_reg(11, rd);
                    self.end_cond(skip);
                    return;
                }
                if (raw & 0x0FF0_00F0) == 0x0780_0010 {
                    // USAD8 / USADA8: the sum of the four absolute byte differences (+ ra).
                    let rd = ((raw >> 16) & 0xF) as u8;
                    let ra = ((raw >> 12) & 0xF) as u8;
                    let rm = ((raw >> 8) & 0xF) as u8;
                    let rn = (raw & 0xF) as u8;
                    let (n_w, m_w) = self.reg_or_load_ro2(9, rn, 10, rm, false, pc);
                    self.hot().fmov_s_w(0, n_w);
                    self.hot().fmov_s_w(1, m_w);
                    self.hot().neon_3same(1, 0, 0b01110, 0, 0, 1); // uabd v0.8b, v0.8b, v1.8b
                    self.hot().fmov_w_s(11, 0);
                    self.hot().and_w_imm(12, 11, 0x00FF_00FF);
                    self.hot().lsr_w_imm(11, 11, 8);
                    self.hot().and_w_imm(11, 11, 0x00FF_00FF);
                    self.hot().add_w(11, 11, 12); // two halfword sums
                    self.hot().lsr_w_imm(12, 11, 16);
                    self.hot().add_w(11, 11, 12);
                    self.hot().and_w_imm(11, 11, 0xFFFF);
                    if ra != 15 {
                        let ra_w = self.reg_or_load_ro(12, ra, pc);
                        self.hot().add_w(11, 11, ra_w);
                    }
                    self.emit_store_guest_reg(11, rd);
                    self.end_cond(skip);
                    return;
                }
                if (raw & 0x0F00_0010) == 0x0600_0010 {
                    let rd = ((raw >> 12) & 0xF) as u8;
                    let rm = (raw & 0xF) as u8;
                    let rev = raw & 0x0FFF_0FF0;
                    let pack = raw & 0x0FF0_0070;
                    if rev == 0x06BF_0F30 {
                        let rm_w = self.reg_or_load_ro(9, rm, pc);
                        let dst_w = self.dst_reg(9, rd);
                        self.hot().rev_w(dst_w, rm_w);
                        self.commit_dst(dst_w, rd);
                    } else if rev == 0x06BF_0FB0 {
                        let rm_w = self.reg_or_load_ro(9, rm, pc);
                        let dst_w = self.dst_reg(9, rd);
                        self.hot().rev16_w(dst_w, rm_w);
                        self.commit_dst(dst_w, rd);
                    } else if rev == 0x06FF_0FB0 {
                        let rm_w = self.reg_or_load_ro(9, rm, pc);
                        let dst_w = self.dst_reg(9, rd);
                        self.hot().rev16_w(9, rm_w);
                        self.hot().sxth_w(dst_w, 9);
                        self.commit_dst(dst_w, rd);
                    } else if matches!(pack, 0x0680_0010 | 0x0680_0050) {
                        let rn = ((raw >> 16) & 0xF) as u8;
                        let amount = (raw >> 7) & 0x1F;
                        let rm_w = self.reg_or_load_ro(10, rm, pc);
                        let rn_w = self.reg_or_load_ro(9, rn, pc);
                        let dst_w = self.dst_reg(12, rd);
                        if pack == 0x0680_0010 {
                            // PKHBT: dst[15:0] = rn[15:0], dst[31:16] = (rm << amount)[31:16]
                            if amount == 16 {
                                if dst_w != rm_w || dst_w == rn_w {
                                    if dst_w != rn_w {
                                        self.hot().mov_w(dst_w, rn_w);
                                    }
                                    self.hot().bfi_w(dst_w, rm_w, 16, 16);
                                } else {
                                    self.hot().lsl_w_imm(dst_w, rm_w, 16);
                                    self.hot().bfxil_w(dst_w, rn_w, 0, 16);
                                }
                            } else if amount == 0 {
                                if dst_w != rn_w {
                                    if dst_w != rm_w {
                                        self.hot().mov_w(dst_w, rm_w);
                                    }
                                    self.hot().bfxil_w(dst_w, rn_w, 0, 16);
                                } else if dst_w != rm_w {
                                    self.hot().mov_w(12, rm_w);
                                    self.hot().bfxil_w(12, rn_w, 0, 16);
                                    self.hot().mov_w(dst_w, 12);
                                }
                            } else if dst_w != rn_w {
                                self.hot().lsl_w_imm(dst_w, rm_w, amount);
                                self.hot().bfxil_w(dst_w, rn_w, 0, 16);
                            } else {
                                self.hot().lsl_w_imm(12, rm_w, amount);
                                self.hot().bfxil_w(12, rn_w, 0, 16);
                                self.hot().mov_w(dst_w, 12);
                            }
                        } else if amount == 16 {
                            // PKHTB #16: dst[31:16] = rn[31:16], dst[15:0] = rm[31:16]
                            if dst_w != rm_w || dst_w == rn_w {
                                if dst_w != rn_w {
                                    self.hot().mov_w(dst_w, rn_w);
                                }
                                self.hot().bfxil_w(dst_w, rm_w, 16, 16);
                            } else {
                                self.hot().mov_w(12, rn_w);
                                self.hot().bfxil_w(12, rm_w, 16, 16);
                                self.hot().mov_w(dst_w, 12);
                            }
                        } else {
                            // PKHTB: dst[31:16] = rn[31:16], dst[15:0] = (rm >>_s sh)[15:0]
                            self.hot().asr_w_imm(10, rm_w, if amount != 0 { amount } else { 31 });
                            if dst_w != rn_w {
                                self.hot().mov_w(dst_w, rn_w);
                            }
                            self.hot().bfxil_w(dst_w, 10, 0, 16);
                        }
                        self.commit_dst(dst_w, rd);
                    } else if matches!(
                        raw & 0x0FF0_00F0,
                        0x06A0_0070 | 0x06B0_0070 | 0x06E0_0070 | 0x06F0_0070
                    ) {
                        let ext = raw & 0x0FF0_00F0;
                        let rn = ((raw >> 16) & 0xF) as u8;
                        let rot = ((raw >> 10) & 3) * 8;
                        let mut src_w = self.reg_or_load_ro(9, rm, pc);
                        if rot != 0 {
                            self.hot().ror_w_imm(9, src_w, rot);
                            src_w = 9;
                        }
                        let dst_w = self.dst_reg(9, rd);
                        if rn != 15 {
                            let rn_w = self.reg_or_load_ro(10, rn, pc);
                            let ext_kind = match ext {
                                0x06A0_0070 => ExtendKind::Sxtb,
                                0x06B0_0070 => ExtendKind::Sxth,
                                0x06E0_0070 => ExtendKind::Uxtb,
                                _ => ExtendKind::Uxth,
                            };
                            self.hot().add_w_ext(dst_w, rn_w, src_w, ext_kind, 0);
                        } else {
                            match ext {
                                0x06A0_0070 => self.hot().sxtb_w(dst_w, src_w),
                                0x06B0_0070 => self.hot().sxth_w(dst_w, src_w),
                                0x06E0_0070 => self.hot().uxtb_w(dst_w, src_w),
                                _ => self.hot().uxth_w(dst_w, src_w),
                            }
                        }
                        self.commit_dst(dst_w, rd);
                    } else if matches!(raw & 0x0FF0_00F0, 0x0680_0070 | 0x06C0_0070) {
                        let signed_ext = (raw & 0x0FF0_00F0) == 0x0680_0070;
                        let rn = ((raw >> 16) & 0xF) as u8;
                        let rot = ((raw >> 10) & 3) * 8;
                        let mut src_w = self.reg_or_load_ro(9, rm, pc);
                        if rot != 0 {
                            self.hot().ror_w_imm(9, src_w, rot);
                            src_w = 9;
                        }
                        if !signed_ext && rn == 15 {
                            let dst_w = self.dst_reg(9, rd);
                            self.hot().and_w_imm(dst_w, src_w, 0x00FF_00FF);
                            self.commit_dst(dst_w, rd);
                        } else {
                            if signed_ext {
                                self.hot().sbfx_w(10, src_w, 0, 8);
                                self.hot().sbfx_w(11, src_w, 16, 8);
                            } else {
                                self.hot().and_w_imm(10, src_w, 0xFF);
                                self.hot().ubfx_w(11, src_w, 16, 8);
                            }
                            if rn != 15 {
                                let rn_w = self.reg_or_load_ro(12, rn, pc);
                                self.hot().add_w(10, 10, rn_w);
                                self.hot().add_w_sh(11, 11, rn_w, ShiftKind::Lsr, 16);
                            }
                            self.hot().and_w_imm(10, 10, 0xFFFF);
                            let dst_w = self.dst_reg(12, rd);
                            self.hot().orr_w_lsl(dst_w, 10, 11, 16);
                            self.commit_dst(dst_w, rd);
                        }
                    } else if matches!(raw & 0x0FE0_0030, 0x06A0_0010 | 0x06E0_0010) {
                        let signed = (raw & 0x0FE0_0030) == 0x06A0_0010;
                        let shift_asr = (raw & (1 << 6)) != 0;
                        let amount = (raw >> 7) & 0x1F;
                        let bits = ((raw >> 16) & 0x1F) + if signed { 1 } else { 0 };
                        let rm_w = self.reg_or_load_ro(9, rm, pc);
                        let mut src_w = if shift_asr {
                            self.hot().asr_w_imm(9, rm_w, if amount != 0 { amount } else { 31 });
                            9
                        } else if amount != 0 {
                            self.hot().lsl_w_imm(9, rm_w, amount);
                            9
                        } else {
                            rm_w
                        };
                        let dst_w = self.dst_reg(12, rd);
                        if signed && bits == 32 {
                            if dst_w != src_w {
                                self.hot().mov_w(dst_w, src_w);
                            }
                            self.commit_dst(dst_w, rd);
                        } else if !signed && bits == 0 {
                            if src_w == dst_w {
                                self.hot().mov_w(9, src_w);
                                src_w = 9;
                            }
                            self.hot().mov_w(dst_w, WZR);
                            self.commit_dst(dst_w, rd);
                            self.hot().cmp_w_imm(src_w, 0);
                            self.emit_set_q_flag_cold(CC_EQ);
                        } else if signed {
                            // AX4: SSAT `bits` in 1..=31 (`low = !high` in two's complement).
                            // Keep inline (zero `.cold` trace split) because narrow 8/16-bit clamping
                            // saturates frequently in real DSP loops (e.g. after SMLAxy).
                            let done = self.new_label();
                            let chk_w = if dst_w != src_w { dst_w } else { 12 };
                            self.hot().sbfx_w(chk_w, src_w, 0, bits);
                            self.hot().cmp_w(src_w, chk_w);
                            self.hot().b_cond_lbl(CC_EQ, done);
                            if bits == 1 {
                                self.hot().asr_w_imm(dst_w, src_w, 31);
                            } else {
                                let high_u32 = (1u32 << (bits - 1)) - 1;
                                self.hot().orr_w_imm(11, WZR, high_u32);
                                self.hot().eor_w_sh(dst_w, 11, src_w, ShiftKind::Asr, 31);
                            }
                            let cpsr_off = self.preserved_cpsr_off();
                            self.hot().ldr_w(14, 21, cpsr_off);
                            self.hot().orr_w_imm(14, 14, 0x0800_0000);
                            self.hot().str_w(14, 21, cpsr_off);
                            self.hot().bind(done);
                            self.commit_dst(dst_w, rd);
                        } else {
                            // AX4: USAT `bits` in 1..=31 (`high = (1<<bits)-1`, `!high` is valid A64 bitmask imm).
                            // Keep inline (zero `.cold` trace split) for frequent narrow clamping.
                            let done = self.new_label();
                            let high_u32 = ((1u64 << bits) - 1) as u32;
                            if dst_w != src_w {
                                self.hot().mov_w(dst_w, src_w);
                            }
                            self.hot().tst_w_imm(src_w, !high_u32);
                            self.hot().b_cond_lbl(CC_EQ, done);
                            self.hot().orr_w_imm(11, WZR, high_u32);
                            self.hot().bic_w_sh(dst_w, 11, src_w, ShiftKind::Asr, 31);
                            let cpsr_off = self.preserved_cpsr_off();
                            self.hot().ldr_w(14, 21, cpsr_off);
                            self.hot().orr_w_imm(14, 14, 0x0800_0000);
                            self.hot().str_w(14, 21, cpsr_off);
                            self.hot().bind(done);
                            self.commit_dst(dst_w, rd);
                        }
                    } else if matches!(raw & 0x0FF0_0FF0, 0x06A0_0F30 | 0x06E0_0F30) {
                        let is_signed = (raw & 0x0FF0_0000) == 0x06A0_0000;
                        let bits = ((raw >> 16) & 0xF) + if is_signed { 1 } else { 0 };
                        let src_w = self.reg_or_load_ro(9, rm, pc);
                        if is_signed && bits == 16 {
                            let dst_w = self.dst_reg(9, rd);
                            if dst_w != src_w {
                                self.hot().mov_w(dst_w, src_w);
                            }
                            self.commit_dst(dst_w, rd);
                        } else {
                            let high_u32 = if is_signed {
                                (1u32 << (bits - 1)) - 1
                            } else {
                                (1u32 << bits) - 1
                            };
                            self.hot().sxth_w(10, src_w);
                            self.hot().asr_w_imm(11, src_w, 16);
                            if is_signed {
                                let low_u32 = (-(1i64 << (bits - 1))) as u32;
                                self.hot().load_u32(14, low_u32);
                                self.hot().cmp_w(10, 14);
                                self.hot().csel_w(12, 14, 10, CC_LT);
                                self.hot().cmp_w(11, 14);
                                self.hot().csel_w(13, 14, 11, CC_LT);
                            } else {
                                self.hot().cmp_w_imm(10, 0);
                                self.hot().csel_w(12, WZR, 10, CC_LT);
                                self.hot().cmp_w_imm(11, 0);
                                self.hot().csel_w(13, WZR, 11, CC_LT);
                            }
                            self.hot().movz_w(14, high_u32, 0);
                            self.hot().cmp_w(12, 14);
                            self.hot().csel_w(12, 14, 12, CC_GT);
                            self.hot().cmp_w(13, 14);
                            self.hot().csel_w(13, 14, 13, CC_GT);
                            self.hot().eor_w(10, 10, 12);
                            self.hot().eor_w(11, 11, 13);
                            self.hot().orr_w(10, 10, 11);
                            self.hot().and_w_imm(12, 12, 0xFFFF);
                            let dst_w = self.dst_reg(11, rd);
                            self.hot().orr_w_lsl(dst_w, 12, 13, 16);
                            self.commit_dst(dst_w, rd);
                            let done_q = self.new_label();
                            let cpsr_off = self.preserved_cpsr_off();
                            self.hot().cbz_lbl(0, 10, done_q);
                            self.hot().ldr_w(14, 21, cpsr_off);
                            self.hot().orr_w_imm(14, 14, 0x0800_0000);
                            self.hot().str_w(14, 21, cpsr_off);
                            self.hot().bind(done_q);
                        }
                    } else if (raw & 0x0F80_0010) == 0x0600_0010 {
                        let op1 = (raw >> 20) & 7;
                        let op2 = (raw >> 5) & 7;
                        let rn = ((raw >> 16) & 0xF) as u8;
                        if matches!(op1, 2 | 3 | 6 | 7) && matches!(op2, 0 | 3 | 4 | 7) {
                            let rn_w = self.reg_or_load(9, rn, pc);
                            let rm_w = self.reg_or_load(10, rm, pc);
                            let is_sub = matches!(op2, 3 | 7);
                            let (u, opc) = match (op1, is_sub) {
                                (2, false) => (0u32, 0b00001u32), // sqadd
                                (2, true) => (0, 0b00101),       // sqsub
                                (3, false) => (0, 0b00000),      // shadd
                                (3, true) => (0, 0b00100),       // shsub
                                (6, false) => (1, 0b00001),      // uqadd
                                (6, true) => (1, 0b00101),       // uqsub
                                (7, false) => (1, 0b00000),      // uhadd
                                _ => (1, 0b00100),               // uhsub
                            };
                            let sz = if matches!(op2, 0 | 3) { 1u32 } else { 0u32 };
                            self.hot().fmov_s_w(0, rn_w);
                            self.hot().fmov_s_w(1, rm_w);
                            self.hot().neon_3same(u, sz, opc, 0, 0, 1);
                            let dst_w = self.dst_reg(9, rd);
                            self.hot().fmov_w_s(dst_w, 0);
                            self.commit_dst(dst_w, rd);
                        } else if matches!(op1, 2 | 3 | 6 | 7) && matches!(op2, 1 | 2) {
                            let rn_w = self.reg_or_load(9, rn, pc);
                            let rm_w = self.reg_or_load(10, rm, pc);
                            let (u, add_opc, sub_opc) = match op1 {
                                2 => (0u32, 0b00001u32, 0b00101u32),
                                3 => (0, 0b00000, 0b00100),
                                6 => (1, 0b00001, 0b00101),
                                _ => (1, 0b00000, 0b00100),
                            };
                            self.hot().ror_w_imm(10, rm_w, 16);
                            self.hot().fmov_s_w(0, rn_w);
                            self.hot().fmov_s_w(1, 10);
                            self.hot().neon_3same(u, 1, add_opc, 2, 0, 1);
                            self.hot().neon_3same(u, 1, sub_opc, 3, 0, 1);
                            self.hot().fmov_w_s(9, 2);
                            self.hot().fmov_w_s(10, 3);
                            if op2 == 1 {
                                self.hot().bfxil_w(9, 10, 0, 16);
                                self.emit_store_guest_reg(9, rd);
                            } else {
                                self.hot().bfxil_w(10, 9, 0, 16);
                                self.emit_store_guest_reg(10, rd);
                            }
                        } else if matches!(op1, 1 | 5) && matches!(op2, 0 | 1 | 2 | 3) {
                            let is_signed = op1 == 1;
                            let rn_w = self.reg_or_load(9, rn, pc);
                            let rm_w = self.reg_or_load(10, rm, pc);
                            let lo_sub = matches!(op2, 1 | 3);
                            let hi_sub = matches!(op2, 2 | 3);
                            let exch = matches!(op2, 1 | 2);
                            if is_signed {
                                self.hot().sxth_w(11, rn_w);
                                self.hot().asr_w_imm(12, rn_w, 16);
                                if exch {
                                    self.hot().asr_w_imm(13, rm_w, 16);
                                    self.hot().sxth_w(14, rm_w);
                                } else {
                                    self.hot().sxth_w(13, rm_w);
                                    self.hot().asr_w_imm(14, rm_w, 16);
                                }
                            } else {
                                self.hot().uxth_w(11, rn_w);
                                self.hot().lsr_w_imm(12, rn_w, 16);
                                if exch {
                                    self.hot().lsr_w_imm(13, rm_w, 16);
                                    self.hot().uxth_w(14, rm_w);
                                } else {
                                    self.hot().uxth_w(13, rm_w);
                                    self.hot().lsr_w_imm(14, rm_w, 16);
                                }
                            }
                            if lo_sub {
                                self.hot().sub_w(11, 11, 13);
                            } else {
                                self.hot().add_w(11, 11, 13);
                            }
                            if hi_sub {
                                self.hot().sub_w(12, 12, 14);
                            } else {
                                self.hot().add_w(12, 12, 14);
                            }
                            if !is_signed && !lo_sub {
                                self.hot().cmp_w_imm(11, 0x10_000);
                            } else {
                                self.hot().cmp_w_imm(11, 0);
                            }
                            self.hot().movz_w(13, 0x3, 16);
                            self.hot().csel_w(9, 13, WZR, CC_GE);
                            if !is_signed && !hi_sub {
                                self.hot().cmp_w_imm(12, 0x10_000);
                            } else {
                                self.hot().cmp_w_imm(12, 0);
                            }
                            self.hot().movz_w(13, 0xC, 16);
                            self.hot().csel_w(10, 13, WZR, CC_GE);
                            self.hot().orr_w(9, 9, 10);
                            let cpsr_off = self.preserved_cpsr_off();
                            self.hot().ldr_w(14, 21, cpsr_off);
                            self.hot().bic_w_imm(14, 14, 0x000F_0000);
                            self.hot().orr_w(14, 14, 9);
                            self.hot().str_w(14, 21, cpsr_off);
                            self.hot().and_w_imm(11, 11, 0xFFFF);
                            let dst_w = self.dst_reg(10, rd);
                            self.hot().orr_w_lsl(dst_w, 11, 12, 16);
                            self.commit_dst(dst_w, rd);
                        } else {
                            self.emit_exec_helper("sm3dl_asm_exec_misc", raw, pc, false, false, false);
                        }
                    } else {
                        self.emit_exec_helper("sm3dl_asm_exec_misc", raw, pc, false, false, false);
                    }
                    self.end_cond(skip);
                    return;
                }
                // Any other media-space instruction (bit 25 and bit 4 set) is not a load or
                // store: the runtime runs it.
                self.emit_exec_helper("sm3dl_asm_exec_misc", raw, pc, false, false, false);
                self.end_cond(skip);
                return;
            }
            self.emit_single_memory(raw, pc, crate::emitter::LdrPcMode::Disallowed);
            self.end_cond(skip);
            return;
        }

        if op26 == 2 {
            if (raw & 0x0200_0000) == 0 {
                self.emit_block_transfer(raw, pc);
            } else {
                self.emit_return_flow_imm(5, pc, raw);
            }
            self.end_cond(skip);
            return;
        }

        // op26 == 3: System, non-VFP coprocessor, or VFP
        let sys_form = raw & 0x0FFF_0FFF;
        if sys_form == 0x0E1D_0F70 {
            let rt = ((raw >> 12) & 0xF) as u8;
            let dst_w = self.dst_reg(9, rt);
            let greg = self.guest_base_reg();
            self.hot().ldr_w(dst_w, greg, OFF_GUEST_TPIDR);
            self.commit_dst(dst_w, rt);
        } else if matches!(sys_form, 0x0E07_0F9A | 0x0E07_0FBA) {
            self.hot().dmb_ish();
        } else if cond != 0xF
            && (raw & 0x0F00_0000) != 0x0F00_0000
            && !matches!((raw >> 8) & 0xF, 10 | 11)
        {
            self.emit_return_flow_imm(5, pc, raw);
        } else {
            self.emit_vfp(raw, pc);
        }
        self.end_cond(skip);
    }
}

#[cfg(test)]
mod tests {
    use super::has_unpredictable_operands;

    #[test]
    fn unpredictable_operands_are_left_to_the_runtime() {
        for raw in [
            0x082F_245Bu32, // stmdaeq pc!, {..}
            0x99BF_1CB6,    // ldmibls pc!, {..}
            0xE891_0000,    // ldm r1, {}
            0xE17F_B5D8,    // ldrsb r11, [pc, #-88]!
            0xE12F_C3BC,    // strh r12, [pc, -r12]!
            0xE18B_E6F9,    // strd lr, pc, [r11, r9]
            0xE180_F6D8,    // ldrd pc, [r0, r8]
            0xE1C2_10D8,    // ldrd r1, [r2, #8] (odd first register)
            0xE5BF_0004,    // ldr r0, [pc, #4]!
            0xE79F_000F,    // ldr r0, [pc, pc]
            0xE5D1_F000,    // ldrb pc, [r1]
            0xE744_F418,    // smlald pc, r4, r8, r4
            0xE741_1418,    // smlald r1, r1, r8, r4 (RdHi = RdLo)
            0xE7AF_FE49,    // sbfx pc, r9, #28, #16
            0xE6EF_F071,    // uxtb pc, r1
            0xF10A_EBD1,    // the unconditional space (its low bits read as ldrd lr, pc)
            0xF57F_F07F,    // an unallocated barrier-like hint
            0xE00F_0291,    // mul pc, r1, r2
            0xE0C1_1392,    // smull r1, r1, r2, r3 (RdHi = RdLo)
            0xE16F_FF11,    // clz pc, r1
            0xE10F_F000,    // mrs pc, cpsr
            0xE1B0_FF9F,    // ldrexd pc, [r0]
            0xE18F_2F91,    // strex r2, r1, [pc]
            0xE10F_0081,    // smlabb pc, r1, r0, r0
        ] {
            assert!(has_unpredictable_operands(raw), "{raw:08x}");
        }
        for raw in [
            0xE92D_4FF0u32, // push {r4-r11, lr}
            0xE8BD_8FF0,    // pop {r4-r11, pc}
            0xE59F_0010,    // ldr r0, [pc, #16]
            0xE59F_F010,    // ldr pc, [pc, #16]
            0xE79F_0100,    // ldr r0, [pc, r0, lsl #2]
            0xE5BD_0004,    // ldr r0, [sp, #4]!
            0xE58F_F000,    // str pc, [pc] (implementation defined, not unpredictable)
            0xE1C2_00D8,    // ldrd r0, [r2, #8]
            0xE1C2_00F8,    // strd r0, [r2, #8]
            0xE0D1_00B2,    // ldrh r0, [r1], #2
            0xE700_F211,    // smuad r0, r1, r2 (Ra = 15: no accumulator)
            0xE751_F213,    // smmul r1, r3, r2
            0xE781_F213,    // usad8 r1, r3, r2
            0xE7DF_0F1F,    // bfc r0, #30, #2 (Rn = 15)
            0xE6AF_0071,    // sxtb r0, r1 (Rn = 15)
            0xE000_0291,    // mul r0, r1, r2
            0xE0C1_0392,    // smull r0, r1, r2, r3
            0xE1B0_2F9F,    // ldrexd r2, [r0]
            0xE180_2F91,    // strex r2, r1, [r0]
            0xE16F_0F11,    // clz r0, r1
            0xE10F_0000,    // mrs r0, cpsr
            0xE1A0_F00E,    // mov pc, lr
            0xF57F_F01F,    // clrex
        ] {
            assert!(!has_unpredictable_operands(raw), "{raw:08x}");
        }
    }
}
