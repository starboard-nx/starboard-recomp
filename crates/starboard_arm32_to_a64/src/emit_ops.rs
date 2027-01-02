//! Clean, zero-allocation AArch64 instruction emission DSL shared identically
//! between hot (`A64ObjectBuilder`) and cold (`ColdBuf`) code streams.

#![allow(dead_code)]

use starboard_a64_elf::builder::{A64ObjectBuilder, LabelId, SymId};
use starboard_a64_elf::encode::*;

pub const XZR: u32 = 31;
pub const WZR: u32 = 31;
pub const SP: u32 = 31;
pub const FP: u32 = 29;
pub const LR: u32 = 30;

// AArch64 condition codes (identical to ARM32 0..13!).
pub const CC_EQ: u32 = 0x0;
pub const CC_NE: u32 = 0x1;
pub const CC_CS: u32 = 0x2;
pub const CC_HS: u32 = 0x2;
pub const CC_CC: u32 = 0x3;
pub const CC_LO: u32 = 0x3;
pub const CC_MI: u32 = 0x4;
pub const CC_PL: u32 = 0x5;
pub const CC_VS: u32 = 0x6;
pub const CC_VC: u32 = 0x7;
pub const CC_HI: u32 = 0x8;
pub const CC_LS: u32 = 0x9;
pub const CC_GE: u32 = 0xA;
pub const CC_LT: u32 = 0xB;
pub const CC_GT: u32 = 0xC;
pub const CC_LE: u32 = 0xD;

#[inline]
pub const fn invert_cond(c: u32) -> u32 {
    c ^ 1
}

#[inline]
pub const fn shift_from_u32(s: u32) -> ShiftKind {
    match s & 3 {
        0 => ShiftKind::Lsl,
        1 => ShiftKind::Lsr,
        2 => ShiftKind::Asr,
        _ => ShiftKind::Ror,
    }
}

#[inline]
pub fn sysreg_nzcv() -> u32 {
    parse_sysreg("nzcv").unwrap()
}

#[inline]
pub fn sysreg_fpcr() -> u32 {
    parse_sysreg("fpcr").unwrap()
}

#[inline]
pub fn sysreg_fpsr() -> u32 {
    parse_sysreg("fpsr").unwrap()
}

#[inline]
pub fn is_a64_bitmask_imm32(val: u32) -> bool {
    encode_logical_imm(val as u64, false).is_some()
}

#[inline]
pub const fn is_a64_addsub_imm(imm: u32) -> bool {
    imm <= 0xFFF || ((imm & 0xFFF) == 0 && (imm >> 12) <= 0xFFF)
}

/// Unified sink implemented by both `A64ObjectBuilder` (hot stream) and `ColdBuf` (cold stream).
pub trait EmitA64 {
    fn word(&mut self, w: u32);
    fn data_word(&mut self, w: u32);
    fn bind(&mut self, lbl: LabelId);
    fn b_lbl(&mut self, lbl: LabelId);
    fn bl_lbl(&mut self, lbl: LabelId);
    fn b_cond_lbl(&mut self, cond: u32, lbl: LabelId);
    fn cbz_lbl(&mut self, sf: u32, rt: u32, lbl: LabelId);
    fn cbnz_lbl(&mut self, sf: u32, rt: u32, lbl: LabelId);
    fn tbz_lbl(&mut self, rt: u32, bit: u32, lbl: LabelId);
    fn tbnz_lbl(&mut self, rt: u32, bit: u32, lbl: LabelId);
    fn adr_lbl(&mut self, rd: u32, lbl: LabelId);
    fn adrp_lbl(&mut self, rd: u32, lbl: LabelId);
    fn add_lo12_lbl(&mut self, rd: u32, rn: u32, lbl: LabelId);
    fn word_label_diff(&mut self, target: LabelId, base: LabelId);
    fn b_sym(&mut self, sym: SymId);
    fn bl_sym(&mut self, sym: SymId);
    fn adrp_sym(&mut self, rd: u32, sym: SymId);
    fn add_lo12_sym(&mut self, rd: u32, rn: u32, sym: SymId);
    fn align(&mut self, a: usize);
    fn cfi_def_cfa_offset(&mut self, off: u32);
    fn cfi_offset(&mut self, reg: u32, off: i32);
    fn cfi_remember_state(&mut self);
    fn cfi_restore_state(&mut self);
}

impl EmitA64 for A64ObjectBuilder {
    #[inline] fn word(&mut self, w: u32) { self.emit_u32(w); }
    #[inline] fn data_word(&mut self, w: u32) { self.emit_data_u32(w); }
    #[inline] fn bind(&mut self, lbl: LabelId) { A64ObjectBuilder::bind(self, lbl); }
    #[inline] fn b_lbl(&mut self, lbl: LabelId) { A64ObjectBuilder::b_lbl(self, lbl); }
    #[inline] fn bl_lbl(&mut self, lbl: LabelId) { A64ObjectBuilder::bl_lbl(self, lbl); }
    #[inline] fn b_cond_lbl(&mut self, cond: u32, lbl: LabelId) { A64ObjectBuilder::b_cond_lbl(self, cond, lbl); }
    #[inline] fn cbz_lbl(&mut self, sf: u32, rt: u32, lbl: LabelId) { A64ObjectBuilder::cbz_lbl(self, sf, rt, lbl); }
    #[inline] fn cbnz_lbl(&mut self, sf: u32, rt: u32, lbl: LabelId) { A64ObjectBuilder::cbnz_lbl(self, sf, rt, lbl); }
    #[inline] fn tbz_lbl(&mut self, rt: u32, bit: u32, lbl: LabelId) { A64ObjectBuilder::tbz_lbl(self, rt, bit, lbl); }
    #[inline] fn tbnz_lbl(&mut self, rt: u32, bit: u32, lbl: LabelId) { A64ObjectBuilder::tbnz_lbl(self, rt, bit, lbl); }
    #[inline] fn adr_lbl(&mut self, rd: u32, lbl: LabelId) { A64ObjectBuilder::adr_lbl(self, rd, lbl); }
    #[inline] fn adrp_lbl(&mut self, rd: u32, lbl: LabelId) { A64ObjectBuilder::adrp_lbl(self, rd, lbl); }
    #[inline] fn add_lo12_lbl(&mut self, rd: u32, rn: u32, lbl: LabelId) { A64ObjectBuilder::add_lo12_lbl(self, rd, rn, lbl); }
    #[inline] fn word_label_diff(&mut self, target: LabelId, base: LabelId) { self.emit_word_label_diff(target, base); }
    #[inline] fn b_sym(&mut self, sym: SymId) { A64ObjectBuilder::b_sym(self, sym); }
    #[inline] fn bl_sym(&mut self, sym: SymId) { A64ObjectBuilder::bl_sym(self, sym); }
    #[inline] fn adrp_sym(&mut self, rd: u32, sym: SymId) { A64ObjectBuilder::adrp_sym(self, rd, sym); }
    #[inline] fn add_lo12_sym(&mut self, rd: u32, rn: u32, sym: SymId) { A64ObjectBuilder::add_lo12_sym(self, rd, rn, sym); }
    #[inline] fn align(&mut self, a: usize) { A64ObjectBuilder::align(self, a); }
    #[inline] fn cfi_def_cfa_offset(&mut self, off: u32) { A64ObjectBuilder::cfi_def_cfa_offset(self, off); }
    #[inline] fn cfi_offset(&mut self, reg: u32, off: i32) { A64ObjectBuilder::cfi_offset(self, reg, off); }
    #[inline] fn cfi_remember_state(&mut self) { A64ObjectBuilder::cfi_remember_state(self); }
    #[inline] fn cfi_restore_state(&mut self) { A64ObjectBuilder::cfi_restore_state(self); }
}

/// Compact buffered op stream for cold paths, flushed into `A64ObjectBuilder` at function end.
#[derive(Debug, Clone, Copy)]
pub enum ColdOp {
    Word(u32),
    DataWord(u32),
    Bind(LabelId),
    BLbl(LabelId),
    BlLbl(LabelId),
    BCondLbl(u32, LabelId),
    CbzLbl(u32, u32, LabelId),
    CbnzLbl(u32, u32, LabelId),
    TbzLbl(u32, u32, LabelId),
    TbnzLbl(u32, u32, LabelId),
    AdrLbl(u32, LabelId),
    AdrpLbl(u32, LabelId),
    AddLo12Lbl(u32, u32, LabelId),
    WordLabelDiff(LabelId, LabelId),
    BSym(SymId),
    BlSym(SymId),
    AdrpSym(u32, SymId),
    AddLo12Sym(u32, u32, SymId),
    Align(usize),
    CfiDefCfa(u32),
    CfiOff(u32, i32),
    CfiRemember,
    CfiRestore,
}

#[derive(Default)]
pub struct ColdBuf {
    pub ops: Vec<ColdOp>,
}

impl ColdBuf {
    pub fn with_capacity(cap: usize) -> Self {
        Self { ops: Vec::with_capacity(cap) }
    }

    pub fn clear(&mut self) {
        self.ops.clear();
    }

    /// Conservative upper bound on the number of bytes emitted by `flush_into`.
    pub fn byte_len_upper_bound(&self) -> usize {
        let mut bytes = 0usize;
        for &op in &self.ops {
            match op {
                ColdOp::Bind(_)
                | ColdOp::CfiDefCfa(_)
                | ColdOp::CfiOff(_, _)
                | ColdOp::CfiRemember
                | ColdOp::CfiRestore => {}
                ColdOp::Align(a) => {
                    if a > 1 {
                        bytes += a - 1;
                    }
                }
                _ => bytes += 4,
            }
        }
        bytes
    }

    pub fn flush_into(&self, dst: &mut A64ObjectBuilder) {
        let ops = &self.ops;
        let mut i = 0;
        let mut batch = [0u32; 64];
        while i < ops.len() {
            if let ColdOp::Word(w0) = ops[i] {
                batch[0] = w0;
                let mut n = 1;
                i += 1;
                while i < ops.len() && n < batch.len() {
                    if let ColdOp::Word(w) = ops[i] {
                        batch[n] = w;
                        n += 1;
                        i += 1;
                    } else {
                        break;
                    }
                }
                dst.emit_u32_slice(&batch[..n]);
                continue;
            }
            let op = ops[i];
            i += 1;
            match op {
                ColdOp::Word(w) => dst.emit_u32(w),
                ColdOp::DataWord(w) => dst.emit_data_u32(w),
                ColdOp::Bind(l) => dst.bind(l),
                ColdOp::BLbl(l) => dst.b_lbl(l),
                ColdOp::BlLbl(l) => dst.bl_lbl(l),
                ColdOp::BCondLbl(c, l) => dst.b_cond_lbl(c, l),
                ColdOp::CbzLbl(sf, r, l) => dst.cbz_lbl(sf, r, l),
                ColdOp::CbnzLbl(sf, r, l) => dst.cbnz_lbl(sf, r, l),
                ColdOp::TbzLbl(r, b, l) => dst.tbz_lbl(r, b, l),
                ColdOp::TbnzLbl(r, b, l) => dst.tbnz_lbl(r, b, l),
                ColdOp::AdrLbl(r, l) => dst.adr_lbl(r, l),
                ColdOp::AdrpLbl(r, l) => dst.adrp_lbl(r, l),
                ColdOp::AddLo12Lbl(d, n, l) => dst.add_lo12_lbl(d, n, l),
                ColdOp::WordLabelDiff(t, b) => dst.emit_word_label_diff(t, b),
                ColdOp::BSym(s) => dst.b_sym(s),
                ColdOp::BlSym(s) => dst.bl_sym(s),
                ColdOp::AdrpSym(r, s) => dst.adrp_sym(r, s),
                ColdOp::AddLo12Sym(d, n, s) => dst.add_lo12_sym(d, n, s),
                ColdOp::Align(a) => dst.align(a),
                ColdOp::CfiDefCfa(o) => dst.cfi_def_cfa_offset(o),
                ColdOp::CfiOff(r, o) => dst.cfi_offset(r, o),
                ColdOp::CfiRemember => dst.cfi_remember_state(),
                ColdOp::CfiRestore => dst.cfi_restore_state(),
            }
        }
    }

    /// BM6: Flush a `.cold` buffer for a zero-frame leaf function, bracketing any cold
    /// `bl`/`bl_sym` helper calls with `stp x29, x30, [sp, #-16]!` / `ldp x29, x30, [sp], #16`
    /// so the hot path executes with zero stack frame push/pop.
    pub fn flush_into_zero_frame(&self, dst: &mut A64ObjectBuilder, base_fs: u32) {
        let ops = &self.ops;
        let mut i = 0;
        let mut batch = [0u32; 64];
        while i < ops.len() {
            if let ColdOp::Word(w0) = ops[i] {
                batch[0] = w0;
                let mut n = 1;
                i += 1;
                while i < ops.len() && n < batch.len() {
                    if let ColdOp::Word(w) = ops[i] {
                        batch[n] = w;
                        n += 1;
                        i += 1;
                    } else {
                        break;
                    }
                }
                dst.emit_u32_slice(&batch[..n]);
                continue;
            }
            let op = ops[i];
            i += 1;
            match op {
                ColdOp::BlLbl(l) => {
                    dst.cfi_remember_state();
                    dst.stp_x_pre(FP, LR, SP, -16);
                    dst.cfi_def_cfa_offset(base_fs + 16);
                    dst.cfi_offset(29, -((base_fs + 16) as i32));
                    dst.cfi_offset(30, -((base_fs + 8) as i32));
                    dst.bl_lbl(l);
                    dst.ldp_x_post(FP, LR, SP, 16);
                    dst.cfi_def_cfa_offset(base_fs);
                    dst.cfi_restore_state();
                }
                ColdOp::BlSym(s) => {
                    dst.cfi_remember_state();
                    dst.stp_x_pre(FP, LR, SP, -16);
                    dst.cfi_def_cfa_offset(base_fs + 16);
                    dst.cfi_offset(29, -((base_fs + 16) as i32));
                    dst.cfi_offset(30, -((base_fs + 8) as i32));
                    dst.bl_sym(s);
                    dst.ldp_x_post(FP, LR, SP, 16);
                    dst.cfi_def_cfa_offset(base_fs);
                    dst.cfi_restore_state();
                }
                ColdOp::Word(w) => dst.emit_u32(w),
                ColdOp::DataWord(w) => dst.emit_data_u32(w),
                ColdOp::Bind(l) => dst.bind(l),
                ColdOp::BLbl(l) => dst.b_lbl(l),
                ColdOp::BCondLbl(c, l) => dst.b_cond_lbl(c, l),
                ColdOp::CbzLbl(sf, r, l) => dst.cbz_lbl(sf, r, l),
                ColdOp::CbnzLbl(sf, r, l) => dst.cbnz_lbl(sf, r, l),
                ColdOp::TbzLbl(r, b, l) => dst.tbz_lbl(r, b, l),
                ColdOp::TbnzLbl(r, b, l) => dst.tbnz_lbl(r, b, l),
                ColdOp::AdrLbl(r, l) => dst.adr_lbl(r, l),
                ColdOp::AdrpLbl(r, l) => dst.adrp_lbl(r, l),
                ColdOp::AddLo12Lbl(d, n, l) => dst.add_lo12_lbl(d, n, l),
                ColdOp::WordLabelDiff(t, b) => dst.emit_word_label_diff(t, b),
                ColdOp::BSym(s) => dst.b_sym(s),
                ColdOp::AdrpSym(r, s) => dst.adrp_sym(r, s),
                ColdOp::AddLo12Sym(d, n, s) => dst.add_lo12_sym(d, n, s),
                ColdOp::Align(a) => dst.align(a),
                ColdOp::CfiDefCfa(o) => dst.cfi_def_cfa_offset(o),
                ColdOp::CfiOff(r, o) => dst.cfi_offset(r, o),
                ColdOp::CfiRemember => dst.cfi_remember_state(),
                ColdOp::CfiRestore => dst.cfi_restore_state(),
            }
        }
    }

    pub fn flush_into_no_cfi(&self, dst: &mut A64ObjectBuilder) {
        let ops = &self.ops;
        let mut i = 0;
        let mut batch = [0u32; 64];
        while i < ops.len() {
            if let ColdOp::Word(w0) = ops[i] {
                batch[0] = w0;
                let mut n = 1;
                i += 1;
                while i < ops.len() && n < batch.len() {
                    if let ColdOp::Word(w) = ops[i] {
                        batch[n] = w;
                        n += 1;
                        i += 1;
                    } else {
                        break;
                    }
                }
                dst.emit_u32_slice(&batch[..n]);
                continue;
            }
            let op = ops[i];
            i += 1;
            match op {
                ColdOp::Word(w) => dst.emit_u32(w),
                ColdOp::DataWord(w) => dst.emit_data_u32(w),
                ColdOp::Bind(l) => dst.bind(l),
                ColdOp::BLbl(l) => dst.b_lbl(l),
                ColdOp::BlLbl(l) => dst.bl_lbl(l),
                ColdOp::BCondLbl(c, l) => dst.b_cond_lbl(c, l),
                ColdOp::CbzLbl(sf, r, l) => dst.cbz_lbl(sf, r, l),
                ColdOp::CbnzLbl(sf, r, l) => dst.cbnz_lbl(sf, r, l),
                ColdOp::TbzLbl(r, b, l) => dst.tbz_lbl(r, b, l),
                ColdOp::TbnzLbl(r, b, l) => dst.tbnz_lbl(r, b, l),
                ColdOp::AdrLbl(r, l) => dst.adr_lbl(r, l),
                ColdOp::AdrpLbl(r, l) => dst.adrp_lbl(r, l),
                ColdOp::AddLo12Lbl(d, n, l) => dst.add_lo12_lbl(d, n, l),
                ColdOp::WordLabelDiff(t, b) => dst.emit_word_label_diff(t, b),
                ColdOp::BSym(s) => dst.b_sym(s),
                ColdOp::BlSym(s) => dst.bl_sym(s),
                ColdOp::AdrpSym(r, s) => dst.adrp_sym(r, s),
                ColdOp::AddLo12Sym(d, n, s) => dst.add_lo12_sym(d, n, s),
                ColdOp::Align(a) => dst.align(a),
                ColdOp::CfiDefCfa(_)
                | ColdOp::CfiOff(_, _)
                | ColdOp::CfiRemember
                | ColdOp::CfiRestore => {}
            }
        }
    }

    pub fn has_bl_sym(&self) -> bool {
        self.ops.iter().any(|op| matches!(op, ColdOp::BlSym(_)))
    }

    /// Expand a function's `.cold` op stream into `dst`, applying:
    /// - Break-even inline expansion for low-use `sm3dl_csw_*` wrappers (`inline_csw`),
    /// - Local `stp/ldp x29, x30` bracketing around calls when `omit_fp_lr` (using ONE pair
    ///   around an entire inlined `flush + bl target + reload` sequence!),
    /// - Optional CFI stripping when `emit_cfi == false` (`noexcept` cold blocks).
    #[allow(clippy::too_many_arguments)]
    pub fn expand_cold_into(
        &self,
        dst: &mut ColdBuf,
        omit_fp_lr: bool,
        base_fs: u32,
        emit_cfi: bool,
        inline_csw: &starboard_a64_elf::fxhash::FxHashMap<LabelId, LabelId>,
        csw_flush: &ColdBuf,
        csw_reload: &ColdBuf,
    ) {
        dst.ops.reserve(self.ops.len());
        for &op in &self.ops {
            if let ColdOp::BlLbl(l) = op {
                if let Some(&target_lbl) = inline_csw.get(&l) {
                    if omit_fp_lr {
                        if emit_cfi {
                            dst.cfi_remember_state();
                        }
                        dst.stp_x_pre(FP, LR, SP, -16);
                        if emit_cfi {
                            dst.cfi_def_cfa_offset(base_fs + 16);
                            dst.cfi_offset(29, -((base_fs + 16) as i32));
                            dst.cfi_offset(30, -((base_fs + 8) as i32));
                        }
                    }
                    dst.ops.extend_from_slice(&csw_flush.ops);
                    dst.bl_lbl(target_lbl);
                    dst.ops.extend_from_slice(&csw_reload.ops);
                    if omit_fp_lr {
                        dst.ldp_x_post(FP, LR, SP, 16);
                        if emit_cfi {
                            dst.cfi_def_cfa_offset(base_fs);
                            dst.cfi_restore_state();
                        }
                    }
                    continue;
                }
            }
            if omit_fp_lr && matches!(op, ColdOp::BlLbl(_) | ColdOp::BlSym(_)) {
                if emit_cfi {
                    dst.cfi_remember_state();
                }
                dst.stp_x_pre(FP, LR, SP, -16);
                if emit_cfi {
                    dst.cfi_def_cfa_offset(base_fs + 16);
                    dst.cfi_offset(29, -((base_fs + 16) as i32));
                    dst.cfi_offset(30, -((base_fs + 8) as i32));
                }
                dst.ops.push(op);
                dst.ldp_x_post(FP, LR, SP, 16);
                if emit_cfi {
                    dst.cfi_def_cfa_offset(base_fs);
                    dst.cfi_restore_state();
                }
                continue;
            }
            if !emit_cfi
                && matches!(
                    op,
                    ColdOp::CfiDefCfa(_)
                        | ColdOp::CfiOff(_, _)
                        | ColdOp::CfiRemember
                        | ColdOp::CfiRestore
                )
            {
                continue;
            }
            dst.ops.push(op);
        }
    }

    pub fn count_bl_ops(&self) -> usize {
        self.ops.iter().filter(|op| matches!(op, ColdOp::BlLbl(_) | ColdOp::BlSym(_))).count()
    }
}

impl EmitA64 for ColdBuf {
    #[inline] fn word(&mut self, w: u32) { self.ops.push(ColdOp::Word(w)); }
    #[inline] fn data_word(&mut self, w: u32) { self.ops.push(ColdOp::DataWord(w)); }
    #[inline] fn bind(&mut self, lbl: LabelId) { self.ops.push(ColdOp::Bind(lbl)); }
    #[inline] fn b_lbl(&mut self, lbl: LabelId) { self.ops.push(ColdOp::BLbl(lbl)); }
    #[inline] fn bl_lbl(&mut self, lbl: LabelId) { self.ops.push(ColdOp::BlLbl(lbl)); }
    #[inline] fn b_cond_lbl(&mut self, cond: u32, lbl: LabelId) { self.ops.push(ColdOp::BCondLbl(cond, lbl)); }
    #[inline] fn cbz_lbl(&mut self, sf: u32, rt: u32, lbl: LabelId) { self.ops.push(ColdOp::CbzLbl(sf, rt, lbl)); }
    #[inline] fn cbnz_lbl(&mut self, sf: u32, rt: u32, lbl: LabelId) { self.ops.push(ColdOp::CbnzLbl(sf, rt, lbl)); }
    #[inline] fn tbz_lbl(&mut self, rt: u32, bit: u32, lbl: LabelId) { self.ops.push(ColdOp::TbzLbl(rt, bit, lbl)); }
    #[inline] fn tbnz_lbl(&mut self, rt: u32, bit: u32, lbl: LabelId) { self.ops.push(ColdOp::TbnzLbl(rt, bit, lbl)); }
    #[inline] fn adr_lbl(&mut self, rd: u32, lbl: LabelId) { self.ops.push(ColdOp::AdrLbl(rd, lbl)); }
    #[inline] fn adrp_lbl(&mut self, rd: u32, lbl: LabelId) { self.ops.push(ColdOp::AdrpLbl(rd, lbl)); }
    #[inline] fn add_lo12_lbl(&mut self, rd: u32, rn: u32, lbl: LabelId) { self.ops.push(ColdOp::AddLo12Lbl(rd, rn, lbl)); }
    #[inline] fn word_label_diff(&mut self, target: LabelId, base: LabelId) { self.ops.push(ColdOp::WordLabelDiff(target, base)); }
    #[inline] fn b_sym(&mut self, sym: SymId) { self.ops.push(ColdOp::BSym(sym)); }
    #[inline] fn bl_sym(&mut self, sym: SymId) { self.ops.push(ColdOp::BlSym(sym)); }
    #[inline] fn adrp_sym(&mut self, rd: u32, sym: SymId) { self.ops.push(ColdOp::AdrpSym(rd, sym)); }
    #[inline] fn add_lo12_sym(&mut self, rd: u32, rn: u32, sym: SymId) { self.ops.push(ColdOp::AddLo12Sym(rd, rn, sym)); }
    #[inline] fn align(&mut self, a: usize) { self.ops.push(ColdOp::Align(a)); }
    #[inline] fn cfi_def_cfa_offset(&mut self, off: u32) { self.ops.push(ColdOp::CfiDefCfa(off)); }
    #[inline] fn cfi_offset(&mut self, reg: u32, off: i32) { self.ops.push(ColdOp::CfiOff(reg, off)); }
    #[inline] fn cfi_remember_state(&mut self) { self.ops.push(ColdOp::CfiRemember); }
    #[inline] fn cfi_restore_state(&mut self) { self.ops.push(ColdOp::CfiRestore); }
}

/// High-level AArch64 instruction helpers implemented automatically for any `EmitA64`.
pub trait A64EmitExt: EmitA64 {
    #[inline] fn mov_w(&mut self, rd: u32, rm: u32) { self.word(enc_logical_shifted(0, 1, 0, rd, 31, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn mov_x(&mut self, rd: u32, rm: u32) { self.word(enc_logical_shifted(1, 1, 0, rd, 31, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn mov_sp(&mut self, rd: u32, rn: u32) { self.word(enc_add_sub_imm(1, 0, 0, rd, rn, 0, false).unwrap()); }
    #[inline] fn movz_w(&mut self, rd: u32, imm16: u32, shift: u32) { self.word(enc_move_wide(0, 2, rd, imm16 as u64, shift).unwrap()); }
    #[inline] fn movz_x(&mut self, rd: u32, imm16: u32, shift: u32) { self.word(enc_move_wide(1, 2, rd, imm16 as u64, shift).unwrap()); }
    #[inline] fn movn_w(&mut self, rd: u32, imm16: u32, shift: u32) { self.word(enc_move_wide(0, 0, rd, imm16 as u64, shift).unwrap()); }
    #[inline] fn movk_w(&mut self, rd: u32, imm16: u32, shift: u32) { self.word(enc_move_wide(0, 3, rd, imm16 as u64, shift).unwrap()); }
    #[inline] fn movk_x(&mut self, rd: u32, imm16: u32, shift: u32) { self.word(enc_move_wide(1, 3, rd, imm16 as u64, shift).unwrap()); }

    #[inline]
    fn load_u32(&mut self, rd: u32, value: u32) {
        if value < 0x10000 {
            if value == 0 {
                self.mov_w(rd, WZR);
            } else {
                self.movz_w(rd, value, 0);
            }
            return;
        }
        let lo = value & 0xFFFF;
        let hi = value >> 16;
        if lo == 0 {
            self.movz_w(rd, hi, 16);
        } else if hi == 0xFFFF {
            self.movn_w(rd, lo ^ 0xFFFF, 0);
        } else if lo == 0xFFFF {
            self.movn_w(rd, hi ^ 0xFFFF, 16);
        } else if rd < 31 && is_a64_bitmask_imm32(value) {
            self.orr_w_imm(rd, WZR, value);
        } else {
            self.movz_w(rd, lo, 0);
            self.movk_w(rd, hi, 16);
        }
    }

    // Add / sub immediate (handles shift12 automatically for multiples of 4096 <= 0xFFF000)
    #[inline] fn add_w_imm(&mut self, rd: u32, rn: u32, imm: u32) {
        self.word(enc_add_sub_imm(0, 0, 0, rd, rn, imm as u64, false).unwrap());
    }
    #[inline] fn adds_w_imm(&mut self, rd: u32, rn: u32, imm: u32) {
        self.word(enc_add_sub_imm(0, 0, 1, rd, rn, imm as u64, false).unwrap());
    }
    #[inline] fn sub_w_imm(&mut self, rd: u32, rn: u32, imm: u32) {
        self.word(enc_add_sub_imm(0, 1, 0, rd, rn, imm as u64, false).unwrap());
    }
    #[inline] fn subs_w_imm(&mut self, rd: u32, rn: u32, imm: u32) {
        self.word(enc_add_sub_imm(0, 1, 1, rd, rn, imm as u64, false).unwrap());
    }
    #[inline] fn add_x_imm(&mut self, rd: u32, rn: u32, imm: u32) {
        self.word(enc_add_sub_imm(1, 0, 0, rd, rn, imm as u64, false).unwrap());
    }
    #[inline] fn adds_x_imm(&mut self, rd: u32, rn: u32, imm: u32) {
        self.word(enc_add_sub_imm(1, 0, 1, rd, rn, imm as u64, false).unwrap());
    }
    #[inline] fn sub_x_imm(&mut self, rd: u32, rn: u32, imm: u32) {
        self.word(enc_add_sub_imm(1, 1, 0, rd, rn, imm as u64, false).unwrap());
    }
    #[inline] fn cmp_w_imm(&mut self, rn: u32, imm: u32) { self.subs_w_imm(WZR, rn, imm); }
    #[inline] fn cmn_w_imm(&mut self, rn: u32, imm: u32) { self.adds_w_imm(WZR, rn, imm); }
    #[inline] fn cmp_x_imm(&mut self, rn: u32, imm: u32) {
        self.word(enc_add_sub_imm(1, 1, 1, XZR, rn, imm as u64, false).unwrap());
    }

    // Add / sub shifted & extended register
    #[inline] fn add_w(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_add_sub_shifted(0, 0, 0, rd, rn, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn adds_w(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_add_sub_shifted(0, 0, 1, rd, rn, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn sub_w(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_add_sub_shifted(0, 1, 0, rd, rn, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn subs_w(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_add_sub_shifted(0, 1, 1, rd, rn, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn add_w_sh(&mut self, rd: u32, rn: u32, rm: u32, sh: ShiftKind, amt: u32) { self.word(enc_add_sub_shifted(0, 0, 0, rd, rn, rm, sh, amt).unwrap()); }
    #[inline] fn adds_w_sh(&mut self, rd: u32, rn: u32, rm: u32, sh: ShiftKind, amt: u32) { self.word(enc_add_sub_shifted(0, 0, 1, rd, rn, rm, sh, amt).unwrap()); }
    #[inline] fn sub_w_sh(&mut self, rd: u32, rn: u32, rm: u32, sh: ShiftKind, amt: u32) { self.word(enc_add_sub_shifted(0, 1, 0, rd, rn, rm, sh, amt).unwrap()); }
    #[inline] fn subs_w_sh(&mut self, rd: u32, rn: u32, rm: u32, sh: ShiftKind, amt: u32) { self.word(enc_add_sub_shifted(0, 1, 1, rd, rn, rm, sh, amt).unwrap()); }
    #[inline] fn add_w_ext(&mut self, rd: u32, rn: u32, rm: u32, ext: ExtendKind, amt: u32) { self.word(enc_add_sub_extended(0, 0, 0, rd, rn, rm, ext, amt).unwrap()); }
    #[inline] fn add_x(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_add_sub_shifted(1, 0, 0, rd, rn, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn add_x_lsl(&mut self, rd: u32, rn: u32, rm: u32, sh: u32) { self.word(enc_add_sub_shifted(1, 0, 0, rd, rn, rm, ShiftKind::Lsl, sh).unwrap()); }
    #[inline] fn add_x_lsr(&mut self, rd: u32, rn: u32, rm: u32, sh: u32) { self.word(enc_add_sub_shifted(1, 0, 0, rd, rn, rm, ShiftKind::Lsr, sh).unwrap()); }
    #[inline] fn add_x_asr(&mut self, rd: u32, rn: u32, rm: u32, sh: u32) { self.word(enc_add_sub_shifted(1, 0, 0, rd, rn, rm, ShiftKind::Asr, sh).unwrap()); }
    #[inline] fn add_x_uxtw(&mut self, rd: u32, rn: u32, rm: u32, sh: u32) { self.word(enc_add_sub_extended(1, 0, 0, rd, rn, rm, ExtendKind::Uxtw, sh).unwrap()); }
    #[inline] fn add_x_sxtw(&mut self, rd: u32, rn: u32, rm: u32, sh: u32) { self.word(enc_add_sub_extended(1, 0, 0, rd, rn, rm, ExtendKind::Sxtw, sh).unwrap()); }
    #[inline] fn sub_x(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_add_sub_shifted(1, 1, 0, rd, rn, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn subs_x(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_add_sub_shifted(1, 1, 1, rd, rn, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn adds_x(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_add_sub_shifted(1, 0, 1, rd, rn, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn adds_x_lsl(&mut self, rd: u32, rn: u32, rm: u32, sh: u32) { self.word(enc_add_sub_shifted(1, 0, 1, rd, rn, rm, ShiftKind::Lsl, sh).unwrap()); }
    #[inline] fn cmp_w(&mut self, rn: u32, rm: u32) { self.subs_w(WZR, rn, rm); }
    #[inline] fn cmp_w_sh(&mut self, rn: u32, rm: u32, sh: ShiftKind, amt: u32) { self.subs_w_sh(WZR, rn, rm, sh, amt); }
    #[inline] fn cmp_x(&mut self, rn: u32, rm: u32) { self.word(enc_add_sub_shifted(1, 1, 1, XZR, rn, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn cmp_x_sh(&mut self, rn: u32, rm: u32, sh: ShiftKind, amt: u32) { self.word(enc_add_sub_shifted(1, 1, 1, XZR, rn, rm, sh, amt).unwrap()); }
    #[inline] fn cmp_x_sxtw(&mut self, rn: u32, rm: u32) { self.word(enc_add_sub_extended(1, 1, 1, XZR, rn, rm, ExtendKind::Sxtw, 0).unwrap()); }
    #[inline] fn cmn_w(&mut self, rn: u32, rm: u32) { self.adds_w(WZR, rn, rm); }
    #[inline] fn cmn_w_sh(&mut self, rn: u32, rm: u32, sh: ShiftKind, amt: u32) { self.adds_w_sh(WZR, rn, rm, sh, amt); }
    #[inline] fn cmn_x_sh(&mut self, rn: u32, rm: u32, sh: ShiftKind, amt: u32) { self.word(enc_add_sub_shifted(1, 0, 1, XZR, rn, rm, sh, amt).unwrap()); }
    #[inline] fn neg_w(&mut self, rd: u32, rm: u32) { self.sub_w(rd, WZR, rm); }
    #[inline] fn negs_w(&mut self, rd: u32, rm: u32) { self.subs_w(rd, WZR, rm); }

    // Carry add/sub
    #[inline] fn adc_w(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_adc_sbc(0, 0, 0, rd, rn, rm)); }
    #[inline] fn adcs_w(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_adc_sbc(0, 0, 1, rd, rn, rm)); }
    #[inline] fn sbc_w(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_adc_sbc(0, 1, 0, rd, rn, rm)); }
    #[inline] fn sbcs_w(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_adc_sbc(0, 1, 1, rd, rn, rm)); }

    // Logical shifted & immediate
    #[inline] fn and_w(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_logical_shifted(0, 0, 0, rd, rn, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn and_x(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_logical_shifted(1, 0, 0, rd, rn, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn ands_w(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_logical_shifted(0, 3, 0, rd, rn, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn bic_w(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_logical_shifted(0, 0, 1, rd, rn, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn bic_x(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_logical_shifted(1, 0, 1, rd, rn, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn bic_w_lsr(&mut self, rd: u32, rn: u32, rm: u32, sh: u32) { self.word(enc_logical_shifted(0, 0, 1, rd, rn, rm, ShiftKind::Lsr, sh).unwrap()); }
    #[inline] fn bics_w(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_logical_shifted(0, 3, 1, rd, rn, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn orr_w(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_logical_shifted(0, 1, 0, rd, rn, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn orr_x(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_logical_shifted(1, 1, 0, rd, rn, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn orr_w_lsl(&mut self, rd: u32, rn: u32, rm: u32, sh: u32) { self.word(enc_logical_shifted(0, 1, 0, rd, rn, rm, ShiftKind::Lsl, sh).unwrap()); }
    #[inline] fn orr_x_lsl(&mut self, rd: u32, rn: u32, rm: u32, sh: u32) { self.word(enc_logical_shifted(1, 1, 0, rd, rn, rm, ShiftKind::Lsl, sh).unwrap()); }
    #[inline] fn orn_w(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_logical_shifted(0, 1, 1, rd, rn, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn mvn_w(&mut self, rd: u32, rm: u32) { self.orn_w(rd, WZR, rm); }
    #[inline] fn eor_w(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_logical_shifted(0, 2, 0, rd, rn, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn eor_x(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_logical_shifted(1, 2, 0, rd, rn, rm, ShiftKind::Lsl, 0).unwrap()); }
    #[inline] fn eor_w_lsl(&mut self, rd: u32, rn: u32, rm: u32, sh: u32) { self.word(enc_logical_shifted(0, 2, 0, rd, rn, rm, ShiftKind::Lsl, sh).unwrap()); }
    #[inline] fn tst_w(&mut self, rn: u32, rm: u32) { self.ands_w(WZR, rn, rm); }
    #[inline] fn and_w_sh(&mut self, rd: u32, rn: u32, rm: u32, sh: ShiftKind, amt: u32) { self.word(enc_logical_shifted(0, 0, 0, rd, rn, rm, sh, amt).unwrap()); }
    #[inline] fn ands_w_sh(&mut self, rd: u32, rn: u32, rm: u32, sh: ShiftKind, amt: u32) { self.word(enc_logical_shifted(0, 3, 0, rd, rn, rm, sh, amt).unwrap()); }
    #[inline] fn bic_w_sh(&mut self, rd: u32, rn: u32, rm: u32, sh: ShiftKind, amt: u32) { self.word(enc_logical_shifted(0, 0, 1, rd, rn, rm, sh, amt).unwrap()); }
    #[inline] fn bics_w_sh(&mut self, rd: u32, rn: u32, rm: u32, sh: ShiftKind, amt: u32) { self.word(enc_logical_shifted(0, 3, 1, rd, rn, rm, sh, amt).unwrap()); }
    #[inline] fn orr_w_sh(&mut self, rd: u32, rn: u32, rm: u32, sh: ShiftKind, amt: u32) { self.word(enc_logical_shifted(0, 1, 0, rd, rn, rm, sh, amt).unwrap()); }
    #[inline] fn orn_w_sh(&mut self, rd: u32, rn: u32, rm: u32, sh: ShiftKind, amt: u32) { self.word(enc_logical_shifted(0, 1, 1, rd, rn, rm, sh, amt).unwrap()); }
    #[inline] fn mvn_w_sh(&mut self, rd: u32, rm: u32, sh: ShiftKind, amt: u32) { self.orn_w_sh(rd, WZR, rm, sh, amt); }
    #[inline] fn eor_w_sh(&mut self, rd: u32, rn: u32, rm: u32, sh: ShiftKind, amt: u32) { self.word(enc_logical_shifted(0, 2, 0, rd, rn, rm, sh, amt).unwrap()); }
    #[inline] fn eor_x_sh(&mut self, rd: u32, rn: u32, rm: u32, sh: ShiftKind, amt: u32) { self.word(enc_logical_shifted(1, 2, 0, rd, rn, rm, sh, amt).unwrap()); }
    #[inline] fn tst_w_sh(&mut self, rn: u32, rm: u32, sh: ShiftKind, amt: u32) { self.ands_w_sh(WZR, rn, rm, sh, amt); }

    #[inline] fn and_w_imm(&mut self, rd: u32, rn: u32, imm: u32) { self.word(enc_logical_imm(0, 0, rd, rn, imm as u64).unwrap()); }
    #[inline] fn bic_w_imm(&mut self, rd: u32, rn: u32, imm: u32) { self.and_w_imm(rd, rn, !imm); }
    #[inline] fn and_x_imm(&mut self, rd: u32, rn: u32, imm: u64) { self.word(enc_logical_imm(1, 0, rd, rn, imm).unwrap()); }
    #[inline] fn bic_x_imm(&mut self, rd: u32, rn: u32, imm: u64) { self.and_x_imm(rd, rn, !imm); }
    #[inline] fn orr_w_imm(&mut self, rd: u32, rn: u32, imm: u32) { self.word(enc_logical_imm(0, 1, rd, rn, imm as u64).unwrap()); }
    #[inline] fn orr_x_imm(&mut self, rd: u32, rn: u32, imm: u64) { self.word(enc_logical_imm(1, 1, rd, rn, imm).unwrap()); }
    #[inline] fn eor_w_imm(&mut self, rd: u32, rn: u32, imm: u32) { self.word(enc_logical_imm(0, 2, rd, rn, imm as u64).unwrap()); }
    #[inline] fn eor_x_imm(&mut self, rd: u32, rn: u32, imm: u64) { self.word(enc_logical_imm(1, 2, rd, rn, imm).unwrap()); }
    #[inline] fn tst_w_imm(&mut self, rn: u32, imm: u32) { self.word(enc_logical_imm(0, 3, WZR, rn, imm as u64).unwrap()); }
    #[inline] fn tst_x_imm(&mut self, rn: u32, imm: u64) { self.word(enc_logical_imm(1, 3, XZR, rn, imm).unwrap()); }
    #[inline] fn ands_w_imm(&mut self, rd: u32, rn: u32, imm: u32) { self.word(enc_logical_imm(0, 3, rd, rn, imm as u64).unwrap()); }

    // Shifts & bitfield
    #[inline] fn lsl_w_imm(&mut self, rd: u32, rn: u32, sh: u32) { self.word(enc_bitfield(0, 2, rd, rn, (32 - sh) & 31, 31 - sh)); }
    #[inline] fn lsr_w_imm(&mut self, rd: u32, rn: u32, sh: u32) { self.word(enc_bitfield(0, 2, rd, rn, sh, 31)); }
    #[inline] fn asr_w_imm(&mut self, rd: u32, rn: u32, sh: u32) { self.word(enc_bitfield(0, 0, rd, rn, sh, 31)); }
    #[inline] fn lsl_x_imm(&mut self, rd: u32, rn: u32, sh: u32) { self.word(enc_bitfield(1, 2, rd, rn, (64 - sh) & 63, 63 - sh)); }
    #[inline] fn lsr_x_imm(&mut self, rd: u32, rn: u32, sh: u32) { self.word(enc_bitfield(1, 2, rd, rn, sh, 63)); }
    #[inline] fn asr_x_imm(&mut self, rd: u32, rn: u32, sh: u32) { self.word(enc_bitfield(1, 0, rd, rn, sh, 63)); }
    #[inline] fn ror_w_imm(&mut self, rd: u32, rn: u32, sh: u32) { self.word(enc_extr(0, rd, rn, rn, sh)); }
    #[inline] fn extr_w(&mut self, rd: u32, rn: u32, rm: u32, lsb: u32) { self.word(enc_extr(0, rd, rn, rm, lsb)); }
    #[inline] fn ubfx_w(&mut self, rd: u32, rn: u32, lsb: u32, width: u32) { self.word(enc_bitfield(0, 2, rd, rn, lsb, lsb + width - 1)); }
    #[inline] fn ubfx_x(&mut self, rd: u32, rn: u32, lsb: u32, width: u32) { self.word(enc_bitfield(1, 2, rd, rn, lsb, lsb + width - 1)); }
    #[inline] fn sbfx_w(&mut self, rd: u32, rn: u32, lsb: u32, width: u32) { self.word(enc_bitfield(0, 0, rd, rn, lsb, lsb + width - 1)); }
    #[inline] fn sbfx_x(&mut self, rd: u32, rn: u32, lsb: u32, width: u32) { self.word(enc_bitfield(1, 0, rd, rn, lsb, lsb + width - 1)); }
    #[inline] fn bfi_w(&mut self, rd: u32, rn: u32, lsb: u32, width: u32) { self.word(enc_bitfield(0, 1, rd, rn, (32 - lsb) & 31, width - 1)); }
    #[inline] fn bfxil_w(&mut self, rd: u32, rn: u32, lsb: u32, width: u32) { self.word(enc_bitfield(0, 1, rd, rn, lsb, lsb + width - 1)); }
    #[inline] fn sxtb_w(&mut self, rd: u32, rn: u32) { self.word(enc_bitfield(0, 0, rd, rn, 0, 7)); }
    #[inline] fn sxth_w(&mut self, rd: u32, rn: u32) { self.word(enc_bitfield(0, 0, rd, rn, 0, 15)); }
    #[inline] fn uxtb_w(&mut self, rd: u32, rn: u32) { self.word(enc_bitfield(0, 2, rd, rn, 0, 7)); }
    #[inline] fn uxth_w(&mut self, rd: u32, rn: u32) { self.word(enc_bitfield(0, 2, rd, rn, 0, 15)); }
    #[inline] fn sxtw_x(&mut self, rd: u32, rn: u32) { self.word(enc_bitfield(1, 0, rd, rn, 0, 31)); }
    #[inline] fn sxth_x(&mut self, rd: u32, rn: u32) { self.word(enc_bitfield(1, 0, rd, rn, 0, 15)); }

    #[inline] fn lsl_w_reg(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_dp_2src(0, 0x08, rd, rn, rm)); }
    #[inline] fn lsr_w_reg(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_dp_2src(0, 0x09, rd, rn, rm)); }
    #[inline] fn asr_w_reg(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_dp_2src(0, 0x0A, rd, rn, rm)); }
    #[inline] fn ror_w_reg(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_dp_2src(0, 0x0B, rd, rn, rm)); }
    #[inline] fn lsl_x_reg(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_dp_2src(1, 0x08, rd, rn, rm)); }
    #[inline] fn lsr_x_reg(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_dp_2src(1, 0x09, rd, rn, rm)); }
    #[inline] fn asr_x_reg(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_dp_2src(1, 0x0A, rd, rn, rm)); }

    // Multiply / 1-src / conditional
    #[inline] fn mul_w(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_dp_3src(0, 0, 0, rd, rn, rm, WZR)); }
    #[inline] fn mul_x(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_dp_3src(1, 0, 0, rd, rn, rm, XZR)); }
    #[inline] fn madd_w(&mut self, rd: u32, rn: u32, rm: u32, ra: u32) { self.word(enc_dp_3src(0, 0, 0, rd, rn, rm, ra)); }
    #[inline] fn madd_x(&mut self, rd: u32, rn: u32, rm: u32, ra: u32) { self.word(enc_dp_3src(1, 0, 0, rd, rn, rm, ra)); }
    #[inline] fn msub_w(&mut self, rd: u32, rn: u32, rm: u32, ra: u32) { self.word(enc_dp_3src(0, 0, 1, rd, rn, rm, ra)); }
    #[inline] fn smull_x(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_dp_3src(1, 1, 0, rd, rn, rm, XZR)); }
    #[inline] fn smaddl_x(&mut self, rd: u32, rn: u32, rm: u32, ra: u32) { self.word(enc_dp_3src(1, 1, 0, rd, rn, rm, ra)); }
    #[inline] fn smsubl_x(&mut self, rd: u32, rn: u32, rm: u32, ra: u32) { self.word(enc_dp_3src(1, 1, 1, rd, rn, rm, ra)); }
    #[inline] fn umull_x(&mut self, rd: u32, rn: u32, rm: u32) { self.word(enc_dp_3src(1, 5, 0, rd, rn, rm, XZR)); }
    #[inline] fn umaddl_x(&mut self, rd: u32, rn: u32, rm: u32, ra: u32) { self.word(enc_dp_3src(1, 5, 0, rd, rn, rm, ra)); }
    #[inline] fn clz_w(&mut self, rd: u32, rn: u32) { self.word(enc_dp_1src(0, 0x04, rd, rn)); }
    #[inline] fn clz_x(&mut self, rd: u32, rn: u32) { self.word(enc_dp_1src(1, 0x04, rd, rn)); }
    #[inline] fn rbit_w(&mut self, rd: u32, rn: u32) { self.word(enc_dp_1src(0, 0x00, rd, rn)); }
    #[inline] fn rbit_x(&mut self, rd: u32, rn: u32) { self.word(enc_dp_1src(1, 0x00, rd, rn)); }
    #[inline] fn rev16_w(&mut self, rd: u32, rn: u32) { self.word(enc_dp_1src(0, 0x01, rd, rn)); }
    #[inline] fn rev_w(&mut self, rd: u32, rn: u32) { self.word(enc_dp_1src(0, 0x02, rd, rn)); }

    #[inline] fn csel_w(&mut self, rd: u32, rn: u32, rm: u32, cond: u32) { self.word(enc_cond_select(0, 0, 0, rd, rn, rm, cond)); }
    #[inline] fn csel_x(&mut self, rd: u32, rn: u32, rm: u32, cond: u32) { self.word(enc_cond_select(1, 0, 0, rd, rn, rm, cond)); }
    #[inline] fn csinc_w(&mut self, rd: u32, rn: u32, rm: u32, cond: u32) { self.word(enc_cond_select(0, 0, 1, rd, rn, rm, cond)); }
    #[inline] fn csinv_w(&mut self, rd: u32, rn: u32, rm: u32, cond: u32) { self.word(enc_cond_select(0, 1, 0, rd, rn, rm, cond)); }
    #[inline] fn csneg_w(&mut self, rd: u32, rn: u32, rm: u32, cond: u32) { self.word(enc_cond_select(0, 1, 1, rd, rn, rm, cond)); }
    #[inline] fn cset_w(&mut self, rd: u32, cond: u32) { self.csinc_w(rd, WZR, WZR, invert_cond(cond)); }
    #[inline] fn ccmp_w_imm(&mut self, rn: u32, imm5: u32, nzcv: u32, cond: u32) { self.word(enc_ccmp_imm(0, 1, rn, imm5, nzcv, cond)); }
    #[inline] fn ccmp_x_imm(&mut self, rn: u32, imm5: u32, nzcv: u32, cond: u32) { self.word(enc_ccmp_imm(1, 1, rn, imm5, nzcv, cond)); }
    #[inline] fn ccmp_w_reg(&mut self, rn: u32, rm: u32, nzcv: u32, cond: u32) { self.word(enc_ccmp_reg(0, 1, rn, rm, nzcv, cond)); }
    #[inline] fn ccmp_x_reg(&mut self, rn: u32, rm: u32, nzcv: u32, cond: u32) { self.word(enc_ccmp_reg(1, 1, rn, rm, nzcv, cond)); }
    #[inline] fn ccmn_w_imm(&mut self, rn: u32, imm5: u32, nzcv: u32, cond: u32) { self.word(enc_ccmp_imm(0, 0, rn, imm5, nzcv, cond)); }
    #[inline] fn ccmn_w_reg(&mut self, rn: u32, rm: u32, nzcv: u32, cond: u32) { self.word(enc_ccmp_reg(0, 0, rn, rm, nzcv, cond)); }
    #[inline] fn ccmn_x_reg(&mut self, rn: u32, rm: u32, nzcv: u32, cond: u32) { self.word(enc_ccmp_reg(1, 0, rn, rm, nzcv, cond)); }

    // Control
    #[inline] fn br(&mut self, rn: u32) { self.word(enc_br_blr_ret(0, rn)); }
    #[inline] fn blr(&mut self, rn: u32) { self.word(enc_br_blr_ret(1, rn)); }
    #[inline] fn ret(&mut self) { self.word(enc_br_blr_ret(2, LR)); }
    #[inline] fn nop(&mut self) { self.word(INSN_NOP); }
    #[inline] fn dmb_ish(&mut self) { self.word(enc_dmb(0b1011)); }

    // System regs
    #[inline] fn mrs_nzcv(&mut self, rt: u32) { self.word(enc_mrs(rt, sysreg_nzcv())); }
    #[inline] fn msr_nzcv(&mut self, rt: u32) { self.word(enc_msr(sysreg_nzcv(), rt)); }
    #[inline] fn mrs_fpcr(&mut self, rt: u32) { self.word(enc_mrs(rt, sysreg_fpcr())); }
    #[inline] fn msr_fpcr(&mut self, rt: u32) { self.word(enc_msr(sysreg_fpcr(), rt)); }
    #[inline] fn mrs_fpsr(&mut self, rt: u32) { self.word(enc_mrs(rt, sysreg_fpsr())); }
    #[inline] fn msr_fpsr(&mut self, rt: u32) { self.word(enc_msr(sysreg_fpsr(), rt)); }

    // Memory unsigned immediate
    #[inline] fn ldr_w(&mut self, rt: u32, rn: u32, off: u32) { self.word(enc_ldst_uimm(2, false, 1, rt, rn, off as i64).unwrap()); }
    #[inline] fn str_w(&mut self, rt: u32, rn: u32, off: u32) { self.word(enc_ldst_uimm(2, false, 0, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldr_x(&mut self, rt: u32, rn: u32, off: u32) { self.word(enc_ldst_uimm(3, false, 1, rt, rn, off as i64).unwrap()); }
    #[inline] fn str_x(&mut self, rt: u32, rn: u32, off: u32) { self.word(enc_ldst_uimm(3, false, 0, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldrb(&mut self, rt: u32, rn: u32, off: u32) { self.word(enc_ldst_uimm(0, false, 1, rt, rn, off as i64).unwrap()); }
    #[inline] fn strb(&mut self, rt: u32, rn: u32, off: u32) { self.word(enc_ldst_uimm(0, false, 0, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldrh(&mut self, rt: u32, rn: u32, off: u32) { self.word(enc_ldst_uimm(1, false, 1, rt, rn, off as i64).unwrap()); }
    #[inline] fn strh(&mut self, rt: u32, rn: u32, off: u32) { self.word(enc_ldst_uimm(1, false, 0, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldrsb_w(&mut self, rt: u32, rn: u32, off: u32) { self.word(enc_ldst_uimm(0, false, 3, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldrsh_w(&mut self, rt: u32, rn: u32, off: u32) { self.word(enc_ldst_uimm(1, false, 3, rt, rn, off as i64).unwrap()); }

    #[inline] fn ldr_s(&mut self, rt: u32, rn: u32, off: u32) { self.word(enc_ldst_uimm(2, true, 1, rt, rn, off as i64).unwrap()); }
    #[inline] fn str_s(&mut self, rt: u32, rn: u32, off: u32) { self.word(enc_ldst_uimm(2, true, 0, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldr_d(&mut self, rt: u32, rn: u32, off: u32) { self.word(enc_ldst_uimm(3, true, 1, rt, rn, off as i64).unwrap()); }
    #[inline] fn str_d(&mut self, rt: u32, rn: u32, off: u32) { self.word(enc_ldst_uimm(3, true, 0, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldr_q(&mut self, rt: u32, rn: u32, off: u32) { self.word(enc_ldst_uimm(0, true, 3, rt, rn, off as i64).unwrap()); }
    #[inline] fn str_q(&mut self, rt: u32, rn: u32, off: u32) { self.word(enc_ldst_uimm(0, true, 2, rt, rn, off as i64).unwrap()); }

    // Unscaled signed imm9 (ldur/stur: mode = 0)
    #[inline] fn ldur_x(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(3, false, 1, 0, rt, rn, off as i64).unwrap()); }
    #[inline] fn stur_x(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(3, false, 0, 0, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldur_w(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(2, false, 1, 0, rt, rn, off as i64).unwrap()); }
    #[inline] fn stur_w(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(2, false, 0, 0, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldurh(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(1, false, 1, 0, rt, rn, off as i64).unwrap()); }
    #[inline] fn sturh(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(1, false, 0, 0, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldursh_w(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(1, false, 3, 0, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldur_b(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(0, false, 1, 0, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldursb_w(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(0, false, 3, 0, rt, rn, off as i64).unwrap()); }
    #[inline] fn stur_b(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(0, false, 0, 0, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldur_s(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(2, true, 1, 0, rt, rn, off as i64).unwrap()); }
    #[inline] fn stur_s(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(2, true, 0, 0, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldur_d(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(3, true, 1, 0, rt, rn, off as i64).unwrap()); }
    #[inline] fn stur_d(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(3, true, 0, 0, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldur_q(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(0, true, 3, 0, rt, rn, off as i64).unwrap()); }
    #[inline] fn stur_q(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(0, true, 2, 0, rt, rn, off as i64).unwrap()); }

    // Post-indexed loads / pre-indexed stores (simm9: mode=1 post, mode=3 pre)
    #[inline] fn ldr_w_post(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(2, false, 1, 1, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldrh_post(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(1, false, 1, 1, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldrsh_w_post(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(1, false, 3, 1, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldrb_post(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(0, false, 1, 1, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldrsb_w_post(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(0, false, 3, 1, rt, rn, off as i64).unwrap()); }
    #[inline] fn str_x_pre(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(3, false, 0, 3, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldr_x_post(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(3, false, 1, 1, rt, rn, off as i64).unwrap()); }
    #[inline] fn str_d_pre(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(3, true, 0, 3, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldr_d_post(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(3, true, 1, 1, rt, rn, off as i64).unwrap()); }
    #[inline] fn ldr_q_post(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(0, true, 3, 1, rt, rn, off as i64).unwrap()); }
    #[inline] fn str_q_post(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(0, true, 2, 1, rt, rn, off as i64).unwrap()); }
    #[inline] fn strb_post(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(0, false, 0, 1, rt, rn, off as i64).unwrap()); }
    #[inline] fn strh_post(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(1, false, 0, 1, rt, rn, off as i64).unwrap()); }
    #[inline] fn str_w_post(&mut self, rt: u32, rn: u32, off: i32) { self.word(enc_ldst_simm9(2, false, 0, 1, rt, rn, off as i64).unwrap()); }

    // Register-offset loads/stores
    #[inline] fn ldr_x_reg(&mut self, rt: u32, rn: u32, rm: u32) { self.word(enc_ldst_reg(3, false, 1, rt, rn, rm, 0b011, false)); }
    #[inline] fn ldr_x_reg_lsl3(&mut self, rt: u32, rn: u32, rm: u32) { self.word(enc_ldst_reg(3, false, 1, rt, rn, rm, 0b011, true)); }
    #[inline] fn ldr_w_uxtw(&mut self, rt: u32, rn: u32, rm: u32) { self.word(enc_ldst_reg(2, false, 1, rt, rn, rm, 0b010, false)); }
    #[inline] fn ldr_w_uxtw_lsl2(&mut self, rt: u32, rn: u32, rm: u32) { self.word(enc_ldst_reg(2, false, 1, rt, rn, rm, 0b010, true)); }
    #[inline] fn str_w_uxtw(&mut self, rt: u32, rn: u32, rm: u32) { self.word(enc_ldst_reg(2, false, 0, rt, rn, rm, 0b010, false)); }
    #[inline] fn str_w_uxtw_lsl2(&mut self, rt: u32, rn: u32, rm: u32) { self.word(enc_ldst_reg(2, false, 0, rt, rn, rm, 0b010, true)); }
    #[inline] fn ldrb_uxtw(&mut self, rt: u32, rn: u32, rm: u32) { self.word(enc_ldst_reg(0, false, 1, rt, rn, rm, 0b010, false)); }
    #[inline] fn strb_uxtw(&mut self, rt: u32, rn: u32, rm: u32) { self.word(enc_ldst_reg(0, false, 0, rt, rn, rm, 0b010, false)); }
    #[inline] fn ldrh_uxtw(&mut self, rt: u32, rn: u32, rm: u32) { self.word(enc_ldst_reg(1, false, 1, rt, rn, rm, 0b010, false)); }
    #[inline] fn strh_uxtw(&mut self, rt: u32, rn: u32, rm: u32) { self.word(enc_ldst_reg(1, false, 0, rt, rn, rm, 0b010, false)); }
    #[inline] fn ldrsb_w_uxtw(&mut self, rt: u32, rn: u32, rm: u32) { self.word(enc_ldst_reg(0, false, 3, rt, rn, rm, 0b010, false)); }
    #[inline] fn ldrsh_w_uxtw(&mut self, rt: u32, rn: u32, rm: u32) { self.word(enc_ldst_reg(1, false, 3, rt, rn, rm, 0b010, false)); }
    #[inline] fn ldr_x_uxtw(&mut self, rt: u32, rn: u32, rm: u32) { self.word(enc_ldst_reg(3, false, 1, rt, rn, rm, 0b010, false)); }
    #[inline] fn str_x_uxtw(&mut self, rt: u32, rn: u32, rm: u32) { self.word(enc_ldst_reg(3, false, 0, rt, rn, rm, 0b010, false)); }
    #[inline] fn ldr_s_uxtw(&mut self, rt: u32, rn: u32, rm: u32) { self.word(enc_ldst_reg(2, true, 1, rt, rn, rm, 0b010, false)); }
    #[inline] fn str_s_uxtw(&mut self, rt: u32, rn: u32, rm: u32) { self.word(enc_ldst_reg(2, true, 0, rt, rn, rm, 0b010, false)); }
    #[inline] fn ldr_d_uxtw(&mut self, rt: u32, rn: u32, rm: u32) { self.word(enc_ldst_reg(3, true, 1, rt, rn, rm, 0b010, false)); }
    #[inline] fn str_d_uxtw(&mut self, rt: u32, rn: u32, rm: u32) { self.word(enc_ldst_reg(3, true, 0, rt, rn, rm, 0b010, false)); }

    // Pair loads/stores
    #[inline] fn stp_x(&mut self, t1: u32, t2: u32, rn: u32, off: i32) { self.word(enc_ldp_stp(2, false, 2, false, t1, t2, rn, off as i64).unwrap()); }
    #[inline] fn ldp_x(&mut self, t1: u32, t2: u32, rn: u32, off: i32) { self.word(enc_ldp_stp(2, false, 2, true, t1, t2, rn, off as i64).unwrap()); }
    #[inline] fn stp_x_pre(&mut self, t1: u32, t2: u32, rn: u32, off: i32) { self.word(enc_ldp_stp(2, false, 3, false, t1, t2, rn, off as i64).unwrap()); }
    #[inline] fn ldp_x_post(&mut self, t1: u32, t2: u32, rn: u32, off: i32) { self.word(enc_ldp_stp(2, false, 1, true, t1, t2, rn, off as i64).unwrap()); }
    #[inline] fn stp_w(&mut self, t1: u32, t2: u32, rn: u32, off: i32) { self.word(enc_ldp_stp(0, false, 2, false, t1, t2, rn, off as i64).unwrap()); }
    #[inline] fn ldp_w(&mut self, t1: u32, t2: u32, rn: u32, off: i32) { self.word(enc_ldp_stp(0, false, 2, true, t1, t2, rn, off as i64).unwrap()); }
    #[inline] fn stp_s(&mut self, t1: u32, t2: u32, rn: u32, off: i32) { self.word(enc_ldp_stp(0, true, 2, false, t1, t2, rn, off as i64).unwrap()); }
    #[inline] fn ldp_s(&mut self, t1: u32, t2: u32, rn: u32, off: i32) { self.word(enc_ldp_stp(0, true, 2, true, t1, t2, rn, off as i64).unwrap()); }
    #[inline] fn stp_d(&mut self, t1: u32, t2: u32, rn: u32, off: i32) { self.word(enc_ldp_stp(1, true, 2, false, t1, t2, rn, off as i64).unwrap()); }
    #[inline] fn ldp_d(&mut self, t1: u32, t2: u32, rn: u32, off: i32) { self.word(enc_ldp_stp(1, true, 2, true, t1, t2, rn, off as i64).unwrap()); }
    #[inline] fn stp_d_pre(&mut self, t1: u32, t2: u32, rn: u32, off: i32) { self.word(enc_ldp_stp(1, true, 3, false, t1, t2, rn, off as i64).unwrap()); }
    #[inline] fn ldp_d_post(&mut self, t1: u32, t2: u32, rn: u32, off: i32) { self.word(enc_ldp_stp(1, true, 1, true, t1, t2, rn, off as i64).unwrap()); }
    #[inline] fn stp_q(&mut self, t1: u32, t2: u32, rn: u32, off: i32) { self.word(enc_ldp_stp(2, true, 2, false, t1, t2, rn, off as i64).unwrap()); }
    #[inline] fn ldp_q(&mut self, t1: u32, t2: u32, rn: u32, off: i32) { self.word(enc_ldp_stp(2, true, 2, true, t1, t2, rn, off as i64).unwrap()); }
    #[inline] fn stp_q_post(&mut self, t1: u32, t2: u32, rn: u32, off: i32) { self.word(enc_ldp_stp(2, true, 1, false, t1, t2, rn, off as i64).unwrap()); }
    #[inline] fn ldp_q_post(&mut self, t1: u32, t2: u32, rn: u32, off: i32) { self.word(enc_ldp_stp(2, true, 1, true, t1, t2, rn, off as i64).unwrap()); }

    // Scalar FP (single-precision ftype=0, double ftype=1)
    #[inline] fn fmov_s(&mut self, sd: u32, sn: u32) { self.word(enc_fp_1src(0, 0x0, sd, sn)); }
    #[inline] fn fmov_d(&mut self, dd: u32, dn: u32) { self.word(enc_fp_1src(1, 0x0, dd, dn)); }
    #[inline] fn mov_v16b(&mut self, vd: u32, vn: u32) { self.word(0x4EA0_1C00 | (vn << 16) | (vn << 5) | vd); }
    #[inline] fn fabs_s(&mut self, sd: u32, sn: u32) { self.word(enc_fp_1src(0, 0x1, sd, sn)); }
    #[inline] fn fabs_d(&mut self, dd: u32, dn: u32) { self.word(enc_fp_1src(1, 0x1, dd, dn)); }
    #[inline] fn fneg_s(&mut self, sd: u32, sn: u32) { self.word(enc_fp_1src(0, 0x2, sd, sn)); }
    #[inline] fn fneg_d(&mut self, dd: u32, dn: u32) { self.word(enc_fp_1src(1, 0x2, dd, dn)); }
    #[inline] fn fsqrt_s(&mut self, sd: u32, sn: u32) { self.word(enc_fp_1src(0, 0x3, sd, sn)); }
    #[inline] fn fsqrt_d(&mut self, dd: u32, dn: u32) { self.word(enc_fp_1src(1, 0x3, dd, dn)); }
    #[inline] fn fcvt_s_d(&mut self, sd: u32, dn: u32) { self.word(enc_fp_1src(1, 0x4, sd, dn)); }
    #[inline] fn fcvt_d_s(&mut self, dd: u32, sn: u32) { self.word(enc_fp_1src(0, 0x5, dd, sn)); }
    #[inline] fn fmul_s(&mut self, sd: u32, sn: u32, sm: u32) { self.word(enc_fp_2src(0, 0x0, sd, sn, sm)); }
    #[inline] fn fmul_d(&mut self, dd: u32, dn: u32, dm: u32) { self.word(enc_fp_2src(1, 0x0, dd, dn, dm)); }
    #[inline] fn fdiv_s(&mut self, sd: u32, sn: u32, sm: u32) { self.word(enc_fp_2src(0, 0x1, sd, sn, sm)); }
    #[inline] fn fdiv_d(&mut self, dd: u32, dn: u32, dm: u32) { self.word(enc_fp_2src(1, 0x1, dd, dn, dm)); }
    #[inline] fn fadd_s(&mut self, sd: u32, sn: u32, sm: u32) { self.word(enc_fp_2src(0, 0x2, sd, sn, sm)); }
    #[inline] fn fadd_d(&mut self, dd: u32, dn: u32, dm: u32) { self.word(enc_fp_2src(1, 0x2, dd, dn, dm)); }
    #[inline] fn fsub_s(&mut self, sd: u32, sn: u32, sm: u32) { self.word(enc_fp_2src(0, 0x3, sd, sn, sm)); }
    #[inline] fn fsub_d(&mut self, dd: u32, dn: u32, dm: u32) { self.word(enc_fp_2src(1, 0x3, dd, dn, dm)); }
    #[inline] fn fnmul_s(&mut self, sd: u32, sn: u32, sm: u32) { self.word(enc_fp_2src(0, 0x8, sd, sn, sm)); }
    #[inline] fn fnmul_d(&mut self, dd: u32, dn: u32, dm: u32) { self.word(enc_fp_2src(1, 0x8, dd, dn, dm)); }
    #[inline] fn fcmp_s(&mut self, sn: u32, sm: u32) { self.word(enc_fcmp(0, sn, sm, 0x00)); }
    #[inline] fn fcmp_s_zero(&mut self, sn: u32) { self.word(enc_fcmp(0, sn, 0, 0x08)); }
    #[inline] fn fcmpe_s(&mut self, sn: u32, sm: u32) { self.word(enc_fcmp(0, sn, sm, 0x10)); }
    #[inline] fn fcmpe_s_zero(&mut self, sn: u32) { self.word(enc_fcmp(0, sn, 0, 0x18)); }
    #[inline] fn fcmp_d(&mut self, dn: u32, dm: u32) { self.word(enc_fcmp(1, dn, dm, 0x00)); }
    #[inline] fn fcmp_d_zero(&mut self, dn: u32) { self.word(enc_fcmp(1, dn, 0, 0x08)); }
    #[inline] fn fcmpe_d(&mut self, dn: u32, dm: u32) { self.word(enc_fcmp(1, dn, dm, 0x10)); }
    #[inline] fn fcmpe_d_zero(&mut self, dn: u32) { self.word(enc_fcmp(1, dn, 0, 0x18)); }
    #[inline] fn fcsel_s(&mut self, sd: u32, sn: u32, sm: u32, cond: u32) { self.word(enc_fcsel(0, sd, sn, sm, cond)); }
    #[inline] fn fcsel_d(&mut self, dd: u32, dn: u32, dm: u32, cond: u32) { self.word(enc_fcsel(1, dd, dn, dm, cond)); }
    #[inline] fn fmov_w_s(&mut self, wd: u32, sn: u32) { self.word(enc_fp_int(0, 0, 0, 6, wd, sn)); }
    #[inline] fn fmov_s_w(&mut self, sd: u32, wn: u32) { self.word(enc_fp_int(0, 0, 0, 7, sd, wn)); }
    #[inline] fn fmov_s_imm(&mut self, sd: u32, imm8: u32) {
        self.word((0b0001_1110u32 << 24) | (1 << 21) | ((imm8 & 0xFF) << 13) | (0b100 << 10) | (sd & 31));
    }
    #[inline] fn fmov_x_d(&mut self, xd: u32, dn: u32) { self.word(enc_fp_int(1, 1, 0, 6, xd, dn)); }
    #[inline] fn fmov_d_x(&mut self, dd: u32, xn: u32) { self.word(enc_fp_int(1, 1, 0, 7, dd, xn)); }
    #[inline] fn scvtf_s_w(&mut self, sd: u32, wn: u32) { self.word(enc_fp_int(0, 0, 0, 2, sd, wn)); }
    #[inline] fn ucvtf_s_w(&mut self, sd: u32, wn: u32) { self.word(enc_fp_int(0, 0, 0, 3, sd, wn)); }
    #[inline] fn scvtf_d_w(&mut self, dd: u32, wn: u32) { self.word(enc_fp_int(0, 1, 0, 2, dd, wn)); }
    #[inline] fn ucvtf_d_w(&mut self, dd: u32, wn: u32) { self.word(enc_fp_int(0, 1, 0, 3, dd, wn)); }
    #[inline] fn fcvtzs_w_s(&mut self, wd: u32, sn: u32) { self.word(enc_fp_int(0, 0, 3, 0, wd, sn)); }
    #[inline] fn fcvtzu_w_s(&mut self, wd: u32, sn: u32) { self.word(enc_fp_int(0, 0, 3, 1, wd, sn)); }
    #[inline] fn fcvtzs_w_d(&mut self, wd: u32, dn: u32) { self.word(enc_fp_int(0, 1, 3, 0, wd, dn)); }
    #[inline] fn fcvtzu_w_d(&mut self, wd: u32, dn: u32) { self.word(enc_fp_int(0, 1, 3, 1, wd, dn)); }
    #[inline] fn scvtf_s_s(&mut self, sd: u32, sn: u32) { self.word(enc_simd_scalar_fp_int(0x5E21_D800, false, sd, sn)); }
    #[inline] fn ucvtf_s_s(&mut self, sd: u32, sn: u32) { self.word(enc_simd_scalar_fp_int(0x7E21_D800, false, sd, sn)); }
    #[inline] fn fcvtzs_s_s(&mut self, sd: u32, sn: u32) { self.word(enc_simd_scalar_fp_int(0x5EA1_B800, false, sd, sn)); }
    #[inline] fn fcvtzu_s_s(&mut self, sd: u32, sn: u32) { self.word(enc_simd_scalar_fp_int(0x7EA1_B800, false, sd, sn)); }

    // NEON helper ops used for ARM32 parallel saturating/halving media ops (Q=0: .8b / .4h)
    #[inline] fn neon_3same(&mut self, u: u32, size: u32, opcode: u32, vd: u32, vn: u32, vm: u32) {
        self.word((u << 29) | (0b01110 << 24) | (size << 22) | (1 << 21) | (vm << 16) | (opcode << 11) | (1 << 10) | (vn << 5) | vd);
    }
}

/// AW4: Encode an IEEE-754 binary32 constant into an 8-bit AArch64 `FMOV Sd, #imm8` operand
/// (`exp in -3..=4` and low 19 mantissa bits zero; covers ±1.0, ±0.5, ±2.0, ±0.25, ±3.0, ±4.0, ...).
#[inline]
pub const fn encode_a64_fmov_s_imm(bits: u32) -> Option<u32> {
    let sign = (bits >> 31) & 1;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let frac = bits & 0x7F_FFFF;
    if exp < -3 || exp > 4 || (frac & 0x7_FFFF) != 0 {
        return None;
    }
    let exp_u = ((exp + 3) as u32) ^ 0x4;
    let frac4 = frac >> 19;
    Some((sign << 7) | (exp_u << 4) | frac4)
}

impl<T: EmitA64 + ?Sized> A64EmitExt for T {}
