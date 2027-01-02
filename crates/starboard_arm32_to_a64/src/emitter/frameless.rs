//! Zero-stack-frame fast path emitter for small 1-block flag-free leaf functions
//! (ALU, single/coalesced loads & stores incl. post-index/writeback, and
//! zero-flag VFP VLDR.32/VSTR.32/VMOV).

use starboard_a64_elf::builder::LabelId;
use starboard_a64_elf::encode::{ExtendKind, ShiftKind};

use crate::abi::*;
use crate::emit_ops::*;
use crate::emitter::{scan_block_rcache_seeds, scan_block_wcache_seeds, FnEmitter};
use crate::helpers::ShardHelper;

#[derive(Debug, Clone)]
enum LeafOp {
    MovWt { is_movt: bool, rd: u8, imm16: u16 },
    DpImm { opcode: u8, rd: u8, rn: u8, imm: u32 },
    DpReg { opcode: u8, rd: u8, rn: u8, rm: u8, stype: u8, amount: u8 },
    Mul { rd: u8, rm: u8, rs: u8, ra: Option<u8>, is_sub: bool },
    UnaryBit { op: u8, rd: u8, rm: u8 }, // 0=clz, 1=rev, 2=rev16, 3=revsh
    Pkh { is_tb: bool, rd: u8, rn: u8, rm: u8, amount: u8 },
    Lit { rd: u8, val: u32 },
    Ext { op: u8, rd: u8, rn: u8, rm: u8, rot: u8 }, // 0=sxtb, 1=sxth, 2=uxtb, 3=uxth; rn==15 => no add
    Load { size: u8, signed: bool, rd: u8, rn: u8, off: i32, pc: u32, pre: bool, wb: bool },
    Store { size: u8, rd: u8, rn: u8, off: i32, pc: u32, pre: bool, wb: bool },
    LoadReg { size: u8, rd: u8, rn: u8, rm: u8, add: bool, stype: u8, amount: u8, pc: u32 },
    StoreReg { size: u8, rd: u8, rn: u8, rm: u8, add: bool, stype: u8, amount: u8, pc: u32 },
    Load64 { is_vfp: bool, rd_or_lane: u8, rn: u8, off: i32, pc: u32 },
    Store64 { is_vfp: bool, rd_or_lane: u8, rn: u8, off: i32, pc: u32 },
    Vlit { lane: u8, val: u32 },
    Vlit64 { lane: u8, val: u64 },
    Vload { lane: u8, rn: u8, off: i32, pc: u32 },
    Vstore { lane: u8, rn: u8, off: i32, pc: u32 },
    VmovToS { lane: u8, rt: u8 },
    VmovFromS { lane: u8, rt: u8 },
    VmovSs { dst: u8, src: u8 },
    VmovDd { dst: u8, src: u8 },
    VmovDrr { to_core: bool, dbl_lane: u8, r_lo: u8, r_hi: u8 },
    CLoad { is_vfp: bool, is_post: bool, rn: u8, min_off: i32, span: u32, items: Vec<(u32, i32, u8)> },
    CStore { is_vfp: bool, is_post: bool, rn: u8, min_off: i32, span: u32, items: Vec<(u32, i32, u8)> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LeafTerm {
    RetLr,
    TailIndirect(u8),
    DirectTail(u32),
}

impl LeafOp {
    fn is_mem(&self) -> bool {
        matches!(
            self,
            Self::Load { .. } | Self::Store { .. }
                | Self::LoadReg { .. } | Self::StoreReg { .. }
                | Self::Load64 { .. } | Self::Store64 { .. }
                | Self::Vload { .. } | Self::Vstore { .. }
                | Self::CLoad { .. } | Self::CStore { .. }
        )
    }
    fn is_vfp(&self) -> bool {
        match self {
            Self::Vlit { .. } | Self::Vlit64 { .. } | Self::Vload { .. } | Self::Vstore { .. }
            | Self::VmovToS { .. } | Self::VmovFromS { .. } | Self::VmovSs { .. }
            | Self::VmovDd { .. } | Self::VmovDrr { .. } => true,
            Self::Load64 { is_vfp, .. } | Self::Store64 { is_vfp, .. }
            | Self::CLoad { is_vfp, .. } | Self::CStore { is_vfp, .. } => *is_vfp,
            _ => false,
        }
    }
}

const fn is_leaf_alu_op(op: u8) -> bool {
    matches!(op, 0x0 | 0x1 | 0x2 | 0x3 | 0x4 | 0xC | 0xD | 0xE | 0xF)
}

impl<'a, 'b> FnEmitter<'a, 'b> {
    pub fn try_emit_frameless_leaf(&mut self) -> bool {
        let blocks = &self.func.blocks;
        if blocks.len() != 1 {
            return false;
        }
        let block = &blocks[0];
        let fn_entry = self.func.entry;
        if block.pc != fn_entry {
            return false;
        }
        if self.func.effective_dispatch_entries().iter().any(|&e| e != fn_entry) {
            return false;
        }
        if self.uses_flags {
            return false;
        }
        let insns = &block.insns;
        if insns.is_empty() || insns.len() > 18 {
            return false;
        }
        let term_insn = insns.last().unwrap();
        let term_raw = term_insn.raw;
        let term = if term_raw == 0xE12F_FF1E || term_raw == 0xE1A0_F00E {
            LeafTerm::RetLr
        } else if (term_raw & 0xFFFF_FFF0) == 0xE12F_FF10 && (term_raw & 0xF) != 15 {
            LeafTerm::TailIndirect((term_raw & 0xF) as u8)
        } else if (term_raw & 0xFF00_0000) == 0xEA00_0000
            && self.fast_abi
            && self.omit_cpp_wrapper
            && !self.ctx.cfg.block_entry_hooks
            && self.ctx.cfg.lean_stats
        {
            let target = crate::emitter::branch_target(term_insn.pc, term_raw);
            if target != fn_entry
                && self.ctx.program_info.map_or(false, |p| p.asm_entries.contains(&target))
            {
                LeafTerm::DirectTail(target)
            } else {
                return false;
            }
        } else {
            return false;
        };

        let mut decoded: Vec<LeafOp> = Vec::with_capacity(insns.len());
        let mut has_mem_read = false;
        let mut has_mem_write = false;
        let mut has_vfp = false;

        for insn in &insns[..insns.len() - 1] {
            let raw = insn.raw;
            let pc = insn.pc;
            if (raw >> 28) != 0xE {
                return false;
            }
            let op26 = (raw >> 26) & 3;
            match op26 {
                0 => {
                    if (raw & 0x0FB0_0000) == 0x0300_0000 {
                        let rd = ((raw >> 12) & 0xF) as u8;
                        if rd == 15 { return false; }
                        let imm16 = (((raw >> 4) & 0xF000) | (raw & 0xFFF)) as u16;
                        decoded.push(LeafOp::MovWt { is_movt: (raw & (1 << 22)) != 0, rd, imm16 });
                    } else if (raw & 0x0200_0000) != 0 {
                        if (raw & (1 << 20)) != 0 { return false; }
                        let opcode = ((raw >> 21) & 0xF) as u8;
                        let rd = ((raw >> 12) & 0xF) as u8;
                        let rn = ((raw >> 16) & 0xF) as u8;
                        if !is_leaf_alu_op(opcode) || rd == 15 { return false; }
                        let imm = ror32(raw & 0xFF, ((raw >> 8) & 0xF) * 2);
                        if !matches!(opcode, 0xD | 0xF) && rn == 15 {
                            // AP4: ADR (ADD/SUB Rd, pc, #imm)
                            if opcode == 0x4 {
                                decoded.push(LeafOp::Lit { rd, val: pc.wrapping_add(8).wrapping_add(imm) });
                            } else if opcode == 0x2 {
                                decoded.push(LeafOp::Lit { rd, val: pc.wrapping_add(8).wrapping_sub(imm) });
                            } else {
                                return false;
                            }
                        } else {
                            decoded.push(LeafOp::DpImm { opcode, rd, rn, imm });
                        }
                    } else if (raw & 0x90) == 0 && (raw & 0x0190_0000) != 0x0100_0000 {
                        if (raw & (1 << 20)) != 0 { return false; }
                        let opcode = ((raw >> 21) & 0xF) as u8;
                        let rd = ((raw >> 12) & 0xF) as u8;
                        let rn = ((raw >> 16) & 0xF) as u8;
                        let rm = (raw & 0xF) as u8;
                        let stype = ((raw >> 5) & 3) as u8;
                        let amount = ((raw >> 7) & 0x1F) as u8;
                        if !is_leaf_alu_op(opcode) || rd == 15 || rm == 15 { return false; }
                        if !matches!(opcode, 0xD | 0xF) && rn == 15 { return false; }
                        if stype == 3 && amount == 0 { return false; }
                        decoded.push(LeafOp::DpReg { opcode, rd, rn, rm, stype, amount });
                    } else if (raw & 0x0FFF_0FF0) == 0x016F_0F10 {
                        let rd = ((raw >> 12) & 0xF) as u8;
                        let rm = (raw & 0xF) as u8;
                        if rd == 15 || rm == 15 { return false; }
                        decoded.push(LeafOp::UnaryBit { op: 0, rd, rm });
                    } else if matches!(raw & 0x0FF0_00F0, 0x0000_0090 | 0x0020_0090 | 0x0060_0090) {
                        let form = raw & 0x0FF0_00F0;
                        let rd = ((raw >> 16) & 0xF) as u8;
                        let ra_reg = ((raw >> 12) & 0xF) as u8;
                        let rs = ((raw >> 8) & 0xF) as u8;
                        let rm = (raw & 0xF) as u8;
                        if rd == 15 || rm == 15 || rs == 15 { return false; }
                        let ra = if form == 0x0000_0090 {
                            None
                        } else {
                            if ra_reg == 15 { return false; }
                            Some(ra_reg)
                        };
                        decoded.push(LeafOp::Mul {
                            rd,
                            rm,
                            rs,
                            ra,
                            is_sub: form == 0x0060_0090,
                        });
                    } else if (raw & 0x0F70_0090) == 0x0150_0090 {
                        let op = (raw >> 5) & 3;
                        if !matches!(op, 1 | 2 | 3) { return false; }
                        let rd = ((raw >> 12) & 0xF) as u8;
                        let rn = ((raw >> 16) & 0xF) as u8;
                        if rd == 15 { return false; }
                        let imm = (((raw >> 4) & 0xF0) | (raw & 0xF)) as i32;
                        let off = if (raw & (1 << 23)) != 0 { imm } else { -imm };
                        let size = if op == 2 { 1u8 } else { 2u8 };
                        let signed = op == 2 || op == 3;
                        if rn == 15 {
                            let Some(lit) = self.ctx.literal_image else { return false };
                            let addr = pc.wrapping_add(8).wrapping_add(off as u32);
                            let Some(mut val) = lit.word(addr, size as u32) else { return false };
                            if signed {
                                let bits = (size as u32) * 8;
                                if (val & (1u64 << (bits - 1))) != 0 {
                                    val = val.wrapping_sub(1u64 << bits) & 0xFFFF_FFFF;
                                }
                            }
                            self.scratch.folded_literals.insert(addr);
                            decoded.push(LeafOp::Lit { rd, val: val as u32 });
                        } else {
                            has_mem_read = true;
                            decoded.push(LeafOp::Load { size, signed, rd, rn, off, pc, pre: true, wb: false });
                        }
                    } else if (raw & 0x0F70_00F0) == 0x0140_00B0 {
                        let rd = ((raw >> 12) & 0xF) as u8;
                        let rn = ((raw >> 16) & 0xF) as u8;
                        if rd == 15 || rn == 15 { return false; }
                        let imm = (((raw >> 4) & 0xF0) | (raw & 0xF)) as i32;
                        let off = if (raw & (1 << 23)) != 0 { imm } else { -imm };
                        has_mem_write = true;
                        decoded.push(LeafOp::Store { size: 2, rd, rn, off, pc, pre: true, wb: false });
                    } else if (raw & 0x0F70_00F0) == 0x0140_00D0 {
                        let rd = ((raw >> 12) & 0xF) as u8;
                        let rn = ((raw >> 16) & 0xF) as u8;
                        if rd >= 14 || (rd & 1) != 0 || rn == 15 { return false; }
                        let imm = (((raw >> 4) & 0xF0) | (raw & 0xF)) as i32;
                        let off = if (raw & (1 << 23)) != 0 { imm } else { -imm };
                        has_mem_read = true;
                        decoded.push(LeafOp::Load64 { is_vfp: false, rd_or_lane: rd, rn, off, pc });
                    } else if (raw & 0x0F70_00F0) == 0x0140_00F0 {
                        let rd = ((raw >> 12) & 0xF) as u8;
                        let rn = ((raw >> 16) & 0xF) as u8;
                        if rd >= 14 || (rd & 1) != 0 || rn == 15 { return false; }
                        let imm = (((raw >> 4) & 0xF0) | (raw & 0xF)) as i32;
                        let off = if (raw & (1 << 23)) != 0 { imm } else { -imm };
                        has_mem_write = true;
                        decoded.push(LeafOp::Store64 { is_vfp: false, rd_or_lane: rd, rn, off, pc });
                    } else {
                        return false;
                    }
                }
                1 => {
                    if (raw & 0x0200_0010) == 0x0200_0010 {
                        let rev = raw & 0x0FFF_0FF0;
                        let pack = raw & 0x0FF0_0070;
                        let ext = raw & 0x0FF0_00F0;
                        let rd = ((raw >> 12) & 0xF) as u8;
                        let rm = (raw & 0xF) as u8;
                        if rd == 15 || rm == 15 { return false; }
                        if matches!(rev, 0x06BF_0F30 | 0x06BF_0FB0 | 0x06FF_0FB0) {
                            let u_op = match rev {
                                0x06BF_0F30 => 1u8,
                                0x06BF_0FB0 => 2,
                                _ => 3,
                            };
                            decoded.push(LeafOp::UnaryBit { op: u_op, rd, rm });
                        } else if matches!(pack, 0x0680_0010 | 0x0680_0050) {
                            let rn = ((raw >> 16) & 0xF) as u8;
                            if rn == 15 { return false; }
                            let amount = ((raw >> 7) & 0x1F) as u8;
                            decoded.push(LeafOp::Pkh {
                                is_tb: pack == 0x0680_0050,
                                rd,
                                rn,
                                rm,
                                amount,
                            });
                        } else if matches!(ext, 0x06A0_0070 | 0x06B0_0070 | 0x06E0_0070 | 0x06F0_0070) {
                            let ext_op = match ext {
                                0x06A0_0070 => 0u8,
                                0x06B0_0070 => 1,
                                0x06E0_0070 => 2,
                                _ => 3,
                            };
                            let rn = ((raw >> 16) & 0xF) as u8;
                            let rot = (((raw >> 10) & 3) * 8) as u8;
                            decoded.push(LeafOp::Ext { op: ext_op, rd, rn, rm, rot });
                        } else {
                            return false;
                        }
                    } else if (raw & 0x0E00_0000) == 0x0400_0000 {
                        let pre = (raw & (1 << 24)) != 0;
                        let wbit = (raw & (1 << 21)) != 0;
                        if !pre && wbit { return false; }
                        let wb = wbit || !pre;
                        let load = (raw & (1 << 20)) != 0;
                        let size = if (raw & (1 << 22)) != 0 { 1u8 } else { 4u8 };
                        let rd = ((raw >> 12) & 0xF) as u8;
                        let rn = ((raw >> 16) & 0xF) as u8;
                        if rd == 15 { return false; }
                        if wb && (rn == 15 || rd == rn) { return false; }
                        let imm = (raw & 0xFFF) as i32;
                        let off = if (raw & (1 << 23)) != 0 { imm } else { -imm };
                        if load {
                            if rn == 15 {
                                let Some(lit) = self.ctx.literal_image else { return false };
                                let addr = pc.wrapping_add(8).wrapping_add(off as u32);
                                let Some(val) = lit.word(addr, size as u32) else { return false };
                                self.scratch.folded_literals.insert(addr);
                                decoded.push(LeafOp::Lit { rd, val: val as u32 });
                            } else {
                                has_mem_read = true;
                                decoded.push(LeafOp::Load { size, signed: false, rd, rn, off, pc, pre, wb });
                            }
                        } else {
                            if rn == 15 { return false; }
                            has_mem_write = true;
                            decoded.push(LeafOp::Store { size, rd, rn, off, pc, pre, wb });
                        }
                    } else if (raw & 0x0F20_0010) == 0x0700_0000 {
                        // Pre-index non-writeback register-shifted LDR/STR/LDRB/STRB
                        let load = (raw & (1 << 20)) != 0;
                        let size = if (raw & (1 << 22)) != 0 { 1u8 } else { 4u8 };
                        let add = (raw & (1 << 23)) != 0;
                        let rd = ((raw >> 12) & 0xF) as u8;
                        let rn = ((raw >> 16) & 0xF) as u8;
                        let rm = (raw & 0xF) as u8;
                        let stype = ((raw >> 5) & 3) as u8;
                        let amount = ((raw >> 7) & 0x1F) as u8;
                        if rd == 15 || rn == 15 || rm == 15 || (stype == 3 && amount == 0) {
                            return false;
                        }
                        if load {
                            has_mem_read = true;
                            decoded.push(LeafOp::LoadReg { size, rd, rn, rm, add, stype, amount, pc });
                        } else {
                            has_mem_write = true;
                            decoded.push(LeafOp::StoreReg { size, rd, rn, rm, add, stype, amount, pc });
                        }
                    } else {
                        return false;
                    }
                }
                3 => {
                    if (raw & 0x0F30_0F00) == 0x0D10_0A00 {
                        let lane = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as u8;
                        let rn = ((raw >> 16) & 0xF) as u8;
                        let imm = ((raw & 0xFF) * 4) as i32;
                        let off = if (raw & (1 << 23)) != 0 { imm } else { -imm };
                        if rn == 15 {
                            let Some(lit) = self.ctx.literal_image else { return false };
                            let addr = (pc.wrapping_add(8) & !3).wrapping_add(off as u32);
                            let Some(val) = lit.word(addr, 4) else { return false };
                            self.scratch.folded_literals.insert(addr);
                            has_vfp = true;
                            decoded.push(LeafOp::Vlit { lane, val: val as u32 });
                        } else {
                            has_mem_read = true;
                            has_vfp = true;
                            decoded.push(LeafOp::Vload { lane, rn, off, pc });
                        }
                    } else if (raw & 0x0F30_0F00) == 0x0D00_0A00 {
                        let lane = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as u8;
                        let rn = ((raw >> 16) & 0xF) as u8;
                        if rn == 15 { return false; }
                        let imm = ((raw & 0xFF) * 4) as i32;
                        let off = if (raw & (1 << 23)) != 0 { imm } else { -imm };
                        has_mem_write = true;
                        has_vfp = true;
                        decoded.push(LeafOp::Vstore { lane, rn, off, pc });
                    } else if (raw & 0x0F30_0F00) == 0x0D10_0B00 && (raw & (1 << 22)) == 0 {
                        let rn = ((raw >> 16) & 0xF) as u8;
                        let lane = (((raw >> 12) & 0xF) * 2) as u8;
                        let imm = ((raw & 0xFF) * 4) as i32;
                        let off = if (raw & (1 << 23)) != 0 { imm } else { -imm };
                        if rn == 15 {
                            // AP4: VLDR.64 Dd, [pc, #±imm] literal fold
                            let Some(lit) = self.ctx.literal_image else { return false };
                            let addr = (pc.wrapping_add(8) & !3).wrapping_add(off as u32);
                            let Some(lo) = lit.word(addr, 4) else { return false };
                            let Some(hi) = lit.word(addr.wrapping_add(4), 4) else { return false };
                            let val = (lo & 0xFFFF_FFFF) | ((hi & 0xFFFF_FFFF) << 32);
                            self.scratch.folded_literals.insert(addr);
                            self.scratch.folded_literals.insert(addr.wrapping_add(4));
                            has_vfp = true;
                            decoded.push(LeafOp::Vlit64 { lane, val });
                        } else {
                            has_mem_read = true;
                            has_vfp = true;
                            decoded.push(LeafOp::Load64 { is_vfp: true, rd_or_lane: lane, rn, off, pc });
                        }
                    } else if (raw & 0x0F30_0F00) == 0x0D00_0B00 && (raw & (1 << 22)) == 0 {
                        let rn = ((raw >> 16) & 0xF) as u8;
                        if rn == 15 { return false; }
                        let lane = (((raw >> 12) & 0xF) * 2) as u8;
                        let imm = ((raw & 0xFF) * 4) as i32;
                        let off = if (raw & (1 << 23)) != 0 { imm } else { -imm };
                        has_mem_write = true;
                        has_vfp = true;
                        decoded.push(LeafOp::Store64 { is_vfp: true, rd_or_lane: lane, rn, off, pc });
                    } else if (raw & 0x0FF0_0F7F) == 0x0E00_0A10 {
                        let rt = ((raw >> 12) & 0xF) as u8;
                        if rt == 15 { return false; }
                        let lane = ((((raw >> 16) & 0xF) * 2) + ((raw >> 7) & 1)) as u8;
                        has_vfp = true;
                        decoded.push(LeafOp::VmovToS { lane, rt });
                    } else if (raw & 0x0FF0_0F7F) == 0x0E10_0A10 {
                        let rt = ((raw >> 12) & 0xF) as u8;
                        if rt == 15 { return false; }
                        let lane = ((((raw >> 16) & 0xF) * 2) + ((raw >> 7) & 1)) as u8;
                        has_vfp = true;
                        decoded.push(LeafOp::VmovFromS { lane, rt });
                    } else if (raw & 0x0FBF_0FD0) == 0x0EB0_0A40 {
                        let dst = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as u8;
                        let src = (((raw & 0xF) * 2) + ((raw >> 5) & 1)) as u8;
                        has_vfp = true;
                        decoded.push(LeafOp::VmovSs { dst, src });
                    } else if (raw & 0x0FBF_0FD0) == 0x0EB0_0B40 && (raw & ((1 << 22) | (1 << 5))) == 0 {
                        // AP4: VMOV.F64 Dd, Dm
                        let dst = (((raw >> 12) & 0xF) * 2) as u8;
                        let src = ((raw & 0xF) * 2) as u8;
                        has_vfp = true;
                        decoded.push(LeafOp::VmovDd { dst, src });
                    } else if matches!(raw & 0x0FF0_0FD0, 0x0C40_0B10 | 0x0C50_0B10) {
                        // AP4: VMOV Dm, Rt, Rt2 / VMOV Rt, Rt2, Dm
                        let to_core = (raw & (1 << 20)) != 0;
                        let r_lo = ((raw >> 12) & 0xF) as u8;
                        let r_hi = ((raw >> 16) & 0xF) as u8;
                        let dbl_reg = (raw & 0xF) + (((raw >> 5) & 1) * 16);
                        if dbl_reg >= 16 || r_lo >= 15 || r_hi >= 15 || (to_core && r_lo == r_hi) {
                            return false;
                        }
                        has_vfp = true;
                        decoded.push(LeafOp::VmovDrr {
                            to_core,
                            dbl_lane: (dbl_reg * 2) as u8,
                            r_lo,
                            r_hi,
                        });
                    } else {
                        return false;
                    }
                }
                _ => return false,
            }
        }

        // Coalesce consecutive 32-bit same-base loads/stores
        let mut coalesced: Vec<LeafOp> = Vec::with_capacity(decoded.len());
        let mut di = 0;
        let dn = decoded.len();
        while di < dn {
            let can_start = match &decoded[di] {
                LeafOp::Vload { lane, rn, off, pc } => Some((true, true, false, *rn, *lane, *off, *pc)),
                LeafOp::Vstore { lane, rn, off, pc } => Some((true, false, false, *rn, *lane, *off, *pc)),
                LeafOp::Load { size: 4, signed: false, rd, rn, off, pc, pre, wb }
                    if (*pre && !*wb) || (!*pre && *wb && *off == 4) =>
                    Some((false, true, !*pre, *rn, *rd, *off, *pc)),
                LeafOp::Store { size: 4, rd, rn, off, pc, pre, wb }
                    if (*pre && !*wb) || (!*pre && *wb && *off == 4) =>
                    Some((false, false, !*pre, *rn, *rd, *off, *pc)),
                _ => None,
            };
            if let Some((is_vfp, is_load, is_post, rn0, reg0, off0, pc0)) = can_start {
                if di + 1 < dn {
                    let eff0 = if is_post { 0 } else { off0 };
                    let mut run_items = vec![(pc0, eff0, reg0)];
                    let mut min_off = eff0;
                    let mut max_off = eff0;
                    let mut rn_clob = !is_vfp && is_load && !is_post && reg0 == rn0;
                    let mut dj = di + 1;
                    while dj < dn && !rn_clob {
                        let nxt = match (&decoded[dj], is_vfp, is_load) {
                            (LeafOp::Vload { lane, rn, off, pc }, true, true)
                                if *rn == rn0 && ((*off - off0) & 3) == 0 =>
                                Some((*lane, *off, *pc)),
                            (LeafOp::Vstore { lane, rn, off, pc }, true, false)
                                if *rn == rn0 && ((*off - off0) & 3) == 0 =>
                                Some((*lane, *off, *pc)),
                            (LeafOp::Load { size: 4, signed: false, rd, rn, off, pc, pre, wb }, false, true)
                                if *rn == rn0
                                    && (!*pre) == is_post
                                    && (if is_post { *wb && *off == 4 } else { !*wb }) =>
                                Some((*rd, *off, *pc)),
                            (LeafOp::Store { size: 4, rd, rn, off, pc, pre, wb }, false, false)
                                if *rn == rn0
                                    && (!*pre) == is_post
                                    && (if is_post { *wb && *off == 4 } else { !*wb }) =>
                                Some((*rd, *off, *pc)),
                            _ => None,
                        };
                        let Some((reg_k, off_k, pc_k)) = nxt else { break };
                        let eff_off = if is_post { (run_items.len() as i32) * 4 } else { off_k };
                        if !is_post && ((eff_off - off0) & 3) != 0 {
                            break;
                        }
                        let new_min = min_off.min(eff_off);
                        let new_max = max_off.max(eff_off);
                        if (new_max + 4) - new_min > 256 {
                            break;
                        }
                        run_items.push((pc_k, eff_off, reg_k));
                        min_off = new_min;
                        max_off = new_max;
                        if !is_vfp && is_load && !is_post && reg_k == rn0 {
                            rn_clob = true;
                        }
                        dj += 1;
                    }
                    if run_items.len() >= 2 {
                        let span = ((max_off + 4) - min_off) as u32;
                        coalesced.push(if is_load {
                            LeafOp::CLoad { is_vfp, is_post, rn: rn0, min_off, span, items: run_items }
                        } else {
                            LeafOp::CStore { is_vfp, is_post, rn: rn0, min_off, span, items: run_items }
                        });
                        di = dj;
                        continue;
                    }
                }
            }
            coalesced.push(decoded[di].clone());
            di += 1;
        }

        let abi_v4 = self.is_abi_v4();
        let pinned_fast = self.omit_cpp_wrapper;
        let guest_reg: u32 = if abi_v4 {
            if pinned_fast { 21 } else { 2 }
        } else if pinned_fast {
            23
        } else {
            8
        };
        let fgroups_reg: u32 = if pinned_fast { 22 } else { 6 };
        // AZ2 + ABI-v4: Under `pinned_fast`, `x0` is NOT a frame pointer (`x23` in v3 / `x21` in v4
        // already holds `&Guest`), and in ABI-v4 `!pinned_fast`, `x2` is `&runState` containing
        // `Guest` at `+0`, so `x0` never needs to be preserved for VFP!
        let preserve_x0 = !pinned_fast && (!matches!(term, LeafTerm::RetLr) || (!abi_v4 && has_vfp));
        let mut leaf_pool: Vec<u8> = vec![15, 16, 17, 3];
        if pinned_fast || abi_v4 || !has_vfp {
            leaf_pool.push(8);
        }
        if pinned_fast || !has_mem_write {
            leaf_pool.push(6);
        }
        if !has_mem_write {
            leaf_pool.push(7);
        }
        if pinned_fast || (!has_mem_read && !has_mem_write) {
            leaf_pool.push(5);
        }
        if !preserve_x0 && (pinned_fast || !self.ctx.cfg.block_entry_hooks) {
            leaf_pool.push(0);
        }

        let mem_indices: Vec<usize> = coalesced
            .iter()
            .enumerate()
            .filter(|(_, op)| op.is_mem())
            .map(|(i, _)| i)
            .collect();
        let callee_saved_promoted = self
            .plan
            .reg_map
            .iter()
            .flatten()
            .filter(|&&h| h >= 19)
            .count();
        if callee_saved_promoted > leaf_pool.len()
            || mem_indices.len() >= 4
            || (mem_indices.len() >= 3
                && ((!has_mem_write && !scan_block_rcache_seeds(insns).is_empty())
                    || (has_mem_write
                        && self.ctx.cfg.enable_wcache
                        && !scan_block_wcache_seeds(insns).is_empty())))
        {
            return false;
        }

        // Compute per-op GPR access counts to cache hot GPRs in caller-saved leaf_pool
        let mut gpr_access = [0u32; 15];
        let mut op_rw: Vec<(u16, u16)> = Vec::with_capacity(coalesced.len());
        for item in &coalesced {
            let mut rmask = 0u16;
            let mut wmask = 0u16;
            match item {
                LeafOp::Lit { rd, .. } | LeafOp::VmovFromS { rt: rd, .. } => wmask |= 1 << rd,
                LeafOp::VmovToS { rt, .. } => rmask |= 1 << rt,
                LeafOp::VmovDrr { to_core, r_lo, r_hi, .. } => {
                    if *to_core {
                        wmask |= (1 << r_lo) | (1 << r_hi);
                    } else {
                        rmask |= (1 << r_lo) | (1 << r_hi);
                    }
                }
                LeafOp::MovWt { is_movt, rd, .. } => {
                    if *is_movt { rmask |= 1 << rd; }
                    wmask |= 1 << rd;
                }
                LeafOp::Mul { rd, rm, rs, ra, .. } => {
                    rmask |= (1 << rm) | (1 << rs);
                    if let Some(a) = ra { rmask |= 1 << a; }
                    wmask |= 1 << rd;
                }
                LeafOp::UnaryBit { rd, rm, .. } => {
                    rmask |= 1 << rm;
                    wmask |= 1 << rd;
                }
                LeafOp::Pkh { rd, rn, rm, .. } => {
                    rmask |= (1 << rn) | (1 << rm);
                    wmask |= 1 << rd;
                }
                LeafOp::Ext { rd, rn, rm, .. } => {
                    rmask |= 1 << rm;
                    if *rn < 15 { rmask |= 1 << rn; }
                    wmask |= 1 << rd;
                }
                LeafOp::DpImm { opcode, rd, rn, .. } => {
                    if !matches!(opcode, 0xD | 0xF) { rmask |= 1 << rn; }
                    wmask |= 1 << rd;
                }
                LeafOp::DpReg { opcode, rd, rn, rm, .. } => {
                    rmask |= 1 << rm;
                    if !matches!(opcode, 0xD | 0xF) { rmask |= 1 << rn; }
                    wmask |= 1 << rd;
                }
                LeafOp::Load { rd, rn, wb, .. } => {
                    rmask |= 1 << rn;
                    wmask |= 1 << rd;
                    if *wb { wmask |= 1 << rn; }
                }
                LeafOp::LoadReg { rd, rn, rm, .. } => {
                    rmask |= (1 << rn) | (1 << rm);
                    wmask |= 1 << rd;
                }
                LeafOp::Load64 { is_vfp, rd_or_lane, rn, .. } => {
                    rmask |= 1 << rn;
                    if !*is_vfp {
                        wmask |= (1 << rd_or_lane) | (1 << (rd_or_lane + 1));
                    }
                }
                LeafOp::Vload { rn, .. } | LeafOp::Vstore { rn, .. } => rmask |= 1 << rn,
                LeafOp::Store { rd, rn, wb, .. } => {
                    rmask |= (1 << rn) | (1 << rd);
                    if *wb { wmask |= 1 << rn; }
                }
                LeafOp::StoreReg { rd, rn, rm, .. } => {
                    rmask |= (1 << rn) | (1 << rm) | (1 << rd);
                }
                LeafOp::Store64 { is_vfp, rd_or_lane, rn, .. } => {
                    rmask |= 1 << rn;
                    if !*is_vfp {
                        rmask |= (1 << rd_or_lane) | (1 << (rd_or_lane + 1));
                    }
                }
                LeafOp::CLoad { is_vfp, is_post, rn, items, .. } => {
                    rmask |= 1 << rn;
                    if *is_post { wmask |= 1 << rn; }
                    if !*is_vfp {
                        for &(_, _, reg_k) in items { wmask |= 1 << reg_k; }
                    }
                }
                LeafOp::CStore { is_vfp, is_post, rn, items, .. } => {
                    rmask |= 1 << rn;
                    if *is_post { wmask |= 1 << rn; }
                    if !*is_vfp {
                        for &(_, _, reg_k) in items { rmask |= 1 << reg_k; }
                    }
                }
                LeafOp::Vlit { .. } | LeafOp::Vlit64 { .. } | LeafOp::VmovSs { .. } | LeafOp::VmovDd { .. } => {}
            }
            for r in 0..15 {
                if (rmask & (1 << r)) != 0 { gpr_access[r] += 1; }
                if (wmask & (1 << r)) != 0 { gpr_access[r] += 1; }
            }
            op_rw.push((rmask, wmask));
        }
        let all_written_gprs: u16 = op_rw.iter().fold(0u16, |acc, &(_, w)| acc | w);
        let fast_zero_ret = matches!(term, LeafTerm::RetLr)
            && self.fast_abi
            && self.omit_cpp_wrapper
            && !self.force_branch_returns
            && !self.ctx.cfg.block_entry_hooks
            && (all_written_gprs & (1 << 14)) == 0;
        let term_read_reg: Option<u8> = match term {
            LeafTerm::RetLr => if fast_zero_ret { None } else { Some(14) },
            LeafTerm::TailIndirect(rm) => Some(rm),
            LeafTerm::DirectTail(_) => None,
        };
        if let Some(tr) = term_read_reg {
            gpr_access[tr as usize] += 1;
        }

        let mut ranked: Vec<(u32, u8)> = (0..15u8)
            .filter(|&r| gpr_access[r as usize] >= 2)
            .map(|r| (gpr_access[r as usize], r))
            .collect();
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut cache_map: [Option<u8>; 15] = [None; 15];
        for (&(_, r), &hreg) in ranked.iter().zip(leaf_pool.iter()) {
            cache_map[r as usize] = Some(hreg);
        }

        let mut first_written = 0u16;
        let mut entry_load_mask = 0u16;
        for &(rmask, wmask) in &op_rw {
            for r in 0..15u8 {
                if (rmask & (1 << r)) != 0 && cache_map[r as usize].is_some() && (first_written & (1 << r)) == 0 {
                    entry_load_mask |= 1 << r;
                }
            }
            first_written |= wmask;
        }
        if let Some(tr) = term_read_reg {
            if cache_map[tr as usize].is_some() && (first_written & (1 << tr)) == 0 {
                entry_load_mask |= 1 << tr;
            }
        }
        let mut all_cached_mask = 0u16;
        for r in 0..15u8 {
            if cache_map[r as usize].is_some() {
                all_cached_mask |= 1 << r;
            }
        }

        // BA1 + CH2: Same-base RMW single write-page lookup in frameless leaves.
        // When `has_mem_write` is true, `x7` is never in `leaf_pool` and no non-mem op touches `x7`;
        // only `Mul{ra:Some(_)}` and `Pkh` touch `x12`. Sharing one `emit_frameless_write_check`
        // across same-base `Load/CLoad/Vload/Store -> ALU -> Store/CStore/Vstore` drops ~8-11 hot
        // insns and a second page-table walk per RMW pair.
        // CH2: On cold miss of `Seed`, replay intermediate non-mem ops in cold code and branch
        // straight to the next `Use`'s cold stub, eliminating hot `cbz x7, slow_lbl` on every
        // `Use` and coalescing write-generation updates onto the final store in each chain.
        #[derive(Debug, Clone, Copy)]
        enum RmwRole {
            Seed {
                comb_min: i32,
                comb_span: u32,
                next_idx: usize,
                next_slow: LabelId,
                gen_count: u32,
            },
            Use {
                comb_min: i32,
                slow_lbl: LabelId,
                next: Option<(usize, LabelId)>,
                gen_count: u32,
            },
        }
        impl RmwRole {
            fn next_link(self) -> Option<(usize, LabelId)> {
                match self {
                    Self::Seed { next_idx, next_slow, .. } => Some((next_idx, next_slow)),
                    Self::Use { next, .. } => next,
                }
            }
            fn gen_count(self) -> u32 {
                match self {
                    Self::Seed { gen_count, .. } | Self::Use { gen_count, .. } => gen_count,
                }
            }
        }
        let rmw_op_writes = |op: &LeafOp| -> u32 {
            match op {
                LeafOp::Store { .. } | LeafOp::Vstore { .. } | LeafOp::Store64 { .. } => 1,
                LeafOp::CStore { items, .. } => items.len() as u32,
                _ => 0,
            }
        };
        let rmw_op_info = |op: &LeafOp| -> Option<(u8, i32, i32, i32, bool, bool)> {
            match op {
                LeafOp::Load { size, rd, rn, off, pre: true, wb: false, .. } => {
                    Some((*rn, *off, *off + *size as i32, *size as i32, false, *rd == *rn))
                }
                LeafOp::Vload { rn, off, .. } => Some((*rn, *off, *off + 4, 4, false, false)),
                LeafOp::Load64 { is_vfp, rd_or_lane, rn, off, .. } => {
                    Some((*rn, *off, *off + 8, 8, false, !*is_vfp && (*rd_or_lane == *rn || *rd_or_lane + 1 == *rn)))
                }
                LeafOp::CLoad { is_vfp, is_post: false, rn, min_off, span, items } => {
                    let clob = !*is_vfp && items.iter().any(|&(_, _, r)| r == *rn);
                    Some((*rn, *min_off, *min_off + *span as i32, 4, false, clob))
                }
                LeafOp::Store { size, rn, off, pre: true, wb: false, .. } => {
                    Some((*rn, *off, *off + *size as i32, *size as i32, true, false))
                }
                LeafOp::Vstore { rn, off, .. } => Some((*rn, *off, *off + 4, 4, true, false)),
                LeafOp::Store64 { rn, off, .. } => Some((*rn, *off, *off + 8, 8, true, false)),
                LeafOp::CStore { is_post: false, rn, min_off, span, .. } => {
                    Some((*rn, *min_off, *min_off + *span as i32, 4, true, false))
                }
                _ => None,
            }
        };
        let mut rmw_roles: Vec<Option<RmwRole>> = vec![None; coalesced.len()];
        if has_mem_write && self.ctx.cfg.enable_wcache && mem_indices.len() >= 2 {
            let mut mi = 0usize;
            while mi < mem_indices.len() {
                let idx0 = mem_indices[mi];
                let Some((rn0, min0, max0, align0, is_wr0, clob0)) = rmw_op_info(&coalesced[idx0]) else {
                    mi += 1;
                    continue;
                };
                if clob0 {
                    mi += 1;
                    continue;
                }
                let mut chain: Vec<(usize, i32, i32)> = vec![(idx0, min0, align0)];
                let mut comb_min = min0;
                let mut comb_max = max0;
                let mut chain_has_write = is_wr0;
                let mut prev_idx = idx0;
                let mut mj = mi + 1;
                while mj < mem_indices.len() {
                    let idx_j = mem_indices[mj];
                    let gap_ok = (prev_idx + 1..idx_j).all(|k| {
                        (op_rw[k].1 & (1 << rn0)) == 0
                            && !matches!(coalesced[k], LeafOp::Mul { ra: Some(_), .. } | LeafOp::Pkh { .. })
                    });
                    if !gap_ok {
                        break;
                    }
                    let Some((rn_j, min_j, max_j, align_j, is_wr_j, clob_j)) = rmw_op_info(&coalesced[idx_j]) else {
                        break;
                    };
                    if rn_j != rn0 || clob_j {
                        break;
                    }
                    let new_min = comb_min.min(min_j);
                    let new_max = comb_max.max(max_j);
                    if new_min.abs() > 4095 || new_max - new_min > 256 {
                        break;
                    }
                    let align_ok = chain.iter().all(|&(_, om, oa)| ((om - new_min) & (oa - 1)) == 0)
                        && ((min_j - new_min) & (align_j - 1)) == 0;
                    if !align_ok {
                        break;
                    }
                    chain.push((idx_j, min_j, align_j));
                    comb_min = new_min;
                    comb_max = new_max;
                    chain_has_write |= is_wr_j;
                    prev_idx = idx_j;
                    mj += 1;
                }
                if chain.len() >= 2 && chain_has_write {
                    let comb_span = (comb_max - comb_min) as u32;
                    let mut total_writes = 0u32;
                    let mut last_write_pos = 0usize;
                    for (ci, &(cidx, _, _)) in chain.iter().enumerate() {
                        let w = rmw_op_writes(&coalesced[cidx]);
                        if w > 0 {
                            total_writes += w;
                            last_write_pos = ci;
                        }
                    }
                    let use_slows: Vec<LabelId> = (1..chain.len())
                        .map(|_| self.obj.new_label())
                        .collect();
                    rmw_roles[chain[0].0] = Some(RmwRole::Seed {
                        comb_min,
                        comb_span,
                        next_idx: chain[1].0,
                        next_slow: use_slows[0],
                        gen_count: if last_write_pos == 0 { total_writes } else { 0 },
                    });
                    for (ci, &(cidx, _, _)) in chain.iter().enumerate().skip(1) {
                        let next = if ci + 1 < chain.len() {
                            Some((chain[ci + 1].0, use_slows[ci]))
                        } else {
                            None
                        };
                        rmw_roles[cidx] = Some(RmwRole::Use {
                            comb_min,
                            slow_lbl: use_slows[ci - 1],
                            next,
                            gen_count: if ci == last_write_pos { total_writes } else { 0 },
                        });
                    }
                    mi = mj;
                } else {
                    mi += 1;
                }
            }
        }

        // Emit directly into self.obj + self.scratch.cold (chunked hot/cold when enabled).
        let leaf_hot_est = decoded.len() * 64 + 512;
        let leaf_cold_est = decoded.len() * 96 + 256;
        if self.scratch.hot_cold.enabled {
            let fits_cur = self.scratch.hot_cold.hot_bytes + leaf_hot_est <= crate::emitter::CHUNK_HOT_CAP
                && self.scratch.hot_cold.cold_bytes + leaf_cold_est <= crate::emitter::CHUNK_COLD_CAP
                && self.scratch.hot_cold.hot_bytes
                    + self.scratch.hot_cold.cold_bytes
                    + leaf_hot_est
                    + leaf_cold_est
                    <= crate::emitter::CHUNK_TOTAL_CAP;
            if self.scratch.hot_cold.hot_bytes > 0 && !fits_cur {
                self.scratch.flush_cold_chunk(self.obj);
            }
            if self.scratch.hot_cold.hot_bytes == 0 {
                self.obj.align(4096);
            }
        }
        let hot_start = self.obj.cur_offset();
        self.obj.align(4);
        let fast_sym_name = fast_execute_symbol(fn_entry);
        let mangled_name = mangle_execute_symbol(&self.func.symbol);
        let body_sym_name = if self.omit_cpp_wrapper { &fast_sym_name } else { &mangled_name };
        let body_sym = self.obj.define_func_sym(body_sym_name, true);
        self.obj.cfi_startproc();

        let ctx_reg: u32 = if self.omit_cpp_wrapper { 20 } else { 1 };
        let state_reg: u32 = if self.omit_cpp_wrapper { 21 } else { 2 };

        let blk_lbl = self.obj.new_label();
        let blim_lbl = self.obj.new_label();

        if self.omit_cpp_wrapper {
            self.obj.bind(blk_lbl);
            self.obj.cbz_lbl(0, 4, blim_lbl);
            self.obj.sub_w_imm(4, 4, 1);
        } else {
            let err_lbl = self.obj.new_label();
            self.obj.load_u32(9, fn_entry);
            self.obj.cmp_w(3, 9);
            self.obj.b_cond_lbl(CC_NE, err_lbl);
            self.obj.ldr_w(4, 1, OFF_CTX_BLOCKS_REM);
            self.obj.bind(blk_lbl);
            self.obj.cbz_lbl(0, 4, blim_lbl);
            self.obj.sub_w_imm(4, 4, 1);

            self.scratch.cold.bind(err_lbl);
            self.scratch.cold.mov_w(9, 3);
            self.scratch.cold.movz_x(0, 5, 0);
            self.scratch.cold.orr_x_lsl(0, 0, 9, 32);
            self.scratch.cold.mov_x(1, XZR);
            self.scratch.cold.ret();
        }

        // BlockLimit cold stub (CL-1b: tail-call shared `ShardHelper::Blim` under fast ABI -> 8 B vs 44 B)
        self.scratch.cold.bind(blim_lbl);
        if self.omit_cpp_wrapper {
            let hi16 = ((fn_entry >> 16) & 0xFFFF) as u16;
            let sh_lbl = if hi16 != 0 {
                self.scratch.helpers.get_or_alloc_hi16(self.obj, ShardHelper::Blim, hi16)
            } else {
                self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Blim)
            };
            self.scratch.cold.movz_w(3, fn_entry & 0xFFFF, 0);
            self.scratch.cold.b_lbl(sh_lbl);
        } else {
            self.scratch.cold.str_w(WZR, ctx_reg, OFF_CTX_BLOCKS_REM);
            self.scratch.cold.ldr_x(9, ctx_reg, OFF_CTX_STATS);
            self.scratch.cold.ldr_x(10, 9, OFF_STATS_BLOCK_LIMIT_EXITS);
            self.scratch.cold.add_x_imm(10, 10, 1);
            self.scratch.cold.str_x(10, 9, OFF_STATS_BLOCK_LIMIT_EXITS);
            self.scratch.cold.load_u32(10, fn_entry);
            self.scratch.cold.movz_x(0, 3, 0);
            self.scratch.cold.orr_x_lsl(0, 0, 10, 32);
            self.scratch.cold.mov_x(1, XZR);
            self.scratch.cold.ret();
        }

        // Optional block entry hook
        if self.ctx.cfg.block_entry_hooks {
            let hook_lbl = self.obj.new_label();
            let hook_done = self.obj.new_label();
            let (word_off, bit_pos) = bit_index_for_pc(fn_entry);
            if self.omit_cpp_wrapper && abi_v4 {
                self.obj.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                self.obj.ldr_x(9, 9, OFF_CTX_BLOCK_GATE);
            } else {
                self.obj.ldr_x(9, ctx_reg, OFF_CTX_BLOCK_GATE);
            }
            self.obj.cbz_lbl(1, 9, hook_done);
            self.obj.ldr_x(10, 9, word_off);
            self.obj.tbz_lbl(10, bit_pos as u32, hook_done);
            self.obj.b_lbl(hook_lbl);
            self.obj.bind(hook_done);

            let run_hook = self.scratch.intern_sym(
                self.obj,
                if abi_v4 { "sm3dl_asm_v4_run_block_hook" } else { "sm3dl_asm_run_block_hook" },
            );
            self.scratch.cold.bind(hook_lbl);
            self.scratch.cold.cfi_remember_state();
            if self.omit_cpp_wrapper {
                if abi_v4 {
                    self.scratch.cold.stp_x_pre(FP, LR, SP, -16);
                    self.scratch.cold.cfi_def_cfa_offset(16);
                    self.scratch.cold.cfi_offset(29, -16);
                    self.scratch.cold.cfi_offset(30, -8);
                    self.scratch.cold.mov_sp(FP, SP);
                    self.scratch.cold.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    self.scratch.cold.str_w(4, 9, OFF_CTX_BLOCKS_REM);
                    self.scratch.cold.mov_x(0, 21);
                    self.scratch.cold.load_u32(1, fn_entry);
                    self.scratch.cold.bl_sym(run_hook);
                    self.scratch.cold.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    self.scratch.cold.ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
                    self.scratch.cold.ldp_x_post(FP, LR, SP, 16);
                    self.scratch.cold.cfi_def_cfa_offset(0);
                } else {
                    self.scratch.cold.stp_x_pre(FP, LR, SP, -32);
                    self.scratch.cold.cfi_def_cfa_offset(32);
                    self.scratch.cold.cfi_offset(29, -32);
                    self.scratch.cold.cfi_offset(30, -24);
                    self.scratch.cold.mov_sp(FP, SP);
                    self.scratch.cold.str_x(23, SP, 16);
                    self.scratch.cold.str_w(4, 20, OFF_CTX_BLOCKS_REM);
                    self.scratch.cold.add_x_imm(1, SP, 16);
                    self.scratch.cold.mov_x(0, 20);
                    self.scratch.cold.mov_x(2, 21);
                    self.scratch.cold.load_u32(3, fn_entry);
                    self.scratch.cold.bl_sym(run_hook);
                    self.scratch.cold.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
                    self.scratch.cold.ldp_x_post(FP, LR, SP, 32);
                    self.scratch.cold.cfi_def_cfa_offset(0);
                }
            } else {
                self.scratch.cold.stp_x_pre(FP, LR, SP, -48);
                self.scratch.cold.cfi_def_cfa_offset(48);
                self.scratch.cold.cfi_offset(29, -48);
                self.scratch.cold.cfi_offset(30, -40);
                self.scratch.cold.mov_sp(FP, SP);
                self.scratch.cold.stp_x(0, 1, SP, 16);
                self.scratch.cold.str_x(2, SP, 32);
                self.scratch.cold.str_w(4, 1, OFF_CTX_BLOCKS_REM);
                if abi_v4 {
                    self.scratch.cold.mov_x(0, 2);
                    self.scratch.cold.load_u32(1, fn_entry);
                } else {
                    self.scratch.cold.mov_x(9, 0);
                    self.scratch.cold.mov_x(0, 1);
                    self.scratch.cold.mov_x(1, 9);
                    self.scratch.cold.load_u32(3, fn_entry);
                }
                self.scratch.cold.bl_sym(run_hook);
                self.scratch.cold.ldp_x(0, 1, SP, 16);
                self.scratch.cold.ldr_x(2, SP, 32);
                self.scratch.cold.ldr_w(4, 1, OFF_CTX_BLOCKS_REM);
                self.scratch.cold.ldp_x_post(FP, LR, SP, 48);
                self.scratch.cold.cfi_def_cfa_offset(0);
            }
            self.scratch.cold.b_lbl(hook_done);
            self.scratch.cold.cfi_restore_state();
        }

        if !pinned_fast {
            if has_vfp && !abi_v4 {
                self.obj.ldr_x(8, 0, 0);
            }
            if has_mem_write {
                self.obj.ldr_x(5, ctx_reg, OFF_CTX_MEMORY);
                if abi_v4 {
                    self.obj.ldr_x(6, state_reg, OFF_V4_RUNSTATE_WRITE_TABLE);
                } else {
                    self.obj.add_x_imm(6, 5, OFF_MEM_FAST_GROUPS as u32);
                }
            } else if has_mem_read {
                self.obj.ldr_x(5, ctx_reg, OFF_CTX_MEMORY);
                self.obj.ldr_x(5, 5, OFF_MEM_FLAT_READ as u32);
            }
        }
        if entry_load_mask != 0 {
            emit_leaf_state_ops(self.obj, state_reg, &cache_map, entry_load_mask, true);
        }

        let mut dirty_cached: u16 = 0;
        let mut last_reg: Option<u8> = None;

        let last_mem_idx = mem_indices.last().copied();
        let last_vfp_idx = coalesced.iter().enumerate().rev().find(|(_, o)| o.is_vfp()).map(|(i, _)| i);
        let save_x20_x21 = !self.omit_cpp_wrapper;
        let cfs: i32 = if save_x20_x21 {
            if preserve_x0 { 48 } else { 32 }
        } else if preserve_x0 {
            32
        } else {
            16
        };
        let x0_spill_off: u32 = if save_x20_x21 { 32 } else { 16 };

        for (op_idx, item) in coalesced.iter().enumerate() {
            if !item.is_mem() {
                emit_leaf_non_mem_op(
                    self.obj,
                    item,
                    state_reg,
                    guest_reg,
                    &cache_map,
                    &mut dirty_cached,
                    &mut last_reg,
                );
                continue;
            }
            match item {
                LeafOp::Load { rd, rn, pc, .. }
                | LeafOp::LoadReg { rd, rn, pc, .. }
                | LeafOp::Vload { lane: rd, rn, pc, .. } => {
                    let is_vfp_ld = matches!(item, LeafOp::Vload { .. });
                    let (size, signed, off, pre, wb) = match item {
                        LeafOp::Load { size, signed, off, pre, wb, .. } => (*size, *signed, *off, *pre, *wb),
                        LeafOp::LoadReg { size, .. } => (*size, false, 0i32, true, false),
                        LeafOp::Vload { off, .. } => (4u8, false, *off, true, false),
                        _ => unreachable!(),
                    };
                    let sh = if abi_v4 {
                        match (size, pinned_fast) {
                            (1, true) => ShardHelper::TryRd8Fast,
                            (2, true) => ShardHelper::TryRd16Fast,
                            (_, true) => ShardHelper::TryRd32Fast,
                            (1, false) => ShardHelper::TryRd8,
                            (2, false) => ShardHelper::TryRd16,
                            (_, false) => ShardHelper::TryRd32,
                        }
                    } else {
                        match size {
                            1 => ShardHelper::Rd8,
                            2 => ShardHelper::Rd16,
                            _ => ShardHelper::Rd32,
                        }
                    };
                    let rmw = rmw_roles[op_idx];
                    let slow_lbl = match rmw {
                        Some(RmwRole::Use { slow_lbl, .. }) => slow_lbl,
                        _ => self.obj.new_label(),
                    };
                    let done_lbl = self.obj.new_label();
                    let fault_ret_lbl = self.obj.new_label();
                    let dirty_before = dirty_cached;
                    let rmw_next = rmw.and_then(|r| r.next_link());

                    let mut cold_addr_w = 13u32;
                    if let Some(role) = rmw {
                        let comb_min = match role {
                            RmwRole::Seed { comb_min, comb_span, .. } => {
                                let rn_s = leaf_reg_or_load(self.obj, state_reg, &cache_map, last_reg, 13, *rn);
                                let addr_w = if comb_min > 0 { self.obj.add_w_imm(13, rn_s, comb_min as u32); 13 }
                                else if comb_min < 0 { self.obj.sub_w_imm(13, rn_s, (-comb_min) as u32); 13 }
                                else { rn_s };
                                emit_frameless_write_check(self.obj, fgroups_reg, addr_w, comb_span, slow_lbl);
                                self.obj.add_x_uxtw(12, 12, 11, 0);
                                comb_min
                            }
                            RmwRole::Use { comb_min, .. } => comb_min,
                        };
                        let rel = (off - comb_min) as u32;
                        if is_vfp_ld {
                            self.obj.ldr_w(9, 12, rel);
                            self.obj.str_w(9, guest_reg, OFF_GUEST_VFP + (*rd as u32) * 4);
                        } else {
                            let d = cache_map[*rd as usize].map_or(9, |h| h as u32);
                            match (size, signed) {
                                (1, false) => self.obj.ldrb(d, 12, rel),
                                (1, true) => self.obj.ldrsb_w(d, 12, rel),
                                (2, false) => self.obj.ldrh(d, 12, rel),
                                (2, true) => self.obj.ldrsh_w(d, 12, rel),
                                _ => self.obj.ldr_w(d, 12, rel),
                            }
                            leaf_commit_reg(self.obj, state_reg, &cache_map, &mut dirty_cached, &mut last_reg, d, *rd);
                        }
                    } else {
                        let addr_w = if let LeafOp::LoadReg { rm, add, stype, amount, .. } = item {
                            let rn_s = leaf_reg_or_load(self.obj, state_reg, &cache_map, last_reg, 10, *rn);
                            let rm_s = leaf_reg_or_load(self.obj, state_reg, &cache_map, last_reg, 11, *rm);
                            emit_leaf_reg_addr(self.obj, rn_s, rm_s, *add, *stype, *amount);
                            13
                        } else {
                            let rn_s = leaf_reg_or_load(self.obj, state_reg, &cache_map, last_reg, 13, *rn);
                            if pre && off > 0 { self.obj.add_w_imm(13, rn_s, off as u32); 13 }
                            else if pre && off < 0 { self.obj.sub_w_imm(13, rn_s, (-off) as u32); 13 }
                            else if wb && !pre && (rn_s == 9 || (!is_vfp_ld && rd == rn)) {
                                self.obj.mov_w(13, rn_s);
                                13
                            } else {
                                rn_s
                            }
                        };
                        cold_addr_w = addr_w;

                        emit_frameless_read_check(self.obj, pinned_fast, has_mem_write, addr_w, size as u32, slow_lbl, abi_v4);
                        if is_vfp_ld {
                            self.obj.ldr_w_uxtw(9, 11, addr_w);
                            self.obj.str_w(9, guest_reg, OFF_GUEST_VFP + (*rd as u32) * 4);
                            last_reg = None;
                        } else {
                            let d = cache_map[*rd as usize].map_or(9, |h| h as u32);
                            match (size, signed) {
                                (1, false) => self.obj.ldrb_uxtw(d, 11, addr_w),
                                (1, true) => self.obj.ldrsb_w_uxtw(d, 11, addr_w),
                                (2, false) => self.obj.ldrh_uxtw(d, 11, addr_w),
                                (2, true) => self.obj.ldrsh_w_uxtw(d, 11, addr_w),
                                _ => self.obj.ldr_w_uxtw(d, 11, addr_w),
                            }
                            leaf_commit_reg(self.obj, state_reg, &cache_map, &mut dirty_cached, &mut last_reg, d, *rd);
                        }
                        if wb {
                            if pre {
                                leaf_commit_reg(self.obj, state_reg, &cache_map, &mut dirty_cached, &mut last_reg, addr_w, *rn);
                            } else {
                                let d_rn = cache_map[*rn as usize].map_or(10, |h| h as u32);
                                if off > 0 { self.obj.add_w_imm(d_rn, addr_w, off as u32); }
                                else if off < 0 { self.obj.sub_w_imm(d_rn, addr_w, (-off) as u32); }
                                else if d_rn != addr_w { self.obj.mov_w(d_rn, addr_w); }
                                leaf_commit_reg(self.obj, state_reg, &cache_map, &mut dirty_cached, &mut last_reg, d_rn, *rn);
                            }
                        }
                    }
                    if rmw_next.is_none() {
                        self.obj.bind(done_lbl);
                    }

                    // Cold slow load (with preserve_x0 fix: store w0 BEFORE mov x0, x10!)
                    self.scratch.cold.bind(slow_lbl);
                    if dirty_before != 0 {
                        emit_leaf_state_ops(&mut self.scratch.cold, state_reg, &cache_map, dirty_before, false);
                    }
                    emit_leaf_cold_enter(&mut self.scratch.cold, cfs, preserve_x0, save_x20_x21, x0_spill_off);
                    if save_x20_x21 {
                        self.scratch.cold.mov_x(20, 1);
                        self.scratch.cold.mov_x(21, 2);
                    }
                    if rmw.is_some() {
                        emit_leaf_cold_rn_addr(&mut self.scratch.cold, *rn, off);
                    } else {
                        self.scratch.cold.mov_w(1, cold_addr_w);
                    }
                    self.emit_leaf_shard_mem_call(sh, *pc);
                    if save_x20_x21 {
                        self.scratch.cold.mov_x(9, 20);
                        self.scratch.cold.mov_x(2, 21);
                    }
                    if preserve_x0 { self.scratch.cold.ldr_x(10, SP, x0_spill_off); }
                    emit_leaf_cold_leave(&mut self.scratch.cold, cfs, save_x20_x21);
                    self.scratch.cold.cbnz_lbl(0, 12, fault_ret_lbl);
                    if save_x20_x21 {
                        self.scratch.cold.mov_x(1, 9);
                    }
                    if signed {
                        if size == 1 { self.scratch.cold.sxtb_w(0, 0); }
                        else { self.scratch.cold.sxth_w(0, 0); }
                    }
                    if is_vfp_ld {
                        if !pinned_fast && !abi_v4 {
                            self.scratch.cold.ldr_x(8, 10, 0);
                        }
                        self.scratch.cold.str_w(0, guest_reg, OFF_GUEST_VFP + (*rd as u32) * 4);
                    } else {
                        self.scratch.cold.str_w(0, state_reg, OFF_STATE_R + (*rd as u32) * 4);
                        if cache_map[*rd as usize].is_none() {
                            self.scratch.cold.mov_w(9, 0);
                        }
                    }
                    // Restore x0 AFTER storing w0!
                    if preserve_x0 { self.scratch.cold.mov_x(0, 10); }
                    if wb {
                        self.scratch.cold.ldr_w(10, state_reg, OFF_STATE_R + (*rn as u32) * 4);
                        if off > 0 { self.scratch.cold.add_w_imm(10, 10, off as u32); }
                        else if off < 0 { self.scratch.cold.sub_w_imm(10, 10, (-off) as u32); }
                        self.scratch.cold.str_w(10, state_reg, OFF_STATE_R + (*rn as u32) * 4);
                    }
                    emit_leaf_cold_reload(
                        &mut self.scratch.cold, pinned_fast, ctx_reg, state_reg, op_idx, last_mem_idx, last_vfp_idx,
                        has_mem_write, has_vfp, &cache_map, all_cached_mask, abi_v4,
                    );
                    emit_rmw_cold_continue(
                        &mut self.scratch.cold,
                        &coalesced,
                        op_idx,
                        rmw_next,
                        done_lbl,
                        state_reg,
                        guest_reg,
                        &cache_map,
                    );
                    self.scratch.cold.bind(fault_ret_lbl);
                    self.scratch.cold.ret();
                    self.scratch.cold.cfi_restore_state();
                    last_reg = if is_vfp_ld || cache_map[*rd as usize].is_some() { None } else { Some(*rd) };
                }
                LeafOp::Load64 { is_vfp, rd_or_lane, rn, off, pc } => {
                    let rmw = rmw_roles[op_idx];
                    let slow_lbl = match rmw {
                        Some(RmwRole::Use { slow_lbl, .. }) => slow_lbl,
                        _ => self.obj.new_label(),
                    };
                    let done_lbl = self.obj.new_label();
                    let fault_ret_lbl = self.obj.new_label();
                    let dirty_before = dirty_cached;
                    let rmw_next = rmw.and_then(|r| r.next_link());

                    let mut cold_addr_w = 13u32;
                    if let Some(role) = rmw {
                        let comb_min = match role {
                            RmwRole::Seed { comb_min, comb_span, .. } => {
                                let rn_s = leaf_reg_or_load(self.obj, state_reg, &cache_map, last_reg, 13, *rn);
                                let addr_w = if comb_min > 0 { self.obj.add_w_imm(13, rn_s, comb_min as u32); 13 }
                                else if comb_min < 0 { self.obj.sub_w_imm(13, rn_s, (-comb_min) as u32); 13 }
                                else { rn_s };
                                emit_frameless_write_check(self.obj, fgroups_reg, addr_w, comb_span, slow_lbl);
                                self.obj.add_x_uxtw(12, 12, 11, 0);
                                comb_min
                            }
                            RmwRole::Use { comb_min, .. } => comb_min,
                        };
                        self.obj.ldr_x(9, 12, (*off - comb_min) as u32);
                    } else {
                        let rn_s = leaf_reg_or_load(self.obj, state_reg, &cache_map, last_reg, 13, *rn);
                        let addr_w = if *off > 0 { self.obj.add_w_imm(13, rn_s, *off as u32); 13 }
                        else if *off < 0 { self.obj.sub_w_imm(13, rn_s, (-*off) as u32); 13 }
                        else { rn_s };
                        cold_addr_w = addr_w;

                        emit_frameless_read_check(self.obj, pinned_fast, has_mem_write, addr_w, 8, slow_lbl, abi_v4);
                        self.obj.ldr_x_uxtw(9, 11, addr_w);
                    }
                    if *is_vfp {
                        self.obj.stur_x(9, guest_reg, (OFF_GUEST_VFP + (*rd_or_lane as u32) * 4) as i32);
                    } else {
                        self.obj.lsr_x_imm(10, 9, 32);
                        leaf_commit_reg(self.obj, state_reg, &cache_map, &mut dirty_cached, &mut last_reg, 9, *rd_or_lane);
                        leaf_commit_reg(self.obj, state_reg, &cache_map, &mut dirty_cached, &mut last_reg, 10, *rd_or_lane + 1);
                    }
                    if rmw_next.is_none() {
                        self.obj.bind(done_lbl);
                    }

                    self.scratch.cold.bind(slow_lbl);
                    if dirty_before != 0 {
                        emit_leaf_state_ops(&mut self.scratch.cold, state_reg, &cache_map, dirty_before, false);
                    }
                    emit_leaf_cold_enter(&mut self.scratch.cold, cfs, preserve_x0, save_x20_x21, x0_spill_off);
                    if save_x20_x21 {
                        self.scratch.cold.mov_x(20, 1);
                        self.scratch.cold.mov_x(21, 2);
                    }
                    if rmw.is_some() {
                        emit_leaf_cold_rn_addr(&mut self.scratch.cold, *rn, *off);
                    } else {
                        self.scratch.cold.mov_w(1, cold_addr_w);
                    }
                    self.emit_leaf_shard_mem_call(ShardHelper::Rd64, *pc);
                    if save_x20_x21 {
                        self.scratch.cold.mov_x(9, 20);
                        self.scratch.cold.mov_x(2, 21);
                    }
                    if preserve_x0 { self.scratch.cold.ldr_x(10, SP, x0_spill_off); }
                    emit_leaf_cold_leave(&mut self.scratch.cold, cfs, save_x20_x21);
                    self.scratch.cold.cbnz_lbl(0, 12, fault_ret_lbl);
                    if save_x20_x21 {
                        self.scratch.cold.mov_x(1, 9);
                    }
                    if *is_vfp {
                        if !pinned_fast && !abi_v4 {
                            self.scratch.cold.ldr_x(8, 10, 0);
                        }
                        self.scratch.cold.stur_x(0, guest_reg, (OFF_GUEST_VFP + (*rd_or_lane as u32) * 4) as i32);
                    } else {
                        self.scratch.cold.str_w(0, state_reg, OFF_STATE_R + (*rd_or_lane as u32) * 4);
                        self.scratch.cold.lsr_x_imm(11, 0, 32);
                        self.scratch.cold.str_w(11, state_reg, OFF_STATE_R + ((*rd_or_lane + 1) as u32) * 4);
                    }
                    if preserve_x0 { self.scratch.cold.mov_x(0, 10); }
                    emit_leaf_cold_reload(
                        &mut self.scratch.cold, pinned_fast, ctx_reg, state_reg, op_idx, last_mem_idx, last_vfp_idx,
                        has_mem_write, has_vfp, &cache_map, all_cached_mask, abi_v4,
                    );
                    emit_rmw_cold_continue(
                        &mut self.scratch.cold,
                        &coalesced,
                        op_idx,
                        rmw_next,
                        done_lbl,
                        state_reg,
                        guest_reg,
                        &cache_map,
                    );
                    self.scratch.cold.bind(fault_ret_lbl);
                    self.scratch.cold.ret();
                    self.scratch.cold.cfi_restore_state();
                    last_reg = None;
                }
                LeafOp::Store { rd, rn, pc, .. }
                | LeafOp::StoreReg { rd, rn, pc, .. }
                | LeafOp::Vstore { lane: rd, rn, pc, .. } => {
                    let is_vfp_st = matches!(item, LeafOp::Vstore { .. });
                    let (size, off, pre, wb) = match item {
                        LeafOp::Store { size, off, pre, wb, .. } => (*size, *off, *pre, *wb),
                        LeafOp::StoreReg { size, .. } => (*size, 0i32, true, false),
                        LeafOp::Vstore { off, .. } => (4u8, *off, true, false),
                        _ => unreachable!(),
                    };
                    let sh = match size {
                        1 => ShardHelper::Wr8,
                        2 => ShardHelper::Wr16,
                        _ => ShardHelper::Wr32,
                    };
                    let rmw = rmw_roles[op_idx];
                    let slow_lbl = match rmw {
                        Some(RmwRole::Use { slow_lbl, .. }) => slow_lbl,
                        _ => self.obj.new_label(),
                    };
                    let done_lbl = self.obj.new_label();
                    let fault_ret_lbl = self.obj.new_label();
                    let dirty_before = dirty_cached;
                    let rmw_next = rmw.and_then(|r| r.next_link());

                    let val_s = if is_vfp_st {
                        self.obj.ldr_w(14, guest_reg, OFF_GUEST_VFP + (*rd as u32) * 4);
                        14
                    } else if let Some(h) = cache_map[*rd as usize] {
                        h as u32
                    } else {
                        leaf_load_reg(self.obj, state_reg, &cache_map, last_reg, 14, *rd);
                        14
                    };
                    let mut cold_addr_w = 13u32;
                    if let Some(role) = rmw {
                        let comb_min = match role {
                            RmwRole::Seed { comb_min, comb_span, .. } => {
                                let rn_s = leaf_reg_or_load(self.obj, state_reg, &cache_map, last_reg, 13, *rn);
                                let addr_w = if comb_min > 0 { self.obj.add_w_imm(13, rn_s, comb_min as u32); 13 }
                                else if comb_min < 0 { self.obj.sub_w_imm(13, rn_s, (-comb_min) as u32); 13 }
                                else { rn_s };
                                emit_frameless_write_check(self.obj, fgroups_reg, addr_w, comb_span, slow_lbl);
                                self.obj.add_x_uxtw(12, 12, 11, 0);
                                comb_min
                            }
                            RmwRole::Use { comb_min, .. } => comb_min,
                        };
                        let rel = (off - comb_min) as u32;
                        match size {
                            1 => self.obj.strb(val_s, 12, rel),
                            2 => self.obj.strh(val_s, 12, rel),
                            _ => self.obj.str_w(val_s, 12, rel),
                        }
                        let gcnt = role.gen_count();
                        if gcnt > 0 {
                            let gen_done = if rmw_next.is_none() { done_lbl } else { self.obj.new_label() };
                            emit_frameless_gen_update(self.obj, &mut self.scratch.cold, pinned_fast, gcnt, gen_done);
                        } else if rmw_next.is_none() {
                            self.obj.bind(done_lbl);
                        }
                    } else {
                        let addr_w = if let LeafOp::StoreReg { rm, add, stype, amount, .. } = item {
                            let rn_s = leaf_reg_or_load(self.obj, state_reg, &cache_map, last_reg, 10, *rn);
                            let rm_s = leaf_reg_or_load(self.obj, state_reg, &cache_map, last_reg, 11, *rm);
                            emit_leaf_reg_addr(self.obj, rn_s, rm_s, *add, *stype, *amount);
                            13
                        } else {
                            let rn_s = leaf_reg_or_load(self.obj, state_reg, &cache_map, last_reg, 13, *rn);
                            if pre && off > 0 { self.obj.add_w_imm(13, rn_s, off as u32); 13 }
                            else if pre && off < 0 { self.obj.sub_w_imm(13, rn_s, (-off) as u32); 13 }
                            else { rn_s }
                        };
                        cold_addr_w = addr_w;

                        emit_frameless_write_check(self.obj, fgroups_reg, addr_w, size as u32, slow_lbl);
                        match size {
                            1 => self.obj.strb_uxtw(val_s, 12, 11),
                            2 => self.obj.strh_uxtw(val_s, 12, 11),
                            _ => self.obj.str_w_uxtw(val_s, 12, 11),
                        }
                        let wrap_done = if wb { self.obj.new_label() } else { done_lbl };
                        emit_frameless_gen_update(self.obj, &mut self.scratch.cold, pinned_fast, 1, wrap_done);
                        if wb {
                            let d_rn = cache_map[*rn as usize].map_or(9, |h| h as u32);
                            if pre {
                                if d_rn != addr_w { self.obj.mov_w(d_rn, addr_w); }
                            } else if off > 0 {
                                self.obj.add_w_imm(d_rn, addr_w, off as u32);
                            } else if off < 0 {
                                self.obj.sub_w_imm(d_rn, addr_w, (-off) as u32);
                            } else if d_rn != addr_w {
                                self.obj.mov_w(d_rn, addr_w);
                            }
                            leaf_commit_reg(self.obj, state_reg, &cache_map, &mut dirty_cached, &mut last_reg, d_rn, *rn);
                            self.obj.bind(done_lbl);
                        }
                    }

                    self.scratch.cold.bind(slow_lbl);
                    if dirty_before != 0 {
                        emit_leaf_state_ops(&mut self.scratch.cold, state_reg, &cache_map, dirty_before, false);
                    }
                    emit_leaf_cold_enter(&mut self.scratch.cold, cfs, preserve_x0, save_x20_x21, x0_spill_off);
                    if save_x20_x21 {
                        self.scratch.cold.mov_x(20, 1);
                        self.scratch.cold.mov_x(21, 2);
                    }
                    if rmw.is_some() {
                        emit_leaf_cold_rn_addr(&mut self.scratch.cold, *rn, off);
                        if is_vfp_st {
                            if abi_v4 {
                                self.scratch.cold.ldr_w(2, 21, OFF_GUEST_VFP + (*rd as u32) * 4);
                            } else if pinned_fast {
                                self.scratch.cold.ldr_w(2, 23, OFF_GUEST_VFP + (*rd as u32) * 4);
                            } else {
                                self.scratch.cold.ldr_x(9, SP, x0_spill_off);
                                self.scratch.cold.ldr_x(9, 9, 0);
                                self.scratch.cold.ldr_w(2, 9, OFF_GUEST_VFP + (*rd as u32) * 4);
                            }
                        } else {
                            self.scratch.cold.ldr_w(2, 21, OFF_STATE_R + (*rd as u32) * 4);
                        }
                    } else {
                        self.scratch.cold.mov_w(1, cold_addr_w);
                        self.scratch.cold.mov_w(2, val_s);
                    }
                    self.emit_leaf_shard_mem_call(sh, *pc);
                    if save_x20_x21 {
                        self.scratch.cold.mov_x(9, 20);
                        self.scratch.cold.mov_x(2, 21);
                    }
                    if preserve_x0 { self.scratch.cold.ldr_x(10, SP, x0_spill_off); }
                    emit_leaf_cold_leave(&mut self.scratch.cold, cfs, save_x20_x21);
                    self.scratch.cold.cbnz_lbl(0, 12, fault_ret_lbl);
                    if save_x20_x21 {
                        self.scratch.cold.mov_x(1, 9);
                    }
                    if preserve_x0 { self.scratch.cold.mov_x(0, 10); }
                    if wb {
                        self.scratch.cold.ldr_w(9, state_reg, OFF_STATE_R + (*rn as u32) * 4);
                        if off > 0 { self.scratch.cold.add_w_imm(9, 9, off as u32); }
                        else if off < 0 { self.scratch.cold.sub_w_imm(9, 9, (-off) as u32); }
                        self.scratch.cold.str_w(9, state_reg, OFF_STATE_R + (*rn as u32) * 4);
                    }
                    emit_leaf_cold_reload(
                        &mut self.scratch.cold, pinned_fast, ctx_reg, state_reg, op_idx, last_mem_idx, last_vfp_idx,
                        has_mem_write, has_vfp, &cache_map, all_cached_mask, abi_v4,
                    );
                    emit_rmw_cold_continue(
                        &mut self.scratch.cold,
                        &coalesced,
                        op_idx,
                        rmw_next,
                        done_lbl,
                        state_reg,
                        guest_reg,
                        &cache_map,
                    );
                    self.scratch.cold.bind(fault_ret_lbl);
                    self.scratch.cold.ret();
                    self.scratch.cold.cfi_restore_state();
                    last_reg = if wb && cache_map[*rn as usize].is_none() { Some(*rn) } else { None };
                }
                LeafOp::Store64 { is_vfp, rd_or_lane, rn, off, pc } => {
                    let rmw = rmw_roles[op_idx];
                    let slow_lbl = match rmw {
                        Some(RmwRole::Use { slow_lbl, .. }) => slow_lbl,
                        _ => self.obj.new_label(),
                    };
                    let done_lbl = self.obj.new_label();
                    let fault_ret_lbl = self.obj.new_label();
                    let dirty_before = dirty_cached;
                    let rmw_next = rmw.and_then(|r| r.next_link());

                    if *is_vfp {
                        self.obj.ldur_x(14, guest_reg, (OFF_GUEST_VFP + (*rd_or_lane as u32) * 4) as i32);
                    } else {
                        let lo_s = leaf_reg_or_load(self.obj, state_reg, &cache_map, last_reg, 10, *rd_or_lane);
                        let hi_s = leaf_reg_or_load(self.obj, state_reg, &cache_map, last_reg, 11, *rd_or_lane + 1);
                        self.obj.orr_x_lsl(14, lo_s, hi_s, 32);
                    }
                    let mut cold_addr_w = 13u32;
                    if let Some(role) = rmw {
                        let comb_min = match role {
                            RmwRole::Seed { comb_min, comb_span, .. } => {
                                let rn_s = leaf_reg_or_load(self.obj, state_reg, &cache_map, last_reg, 13, *rn);
                                let addr_w = if comb_min > 0 { self.obj.add_w_imm(13, rn_s, comb_min as u32); 13 }
                                else if comb_min < 0 { self.obj.sub_w_imm(13, rn_s, (-comb_min) as u32); 13 }
                                else { rn_s };
                                emit_frameless_write_check(self.obj, fgroups_reg, addr_w, comb_span, slow_lbl);
                                self.obj.add_x_uxtw(12, 12, 11, 0);
                                comb_min
                            }
                            RmwRole::Use { comb_min, .. } => comb_min,
                        };
                        self.obj.str_x(14, 12, (*off - comb_min) as u32);
                        let gcnt = role.gen_count();
                        if gcnt > 0 {
                            let gen_done = if rmw_next.is_none() { done_lbl } else { self.obj.new_label() };
                            emit_frameless_gen_update(self.obj, &mut self.scratch.cold, pinned_fast, gcnt, gen_done);
                        } else if rmw_next.is_none() {
                            self.obj.bind(done_lbl);
                        }
                    } else {
                        let rn_s = leaf_reg_or_load(self.obj, state_reg, &cache_map, last_reg, 13, *rn);
                        let addr_w = if *off > 0 { self.obj.add_w_imm(13, rn_s, *off as u32); 13 }
                        else if *off < 0 { self.obj.sub_w_imm(13, rn_s, (-*off) as u32); 13 }
                        else { rn_s };
                        cold_addr_w = addr_w;

                        emit_frameless_write_check(self.obj, fgroups_reg, addr_w, 8, slow_lbl);
                        self.obj.str_x_uxtw(14, 12, 11);
                        emit_frameless_gen_update(self.obj, &mut self.scratch.cold, pinned_fast, 1, done_lbl);
                    }

                    self.scratch.cold.bind(slow_lbl);
                    if dirty_before != 0 {
                        emit_leaf_state_ops(&mut self.scratch.cold, state_reg, &cache_map, dirty_before, false);
                    }
                    emit_leaf_cold_enter(&mut self.scratch.cold, cfs, preserve_x0, save_x20_x21, x0_spill_off);
                    if save_x20_x21 {
                        self.scratch.cold.mov_x(20, 1);
                        self.scratch.cold.mov_x(21, 2);
                    }
                    if rmw.is_some() {
                        emit_leaf_cold_rn_addr(&mut self.scratch.cold, *rn, *off);
                        if *is_vfp {
                            let voff = (OFF_GUEST_VFP + (*rd_or_lane as u32) * 4) as i32;
                            if abi_v4 {
                                self.scratch.cold.ldur_x(2, 21, voff);
                            } else if pinned_fast {
                                self.scratch.cold.ldur_x(2, 23, voff);
                            } else {
                                self.scratch.cold.ldr_x(9, SP, x0_spill_off);
                                self.scratch.cold.ldr_x(9, 9, 0);
                                self.scratch.cold.ldur_x(2, 9, voff);
                            }
                        } else {
                            self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (*rd_or_lane as u32) * 4);
                            self.scratch.cold.ldr_w(10, 21, OFF_STATE_R + ((*rd_or_lane + 1) as u32) * 4);
                            self.scratch.cold.orr_x_lsl(2, 9, 10, 32);
                        }
                    } else {
                        self.scratch.cold.mov_w(1, cold_addr_w);
                        self.scratch.cold.mov_x(2, 14);
                    }
                    self.emit_leaf_shard_mem_call(ShardHelper::Wr64, *pc);
                    if save_x20_x21 {
                        self.scratch.cold.mov_x(9, 20);
                        self.scratch.cold.mov_x(2, 21);
                    }
                    if preserve_x0 { self.scratch.cold.ldr_x(10, SP, x0_spill_off); }
                    emit_leaf_cold_leave(&mut self.scratch.cold, cfs, save_x20_x21);
                    self.scratch.cold.cbnz_lbl(0, 12, fault_ret_lbl);
                    if save_x20_x21 {
                        self.scratch.cold.mov_x(1, 9);
                    }
                    if preserve_x0 { self.scratch.cold.mov_x(0, 10); }
                    emit_leaf_cold_reload(
                        &mut self.scratch.cold, pinned_fast, ctx_reg, state_reg, op_idx, last_mem_idx, last_vfp_idx,
                        has_mem_write, has_vfp, &cache_map, all_cached_mask, abi_v4,
                    );
                    emit_rmw_cold_continue(
                        &mut self.scratch.cold,
                        &coalesced,
                        op_idx,
                        rmw_next,
                        done_lbl,
                        state_reg,
                        guest_reg,
                        &cache_map,
                    );
                    self.scratch.cold.bind(fault_ret_lbl);
                    self.scratch.cold.ret();
                    self.scratch.cold.cfi_restore_state();
                    last_reg = None;
                }
                LeafOp::CLoad { is_vfp, is_post, rn, min_off, span, items } => {
                    let rmw = rmw_roles[op_idx];
                    let slow_lbl = match rmw {
                        Some(RmwRole::Use { slow_lbl, .. }) => slow_lbl,
                        _ => self.obj.new_label(),
                    };
                    let done_lbl = self.obj.new_label();
                    let loop_done_lbl = self.obj.new_label();
                    let fault_ret_lbl = self.obj.new_label();
                    let dirty_before = dirty_cached;
                    let rmw_next = rmw.and_then(|r| r.next_link());

                    let mut post_addr_w = 13u32;
                    let base_off = match rmw {
                        Some(RmwRole::Seed { comb_min, comb_span, .. }) => {
                            let rn_s = leaf_reg_or_load(self.obj, state_reg, &cache_map, last_reg, 13, *rn);
                            let addr_w = if comb_min > 0 { self.obj.add_w_imm(13, rn_s, comb_min as u32); 13 }
                            else if comb_min < 0 { self.obj.sub_w_imm(13, rn_s, (-comb_min) as u32); 13 }
                            else { rn_s };
                            emit_frameless_write_check(self.obj, fgroups_reg, addr_w, comb_span, slow_lbl);
                            self.obj.add_x_uxtw(12, 12, 11, 0);
                            comb_min
                        }
                        Some(RmwRole::Use { comb_min, .. }) => comb_min,
                        None => {
                            let rn_s = leaf_reg_or_load(self.obj, state_reg, &cache_map, last_reg, 13, *rn);
                            let addr_w = if *min_off > 0 { self.obj.add_w_imm(13, rn_s, *min_off as u32); 13 }
                            else if *min_off < 0 { self.obj.sub_w_imm(13, rn_s, (-*min_off) as u32); 13 }
                            else if *is_post && (rn_s == 9 || (!*is_vfp && items.iter().any(|&(_, _, r)| r == *rn))) {
                                self.obj.mov_w(13, rn_s);
                                13
                            } else {
                                rn_s
                            };
                            post_addr_w = addr_w;
                            emit_frameless_read_check(self.obj, pinned_fast, has_mem_write, addr_w, *span, slow_lbl, abi_v4);
                            self.obj.add_x_uxtw(12, 11, addr_w, 0);
                            *min_off
                        }
                    };
                    let dst_base = if *is_vfp { guest_reg } else { state_reg };
                    let dst_off_base = if *is_vfp { OFF_GUEST_VFP } else { OFF_STATE_R };
                    let mut k = 0;
                    let rcount = items.len();
                    while k < rcount {
                        let (_, off0, reg0) = items[k];
                        let rel0 = (off0 - base_off) as i32;
                        if k + 1 < rcount && (items[k + 1].1 - base_off) == rel0 + 4 {
                            let reg1 = items[k + 1].2;
                            if *is_vfp {
                                self.obj.ldp_w(9, 10, 12, rel0);
                                if reg1 == reg0 + 1 {
                                    self.obj.stp_w(9, 10, dst_base, (dst_off_base + (reg0 as u32) * 4) as i32);
                                } else {
                                    self.obj.str_w(9, dst_base, dst_off_base + (reg0 as u32) * 4);
                                    self.obj.str_w(10, dst_base, dst_off_base + (reg1 as u32) * 4);
                                }
                            } else {
                                let d0 = cache_map[reg0 as usize].map_or(9, |h| h as u32);
                                let d1 = cache_map[reg1 as usize].map_or(10, |h| h as u32);
                                if d0 != d1 {
                                    self.obj.ldp_w(d0, d1, 12, rel0);
                                    if cache_map[reg0 as usize].is_none() && cache_map[reg1 as usize].is_none() && reg1 == reg0 + 1 {
                                        self.obj.stp_w(9, 10, state_reg, (OFF_STATE_R + (reg0 as u32) * 4) as i32);
                                    } else {
                                        if cache_map[reg0 as usize].is_none() {
                                            self.obj.str_w(9, state_reg, OFF_STATE_R + (reg0 as u32) * 4);
                                        }
                                        if cache_map[reg1 as usize].is_none() {
                                            self.obj.str_w(10, state_reg, OFF_STATE_R + (reg1 as u32) * 4);
                                        }
                                    }
                                } else {
                                    self.obj.ldr_w(d0, 12, (rel0 + 4) as u32);
                                }
                                if cache_map[reg0 as usize].is_some() { dirty_cached |= 1 << reg0; }
                                if cache_map[reg1 as usize].is_some() { dirty_cached |= 1 << reg1; }
                            }
                            k += 2;
                        } else {
                            if *is_vfp {
                                self.obj.ldr_w(9, 12, rel0 as u32);
                                self.obj.str_w(9, dst_base, dst_off_base + (reg0 as u32) * 4);
                            } else {
                                let d0 = cache_map[reg0 as usize].map_or(9, |h| h as u32);
                                self.obj.ldr_w(d0, 12, rel0 as u32);
                                leaf_commit_reg(self.obj, state_reg, &cache_map, &mut dirty_cached, &mut last_reg, d0, reg0);
                            }
                            k += 1;
                        }
                    }
                    if *is_post {
                        let d_rn = cache_map[*rn as usize].map_or(9, |h| h as u32);
                        self.obj.add_w_imm(d_rn, post_addr_w, *span);
                        leaf_commit_reg(self.obj, state_reg, &cache_map, &mut dirty_cached, &mut last_reg, d_rn, *rn);
                    }
                    if rmw_next.is_none() {
                        self.obj.bind(done_lbl);
                    }

                    // Cold replay
                    self.scratch.cold.bind(slow_lbl);
                    if dirty_before != 0 {
                        emit_leaf_state_ops(&mut self.scratch.cold, state_reg, &cache_map, dirty_before, false);
                    }
                    emit_leaf_cold_enter(&mut self.scratch.cold, cfs, preserve_x0, save_x20_x21, x0_spill_off);
                    if save_x20_x21 {
                        self.scratch.cold.mov_x(20, 1);
                        self.scratch.cold.mov_x(21, 2);
                    }
                    for &(pc_k, off_k, reg_k) in items {
                        self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (*rn as u32) * 4);
                        if !*is_post {
                            if off_k > 0 { self.scratch.cold.add_w_imm(1, 1, off_k as u32); }
                            else if off_k < 0 { self.scratch.cold.sub_w_imm(1, 1, (-off_k) as u32); }
                        }
                        let cld_sh = if abi_v4 {
                            if pinned_fast { ShardHelper::TryRd32Fast } else { ShardHelper::TryRd32 }
                        } else {
                            ShardHelper::Rd32
                        };
                        self.emit_leaf_shard_mem_call(cld_sh, pc_k);
                        self.scratch.cold.cbnz_lbl(0, 12, loop_done_lbl);
                        if *is_vfp {
                            if abi_v4 {
                                self.scratch.cold.str_w(0, 21, OFF_GUEST_VFP + (reg_k as u32) * 4);
                            } else if pinned_fast {
                                self.scratch.cold.str_w(0, 23, OFF_GUEST_VFP + (reg_k as u32) * 4);
                            } else {
                                self.scratch.cold.ldr_x(9, SP, x0_spill_off);
                                self.scratch.cold.ldr_x(9, 9, 0);
                                self.scratch.cold.str_w(0, 9, OFF_GUEST_VFP + (reg_k as u32) * 4);
                            }
                        } else {
                            self.scratch.cold.str_w(0, 21, OFF_STATE_R + (reg_k as u32) * 4);
                        }
                        if *is_post {
                            self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (*rn as u32) * 4);
                            self.scratch.cold.add_w_imm(9, 9, 4);
                            self.scratch.cold.str_w(9, 21, OFF_STATE_R + (*rn as u32) * 4);
                        }
                    }
                    self.scratch.cold.bind(loop_done_lbl);
                    if save_x20_x21 {
                        self.scratch.cold.mov_x(9, 20);
                        self.scratch.cold.mov_x(2, 21);
                    }
                    if preserve_x0 { self.scratch.cold.ldr_x(10, SP, x0_spill_off); }
                    emit_leaf_cold_leave(&mut self.scratch.cold, cfs, save_x20_x21);
                    self.scratch.cold.cbnz_lbl(0, 12, fault_ret_lbl);
                    if save_x20_x21 {
                        self.scratch.cold.mov_x(1, 9);
                    }
                    if preserve_x0 { self.scratch.cold.mov_x(0, 10); }
                    if *is_post && cache_map[*rn as usize].is_none() {
                        self.scratch.cold.ldr_w(9, state_reg, OFF_STATE_R + (*rn as u32) * 4);
                    }
                    emit_leaf_cold_reload(
                        &mut self.scratch.cold, pinned_fast, ctx_reg, state_reg, op_idx, last_mem_idx, last_vfp_idx,
                        has_mem_write, has_vfp, &cache_map, all_cached_mask, abi_v4,
                    );
                    emit_rmw_cold_continue(
                        &mut self.scratch.cold,
                        &coalesced,
                        op_idx,
                        rmw_next,
                        done_lbl,
                        state_reg,
                        guest_reg,
                        &cache_map,
                    );
                    self.scratch.cold.bind(fault_ret_lbl);
                    self.scratch.cold.ret();
                    self.scratch.cold.cfi_restore_state();
                    last_reg = if *is_post && cache_map[*rn as usize].is_none() { Some(*rn) } else { None };
                }
                LeafOp::CStore { is_vfp, is_post, rn, min_off, span, items } => {
                    let rmw = rmw_roles[op_idx];
                    let slow_lbl = match rmw {
                        Some(RmwRole::Use { slow_lbl, .. }) => slow_lbl,
                        _ => self.obj.new_label(),
                    };
                    let done_lbl = self.obj.new_label();
                    let loop_done_lbl = self.obj.new_label();
                    let fault_ret_lbl = self.obj.new_label();
                    let dirty_before = dirty_cached;
                    let rmw_next = rmw.and_then(|r| r.next_link());

                    let mut post_addr_w = 13u32;
                    let base_off = match rmw {
                        Some(RmwRole::Seed { comb_min, comb_span, .. }) => {
                            let rn_s = leaf_reg_or_load(self.obj, state_reg, &cache_map, last_reg, 13, *rn);
                            let addr_w = if comb_min > 0 { self.obj.add_w_imm(13, rn_s, comb_min as u32); 13 }
                            else if comb_min < 0 { self.obj.sub_w_imm(13, rn_s, (-comb_min) as u32); 13 }
                            else { rn_s };
                            emit_frameless_write_check(self.obj, fgroups_reg, addr_w, comb_span, slow_lbl);
                            self.obj.add_x_uxtw(12, 12, 11, 0);
                            comb_min
                        }
                        Some(RmwRole::Use { comb_min, .. }) => comb_min,
                        None => {
                            let rn_s = leaf_reg_or_load(self.obj, state_reg, &cache_map, last_reg, 13, *rn);
                            let addr_w = if *min_off > 0 { self.obj.add_w_imm(13, rn_s, *min_off as u32); 13 }
                            else if *min_off < 0 { self.obj.sub_w_imm(13, rn_s, (-*min_off) as u32); 13 }
                            else if *is_post && rn_s == 9 {
                                self.obj.mov_w(13, rn_s);
                                13
                            } else {
                                rn_s
                            };
                            post_addr_w = addr_w;
                            emit_frameless_write_check(self.obj, fgroups_reg, addr_w, *span, slow_lbl);
                            self.obj.add_x_uxtw(12, 12, 11, 0);
                            *min_off
                        }
                    };
                    let src_base = if *is_vfp { guest_reg } else { state_reg };
                    let src_off_base = if *is_vfp { OFF_GUEST_VFP } else { OFF_STATE_R };
                    let mut k = 0;
                    let rcount = items.len();
                    while k < rcount {
                        let (_, off0, reg0) = items[k];
                        let rel0 = (off0 - base_off) as i32;
                        if k + 1 < rcount && (items[k + 1].1 - base_off) == rel0 + 4 {
                            let reg1 = items[k + 1].2;
                            if *is_vfp {
                                if reg1 == reg0 + 1 {
                                    self.obj.ldp_w(9, 10, src_base, (src_off_base + (reg0 as u32) * 4) as i32);
                                } else {
                                    self.obj.ldr_w(9, src_base, src_off_base + (reg0 as u32) * 4);
                                    self.obj.ldr_w(10, src_base, src_off_base + (reg1 as u32) * 4);
                                }
                                self.obj.stp_w(9, 10, 12, rel0);
                            } else if cache_map[reg0 as usize].is_none() && cache_map[reg1 as usize].is_none() && reg1 == reg0 + 1 {
                                self.obj.ldp_w(9, 10, state_reg, (OFF_STATE_R + (reg0 as u32) * 4) as i32);
                                self.obj.stp_w(9, 10, 12, rel0);
                            } else {
                                let s0 = match cache_map[reg0 as usize] {
                                    Some(h) => h as u32,
                                    None => { self.obj.ldr_w(9, state_reg, OFF_STATE_R + (reg0 as u32) * 4); 9 }
                                };
                                let s1 = match cache_map[reg1 as usize] {
                                    Some(h) => h as u32,
                                    None => { self.obj.ldr_w(10, state_reg, OFF_STATE_R + (reg1 as u32) * 4); 10 }
                                };
                                self.obj.stp_w(s0, s1, 12, rel0);
                            }
                            k += 2;
                        } else {
                            let s0 = if *is_vfp {
                                self.obj.ldr_w(9, src_base, src_off_base + (reg0 as u32) * 4);
                                9
                            } else if let Some(h) = cache_map[reg0 as usize] {
                                h as u32
                            } else {
                                self.obj.ldr_w(9, state_reg, OFF_STATE_R + (reg0 as u32) * 4);
                                9
                            };
                            self.obj.str_w(s0, 12, rel0 as u32);
                            k += 1;
                        }
                    }
                    if let Some(role) = rmw {
                        let gcnt = role.gen_count();
                        if gcnt > 0 {
                            let gen_done = if rmw_next.is_none() { done_lbl } else { self.obj.new_label() };
                            emit_frameless_gen_update(self.obj, &mut self.scratch.cold, pinned_fast, gcnt, gen_done);
                        } else if rmw_next.is_none() {
                            self.obj.bind(done_lbl);
                        }
                    } else {
                        let wrap_done = if *is_post { self.obj.new_label() } else { done_lbl };
                        emit_frameless_gen_update(self.obj, &mut self.scratch.cold, pinned_fast, rcount as u32, wrap_done);
                        if *is_post {
                            let d_rn = cache_map[*rn as usize].map_or(9, |h| h as u32);
                            self.obj.add_w_imm(d_rn, post_addr_w, *span);
                            leaf_commit_reg(self.obj, state_reg, &cache_map, &mut dirty_cached, &mut last_reg, d_rn, *rn);
                            self.obj.bind(done_lbl);
                        }
                    }

                    // Cold replay
                    self.scratch.cold.bind(slow_lbl);
                    if dirty_before != 0 {
                        emit_leaf_state_ops(&mut self.scratch.cold, state_reg, &cache_map, dirty_before, false);
                    }
                    emit_leaf_cold_enter(&mut self.scratch.cold, cfs, preserve_x0, save_x20_x21, x0_spill_off);
                    if save_x20_x21 {
                        self.scratch.cold.mov_x(20, 1);
                        self.scratch.cold.mov_x(21, 2);
                    }
                    for &(pc_k, off_k, reg_k) in items {
                        self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (*rn as u32) * 4);
                        if !*is_post {
                            if off_k > 0 { self.scratch.cold.add_w_imm(1, 1, off_k as u32); }
                            else if off_k < 0 { self.scratch.cold.sub_w_imm(1, 1, (-off_k) as u32); }
                        }
                        if *is_vfp {
                            if abi_v4 {
                                self.scratch.cold.ldr_w(2, 21, OFF_GUEST_VFP + (reg_k as u32) * 4);
                            } else if pinned_fast {
                                self.scratch.cold.ldr_w(2, 23, OFF_GUEST_VFP + (reg_k as u32) * 4);
                            } else {
                                self.scratch.cold.ldr_x(9, SP, x0_spill_off);
                                self.scratch.cold.ldr_x(9, 9, 0);
                                self.scratch.cold.ldr_w(2, 9, OFF_GUEST_VFP + (reg_k as u32) * 4);
                            }
                        } else {
                            self.scratch.cold.ldr_w(2, 21, OFF_STATE_R + (reg_k as u32) * 4);
                        }
                        self.emit_leaf_shard_mem_call(ShardHelper::Wr32, pc_k);
                        self.scratch.cold.cbnz_lbl(0, 12, loop_done_lbl);
                        if *is_post {
                            self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (*rn as u32) * 4);
                            self.scratch.cold.add_w_imm(9, 9, 4);
                            self.scratch.cold.str_w(9, 21, OFF_STATE_R + (*rn as u32) * 4);
                        }
                    }
                    self.scratch.cold.bind(loop_done_lbl);
                    if save_x20_x21 {
                        self.scratch.cold.mov_x(9, 20);
                        self.scratch.cold.mov_x(2, 21);
                    }
                    if preserve_x0 { self.scratch.cold.ldr_x(10, SP, x0_spill_off); }
                    emit_leaf_cold_leave(&mut self.scratch.cold, cfs, save_x20_x21);
                    self.scratch.cold.cbnz_lbl(0, 12, fault_ret_lbl);
                    if save_x20_x21 {
                        self.scratch.cold.mov_x(1, 9);
                    }
                    if preserve_x0 { self.scratch.cold.mov_x(0, 10); }
                    if *is_post && cache_map[*rn as usize].is_none() {
                        self.scratch.cold.ldr_w(9, state_reg, OFF_STATE_R + (*rn as u32) * 4);
                    }
                    emit_leaf_cold_reload(
                        &mut self.scratch.cold, pinned_fast, ctx_reg, state_reg, op_idx, last_mem_idx, last_vfp_idx,
                        has_mem_write, has_vfp, &cache_map, all_cached_mask, abi_v4,
                    );
                    emit_rmw_cold_continue(
                        &mut self.scratch.cold,
                        &coalesced,
                        op_idx,
                        rmw_next,
                        done_lbl,
                        state_reg,
                        guest_reg,
                        &cache_map,
                    );
                    self.scratch.cold.bind(fault_ret_lbl);
                    self.scratch.cold.ret();
                    self.scratch.cold.cfi_restore_state();
                    last_reg = if *is_post && cache_map[*rn as usize].is_none() { Some(*rn) } else { None };
                }
                _ => unreachable!(),
            }
        }

        // Epilogue (BT3: skip dead-at-return GPR flushes on normal `BX lr` / `MOV pc, lr` returns)
        let flush_cached = if matches!(term, LeafTerm::RetLr)
            && self.fast_abi
            && !self.force_branch_returns
            && !self.ctx.cfg.block_entry_hooks
        {
            dirty_cached & self.return_live_gprs
        } else {
            dirty_cached
        };
        if flush_cached != 0 {
            emit_leaf_state_ops(self.obj, state_reg, &cache_map, flush_cached, false);
        }
        if !self.omit_cpp_wrapper {
            self.obj.str_w(4, 1, OFF_CTX_BLOCKS_REM);
        }
        match term {
            LeafTerm::RetLr => {
                if fast_zero_ret {
                    self.obj.mov_x(0, XZR);
                } else {
                    leaf_load_reg(self.obj, state_reg, &cache_map, last_reg, 9, 14);
                    self.obj.lsl_x_imm(0, 9, 32);
                    if self.force_branch_returns {
                        self.obj.orr_x_imm(0, 0, 1);
                    }
                    if !(self.fast_abi && self.omit_cpp_wrapper) {
                        self.obj.mov_x(1, XZR);
                    }
                }
                self.obj.ret();
            }
            LeafTerm::DirectTail(target) => {
                debug_assert!(self.omit_cpp_wrapper);
                if self.force_branch_returns {
                    self.obj.load_u32(9, target);
                    self.obj.movz_x(0, 1, 0);
                    self.obj.orr_x_lsl(0, 0, 9, 32);
                    if !(self.fast_abi && self.omit_cpp_wrapper) {
                        self.obj.mov_x(1, XZR);
                    }
                    self.obj.ret();
                } else {
                    let tgt = self.scratch.intern_sym(self.obj, &fast_execute_symbol(target));
                    if self.ctx.program_info.map_or(true, |p| p.has_resume_entries.contains(&target)) {
                        self.obj.mov_w(0, WZR);
                    }
                    self.obj.b_sym(tgt);
                }
            }
            LeafTerm::TailIndirect(term_rm) => {
                if self.force_branch_returns {
                    leaf_load_reg(self.obj, state_reg, &cache_map, last_reg, 9, term_rm);
                    self.obj.movz_x(0, 1, 0);
                    self.obj.orr_x_lsl(0, 0, 9, 32);
                    if !(self.fast_abi && self.omit_cpp_wrapper) {
                        self.obj.mov_x(1, XZR);
                    }
                    self.obj.ret();
                } else if self.omit_cpp_wrapper && self.fast_indirect {
                    let tgt = self.scratch.intern_sym(self.obj, "sm3dl_afast_tail_indirect");
                    let sym_fcache = self.scratch.intern_sym(self.obj, "gSm3dlAotFastEntryCache");
                    leaf_load_reg(self.obj, state_reg, &cache_map, last_reg, 3, term_rm);
                    let ti_miss = self.obj.new_label();
                    if self.ctx.cfg.sample_profile {
                        let sym_hc = self.scratch.intern_sym(self.obj, "gSm3dlAotHelperCounts");
                        self.obj.adrp_sym(9, sym_hc);
                        self.obj.add_lo12_sym(9, 9, sym_hc);
                        self.obj.ldr_x(10, 9, 8 * 8);
                        self.obj.add_x_imm(10, 10, 1);
                        self.obj.str_x(10, 9, 8 * 8);
                    }
                    // CI1: Per-site single-branch 2-way `gSm3dlAotFastEntryCache` probe + `br x16`
                    // on frameless tail-indirect thunks (dedicated BTB slot, 0 shared jump).
                    self.obj.eor_w_sh(9, 3, 3, ShiftKind::Lsr, 11);
                    self.obj.ubfx_w(9, 9, 2, 11);
                    self.obj.adrp_sym(10, sym_fcache);
                    self.obj.add_x_lsl(13, 10, 9, 4);
                    self.obj.ldp_x(11, 12, 13, 0);
                    self.obj.cmp_x_sh(3, 11, ShiftKind::Lsr, 32);
                    self.obj.csel_x(11, 11, 12, CC_EQ);
                    self.obj.cmp_x_sh(3, 11, ShiftKind::Lsr, 32);
                    self.obj.ccmp_w_imm(11, 0, 4, CC_EQ);
                    self.obj.b_cond_lbl(CC_EQ, ti_miss);
                    self.obj.mov_w(0, WZR);
                    self.obj.add_x_sxtw(16, 10, 11, 0);
                    self.obj.br(16);
                    self.obj.bind(ti_miss);
                    self.obj.b_sym(tgt);
                } else if self.omit_cpp_wrapper {
                    let tgt = self.scratch.intern_sym(self.obj, MANGLED_TAIL_INDIRECT);
                    leaf_load_reg(self.obj, state_reg, &cache_map, last_reg, 9, term_rm);
                    if abi_v4 {
                        self.obj.ldr_x(10, 21, OFF_V4_RUNSTATE_CTX);
                        self.obj.str_w(4, 10, OFF_CTX_BLOCKS_REM);
                        self.obj.stp_x_pre(FP, LR, SP, -16);
                        self.obj.cfi_def_cfa_offset(16);
                        self.obj.cfi_offset(29, -16);
                        self.obj.cfi_offset(30, -8);
                        self.obj.mov_sp(FP, SP);
                        self.obj.mov_x(1, XZR);
                        self.obj.mov_x(2, 10);
                        self.obj.mov_x(3, 21);
                        self.obj.mov_w(0, 9);
                        self.obj.bl_sym(tgt);
                        self.obj.and_x_imm(0, 0, 0xFFFF_FFFF_0000_00FF);
                        self.obj.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                        self.obj.ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
                        self.obj.ldp_x_post(FP, LR, SP, 16);
                        self.obj.cfi_def_cfa_offset(0);
                        self.obj.ret();
                    } else {
                        self.obj.str_w(4, 20, OFF_CTX_BLOCKS_REM);
                        self.obj.stp_x_pre(FP, LR, SP, -32);
                        self.obj.cfi_def_cfa_offset(32);
                        self.obj.cfi_offset(29, -32);
                        self.obj.cfi_offset(30, -24);
                        self.obj.mov_sp(FP, SP);
                        self.obj.str_x(23, SP, 16);
                        self.obj.add_x_imm(1, SP, 16);
                        self.obj.mov_x(3, 21);
                        self.obj.mov_x(2, 20);
                        self.obj.mov_w(0, 9);
                        self.obj.bl_sym(tgt);
                        self.obj.and_x_imm(0, 0, 0xFFFF_FFFF_0000_00FF);
                        self.obj.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
                        self.obj.ldp_x_post(FP, LR, SP, 32);
                        self.obj.cfi_def_cfa_offset(0);
                        self.obj.ret();
                    }
                } else {
                    let tgt = self.scratch.intern_sym(self.obj, MANGLED_TAIL_INDIRECT);
                    leaf_load_reg(self.obj, state_reg, &cache_map, last_reg, 9, term_rm);
                    self.obj.mov_x(3, 2);
                    self.obj.mov_x(2, 1);
                    self.obj.mov_x(1, 0);
                    self.obj.mov_w(0, 9);
                    self.obj.b_sym(tgt);
                }
            }
        }

        self.obj.cfi_endproc();
        self.obj.end_sym_size(body_sym);

        if self.fast_abi && !self.omit_cpp_wrapper {
            self.obj.align(4);
            let fsym = self.obj.define_func_sym(&fast_sym_name, true);
            self.obj.cfi_startproc();
            if abi_v4 {
                if matches!(term, LeafTerm::RetLr) && !self.ctx.cfg.block_entry_hooks {
                    self.obj.ldr_x(1, 21, OFF_V4_RUNSTATE_CTX);
                    self.obj.mov_x(2, 21);
                    self.obj.b_lbl(blk_lbl);
                } else {
                    self.obj.stp_x_pre(FP, LR, SP, -16);
                    self.obj.cfi_def_cfa_offset(16);
                    self.obj.cfi_offset(29, -16);
                    self.obj.cfi_offset(30, -8);
                    self.obj.mov_sp(FP, SP);
                    self.obj.mov_x(0, XZR);
                    self.obj.ldr_x(1, 21, OFF_V4_RUNSTATE_CTX);
                    self.obj.mov_x(2, 21);
                    self.obj.bl_lbl(blk_lbl);
                    self.obj.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    self.obj.ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
                    self.obj.ldp_x_post(FP, LR, SP, 16);
                    self.obj.cfi_def_cfa_offset(0);
                    self.obj.ret();
                }
            } else if matches!(term, LeafTerm::RetLr) && !has_vfp && !self.ctx.cfg.block_entry_hooks {
                self.obj.mov_x(1, 20);
                self.obj.mov_x(2, 21);
                self.obj.b_lbl(blk_lbl);
            } else {
                self.obj.stp_x_pre(FP, LR, SP, -32);
                self.obj.cfi_def_cfa_offset(32);
                self.obj.cfi_offset(29, -32);
                self.obj.cfi_offset(30, -24);
                self.obj.mov_sp(FP, SP);
                self.obj.str_x(23, SP, 16);
                self.obj.add_x_imm(0, SP, 16);
                self.obj.mov_x(1, 20);
                self.obj.mov_x(2, 21);
                self.obj.bl_lbl(blk_lbl);
                self.obj.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
                self.obj.ldp_x_post(FP, LR, SP, 32);
                self.obj.cfi_def_cfa_offset(0);
                self.obj.ret();
            }
            self.obj.cfi_endproc();
            self.obj.end_sym_size(fsym);
        }

        let hot_written = self.obj.cur_offset().saturating_sub(hot_start);
        if !self.scratch.cold.ops.is_empty() {
            let has_throwing_cold = self.scratch.cold.has_bl_sym();
            let mut cold_buf = ColdBuf::with_capacity(self.scratch.cold.ops.len());
            if has_throwing_cold {
                cold_buf.ops.extend_from_slice(&self.scratch.cold.ops);
            } else {
                for &op in &self.scratch.cold.ops {
                    if !matches!(
                        op,
                        ColdOp::CfiDefCfa(_)
                            | ColdOp::CfiOff(_, _)
                            | ColdOp::CfiRemember
                            | ColdOp::CfiRestore
                    ) {
                        cold_buf.ops.push(op);
                    }
                }
            }
            let entry = crate::emitter::DeferredColdEntry {
                cold_sym_name: Some(format!("sm3dl_cold_{fn_entry:08x}")),
                cold_fde: if has_throwing_cold {
                    Some(crate::emitter::ColdFdeInfo {
                        fs: 0,
                        omit_fp_lr: true,
                        save_pairs: Vec::new(),
                    })
                } else {
                    None
                },
                buf: cold_buf,
                extra_helpers: Vec::new(),
            };
            if self.scratch.hot_cold.enabled {
                self.scratch.hot_cold.hot_bytes += hot_written;
                self.scratch.hot_cold.cold_bytes += entry.byte_len_upper_bound();
                self.scratch.hot_cold.entries.push(entry);
            } else {
                entry.emit_into(self.obj);
            }
        } else if self.scratch.hot_cold.enabled {
            self.scratch.hot_cold.hot_bytes += hot_written;
        }

        true
    }

    fn emit_leaf_shard_mem_call(&mut self, sh: ShardHelper, pc: u32) {
        let lo16 = pc & 0xFFFF;
        let hi16 = ((pc >> 16) & 0xFFFF) as u16;
        let lbl = if hi16 == 0 {
            self.scratch.helpers.get_or_alloc(self.obj, sh)
        } else {
            self.scratch.helpers.get_or_alloc_hi16(self.obj, sh, hi16)
        };
        self.scratch.cold.movz_w(3, lo16, 0);
        self.scratch.cold.bl_lbl(lbl);
    }
}

fn emit_leaf_state_ops<E: EmitA64 + ?Sized>(
    out: &mut E,
    state_reg: u32,
    cache_map: &[Option<u8>; 15],
    mask: u16,
    is_load: bool,
) {
    let mut items: Vec<(u8, u8)> = Vec::new();
    for r in 0..15u8 {
        if (mask & (1 << r)) != 0 {
            if let Some(h) = cache_map[r as usize] {
                items.push((r, h));
            }
        }
    }
    let mut i = 0;
    while i < items.len() {
        let (r0, h0) = items[i];
        let off = (OFF_STATE_R + (r0 as u32) * 4) as i32;
        if i + 1 < items.len() && items[i + 1].0 == r0 + 1 {
            let h1 = items[i + 1].1;
            if is_load { out.ldp_w(h0 as u32, h1 as u32, state_reg, off); }
            else { out.stp_w(h0 as u32, h1 as u32, state_reg, off); }
            i += 2;
        } else {
            if is_load { out.ldr_w(h0 as u32, state_reg, off as u32); }
            else { out.str_w(h0 as u32, state_reg, off as u32); }
            i += 1;
        }
    }
}

fn leaf_load_reg<E: EmitA64 + ?Sized>(
    out: &mut E,
    state_reg: u32,
    cache_map: &[Option<u8>; 15],
    last_reg: Option<u8>,
    dst: u32,
    r: u8,
) {
    if let Some(h) = cache_map[r as usize] {
        if dst != h as u32 { out.mov_w(dst, h as u32); }
        return;
    }
    if last_reg == Some(r) {
        if dst != 9 { out.mov_w(dst, 9); }
        return;
    }
    out.ldr_w(dst, state_reg, OFF_STATE_R + (r as u32) * 4);
}

fn leaf_reg_or_load<E: EmitA64 + ?Sized>(
    out: &mut E,
    state_reg: u32,
    cache_map: &[Option<u8>; 15],
    last_reg: Option<u8>,
    scratch: u32,
    r: u8,
) -> u32 {
    if let Some(h) = cache_map[r as usize] {
        return h as u32;
    }
    if last_reg == Some(r) {
        return 9;
    }
    out.ldr_w(scratch, state_reg, OFF_STATE_R + (r as u32) * 4);
    scratch
}

fn leaf_commit_reg<E: EmitA64 + ?Sized>(
    out: &mut E,
    state_reg: u32,
    cache_map: &[Option<u8>; 15],
    dirty_cached: &mut u16,
    last_reg: &mut Option<u8>,
    val_reg: u32,
    r: u8,
) {
    if let Some(h) = cache_map[r as usize] {
        if val_reg != h as u32 { out.mov_w(h as u32, val_reg); }
        *dirty_cached |= 1 << r;
        if *last_reg == Some(r) { *last_reg = None; }
        return;
    }
    out.str_w(val_reg, state_reg, OFF_STATE_R + (r as u32) * 4);
    *last_reg = if val_reg == 9 { Some(r) } else { None };
}

fn emit_shift_imm<E: EmitA64 + ?Sized>(out: &mut E, d: u32, s: u32, sk: ShiftKind, amt: u32) {
    match sk {
        ShiftKind::Lsl => out.lsl_w_imm(d, s, amt),
        ShiftKind::Lsr => out.lsr_w_imm(d, s, amt),
        ShiftKind::Asr => out.asr_w_imm(d, s, amt),
        ShiftKind::Ror => out.ror_w_imm(d, s, amt),
    }
}

fn emit_leaf_reg_addr<E: EmitA64 + ?Sized>(
    out: &mut E,
    rn_s: u32,
    rm_s: u32,
    add: bool,
    stype: u8,
    amount: u8,
) {
    if amount == 0 && stype == 1 {
        // LSR #32 == 0
        if rn_s != 13 {
            out.mov_w(13, rn_s);
        }
    } else if amount == 0 && stype == 2 {
        // ASR #32 == ASR #31
        if add {
            out.add_w_sh(13, rn_s, rm_s, ShiftKind::Asr, 31);
        } else {
            out.sub_w_sh(13, rn_s, rm_s, ShiftKind::Asr, 31);
        }
    } else if stype == 3 {
        // ROR #amount (amount != 0)
        out.ror_w_imm(11, rm_s, amount as u32);
        if add {
            out.add_w(13, rn_s, 11);
        } else {
            out.sub_w(13, rn_s, 11);
        }
    } else {
        let sk = shift_from_u32(stype as u32);
        if add {
            out.add_w_sh(13, rn_s, rm_s, sk, amount as u32);
        } else {
            out.sub_w_sh(13, rn_s, rm_s, sk, amount as u32);
        }
    }
}

fn emit_frameless_read_check<E: EmitA64 + ?Sized>(
    out: &mut E,
    pinned_fast: bool,
    has_mem_write: bool,
    addr_w: u32,
    span: u32,
    slow_lbl: LabelId,
    abi_v4: bool,
) {
    if abi_v4 {
        if !pinned_fast && has_mem_write {
            out.ldr_x(7, 5, OFF_MEM_FLAT_READ as u32);
            out.lsr_w_imm(10, addr_w, 12);
            out.ldr_x_reg_lsl3(11, 7, 10);
        } else {
            let rtab = if pinned_fast { 19 } else { 5 };
            out.lsr_w_imm(10, addr_w, 12);
            out.ldr_x_reg_lsl3(11, rtab, 10);
        }
        out.and_x_imm(10, 11, 1);
        out.cbnz_lbl(1, 10, slow_lbl);
        return;
    }
    if span == 1 {
        if !pinned_fast && has_mem_write {
            out.ldr_x(7, 5, OFF_MEM_FLAT_READ as u32);
            out.lsr_w_imm(10, addr_w, 12);
            out.ldr_x_reg_lsl3(11, 7, 10);
        } else {
            let rtab = if pinned_fast { 19 } else { 5 };
            out.lsr_w_imm(10, addr_w, 12);
            out.ldr_x_reg_lsl3(11, rtab, 10);
        }
        out.cbz_lbl(1, 11, slow_lbl);
    } else {
        if !pinned_fast && has_mem_write {
            out.ldr_x(7, 5, OFF_MEM_FLAT_READ as u32);
            out.lsr_w_imm(10, addr_w, 12);
            out.and_w_imm(12, addr_w, 0xFFF);
            out.ldr_x_reg_lsl3(11, 7, 10);
        } else {
            let rtab = if pinned_fast { 19 } else { 5 };
            out.lsr_w_imm(10, addr_w, 12);
            out.and_w_imm(12, addr_w, 0xFFF);
            out.ldr_x_reg_lsl3(11, rtab, 10);
        }
        out.cmp_w_imm(12, 4096 - span);
        out.ccmp_x_imm(11, 0, 4, CC_LS);
        out.b_cond_lbl(CC_EQ, slow_lbl);
    }
}

fn emit_frameless_write_check<E: EmitA64 + ?Sized>(
    out: &mut E,
    fgroups_reg: u32,
    addr_w: u32,
    span: u32,
    slow_lbl: LabelId,
) {
    out.lsr_w_imm(10, addr_w, 20);
    out.ldr_x_reg_lsl3(7, fgroups_reg, 10);
    out.and_w_imm(11, addr_w, 0xFFF);
    if span > 1 {
        out.cmp_w_imm(11, 4096 - span);
        out.ccmp_x_imm(7, 0, 4, CC_LS);
        out.b_cond_lbl(CC_EQ, slow_lbl);
    } else {
        out.cbz_lbl(1, 7, slow_lbl);
    }
    out.ubfx_x(10, addr_w, 12, 8);
    out.add_x_lsl(7, 7, 10, 5);
    out.ldr_x(12, 7, 8);
    out.cbz_lbl(1, 12, slow_lbl);
}

fn emit_frameless_gen_update(
    obj: &mut starboard_a64_elf::builder::A64ObjectBuilder,
    _cold: &mut ColdBuf,
    pinned_fast: bool,
    count: u32,
    resume_lbl: LabelId,
) {
    if pinned_fast {
        obj.ldur_x(10, 22, OFF_MEM_REL_RANGE_GEN);
    } else {
        obj.ldr_x(10, 5, OFF_MEM_RANGE_GEN as u32);
    }
    obj.add_x_imm(10, 10, count);
    if pinned_fast {
        obj.stur_x(10, 22, OFF_MEM_REL_RANGE_GEN);
    } else {
        obj.str_x(10, 5, OFF_MEM_RANGE_GEN as u32);
    }
    obj.str_x(10, 7, 16);
    obj.bind(resume_lbl);
}

fn emit_leaf_cold_enter<E: EmitA64 + ?Sized>(
    out: &mut E,
    cfs: i32,
    preserve_x0: bool,
    save_x20_x21: bool,
    x0_spill_off: u32,
) {
    out.cfi_remember_state();
    out.stp_x_pre(FP, LR, SP, -cfs);
    out.cfi_def_cfa_offset(cfs as u32);
    out.cfi_offset(29, -cfs);
    out.cfi_offset(30, -(cfs - 8));
    out.mov_sp(FP, SP);
    if save_x20_x21 {
        out.stp_x(20, 21, SP, 16);
        out.cfi_offset(20, -(cfs - 16));
        out.cfi_offset(21, -(cfs - 24));
    }
    if preserve_x0 {
        out.str_x(0, SP, x0_spill_off);
    }
}

fn emit_leaf_cold_leave<E: EmitA64 + ?Sized>(out: &mut E, cfs: i32, save_x20_x21: bool) {
    if save_x20_x21 {
        out.ldp_x(20, 21, SP, 16);
    }
    out.ldp_x_post(FP, LR, SP, cfs);
    out.cfi_def_cfa_offset(0);
}

#[allow(clippy::too_many_arguments)]
fn emit_leaf_cold_reload<E: EmitA64 + ?Sized>(
    out: &mut E,
    pinned_fast: bool,
    ctx_reg: u32,
    state_reg: u32,
    op_idx: usize,
    last_mem_idx: Option<usize>,
    last_vfp_idx: Option<usize>,
    has_mem_write: bool,
    has_vfp: bool,
    cache_map: &[Option<u8>; 15],
    all_cached_mask: u16,
    abi_v4: bool,
) {
    if !pinned_fast {
        if last_mem_idx.map_or(false, |l| op_idx < l) {
            if has_mem_write {
                out.ldr_x(5, ctx_reg, OFF_CTX_MEMORY);
                if abi_v4 {
                    out.ldr_x(6, state_reg, OFF_V4_RUNSTATE_WRITE_TABLE);
                } else {
                    out.add_x_imm(6, 5, OFF_MEM_FAST_GROUPS as u32);
                }
            } else {
                out.ldr_x(5, ctx_reg, OFF_CTX_MEMORY);
                out.ldr_x(5, 5, OFF_MEM_FLAT_READ as u32);
            }
        }
        if has_vfp && !abi_v4 && last_vfp_idx.map_or(false, |l| op_idx < l) {
            out.ldr_x(8, 0, 0);
        }
    }
    if all_cached_mask != 0 {
        emit_leaf_state_ops(out, state_reg, cache_map, all_cached_mask, true);
    }
}

fn emit_leaf_cold_rn_addr<E: EmitA64 + ?Sized>(out: &mut E, rn: u8, off: i32) {
    out.ldr_w(1, 21, OFF_STATE_R + (rn as u32) * 4);
    if off > 0 {
        out.add_w_imm(1, 1, off as u32);
    } else if off < 0 {
        out.sub_w_imm(1, 1, (-off) as u32);
    }
}

fn emit_rmw_cold_continue<E: EmitA64 + ?Sized>(
    out: &mut E,
    coalesced: &[LeafOp],
    op_idx: usize,
    rmw_next: Option<(usize, LabelId)>,
    done_lbl: LabelId,
    state_reg: u32,
    guest_reg: u32,
    cache_map: &[Option<u8>; 15],
) {
    if let Some((next_idx, next_slow)) = rmw_next {
        let mut cold_dirty = 0u16;
        let mut cold_last_reg = None;
        for mid_op in &coalesced[op_idx + 1..next_idx] {
            emit_leaf_non_mem_op(
                out,
                mid_op,
                state_reg,
                guest_reg,
                cache_map,
                &mut cold_dirty,
                &mut cold_last_reg,
            );
        }
        out.b_lbl(next_slow);
    } else {
        out.b_lbl(done_lbl);
    }
}

fn emit_leaf_non_mem_op<E: EmitA64 + ?Sized>(
    out: &mut E,
    item: &LeafOp,
    state_reg: u32,
    guest_reg: u32,
    cache_map: &[Option<u8>; 15],
    dirty_cached: &mut u16,
    last_reg: &mut Option<u8>,
) {
    match item {
        LeafOp::Lit { rd, val } => {
            if let Some(h) = cache_map[*rd as usize] {
                if *val == 0 { out.mov_w(h as u32, WZR); }
                else { out.load_u32(h as u32, *val); }
                *dirty_cached |= 1 << rd;
            } else if *val == 0 {
                out.str_w(WZR, state_reg, OFF_STATE_R + (*rd as u32) * 4);
                if *last_reg == Some(*rd) { *last_reg = None; }
            } else {
                out.load_u32(9, *val);
                out.str_w(9, state_reg, OFF_STATE_R + (*rd as u32) * 4);
                *last_reg = Some(*rd);
            }
        }
        LeafOp::Vlit { lane, val } => {
            if *val == 0 {
                out.str_w(WZR, guest_reg, OFF_GUEST_VFP + (*lane as u32) * 4);
            } else {
                out.load_u32(10, *val);
                out.str_w(10, guest_reg, OFF_GUEST_VFP + (*lane as u32) * 4);
            }
        }
        LeafOp::Vlit64 { lane, val } => {
            let off = (OFF_GUEST_VFP + (*lane as u32) * 4) as i32;
            if *val == 0 {
                out.stur_x(XZR, guest_reg, off);
            } else {
                let mut first = true;
                for shift in [0u32, 16, 32, 48] {
                    let chunk = ((*val >> shift) & 0xFFFF) as u32;
                    if chunk != 0 {
                        if first {
                            out.movz_x(10, chunk, shift);
                            first = false;
                        } else {
                            out.movk_x(10, chunk, shift);
                        }
                    }
                }
                out.stur_x(10, guest_reg, off);
            }
        }
        LeafOp::VmovToS { lane, rt } => {
            let sr = leaf_reg_or_load(out, state_reg, cache_map, *last_reg, 10, *rt);
            out.str_w(sr, guest_reg, OFF_GUEST_VFP + (*lane as u32) * 4);
        }
        LeafOp::VmovFromS { lane, rt } => {
            let d = cache_map[*rt as usize].map_or(9, |h| h as u32);
            out.ldr_w(d, guest_reg, OFF_GUEST_VFP + (*lane as u32) * 4);
            leaf_commit_reg(out, state_reg, cache_map, dirty_cached, last_reg, d, *rt);
        }
        LeafOp::VmovSs { dst, src } => {
            if dst != src {
                out.ldr_w(10, guest_reg, OFF_GUEST_VFP + (*src as u32) * 4);
                out.str_w(10, guest_reg, OFF_GUEST_VFP + (*dst as u32) * 4);
            }
        }
        LeafOp::VmovDd { dst, src } => {
            if dst != src {
                out.ldur_x(10, guest_reg, (OFF_GUEST_VFP + (*src as u32) * 4) as i32);
                out.stur_x(10, guest_reg, (OFF_GUEST_VFP + (*dst as u32) * 4) as i32);
            }
        }
        LeafOp::VmovDrr { to_core, dbl_lane, r_lo, r_hi } => {
            let voff = (OFF_GUEST_VFP + (*dbl_lane as u32) * 4) as i32;
            if *to_core {
                let d0 = cache_map[*r_lo as usize].map_or(9, |h| h as u32);
                let d1 = cache_map[*r_hi as usize].map_or(10, |h| h as u32);
                out.ldp_w(d0, d1, guest_reg, voff);
                if d0 == 9 && d1 == 10 && *r_hi == *r_lo + 1 {
                    out.stp_w(9, 10, state_reg, (OFF_STATE_R + (*r_lo as u32) * 4) as i32);
                    *last_reg = Some(*r_lo);
                } else {
                    leaf_commit_reg(out, state_reg, cache_map, dirty_cached, last_reg, d0, *r_lo);
                    leaf_commit_reg(out, state_reg, cache_map, dirty_cached, last_reg, d1, *r_hi);
                }
            } else {
                let s0 = leaf_reg_or_load(out, state_reg, cache_map, *last_reg, 10, *r_lo);
                let s1 = leaf_reg_or_load(out, state_reg, cache_map, *last_reg, 11, *r_hi);
                out.stp_w(s0, s1, guest_reg, voff);
            }
        }
        LeafOp::MovWt { is_movt, rd, imm16 } => {
            let d = cache_map[*rd as usize].map_or(9, |h| h as u32);
            if *is_movt {
                if cache_map[*rd as usize].is_none() {
                    leaf_load_reg(out, state_reg, cache_map, *last_reg, 9, *rd);
                }
                out.movk_w(d, *imm16 as u32, 16);
                leaf_commit_reg(out, state_reg, cache_map, dirty_cached, last_reg, d, *rd);
            } else if *imm16 == 0 {
                if let Some(h) = cache_map[*rd as usize] {
                    out.mov_w(h as u32, WZR);
                    *dirty_cached |= 1 << rd;
                } else {
                    out.str_w(WZR, state_reg, OFF_STATE_R + (*rd as u32) * 4);
                    if *last_reg == Some(*rd) { *last_reg = None; }
                }
            } else {
                out.movz_w(d, *imm16 as u32, 0);
                leaf_commit_reg(out, state_reg, cache_map, dirty_cached, last_reg, d, *rd);
            }
        }
        LeafOp::Mul { rd, rm, rs, ra, is_sub } => {
            let rm_s = leaf_reg_or_load(out, state_reg, cache_map, *last_reg, 10, *rm);
            let rs_s = leaf_reg_or_load(out, state_reg, cache_map, *last_reg, 11, *rs);
            let ra_s = ra.map(|a| leaf_reg_or_load(out, state_reg, cache_map, *last_reg, 12, a));
            let d = cache_map[*rd as usize].map_or(9, |h| h as u32);
            match (ra_s, *is_sub) {
                (None, _) => out.mul_w(d, rm_s, rs_s),
                (Some(a), false) => out.madd_w(d, rm_s, rs_s, a),
                (Some(a), true) => out.msub_w(d, rm_s, rs_s, a),
            }
            leaf_commit_reg(out, state_reg, cache_map, dirty_cached, last_reg, d, *rd);
        }
        LeafOp::UnaryBit { op, rd, rm } => {
            let sr = leaf_reg_or_load(out, state_reg, cache_map, *last_reg, 10, *rm);
            let d = cache_map[*rd as usize].map_or(9, |h| h as u32);
            match *op {
                0 => out.clz_w(d, sr),
                1 => out.rev_w(d, sr),
                2 => out.rev16_w(d, sr),
                _ => {
                    out.rev16_w(10, sr);
                    out.sxth_w(d, 10);
                }
            }
            leaf_commit_reg(out, state_reg, cache_map, dirty_cached, last_reg, d, *rd);
        }
        LeafOp::Pkh { is_tb, rd, rn, rm, amount } => {
            let rn_s = leaf_reg_or_load(out, state_reg, cache_map, *last_reg, 10, *rn);
            let rm_s = leaf_reg_or_load(out, state_reg, cache_map, *last_reg, 11, *rm);
            let d = cache_map[*rd as usize].map_or(9, |h| h as u32);
            if !*is_tb {
                if *amount == 16 {
                    if d != rm_s || d == rn_s {
                        if d != rn_s {
                            out.mov_w(d, rn_s);
                        }
                        out.bfi_w(d, rm_s, 16, 16);
                    } else {
                        out.lsl_w_imm(d, rm_s, 16);
                        out.bfxil_w(d, rn_s, 0, 16);
                    }
                } else if *amount == 0 {
                    if d != rn_s {
                        if d != rm_s {
                            out.mov_w(d, rm_s);
                        }
                        out.bfxil_w(d, rn_s, 0, 16);
                    } else if d != rm_s {
                        out.mov_w(12, rm_s);
                        out.bfxil_w(12, rn_s, 0, 16);
                        out.mov_w(d, 12);
                    }
                } else if d != rn_s {
                    out.lsl_w_imm(d, rm_s, *amount as u32);
                    out.bfxil_w(d, rn_s, 0, 16);
                } else {
                    out.lsl_w_imm(12, rm_s, *amount as u32);
                    out.bfxil_w(12, rn_s, 0, 16);
                    out.mov_w(d, 12);
                }
            } else if *amount == 16 {
                if d != rm_s || d == rn_s {
                    if d != rn_s {
                        out.mov_w(d, rn_s);
                    }
                    out.bfxil_w(d, rm_s, 16, 16);
                } else {
                    out.mov_w(12, rn_s);
                    out.bfxil_w(12, rm_s, 16, 16);
                    out.mov_w(d, 12);
                }
            } else {
                let sh = if *amount != 0 { *amount as u32 } else { 31 };
                out.asr_w_imm(11, rm_s, sh);
                if d != rn_s {
                    out.mov_w(d, rn_s);
                }
                out.bfxil_w(d, 11, 0, 16);
            }
            leaf_commit_reg(out, state_reg, cache_map, dirty_cached, last_reg, d, *rd);
        }
        LeafOp::Ext { op, rd, rn, rm, rot } => {
            let sr = leaf_reg_or_load(out, state_reg, cache_map, *last_reg, 10, *rm);
            let rn_s = if *rn < 15 {
                Some(leaf_reg_or_load(out, state_reg, cache_map, *last_reg, 11, *rn))
            } else {
                None
            };
            let d = cache_map[*rd as usize].map_or(9, |h| h as u32);
            let src = if *rot != 0 {
                out.ror_w_imm(10, sr, *rot as u32);
                10
            } else {
                sr
            };
            if let Some(rs) = rn_s {
                let ext_kind = match *op {
                    0 => ExtendKind::Sxtb,
                    1 => ExtendKind::Sxth,
                    2 => ExtendKind::Uxtb,
                    _ => ExtendKind::Uxth,
                };
                out.add_w_ext(d, rs, src, ext_kind, 0);
            } else {
                match *op {
                    0 => out.sxtb_w(d, src),
                    1 => out.sxth_w(d, src),
                    2 => out.uxtb_w(d, src),
                    _ => out.uxth_w(d, src),
                }
            }
            leaf_commit_reg(out, state_reg, cache_map, dirty_cached, last_reg, d, *rd);
        }
        LeafOp::DpImm { opcode, rd, rn, imm } => {
            let d = cache_map[*rd as usize].map_or(9, |h| h as u32);
            let imm = *imm;
            if *opcode == 0xD {
                if imm == 0 {
                    if let Some(h) = cache_map[*rd as usize] {
                        out.mov_w(h as u32, WZR);
                        *dirty_cached |= 1 << rd;
                    } else {
                        out.str_w(WZR, state_reg, OFF_STATE_R + (*rd as u32) * 4);
                        if *last_reg == Some(*rd) { *last_reg = None; }
                    }
                    return;
                }
                out.load_u32(d, imm);
            } else if *opcode == 0xF {
                let inv = !imm;
                if inv == 0 && cache_map[*rd as usize].is_none() {
                    out.str_w(WZR, state_reg, OFF_STATE_R + (*rd as u32) * 4);
                    if *last_reg == Some(*rd) { *last_reg = None; }
                    return;
                }
                out.load_u32(d, inv);
            } else if *opcode == 0x3 && imm == 0 {
                let sr = leaf_reg_or_load(out, state_reg, cache_map, *last_reg, 9, *rn);
                out.neg_w(d, sr);
            } else if matches!(*opcode, 0x2 | 0x4)
                && (is_a64_addsub_imm(imm) || is_a64_addsub_imm(0u32.wrapping_sub(imm)))
            {
                let (eff_add, eff_imm) = if is_a64_addsub_imm(imm) {
                    (*opcode == 0x4, imm)
                } else {
                    (*opcode != 0x4, 0u32.wrapping_sub(imm))
                };
                if eff_imm == 0 && *rd == *rn {
                    return;
                }
                let sr = leaf_reg_or_load(out, state_reg, cache_map, *last_reg, 9, *rn);
                if eff_imm != 0 {
                    if eff_add { out.add_w_imm(d, sr, eff_imm); }
                    else { out.sub_w_imm(d, sr, eff_imm); }
                } else if d != sr {
                    out.mov_w(d, sr);
                }
            } else if matches!(*opcode, 0x0 | 0x1 | 0xC) && is_a64_bitmask_imm32(imm) {
                let sr = leaf_reg_or_load(out, state_reg, cache_map, *last_reg, 9, *rn);
                match *opcode {
                    0x0 => out.and_w_imm(d, sr, imm),
                    0x1 => out.eor_w_imm(d, sr, imm),
                    _ => out.orr_w_imm(d, sr, imm),
                }
            } else if *opcode == 0xE && is_a64_bitmask_imm32(!imm) {
                let sr = leaf_reg_or_load(out, state_reg, cache_map, *last_reg, 9, *rn);
                out.and_w_imm(d, sr, !imm);
            } else {
                let sr = leaf_reg_or_load(out, state_reg, cache_map, *last_reg, 10, *rn);
                out.load_u32(11, imm);
                match *opcode {
                    0x3 => out.sub_w(d, 11, sr),
                    0x0 => out.and_w(d, sr, 11),
                    0x1 => out.eor_w(d, sr, 11),
                    0x2 => out.sub_w(d, sr, 11),
                    0x4 => out.add_w(d, sr, 11),
                    0xC => out.orr_w(d, sr, 11),
                    _ => out.bic_w(d, sr, 11),
                }
            }
            leaf_commit_reg(out, state_reg, cache_map, dirty_cached, last_reg, d, *rd);
        }
        LeafOp::DpReg { opcode, rd, rn, rm, stype, amount } => {
            let d = cache_map[*rd as usize].map_or(9, |h| h as u32);
            let rm_s = leaf_reg_or_load(out, state_reg, cache_map, *last_reg, 11, *rm);
            let (op2, sh_opt): (u32, Option<(ShiftKind, u32)>) = if *amount == 0 && *stype == 1 {
                (WZR, None)
            } else if *amount == 0 && *stype == 2 {
                (rm_s, Some((ShiftKind::Asr, 31)))
            } else if *amount == 0 {
                (rm_s, None)
            } else {
                (rm_s, Some((shift_from_u32(*stype as u32), *amount as u32)))
            };
            if *opcode == 0xD {
                if let Some((sk, amt)) = sh_opt {
                    emit_shift_imm(out, d, op2, sk, amt);
                    leaf_commit_reg(out, state_reg, cache_map, dirty_cached, last_reg, d, *rd);
                } else if let Some(h) = cache_map[*rd as usize] {
                    if h as u32 != op2 { out.mov_w(h as u32, op2); }
                    *dirty_cached |= 1 << rd;
                } else {
                    out.str_w(op2, state_reg, OFF_STATE_R + (*rd as u32) * 4);
                    *last_reg = if op2 == 9 { Some(*rd) } else { None };
                }
                return;
            }
            if *opcode == 0xF {
                if let Some((sk, amt)) = sh_opt {
                    out.mvn_w_sh(d, op2, sk, amt);
                } else {
                    out.mvn_w(d, op2);
                }
                leaf_commit_reg(out, state_reg, cache_map, dirty_cached, last_reg, d, *rd);
                return;
            }
            if *opcode == 0x3 {
                let op2_v = if let Some((sk, amt)) = sh_opt {
                    emit_shift_imm(out, 11, op2, sk, amt);
                    11
                } else {
                    op2
                };
                let rn_s = leaf_reg_or_load(out, state_reg, cache_map, *last_reg, 10, *rn);
                out.sub_w(d, op2_v, rn_s);
                leaf_commit_reg(out, state_reg, cache_map, dirty_cached, last_reg, d, *rd);
                return;
            }
            let (op2_f, sh_f) = if matches!(*opcode, 0x2 | 0x4) && *stype == 3 && *amount != 0 {
                out.ror_w_imm(11, op2, *amount as u32);
                (11, None)
            } else {
                (op2, sh_opt)
            };
            let rn_s = leaf_reg_or_load(out, state_reg, cache_map, *last_reg, 10, *rn);
            let (sk, amt) = sh_f.unwrap_or((ShiftKind::Lsl, 0));
            match *opcode {
                0x0 => out.and_w_sh(d, rn_s, op2_f, sk, amt),
                0x1 => out.eor_w_sh(d, rn_s, op2_f, sk, amt),
                0x2 => out.sub_w_sh(d, rn_s, op2_f, sk, amt),
                0x4 => out.add_w_sh(d, rn_s, op2_f, sk, amt),
                0xC => out.orr_w_sh(d, rn_s, op2_f, sk, amt),
                _ => out.bic_w_sh(d, rn_s, op2_f, sk, amt),
            }
            leaf_commit_reg(out, state_reg, cache_map, dirty_cached, last_reg, d, *rd);
        }
        _ => unreachable!(),
    }
}

