//! Exact port of `whole_aot_optimization_ir.py` flag liveness, instruction effects,
//! self-killing flag blocks, and interprocedural flag analysis.
//!
//! Runs in ~10ms on 13,000+ functions in Rust with zero heap churn.

use std::collections::{HashMap, HashSet, VecDeque};

use starboard_a64_elf::fxhash::{fx_map, fx_map_cap, fx_set, FxHashMap, FxHashSet};

use crate::abi::ExternalAccess;
use crate::ir::{EdgeKind, IrBlock, IrFunction};

pub const FLAG_NONE: u8 = 0;
pub const FLAG_N: u8 = 1;
pub const FLAG_Z: u8 = 2;
pub const FLAG_C: u8 = 4;
pub const FLAG_V: u8 = 8;
pub const FLAG_NZ: u8 = FLAG_N | FLAG_Z;
pub const FLAG_NZC: u8 = FLAG_N | FLAG_Z | FLAG_C;
pub const FLAG_NZCV: u8 = FLAG_N | FLAG_Z | FLAG_C | FLAG_V;
pub const ALL_GPRS: u16 = 0x7FFF;

const CONDITION_READS: [u8; 16] = [
    FLAG_Z,                     // 0: EQ
    FLAG_Z,                     // 1: NE
    FLAG_C,                     // 2: CS
    FLAG_C,                     // 3: CC
    FLAG_N,                     // 4: MI
    FLAG_N,                     // 5: PL
    FLAG_V,                     // 6: VS
    FLAG_V,                     // 7: VC
    FLAG_Z | FLAG_C,            // 8: HI
    FLAG_Z | FLAG_C,            // 9: LS
    FLAG_N | FLAG_V,            // A: GE
    FLAG_N | FLAG_V,            // B: LT
    FLAG_N | FLAG_Z | FLAG_V,   // C: GT
    FLAG_N | FLAG_Z | FLAG_V,   // D: LE
    FLAG_NONE,                  // E: AL
    FLAG_NONE,                  // F: NV/uncond
];

#[inline]
const fn reg_bit(index: u32) -> u16 {
    if index < 15 { 1u16 << index } else { 0 }
}

#[inline]
const fn operand2_register_reads(raw: u32) -> u16 {
    if (raw & (1 << 25)) != 0 {
        return 0;
    }
    let mut reads = reg_bit(raw & 0xF);
    if (raw & (1 << 4)) != 0 {
        reads |= reg_bit((raw >> 8) & 0xF);
    }
    reads
}

#[inline]
const fn operand2_preserves_carry(raw: u32) -> bool {
    if (raw & (1 << 25)) != 0 {
        ((raw >> 8) & 0xF) == 0
    } else {
        (raw & (1 << 4)) == 0 && ((raw >> 5) & 0x7F) == 0
    }
}

#[inline]
const fn operand2_reads_carry(raw: u32) -> bool {
    if (raw & (1 << 25)) != 0 {
        // AX2: rotate==0 preserves C without modifying it (handled via flag_writes=FLAG_NZ);
        // rotate!=0 unconditionally overwrites C without reading it.
        return false;
    }
    if (raw & (1 << 4)) != 0 {
        // BI1a: Register shift preserves C when (rs & 0xFF)==0 and writes C when !=0.
        // Modeled exactly via `flag_writes = FLAG_NZC` (may-write) and `flag_kills = FLAG_NZ`
        // (must-write), so C is preserved backward iff C is live after!
        return false;
    }
    let shift_type = (raw >> 5) & 3;
    let amount = (raw >> 7) & 0x1F;
    // RRX (shift_type==3, amount==0) genuinely reads C as bit 31 of the shifted value.
    // LSL #0 preserves C without modifying it (handled via flag_writes=FLAG_NZ).
    shift_type == 3 && amount == 0
}

#[derive(Debug, Clone, Copy)]
pub struct InsnEffects {
    pub gpr_reads: u16,
    pub gpr_writes: u16,
    pub flag_reads: u8,
    /// Flags that MAY be written (used for `required_by_pc = flag_writes & live_after`).
    pub flag_writes: u8,
    /// Flags that are UNCONDITIONALLY overwritten (used for killing backward liveness).
    pub flag_kills: u8,
    pub predicated: bool,
    pub barrier: bool,
}

/// Exact port of `_compute_instruction_effects_raw(raw)` in `whole_aot_optimization_ir.py`,
/// extended with BI1a `flag_kills` vs `flag_writes` precision for register-shifted logical-S.
pub const fn instruction_effects_raw(raw: u32) -> InsnEffects {
    let condition = ((raw >> 28) & 0xF) as usize;
    let predicated = condition != 0xE && condition != 0xF;
    let mut flag_reads = CONDITION_READS[condition];
    let mut gpr_reads: u16 = 0;
    let mut gpr_writes: u16 = 0;
    let mut flag_writes: u8 = FLAG_NONE;

    if raw == 0xF57F_F01F
        || matches!(raw & 0xFFFF_FFF0, 0xF57F_F040 | 0xF57F_F050 | 0xF57F_F060)
        || (raw & 0x0FFF_FFFF) == 0x0320_F000
        || (raw & 0xFF30_F000) == 0xF510_F000
        || (raw & 0xFF30_F010) == 0xF710_F000
        || (raw & 0xFF70_F000) == 0xF450_F000
        || (raw & 0xFF70_F010) == 0xF650_F000
    {
        return InsnEffects { gpr_reads, gpr_writes, flag_reads, flag_writes, flag_kills: flag_writes, predicated, barrier: false };
    }

    if (raw & 0x0FBF_0FFF) == 0x010F_0000 {
        gpr_writes |= reg_bit((raw >> 12) & 0xF);
        flag_reads |= FLAG_NZCV;
        return InsnEffects { gpr_reads, gpr_writes, flag_reads, flag_writes, flag_kills: flag_writes, predicated, barrier: false };
    }

    if (raw & 0x0FB0_FFF0) == 0x0120_F000 {
        gpr_reads |= reg_bit(raw & 0xF);
        if ((raw >> 16) & 8) != 0 {
            flag_writes = FLAG_NZCV;
        }
        return InsnEffects { gpr_reads, gpr_writes, flag_reads, flag_writes, flag_kills: flag_writes, predicated, barrier: false };
    }

    if (raw & 0x0FF0_0000) == 0x0300_0000 || (raw & 0x0FF0_0000) == 0x0340_0000 {
        gpr_writes |= reg_bit((raw >> 12) & 0xF);
        return InsnEffects { gpr_reads, gpr_writes, flag_reads, flag_writes, flag_kills: flag_writes, predicated, barrier: false };
    }

    let cp15 = raw & 0x0FFF_0FFF;
    if cp15 == 0x0E1D_0F70 || cp15 == 0x0E07_0F9A || cp15 == 0x0E07_0FBA {
        if cp15 == 0x0E1D_0F70 {
            gpr_writes |= reg_bit((raw >> 12) & 0xF);
        } else {
            gpr_reads |= reg_bit((raw >> 12) & 0xF);
        }
        return InsnEffects { gpr_reads, gpr_writes, flag_reads, flag_writes, flag_kills: flag_writes, predicated, barrier: false };
    }

    if (raw & 0x0E00_0000) == 0x0A00_0000 && condition != 0xF {
        if (raw & (1 << 24)) != 0 {
            gpr_writes |= reg_bit(14);
        }
        return InsnEffects { gpr_reads, gpr_writes, flag_reads, flag_writes, flag_kills: flag_writes, predicated, barrier: false };
    }

    if (raw & 0x0FFF_FFF0) == 0x012F_FF10 || (raw & 0x0FFF_FFF0) == 0x012F_FF30 {
        gpr_reads |= reg_bit(raw & 0xF);
        if (raw & 0x0FFF_FFF0) == 0x012F_FF30 {
            gpr_writes |= reg_bit(14);
        }
        return InsnEffects { gpr_reads, gpr_writes, flag_reads, flag_writes, flag_kills: flag_writes, predicated, barrier: false };
    }

    if (raw & 0x0E00_0000) == 0x0800_0000 {
        let base = (raw >> 16) & 0xF;
        let registers = (raw & 0x7FFF) as u16;
        gpr_reads |= reg_bit(base);
        if (raw & (1 << 20)) != 0 {
            gpr_writes |= registers;
        } else {
            gpr_reads |= registers;
        }
        if (raw & (1 << 21)) != 0 {
            gpr_writes |= reg_bit(base);
        }
        return InsnEffects { gpr_reads, gpr_writes, flag_reads, flag_writes, flag_kills: flag_writes, predicated, barrier: false };
    }

    let op8 = (raw >> 20) & 0xFF;
    if condition != 0xF && op8 >= 0x18 && op8 <= 0x1F && (raw & 0x0000_0FF0) == 0x0000_0F90 {
        let base = (raw >> 16) & 0xF;
        let dest = (raw >> 12) & 0xF;
        gpr_reads |= reg_bit(base);
        gpr_writes |= reg_bit(dest);
        if matches!(op8, 0x19 | 0x1B | 0x1D | 0x1F) {
            gpr_reads |= reg_bit(raw & 0xF);
        }
        return InsnEffects { gpr_reads, gpr_writes, flag_reads, flag_writes, flag_kills: flag_writes, predicated, barrier: false };
    }

    if (raw & 0x0C00_0000) == 0x0400_0000 {
        let base = (raw >> 16) & 0xF;
        let dest = (raw >> 12) & 0xF;
        gpr_reads |= reg_bit(base);
        if (raw & (1 << 25)) == 0 {
            gpr_reads |= reg_bit(raw & 0xF);
        }
        if (raw & (1 << 25)) != 0 && (raw & 0xFF0) == 0x060 {
            flag_reads |= FLAG_C; // RRX offset
        }
        if (raw & (1 << 20)) != 0 {
            gpr_writes |= reg_bit(dest);
        } else {
            gpr_reads |= reg_bit(dest);
        }
        if (raw & (1 << 21)) != 0 || (raw & (1 << 24)) == 0 {
            gpr_writes |= reg_bit(base);
        }
        return InsnEffects { gpr_reads, gpr_writes, flag_reads, flag_writes, flag_kills: flag_writes, predicated, barrier: false };
    }

    if (raw & 0x0FC0_00F0) == 0x0000_0090 {
        gpr_reads |= reg_bit(raw & 0xF) | reg_bit((raw >> 8) & 0xF);
        if (raw & (1 << 21)) != 0 {
            gpr_reads |= reg_bit((raw >> 12) & 0xF);
        }
        gpr_writes |= reg_bit((raw >> 16) & 0xF);
        if (raw & (1 << 20)) != 0 {
            flag_writes = FLAG_NZ;
        }
        return InsnEffects { gpr_reads, gpr_writes, flag_reads, flag_writes, flag_kills: flag_writes, predicated, barrier: false };
    }

    if matches!(raw & 0x0FE0_00F0, 0x0080_0090 | 0x00A0_0090 | 0x00C0_0090 | 0x00E0_0090) {
        gpr_reads |= reg_bit(raw & 0xF) | reg_bit((raw >> 8) & 0xF);
        if (raw & (1 << 21)) != 0 {
            gpr_reads |= reg_bit((raw >> 12) & 0xF) | reg_bit((raw >> 16) & 0xF);
        }
        gpr_writes |= reg_bit((raw >> 12) & 0xF) | reg_bit((raw >> 16) & 0xF);
        if (raw & (1 << 20)) != 0 {
            flag_writes = FLAG_NZ;
        }
        return InsnEffects { gpr_reads, gpr_writes, flag_reads, flag_writes, flag_kills: flag_writes, predicated, barrier: false };
    }

    if (raw & 0x0FFF_0FFF) == 0x0EF1_0A10 {
        let core = (raw >> 12) & 0xF;
        if core == 15 {
            flag_writes = FLAG_NZCV;
        } else {
            gpr_writes |= reg_bit(core);
        }
        return InsnEffects { gpr_reads, gpr_writes, flag_reads, flag_writes, flag_kills: flag_writes, predicated, barrier: false };
    }

    if (raw & 0x0FFF_0FFF) == 0x0EE1_0A10 {
        gpr_reads |= reg_bit((raw >> 12) & 0xF);
        return InsnEffects { gpr_reads, gpr_writes, flag_reads, flag_writes, flag_kills: flag_writes, predicated, barrier: false };
    }

    if (raw & 0x0C00_0000) == 0x0C00_0000 {
        let core_pair = matches!(raw & 0x0FF0_0FD0, 0x0C40_0B10 | 0x0C50_0B10);
        let push = (raw & 0x0FBF_0E00) == 0x0D2D_0A00;
        let pop = (raw & 0x0FBF_0E00) == 0x0CBD_0A00;
        if core_pair {
            let first = (raw >> 12) & 0xF;
            let second = (raw >> 16) & 0xF;
            if (raw & (1 << 20)) != 0 {
                gpr_writes |= reg_bit(first) | reg_bit(second);
            } else {
                gpr_reads |= reg_bit(first) | reg_bit(second);
            }
        } else if push || pop {
            gpr_reads |= reg_bit(13);
            gpr_writes |= reg_bit(13);
        } else if (raw & 0x0E00_0E00) == 0x0C00_0A00 {
            let base = (raw >> 16) & 0xF;
            gpr_reads |= reg_bit(base);
            if (raw & (1 << 21)) != 0 {
                gpr_writes |= reg_bit(base);
            }
        } else if matches!(raw & 0x0F30_0E00, 0x0D00_0A00 | 0x0D10_0A00) {
            gpr_reads |= reg_bit((raw >> 16) & 0xF);
        } else if (raw & 0x0FF0_0F7F) == 0x0E00_0A10 {
            gpr_reads |= reg_bit((raw >> 12) & 0xF);
        } else if (raw & 0x0FF0_0F7F) == 0x0E10_0A10 {
            gpr_writes |= reg_bit((raw >> 12) & 0xF);
        }
        return InsnEffects { gpr_reads, gpr_writes, flag_reads, flag_writes, flag_kills: flag_writes, predicated, barrier: false };
    }

    let non_flag_misc = matches!(raw & 0x0FF0_00D0, 0x0740_0010 | 0x0740_0050)
        || (raw & 0x0F00_0010) == 0x0600_0010
        || matches!(
            raw & 0x0FF0_00F0,
            0x0100_0050 | 0x0120_0050 | 0x0140_0050 | 0x0160_0050 | 0x0040_0090 | 0x0060_0090
        )
        || (raw & 0x0FFF_0FF0) == 0x016F_0F10
        || matches!(raw & 0x0FF0_0090, 0x0100_0080 | 0x0120_0080 | 0x0140_0080 | 0x0160_0080)
        || (raw & 0x0E00_0090) == 0x0000_0090;
    if non_flag_misc {
        return InsnEffects {
            gpr_reads: ALL_GPRS,
            gpr_writes: ALL_GPRS,
            flag_reads,
            flag_writes: FLAG_NONE,
            flag_kills: FLAG_NONE,
            predicated,
            barrier: false,
        };
    }

    if (raw & 0x0C00_0000) == 0 {
        let opcode = (raw >> 21) & 0xF;
        let set_flags = (raw & (1 << 20)) != 0;
        let rn = (raw >> 16) & 0xF;
        let rd = (raw >> 12) & 0xF;
        let logical = matches!(opcode, 0x0 | 0x1 | 0x8 | 0x9 | 0xC | 0xD | 0xE | 0xF);
        let test = opcode >= 0x8 && opcode <= 0xB;
        if opcode != 0xD && opcode != 0xF {
            gpr_reads |= reg_bit(rn);
        }
        gpr_reads |= operand2_register_reads(raw);
        if !test {
            gpr_writes |= reg_bit(rd);
        }
        if (opcode >= 0x5 && opcode <= 0x7) || operand2_reads_carry(raw) {
            flag_reads |= FLAG_C;
        }
        let mut flag_kills = FLAG_NONE;
        if set_flags {
            if logical {
                if operand2_preserves_carry(raw) {
                    flag_writes = FLAG_NZ;
                    flag_kills = FLAG_NZ;
                } else if (raw & (1 << 25)) == 0 && (raw & (1 << 4)) != 0 {
                    // BI1a: Register-shifted logical-S may write C, must write N/Z.
                    flag_writes = FLAG_NZC;
                    flag_kills = FLAG_NZ;
                } else {
                    flag_writes = FLAG_NZC;
                    flag_kills = FLAG_NZC;
                }
            } else {
                flag_writes = FLAG_NZCV;
                flag_kills = FLAG_NZCV;
            }
        }
        return InsnEffects { gpr_reads, gpr_writes, flag_reads, flag_writes, flag_kills, predicated, barrier: false };
    }

    InsnEffects {
        gpr_reads: ALL_GPRS,
        gpr_writes: ALL_GPRS,
        flag_reads: flag_reads | FLAG_NZCV,
        flag_writes: FLAG_NZCV,
        flag_kills: FLAG_NZCV,
        predicated,
        barrier: true,
    }
}

#[inline]
const fn is_media_encoding(raw: u32) -> bool {
    (raw & 0x0E00_0010) == 0x0600_0010
}

#[inline]
const fn lr_write_is_call_or_frame(raw: u32) -> bool {
    if (raw & 0x0F00_0000) == 0x0B00_0000 || (raw & 0xFE00_0000) == 0xFA00_0000 {
        return true;
    }
    if (raw & 0x0FFF_FFF0) == 0x012F_FF30 {
        return true;
    }
    let base = (raw >> 16) & 0xF;
    if !is_media_encoding(raw)
        && (raw & 0x0C10_0000) == 0x0410_0000
        && base == 13
        && ((raw >> 12) & 0xF) == 14
    {
        return true;
    }
    if (raw & 0x0E10_0000) == 0x0810_0000 && base == 13 {
        return true;
    }
    false
}

#[inline]
const fn sp_write_is_frame(raw: u32) -> bool {
    if (raw & 0x0FFF_F000) == 0x028D_D000 || (raw & 0x0FFF_F000) == 0x024D_D000 {
        return true;
    }
    let base = (raw >> 16) & 0xF;
    let rt = (raw >> 12) & 0xF;
    if base != 13 {
        return false;
    }
    if (raw & 0x0E00_0000) == 0x0800_0000 {
        return !((raw & (1 << 20)) != 0 && (raw & (1 << 13)) != 0);
    }
    if (raw & 0x0E00_0E00) == 0x0C00_0A00
        && !matches!(raw & 0x0FF0_0FD0, 0x0C40_0B10 | 0x0C50_0B10)
    {
        return true;
    }
    if !is_media_encoding(raw) && (raw & 0x0C00_0000) == 0x0400_0000 {
        if (raw & (1 << 20)) != 0 && rt == 13 {
            return false;
        }
        return true;
    }
    if (raw & 0x0E00_0090) == 0x0000_0090 && (raw & 0x60) != 0 {
        let load = (raw & (1 << 20)) != 0;
        let op = (raw >> 5) & 3;
        if load && rt == 13 {
            return false;
        }
        if !load && op == 2 && (rt == 13 || ((rt + 1) & 0xF) == 13) {
            return false;
        }
        return true;
    }
    false
}

#[inline]
const fn gpr_writes_exact(raw: u32, gpr_writes: u16) -> u16 {
    let rn = (raw >> 16) & 0xF;
    let rt = (raw >> 12) & 0xF;
    if is_media_encoding(raw) {
        if matches!(raw & 0x0FF0_00D0, 0x0700_0010 | 0x0700_0050) {
            return reg_bit(rn);
        }
        if matches!(raw & 0x0FF0_00D0, 0x0740_0010 | 0x0740_0050) {
            return reg_bit(rn) | reg_bit(rt);
        }
        if (raw & 0x0F00_0010) == 0x0600_0010 {
            return reg_bit(rt);
        }
        return ALL_GPRS;
    }
    if gpr_writes != ALL_GPRS {
        return gpr_writes;
    }
    if (raw & 0x0E00_0090) == 0x0000_0090 && (raw & 0x60) != 0 {
        let mut writes = 0u16;
        let load = (raw & (1 << 20)) != 0;
        let op = (raw >> 5) & 3;
        if load {
            writes |= reg_bit(rt);
        } else if op == 2 {
            writes |= reg_bit(rt) | reg_bit((rt + 1) & 0xF);
        }
        if (raw & (1 << 24)) == 0 || (raw & (1 << 21)) != 0 {
            writes |= reg_bit(rn);
        }
        return writes;
    }
    if (raw & 0x0F00_00F0) == 0x0000_0090 {
        let is_umaal = (raw & 0x0FF0_00F0) == 0x0040_0090;
        return reg_bit(rn) | if (raw & (1 << 23)) != 0 || is_umaal { reg_bit(rt) } else { 0 };
    }
    if (raw & 0x0F90_0090) == 0x0100_0080 {
        return reg_bit(rn) | if (raw & 0x0060_0000) == 0x0040_0000 { reg_bit(rt) } else { 0 };
    }
    if (raw & 0x0FFF_0FF0) == 0x016F_0F10 {
        return reg_bit(rt);
    }
    if (raw & 0x0FB0_0FF0) == 0x0100_0090 {
        return reg_bit(rt);
    }
    ALL_GPRS
}

#[inline]
const fn compute_ip_insn_info(raw: u32) -> u16 {
    let eff = instruction_effects_raw(raw);
    let mut info = (eff.flag_reads as u16) | ((eff.flag_kills as u16) << 4);
    if eff.predicated {
        info |= 0x100;
    }
    if (eff.gpr_writes & 0x6000) != 0 || is_media_encoding(raw) {
        let writes = gpr_writes_exact(raw, eff.gpr_writes);
        if (writes & (1 << 13)) != 0 && !sp_write_is_frame(raw) {
            info |= 0x200;
        }
        if (writes & (1 << 14)) != 0 && !lr_write_is_call_or_frame(raw) {
            info |= 0x400;
        }
    }
    info
}

#[inline]
fn block_last_is_ldr_pc_sp(blk: &IrBlock) -> bool {
    blk.insns.last().map_or(false, |i| (i.raw & 0x0FFF_F000) == 0x049D_F000)
}

#[inline]
fn block_last_is_bx_reg(blk: &IrBlock) -> bool {
    blk.insns.last().map_or(false, |i| {
        (i.raw & 0x0FFF_FFF0) == 0x012F_FF10
            || ((i.raw & 0x0FFF_FFF0) == 0x01A0_F000 && (i.raw & 0xF) < 15)
    })
}

/// BX4: Detects ARMCC inline-table return helpers (`ADD rX, lr, op2; [POP {..}]; BX rX`,
/// e.g. `__fpl_fcheck_NaN2`), which return into the caller's code rather than tail-calling
/// an arbitrary `can_be_indirect_target` function.
fn block_last_is_lr_offset_return(blk: &IrBlock) -> bool {
    let Some(last) = blk.insns.last() else { return false };
    if (last.raw & 0xFFFF_FFF0) != 0xE12F_FF10 {
        return false;
    }
    let rm = last.raw & 0xF;
    if rm >= 14 {
        return false;
    }
    for insn in blk.insns[..blk.insns.len() - 1].iter().rev() {
        let w = insn.raw;
        // Skip unconditional POP (`LDMIA sp!, {...}`) that does not overwrite `rm`.
        if (w & 0xFFFF_0000) == 0xE8BD_0000 && (w & (1 << rm)) == 0 {
            continue;
        }
        // Unconditional ADD/SUB `rm, lr, op2`
        if (w & 0xFC00_0000) == 0xE000_0000 {
            let op = (w >> 21) & 0xF;
            let rn = (w >> 16) & 0xF;
            let rd = (w >> 12) & 0xF;
            if rd == rm && rn == 14 && (op == 0x4 || op == 0x2) {
                return true;
            }
        }
        break;
    }
    false
}

/// BX5: Non-returning 3DS CTR kernel SVCs (`0x03` ExitProcess, `0x09` ExitThread, `0x3C` Break).
#[inline]
fn block_last_is_noreturn_svc(blk: &IrBlock) -> bool {
    blk.insns.last().map_or(false, |i| {
        (i.raw & 0xFF00_0000) == 0xEF00_0000 && matches!(i.raw & 0xFF, 0x03 | 0x09 | 0x3C)
    })
}

#[inline]
fn block_last_is_stack_pop_return(blk: &IrBlock) -> bool {
    blk.insns.last().map_or(false, |i| {
        (i.raw & 0x0FFF_8000) == 0x08BD_8000 || (i.raw & 0x0FFF_F000) == 0x049D_F000
    })
}

/// BI1b: Returns true when a function with only standard frame SP writes only ever clobbers
/// `lr` on paths where `lr` has already been saved to `sp` (supporting shrink-wrapped prologues
/// like `cmp; bxeq lr; push {r4-r11, lr}`), and every exit block returning via `lr` or
/// tail-branching externally either has `lr` untouched or restores `lr` from `sp`.
fn function_lr_scratch_is_frame_balanced(
    f: &IrFunction,
    idx_of: &FxHashMap<u32, usize>,
    entry_idx: i32,
) -> bool {
    let n = f.blocks.len();
    if entry_idx < 0 || n == 0 {
        return false;
    }
    let eidx = entry_idx as usize;

    let mut blk_succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (bi, blk) in f.blocks.iter().enumerate() {
        for e in &blk.successors {
            if let Some(t) = e.target {
                if let Some(&si) = idx_of.get(&t) {
                    if !blk_succs[bi].contains(&si) {
                        blk_succs[bi].push(si);
                    }
                }
            }
        }
    }

    // BY1: Exact per-instruction `(saved, dirty)` forward dataflow across blocks so shrink-wrapped
    // `PUSH {..., lr} ... <lr scratch> ... POP {..., lr} ... BX lr` frames (e.g. `__aeabi_memcpy`
    // `0x00292354`) clear `lr_dirty_in` after `POP {..., lr}` instead of staying tainted until exit.
    let step_block = |blk: &IrBlock, mut saved: bool, mut dirty: bool| -> Option<(bool, bool)> {
        let is_expl = is_explicit_lr_call_block(blk);
        for insn in &blk.insns {
            let w = insn.raw;
            if (w & 0xFFFF_4000) == 0xE92D_4000 || w == 0xE52D_E004 {
                if !dirty {
                    saved = true;
                }
                continue;
            }
            if (w & 0xFFFF_4000) == 0xE8BD_4000
                || (w & 0xFFFF_F000) == 0xE49D_E000
                || (w & 0xFFFF_F000) == 0xE59D_E000
            {
                if saved {
                    dirty = false;
                    if (w & 0xFFFF_F000) != 0xE59D_E000 {
                        saved = false;
                    }
                } else {
                    dirty = true;
                }
                continue;
            }
            let info = compute_ip_insn_info(w);
            if (info & 0x400) != 0 && !is_expl {
                if !saved {
                    return None;
                }
                dirty = true;
            }
        }
        Some((saved, dirty))
    };

    // Forward must-analysis: `lr_saved_in[bi]` = true iff entry `lr` is saved on EVERY path to `bi`.
    // Also track `lr_dirty_in[bi]` = true iff `lr` MAY currently differ from entry `lr` on SOME path.
    let mut reachable = vec![false; n];
    reachable[eidx] = true;
    let mut lr_saved_in = vec![true; n];
    lr_saved_in[eidx] = false;
    let mut lr_dirty_in = vec![false; n];
    let mut changed = true;
    while changed {
        changed = false;
        for bi in 0..n {
            if !reachable[bi] {
                continue;
            }
            let Some((saved_out, dirty_out)) = step_block(&f.blocks[bi], lr_saved_in[bi], lr_dirty_in[bi]) else {
                return false;
            };
            for &si in &blk_succs[bi] {
                if !reachable[si] {
                    reachable[si] = true;
                    lr_saved_in[si] = saved_out;
                    lr_dirty_in[si] = dirty_out;
                    changed = true;
                } else {
                    let ns = lr_saved_in[si] && saved_out;
                    let nd = lr_dirty_in[si] || dirty_out;
                    if ns != lr_saved_in[si] || nd != lr_dirty_in[si] {
                        lr_saved_in[si] = ns;
                        lr_dirty_in[si] = nd;
                        changed = true;
                    }
                }
            }
        }
    }

    for (bi, blk) in f.blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        let is_ldr_pc_sp = block_last_is_ldr_pc_sp(blk);
        let has_resumes = blk.successors.iter().any(|e| e.kind == EdgeKind::Resume);
        let mut needs_lr_clean = false;
        for e in &blk.successors {
            let eff_kind = if e.kind == EdgeKind::IndirectBranch && is_ldr_pc_sp {
                EdgeKind::Return
            } else {
                e.kind
            };
            let is_internal = e.target.map_or(false, |t| idx_of.contains_key(&t));
            if is_internal {
                continue;
            }
            match eff_kind {
                EdgeKind::Return => {
                    if !block_last_is_stack_pop_return(blk) {
                        needs_lr_clean = true;
                    }
                }
                EdgeKind::Branch | EdgeKind::IndirectBranch | EdgeKind::Fallthrough
                    if !has_resumes =>
                {
                    needs_lr_clean = true;
                }
                _ => {}
            }
        }
        if needs_lr_clean {
            let Some((_, dirty_out)) = step_block(blk, lr_saved_in[bi], lr_dirty_in[bi]) else {
                return false;
            };
            if dirty_out {
                return false;
            }
        }
    }
    true
}

fn is_explicit_lr_call_block(blk: &IrBlock) -> bool {
    let mut has_resume = false;
    let mut has_transfer = false;
    for e in &blk.successors {
        if e.kind == EdgeKind::Svc || e.has_cond {
            return false;
        }
        match e.kind {
            EdgeKind::Resume => has_resume = true,
            EdgeKind::Branch | EdgeKind::IndirectBranch | EdgeKind::IndirectCall => has_transfer = true,
            _ => {}
        }
    }
    has_resume && has_transfer
}

/// BN2: 47-bit packed GPR (`r0..r14` in bits `0..14`) + VFP (`s0..s31` in bits `16..47`) mask.
pub const ALL_GPR_VFP_REGS: u64 = 0x0000_FFFF_FFFF_7FFF;

#[inline]
pub(crate) const fn insn_reg_rw_kills(raw: u32) -> (u64, u64) {
    // BLX Rm: callee reads are handled by the CFG (`dyn_ind_call`/`dyn_ind_tail`); the
    // instruction itself reads `Rm` and writes `lr` (conservatively not killed).
    if (raw >> 28) != 0xF && (raw & 0x0FFF_FFF0) == 0x012F_FF30 {
        let rm = raw & 0xF;
        let r = if rm < 15 { 1u64 << rm } else { 0 };
        return (r, 0);
    }
    // 3DS/CTR `SVC #imm`: kernel syscalls read/write GPRs only (`r0..r14`), never VFP `s0..s31`.
    // Any VFP register read by the thread after resuming from `SVC` flows via the resume edge.
    if (raw >> 28) != 0xF && (raw & 0x0F00_0000) == 0x0F00_0000 {
        return (0x7FFF, 0);
    }
    let (gr, gw, vr, vw, may_throw) = crate::program_info::insn_gpr_vfp_rw(raw);
    if may_throw {
        return (ALL_GPR_VFP_REGS, 0);
    }
    let reads = (gr as u64) | ((vr as u64) << 16);
    if (raw >> 28) != 0xE {
        return (reads, 0);
    }
    // Conservative unknown/fallback encodings report `gr == gw == 0x7FFF` or `vw == 0xFFFF_FFFF`:
    // never treat conservative over-approximated writes as kills!
    let g_kills = if gr == 0x7FFF && gw == 0x7FFF { 0u64 } else { gw as u64 };
    let v_kills = if vw == 0xFFFF_FFFF { 0u64 } else { (vw as u64) << 16 };
    (reads, g_kills | v_kills)
}

/// Whole-program interprocedural flag & register liveness results.
pub struct InterproceduralFlags {
    pub entry_live: FxHashMap<u32, u8>,
    pub returns_live: FxHashMap<u32, u8>,
    pub entry_reads: FxHashMap<u32, u8>,
    /// BI1b: Flags live into an `IndirectCall` (`BLX rN`) with an internal resume block.
    pub indirect_call_flags: u8,
    /// BI1b: Flags live into an `IndirectBranch` (`BX rN`) tail transfer.
    pub indirect_tail_flags: u8,
    /// BN2: GPRs (`r0..r14`, bit `13` always set) live upon normal return (`kind == 0`).
    pub return_live_gprs: FxHashMap<u32, u16>,
    /// BN2: VFP single-precision lanes (`s0..s31`) live upon normal return (`kind == 0`).
    pub return_live_vfp: FxHashMap<u32, u32>,
    /// BO2: True when caller requested conservative all-returns-live parity mode.
    pub all_returns_live: bool,
    /// BX2: Flags unconditionally overwritten on every path from entry to return for
    /// `!may_return_elsewhere` functions (missing entry means `may_return_elsewhere` or external).
    pub must_kill_flags: FxHashMap<u32, u8>,
}

/// Exact port of `compute_interprocedural_flags` in `whole_aot_optimization_ir.py`.
pub fn compute_interprocedural_flags(
    functions: &[IrFunction],
    external_call_targets: &HashSet<u32>,
    all_returns_live: bool,
) -> InterproceduralFlags {
    let empty_ext = HashMap::new();
    compute_interprocedural_flags_with_ext(functions, external_call_targets, &empty_ext, all_returns_live)
}

pub fn compute_interprocedural_flags_with_ext(
    functions: &[IrFunction],
    external_call_targets: &HashSet<u32>,
    external_access: &HashMap<u32, ExternalAccess>,
    all_returns_live: bool,
) -> InterproceduralFlags {
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(12);
    compute_interprocedural_flags_with_ext_jobs(
        functions,
        external_call_targets,
        external_access,
        all_returns_live,
        workers,
    )
}

pub fn compute_interprocedural_flags_with_ext_jobs(
    functions: &[IrFunction],
    external_call_targets: &HashSet<u32>,
    external_access: &HashMap<u32, ExternalAccess>,
    all_returns_live: bool,
    jobs: usize,
) -> InterproceduralFlags {
    let n_fns = functions.len();
    let mut entry_to_idx: FxHashMap<u32, usize> = fx_map_cap(n_fns);
    for (i, f) in functions.iter().enumerate() {
        entry_to_idx.insert(f.entry, i);
    }

    // Union-find for functions sharing block PCs
    let mut parent: Vec<usize> = (0..n_fns).collect();
    fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }

    let mut first_owner: FxHashMap<u32, usize> = fx_map_cap(n_fns * 4);
    let mut callers_of: Vec<Vec<usize>> = vec![Vec::new(); n_fns];
    let mut call_resumes: Vec<Vec<(Option<usize>, i32)>> = vec![Vec::new(); n_fns];
    let mut tail_targets: Vec<Vec<usize>> = vec![Vec::new(); n_fns];
    let mut untracked_tail: Vec<bool> = vec![false; n_fns];
    let mut may_return_elsewhere: Vec<bool> = vec![false; n_fns];

    struct CompiledFn {
        n: usize,
        entry_idx: i32,
        gens: Vec<u8>,
        nkills: Vec<u8>,
        succ_idxs: Vec<Vec<usize>>,
        static_exits: Vec<u8>,
        dyn_ret_idxs: Vec<usize>,
        /// Normal direct calls with internal resume (Pass 2 uses `entry_reads` when `!may_return_elsewhere[ci]`).
        dyn_call_er_blocks: Vec<(usize, Vec<usize>)>,
        /// Direct calls without internal resume (Pass 2 uses `entry_live`).
        dyn_call_el_blocks: Vec<(usize, Vec<usize>)>,
        /// Direct tail branches `B ci` (Pass 2 uses exact context-sensitive `entry_reads | (own_returns & !must_kill)`).
        dyn_tail_blocks: Vec<(usize, Vec<usize>)>,
        /// Indirect calls (`BLX rN`) with internal resume.
        dyn_ind_call_idxs: Vec<usize>,
        /// Indirect tail transfers (`BX rN`) or indirect calls without internal resume.
        dyn_ind_tail_idxs: Vec<usize>,
        // BN2: 47-bit GPR+VFP liveness data (sharing the same CFG & call-graph)
        reg_gens: Vec<u64>,
        reg_nkills: Vec<u64>,
        reg_static_exits: Vec<u64>,
        reg_dyn_ret_idxs: Vec<usize>,
        reg_dyn_call_er_blocks: Vec<(usize, Vec<usize>)>,
        reg_dyn_call_el_blocks: Vec<(usize, Vec<usize>)>,
        reg_dyn_tail_blocks: Vec<(usize, Vec<usize>)>,
        reg_dyn_ind_call_idxs: Vec<usize>,
        reg_dyn_ind_tail_idxs: Vec<usize>,
        /// BN2: For blocks ending in a single unconditional direct `BL ci` with a single internal
        /// resume successor, stores `Some(ci)` so `must_write[ci]` can kill overwritten regs.
        uncond_direct_callee: Vec<Option<usize>>,
        /// BN2: Whether block `bi` has an external exit other than `Return` or direct tail `Branch`.
        has_other_ext_exit: Vec<bool>,
        /// BN2: Direct tail-branch targets per block (for transitive `must_write`).
        direct_tail_callees: Vec<Vec<usize>>,
        /// Blocks with `has_other_ext_exit[bi] || !direct_tail_callees[bi].is_empty()`.
        non_ret_exit_blocks: Vec<usize>,
        /// Whether any block in this function calls/tail-branches to another function in must-kill/write.
        has_must_deps: bool,
    }

    struct PerFnBuild {
        compiled: CompiledFn,
        called_cis: Vec<usize>,
        call_resumes: Vec<(Option<usize>, i32)>,
        tail_targets: Vec<usize>,
        untracked_tail: bool,
        may_return_elsewhere: bool,
    }

    let build_one = |f: &IrFunction| -> PerFnBuild {
        let blocks = &f.blocks;
        let n = blocks.len();
        if n == 0 {
            return PerFnBuild {
                compiled: CompiledFn {
                    n: 0, entry_idx: -1, gens: Vec::new(), nkills: Vec::new(),
                    succ_idxs: Vec::new(), static_exits: Vec::new(),
                    dyn_ret_idxs: Vec::new(), dyn_call_er_blocks: Vec::new(),
                    dyn_call_el_blocks: Vec::new(), dyn_tail_blocks: Vec::new(),
                    dyn_ind_call_idxs: Vec::new(),
                    dyn_ind_tail_idxs: Vec::new(),
                    reg_gens: Vec::new(), reg_nkills: Vec::new(),
                    reg_static_exits: Vec::new(), reg_dyn_ret_idxs: Vec::new(),
                    reg_dyn_call_er_blocks: Vec::new(), reg_dyn_call_el_blocks: Vec::new(),
                    reg_dyn_tail_blocks: Vec::new(),
                    reg_dyn_ind_call_idxs: Vec::new(), reg_dyn_ind_tail_idxs: Vec::new(),
                    uncond_direct_callee: Vec::new(), has_other_ext_exit: Vec::new(),
                    direct_tail_callees: Vec::new(), non_ret_exit_blocks: Vec::new(),
                    has_must_deps: false,
                },
                called_cis: Vec::new(),
                call_resumes: Vec::new(),
                tail_targets: Vec::new(),
                untracked_tail: false,
                may_return_elsewhere: false,
            };
        }
        let mut idx_of: FxHashMap<u32, usize> = fx_map_cap(n);
        let mut gens = vec![0u8; n];
        let mut nkills = vec![0xFFu8; n];
        let mut reg_gens = vec![0u64; n];
        let mut reg_nkills = vec![ALL_GPR_VFP_REGS; n];
        let mut sp_bad = false;
        let mut lr_bad = false;
        for (bi, blk) in blocks.iter().enumerate() {
            idx_of.insert(blk.pc, bi);
            let mut gen = 0u8;
            let mut kill = 0u8;
            let mut rgen = 0u64;
            let mut rkill = 0u64;
            let mut bad_flags = 0u16;
            for insn in blk.insns.iter().rev() {
                let info = compute_ip_insn_info(insn.raw);
                bad_flags |= info;
                let fr = (info & 0xF) as u8;
                if (info & 0x100) != 0 {
                    gen |= fr;
                } else {
                    let fk = ((info >> 4) & 0xF) as u8;
                    gen = (gen & !fk) | fr;
                    kill |= fk;
                }
                let (rr, rk) = insn_reg_rw_kills(insn.raw);
                rgen = (rgen & !rk) | rr;
                rkill |= rk;
            }
            gens[bi] = gen;
            nkills[bi] = !kill;
            reg_gens[bi] = rgen;
            reg_nkills[bi] = ALL_GPR_VFP_REGS & !rkill;
            if (bad_flags & 0x200) != 0 {
                sp_bad = true;
            }
            if (bad_flags & 0x400) != 0 && !is_explicit_lr_call_block(blk) {
                lr_bad = true;
            }
        }
        let entry_idx = idx_of.get(&f.entry).map_or(-1, |&x| x as i32);
        let mre = sp_bad
            || (lr_bad && !function_lr_scratch_is_frame_balanced(f, &idx_of, entry_idx));

        let mut called_cis: Vec<usize> = Vec::new();
        let mut fn_call_resumes: Vec<(Option<usize>, i32)> = Vec::new();
        let mut fn_tail_targets: Vec<usize> = Vec::new();
        let mut fn_untracked_tail = false;

        let mut succ_idxs: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut static_exits = vec![0u8; n];
        let mut dyn_ret_idxs: Vec<usize> = Vec::new();
        let mut dyn_call_er_blocks: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut dyn_call_el_blocks: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut dyn_tail_blocks: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut dyn_ind_call_idxs: Vec<usize> = Vec::new();
        let mut dyn_ind_tail_idxs: Vec<usize> = Vec::new();
        let mut reg_static_exits = vec![0u64; n];
        let mut reg_dyn_ret_idxs: Vec<usize> = Vec::new();
        let mut reg_dyn_call_er_blocks: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut reg_dyn_call_el_blocks: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut reg_dyn_tail_blocks: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut reg_dyn_ind_call_idxs: Vec<usize> = Vec::new();
        let mut reg_dyn_ind_tail_idxs: Vec<usize> = Vec::new();
        let mut uncond_direct_callee: Vec<Option<usize>> = vec![None; n];
        let mut has_other_ext_exit: Vec<bool> = vec![false; n];
        let mut direct_tail_callees: Vec<Vec<usize>> = vec![Vec::new(); n];

        for (bi, blk) in blocks.iter().enumerate() {
            if blk.successors.is_empty() {
                static_exits[bi] = FLAG_NZCV;
                reg_static_exits[bi] = ALL_GPR_VFP_REGS;
                has_other_ext_exit[bi] = true;
                continue;
            }
            let is_ldr_pc_sp = block_last_is_ldr_pc_sp(blk);
            let is_lr_off_ret = block_last_is_lr_offset_return(blk);
            let is_bx_reg = block_last_is_bx_reg(blk);
            let is_noreturn_svc = !all_returns_live && block_last_is_noreturn_svc(blk);
            // Call-graph & tail-call classification
            let mut resumes: Vec<i32> = Vec::new();
            let mut is_call = false;
            for e in &blk.successors {
                match e.kind {
                    EdgeKind::Resume => {
                        if let Some(t) = e.target {
                            resumes.push(idx_of.get(&t).map_or(-1, |&x| x as i32));
                        }
                    }
                    EdgeKind::DirectCall | EdgeKind::Call | EdgeKind::IndirectCall => {
                        is_call = true;
                    }
                    _ => {}
                }
            }
            if resumes.is_empty() && is_call {
                for e in &blk.successors {
                    if e.kind == EdgeKind::Fallthrough {
                        if let Some(t) = e.target {
                            resumes.push(idx_of.get(&t).map_or(-1, |&x| x as i32));
                        }
                    }
                }
            }
            let has_internal_resumes = !resumes.is_empty() && resumes.iter().all(|&r| r >= 0);
            let has_resumes = !resumes.is_empty();
            if resumes.is_empty() {
                resumes.push(-1);
            }

            let mut fixed_mask = 0u8;
            let mut uses_ret = false;
            let mut uses_ind_call = false;
            let mut uses_ind_tail = false;
            let mut callee_er_list: Vec<usize> = Vec::new();
            let mut callee_el_list: Vec<usize> = Vec::new();
            let mut callee_tail_list: Vec<usize> = Vec::new();

            let mut reg_fixed_mask = 0u64;
            let mut reg_uses_ret = false;
            let mut reg_uses_ind_call = false;
            let mut reg_uses_ind_tail = false;
            let mut reg_callee_er_list: Vec<usize> = Vec::new();
            let mut reg_callee_el_list: Vec<usize> = Vec::new();
            let mut reg_callee_tail_list: Vec<usize> = Vec::new();

            for e in &blk.successors {
                if is_noreturn_svc && e.kind == EdgeKind::Resume {
                    continue;
                }
                // BE1b/BI1b/BX4: `LDR{cond} pc, [sp], #imm` and `ADD rX, lr, op2; [POP]; BX rX`
                // return to the caller (not an arbitrary indirect tail call).
                let eff_kind = if e.kind == EdgeKind::IndirectBranch && (is_ldr_pc_sp || is_lr_off_ret) {
                    EdgeKind::Return
                } else {
                    e.kind
                };
                let target_idx = e.target.and_then(|t| idx_of.get(&t).copied());
                // 1. Call-graph recording
                if !matches!(eff_kind, EdgeKind::Resume | EdgeKind::Return | EdgeKind::Svc) {
                    let transfer_call = matches!(
                        eff_kind,
                        EdgeKind::DirectCall | EdgeKind::Call | EdgeKind::IndirectCall
                    ) || (has_resumes
                        && matches!(
                            eff_kind,
                            EdgeKind::Branch | EdgeKind::IndirectBranch | EdgeKind::Unknown
                        ));
                    if transfer_call {
                        if let Some(ci) = e.target.and_then(|t| entry_to_idx.get(&t).copied()) {
                            called_cis.push(ci);
                            for &r_idx in &resumes {
                                fn_call_resumes.push((Some(ci), r_idx));
                            }
                        } else if !e.target.map_or(false, |t| external_access.contains_key(&t)) {
                            // AZ1: Known leaf external overrides return directly to their caller
                            // and never dispatch to another compiled function.
                            for &r_idx in &resumes {
                                fn_call_resumes.push((None, r_idx));
                            }
                        }
                    } else if target_idx.is_none() {
                        if eff_kind == EdgeKind::Branch
                            || (eff_kind == EdgeKind::Fallthrough && !is_call)
                        {
                            if let Some(ci) = e.target.and_then(|t| entry_to_idx.get(&t).copied()) {
                                called_cis.push(ci);
                                if !fn_tail_targets.contains(&ci) {
                                    fn_tail_targets.push(ci);
                                }
                                if !direct_tail_callees[bi].contains(&ci) {
                                    direct_tail_callees[bi].push(ci);
                                }
                            } else if !e.target.and_then(|t| external_access.get(&t))
                                .map_or(false, |ext| !ext.in_flags && !ext.out_flags)
                            {
                                fn_untracked_tail = true;
                            }
                        } else {
                            fn_untracked_tail = true;
                        }
                    }
                }
                // 2. Intra-function CFG + static/dynamic exit flags & registers
                if let Some(s_idx) = target_idx {
                    if !succ_idxs[bi].contains(&s_idx) {
                        succ_idxs[bi].push(s_idx);
                    }
                    continue;
                }
                if fixed_mask != FLAG_NZCV {
                    match eff_kind {
                        EdgeKind::DirectCall
                        | EdgeKind::Branch
                        | EdgeKind::Call
                        | EdgeKind::Fallthrough
                            if eff_kind != EdgeKind::Fallthrough || !is_call =>
                        {
                            let is_tail = matches!(eff_kind, EdgeKind::Branch | EdgeKind::Fallthrough);
                            if let Some(ci) = e.target.and_then(|t| entry_to_idx.get(&t).copied()) {
                                if is_tail {
                                    if !callee_tail_list.contains(&ci) {
                                        callee_tail_list.push(ci);
                                    }
                                } else if has_internal_resumes {
                                    if !callee_er_list.contains(&ci) {
                                        callee_er_list.push(ci);
                                    }
                                } else if !callee_el_list.contains(&ci) {
                                    callee_el_list.push(ci);
                                }
                            } else if let Some(ext) = e.target.and_then(|t| external_access.get(&t)) {
                                if ext.in_flags {
                                    fixed_mask = FLAG_NZCV;
                                } else if is_tail {
                                    if !ext.out_flags {
                                        uses_ret = true;
                                    } else {
                                        fixed_mask = FLAG_NZCV;
                                    }
                                }
                            } else {
                                fixed_mask = FLAG_NZCV;
                            }
                        }
                        EdgeKind::Return => {
                            uses_ret = true;
                        }
                        EdgeKind::IndirectCall if !all_returns_live => {
                            if has_internal_resumes {
                                uses_ind_call = true;
                            } else {
                                uses_ind_tail = true;
                            }
                        }
                        EdgeKind::IndirectBranch if !all_returns_live && is_bx_reg => {
                            uses_ind_tail = true;
                        }
                        EdgeKind::Svc if !all_returns_live => {}
                        _ => {
                            fixed_mask = FLAG_NZCV;
                        }
                    }
                }
                if reg_fixed_mask != ALL_GPR_VFP_REGS {
                    match eff_kind {
                        EdgeKind::DirectCall
                        | EdgeKind::Branch
                        | EdgeKind::Call
                        | EdgeKind::Fallthrough
                            if eff_kind != EdgeKind::Fallthrough || !is_call =>
                        {
                            let is_tail = matches!(eff_kind, EdgeKind::Branch | EdgeKind::Fallthrough);
                            if let Some(ci) = e.target.and_then(|t| entry_to_idx.get(&t).copied()) {
                                if is_tail {
                                    if !reg_callee_tail_list.contains(&ci) {
                                        reg_callee_tail_list.push(ci);
                                    }
                                } else if has_internal_resumes {
                                    if !reg_callee_er_list.contains(&ci) {
                                        reg_callee_er_list.push(ci);
                                    }
                                } else if !reg_callee_el_list.contains(&ci) {
                                    reg_callee_el_list.push(ci);
                                }
                            } else if let Some(ext) = e.target.and_then(|t| external_access.get(&t)) {
                                reg_fixed_mask |= (ext.in_gpr_mask as u64)
                                    | if ext.touches_vfp { 0xFFFF_FFFFu64 << 16 } else { 0 };
                                if is_tail {
                                    reg_uses_ret = true;
                                    has_other_ext_exit[bi] = true;
                                }
                            } else {
                                reg_fixed_mask = ALL_GPR_VFP_REGS;
                                has_other_ext_exit[bi] = true;
                            }
                        }
                        EdgeKind::Return => {
                            reg_uses_ret = true;
                        }
                        EdgeKind::IndirectCall if !all_returns_live => {
                            if has_internal_resumes {
                                reg_uses_ind_call = true;
                            } else {
                                reg_uses_ind_tail = true;
                                has_other_ext_exit[bi] = true;
                            }
                        }
                        EdgeKind::IndirectBranch if !all_returns_live && is_bx_reg => {
                            reg_uses_ind_tail = true;
                            has_other_ext_exit[bi] = true;
                        }
                        EdgeKind::Svc if !all_returns_live => {
                            // BO2: 3DS/CTR kernel SVCs read GPRs only (`r0..r14`), never VFP `s0..s31`.
                            reg_fixed_mask |= 0x7FFF;
                            has_other_ext_exit[bi] = true;
                        }
                        _ => {
                            reg_fixed_mask = ALL_GPR_VFP_REGS;
                            has_other_ext_exit[bi] = true;
                        }
                    }
                } else {
                    has_other_ext_exit[bi] = true;
                }
            }
            if succ_idxs[bi].len() == 1
                && reg_callee_er_list.len() == 1
                && reg_callee_el_list.is_empty()
                && reg_callee_tail_list.is_empty()
                && !reg_uses_ind_call
                && !reg_uses_ind_tail
                && !reg_uses_ret
                && reg_fixed_mask == 0
                && blk.insns.last().map_or(false, |i| {
                    (i.raw >> 28) == 0xE && (i.raw & 0x0F00_0000) == 0x0B00_0000
                })
            {
                uncond_direct_callee[bi] = Some(reg_callee_er_list[0]);
            }
            static_exits[bi] = fixed_mask;
            if fixed_mask != FLAG_NZCV {
                if uses_ret {
                    dyn_ret_idxs.push(bi);
                }
                if uses_ind_call {
                    dyn_ind_call_idxs.push(bi);
                }
                if uses_ind_tail {
                    dyn_ind_tail_idxs.push(bi);
                }
                if !callee_er_list.is_empty() {
                    dyn_call_er_blocks.push((bi, callee_er_list));
                }
                if !callee_el_list.is_empty() {
                    dyn_call_el_blocks.push((bi, callee_el_list));
                }
                if !callee_tail_list.is_empty() {
                    dyn_tail_blocks.push((bi, callee_tail_list));
                }
            }
            reg_static_exits[bi] = reg_fixed_mask;
            if reg_fixed_mask != ALL_GPR_VFP_REGS {
                if reg_uses_ret {
                    reg_dyn_ret_idxs.push(bi);
                }
                if reg_uses_ind_call {
                    reg_dyn_ind_call_idxs.push(bi);
                }
                if reg_uses_ind_tail {
                    reg_dyn_ind_tail_idxs.push(bi);
                }
                if !reg_callee_er_list.is_empty() {
                    reg_dyn_call_er_blocks.push((bi, reg_callee_er_list));
                }
                if !reg_callee_el_list.is_empty() {
                    reg_dyn_call_el_blocks.push((bi, reg_callee_el_list));
                }
                if !reg_callee_tail_list.is_empty() {
                    reg_dyn_tail_blocks.push((bi, reg_callee_tail_list));
                }
            }
        }

        let mut non_ret_exit_blocks: Vec<usize> = Vec::new();
        let mut has_must_deps = false;
        for bi in 0..n {
            if has_other_ext_exit[bi] || !direct_tail_callees[bi].is_empty() {
                non_ret_exit_blocks.push(bi);
            }
            if uncond_direct_callee[bi].is_some() || !direct_tail_callees[bi].is_empty() {
                has_must_deps = true;
            }
        }

        PerFnBuild {
            compiled: CompiledFn {
                n,
                entry_idx,
                gens,
                nkills,
                succ_idxs,
                static_exits,
                dyn_ret_idxs,
                dyn_call_er_blocks,
                dyn_call_el_blocks,
                dyn_tail_blocks,
                dyn_ind_call_idxs,
                dyn_ind_tail_idxs,
                reg_gens,
                reg_nkills,
                reg_static_exits,
                reg_dyn_ret_idxs,
                reg_dyn_call_er_blocks,
                reg_dyn_call_el_blocks,
                reg_dyn_tail_blocks,
                reg_dyn_ind_call_idxs,
                reg_dyn_ind_tail_idxs,
                uncond_direct_callee,
                has_other_ext_exit,
                direct_tail_callees,
                non_ret_exit_blocks,
                has_must_deps,
            },
            called_cis,
            call_resumes: fn_call_resumes,
            tail_targets: fn_tail_targets,
            untracked_tail: fn_untracked_tail,
            may_return_elsewhere: mre,
        }
    };

    let per_fn: Vec<PerFnBuild> = if jobs > 1 && n_fns >= 256 {
        let workers = jobs.min(n_fns);
        let chunk_size = (n_fns + workers - 1) / workers;
        let parts: Vec<Vec<PerFnBuild>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for slice in functions.chunks(chunk_size) {
                let build_ref = &build_one;
                handles.push(scope.spawn(move || {
                    let mut out = Vec::with_capacity(slice.len());
                    for f in slice {
                        out.push(build_ref(f));
                    }
                    out
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("interprocedural liveness worker"))
                .collect()
        });
        let mut flat = Vec::with_capacity(n_fns);
        for p in parts {
            flat.extend(p);
        }
        flat
    } else {
        functions.iter().map(build_one).collect()
    };

    let mut compiled: Vec<CompiledFn> = Vec::with_capacity(n_fns);
    for (fi, item) in per_fn.into_iter().enumerate() {
        for blk in &functions[fi].blocks {
            let other = *first_owner.entry(blk.pc).or_insert(fi);
            if other != fi {
                let a = uf_find(&mut parent, other);
                let b = uf_find(&mut parent, fi);
                if a != b {
                    parent[b] = a;
                }
            }
        }
        for ci in item.called_cis {
            callers_of[ci].push(fi);
        }
        call_resumes[fi] = item.call_resumes;
        tail_targets[fi] = item.tail_targets;
        untracked_tail[fi] = item.untracked_tail;
        may_return_elsewhere[fi] = item.may_return_elsewhere;
        compiled.push(item.compiled);
    }

    for c in &mut callers_of {
        c.sort_unstable();
        c.dedup();
    }

    let mut root_of = vec![0usize; n_fns];
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); n_fns];
    let mut group_can_be_indirect = vec![false; n_fns];
    for fi in 0..n_fns {
        let r = uf_find(&mut parent, fi);
        root_of[fi] = r;
        members[r].push(fi);
        if functions[fi].can_be_indirect_target {
            group_can_be_indirect[r] = true;
        }
    }

    // Run the NZCV flags fixpoints and the independent BN2 47-bit GPR+VFP fixpoints
    // concurrently when multiple worker threads are available.
    let solve_flags = || -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, u8, u8, u8) {
        let mut fn_live_in: Vec<Vec<u8>> = compiled
            .iter()
            .map(|c| if c.n > 1 { vec![0u8; c.n] } else { Vec::new() })
            .collect();

        // BX2: Monotone forward must-kill-flags fixpoint (leaf-first worklist).
        let mut must_kill_flags = vec![0u8; n_fns];
        let mut worklist: VecDeque<usize> = VecDeque::with_capacity(n_fns);
        let mut queued = vec![true; n_fns];
        if !all_returns_live {
            for fi in 0..n_fns {
                if !compiled[fi].has_must_deps {
                    worklist.push_back(fi);
                }
            }
            for fi in 0..n_fns {
                if compiled[fi].has_must_deps {
                    worklist.push_back(fi);
                }
            }
            let mut mk_in_buf: Vec<u8> = Vec::new();
            let mut mk_reach_buf: Vec<bool> = Vec::new();
            while let Some(fi) = worklist.pop_front() {
                queued[fi] = false;
                if may_return_elsewhere[fi] {
                    continue;
                }
                let c = &compiled[fi];
                if c.n == 0 || c.entry_idx < 0 {
                    continue;
                }
                let eidx = c.entry_idx as usize;
                let new_mk = if c.n == 1 {
                    let mut mk = FLAG_NZCV & !c.nkills[0];
                    if let Some(ci) = c.uncond_direct_callee[0] {
                        if !may_return_elsewhere[ci] {
                            mk |= must_kill_flags[ci];
                        }
                    }
                    if !c.dyn_ret_idxs.is_empty() || c.has_other_ext_exit[0] {
                        mk
                    } else if !c.direct_tail_callees[0].is_empty() {
                        let mut tail_mk = FLAG_NZCV;
                        for &ti in &c.direct_tail_callees[0] {
                            tail_mk &= mk
                                | if !may_return_elsewhere[ti] {
                                    must_kill_flags[ti]
                                } else {
                                    0
                                };
                        }
                        tail_mk
                    } else {
                        0
                    }
                } else {
                    mk_in_buf.clear();
                    mk_in_buf.resize(c.n, FLAG_NZCV);
                    mk_reach_buf.clear();
                    mk_reach_buf.resize(c.n, false);
                    mk_in_buf[eidx] = 0;
                    mk_reach_buf[eidx] = true;
                    let mut changed = true;
                    while changed {
                        changed = false;
                        for bi in 0..c.n {
                            if !mk_reach_buf[bi] {
                                continue;
                            }
                            let mut mk_out = mk_in_buf[bi] | (FLAG_NZCV & !c.nkills[bi]);
                            if let Some(ci) = c.uncond_direct_callee[bi] {
                                if !may_return_elsewhere[ci] {
                                    mk_out |= must_kill_flags[ci];
                                }
                            }
                            for &s in &c.succ_idxs[bi] {
                                if !mk_reach_buf[s] {
                                    mk_reach_buf[s] = true;
                                    mk_in_buf[s] = mk_out;
                                    changed = true;
                                } else {
                                    let nm = mk_in_buf[s] & mk_out;
                                    if nm != mk_in_buf[s] {
                                        mk_in_buf[s] = nm;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    let mut fn_mk = FLAG_NZCV;
                    let mut any_exit = false;
                    for &bi in &c.dyn_ret_idxs {
                        if mk_reach_buf[bi] {
                            any_exit = true;
                            let mut mk_out = mk_in_buf[bi] | (FLAG_NZCV & !c.nkills[bi]);
                            if let Some(ci) = c.uncond_direct_callee[bi] {
                                if !may_return_elsewhere[ci] {
                                    mk_out |= must_kill_flags[ci];
                                }
                            }
                            fn_mk &= mk_out;
                        }
                    }
                    for &bi in &c.non_ret_exit_blocks {
                        if !mk_reach_buf[bi] {
                            continue;
                        }
                        let mut mk_out = mk_in_buf[bi] | (FLAG_NZCV & !c.nkills[bi]);
                        if let Some(ci) = c.uncond_direct_callee[bi] {
                            if !may_return_elsewhere[ci] {
                                mk_out |= must_kill_flags[ci];
                            }
                        }
                        if c.has_other_ext_exit[bi] {
                            any_exit = true;
                            fn_mk &= mk_out;
                        }
                        for &ti in &c.direct_tail_callees[bi] {
                            any_exit = true;
                            fn_mk &= mk_out
                                | if !may_return_elsewhere[ti] {
                                    must_kill_flags[ti]
                                } else {
                                    0
                                };
                        }
                    }
                    if any_exit { fn_mk } else { 0 }
                };
                if (new_mk & !must_kill_flags[fi]) != 0 {
                    must_kill_flags[fi] |= new_mk;
                    for &caller in &callers_of[fi] {
                        if !queued[caller] {
                            queued[caller] = true;
                            worklist.push_back(caller);
                        }
                    }
                }
            }
        }

        // BI1b Pass 1: Compute exact `entry_reads` + `shared_entry_reads` FIRST (with own_returns = 0),
        // pre-seeded with the exact monotone lower bound `gens[entry]` of indirect targets.
        let mut entry_reads = vec![0u8; n_fns];
        let mut shared_entry_reads: u8 = if all_returns_live { FLAG_NZCV } else { 0 };
        if !all_returns_live {
            for (fi, c) in compiled.iter().enumerate() {
                if functions[fi].can_be_indirect_target {
                    shared_entry_reads |= if c.n == 0 || c.entry_idx < 0 {
                        FLAG_NZCV
                    } else {
                        c.gens[c.entry_idx as usize]
                    };
                }
            }
        }
        let ind_any_deps: Vec<usize> = (0..n_fns)
            .filter(|&fi| {
                !compiled[fi].dyn_ind_call_idxs.is_empty()
                    || !compiled[fi].dyn_ind_tail_idxs.is_empty()
            })
            .collect();
        worklist.clear();
        worklist.extend(0..n_fns);
        queued.fill(true);
        let mut exits_buf: Vec<u8> = Vec::new();
        while let Some(fi) = worklist.pop_front() {
            queued[fi] = false;
            let c = &compiled[fi];
            let new_r = if c.n == 0 {
                FLAG_NZCV
            } else if c.n == 1 {
                let mut ex0 = c.static_exits[0];
                if shared_entry_reads != 0
                    && (!c.dyn_ind_call_idxs.is_empty() || !c.dyn_ind_tail_idxs.is_empty())
                {
                    ex0 |= shared_entry_reads;
                }
                if !c.dyn_call_er_blocks.is_empty() {
                    for &ci in &c.dyn_call_er_blocks[0].1 {
                        ex0 |= entry_reads[ci];
                    }
                }
                if !c.dyn_call_el_blocks.is_empty() {
                    for &ci in &c.dyn_call_el_blocks[0].1 {
                        ex0 |= entry_reads[ci];
                    }
                }
                if !c.dyn_tail_blocks.is_empty() {
                    for &ci in &c.dyn_tail_blocks[0].1 {
                        ex0 |= entry_reads[ci];
                    }
                }
                let l0 = (ex0 & c.nkills[0]) | c.gens[0];
                if c.entry_idx == 0 { l0 } else { FLAG_NZCV }
            } else {
                let live_in = &mut fn_live_in[fi];
                exits_buf.clear();
                exits_buf.extend_from_slice(&c.static_exits);
                if shared_entry_reads != 0 {
                    for &bi in &c.dyn_ind_call_idxs {
                        exits_buf[bi] |= shared_entry_reads;
                    }
                    for &bi in &c.dyn_ind_tail_idxs {
                        exits_buf[bi] |= shared_entry_reads;
                    }
                }
                for (bi, cs) in &c.dyn_call_er_blocks {
                    let mut m = exits_buf[*bi];
                    for &ci in cs {
                        m |= entry_reads[ci];
                    }
                    exits_buf[*bi] = m;
                }
                for (bi, cs) in &c.dyn_call_el_blocks {
                    let mut m = exits_buf[*bi];
                    for &ci in cs {
                        m |= entry_reads[ci];
                    }
                    exits_buf[*bi] = m;
                }
                for (bi, cs) in &c.dyn_tail_blocks {
                    let mut m = exits_buf[*bi];
                    for &ci in cs {
                        m |= entry_reads[ci];
                    }
                    exits_buf[*bi] = m;
                }
                let mut changed = true;
                while changed {
                    changed = false;
                    for bi in (0..c.n).rev() {
                        let mut out = exits_buf[bi];
                        let call_kill = c
                            .uncond_direct_callee[bi]
                            .filter(|&ci| !may_return_elsewhere[ci])
                            .map_or(0u8, |ci| must_kill_flags[ci]);
                        for &s in &c.succ_idxs[bi] {
                            out |= live_in[s] & !call_kill;
                        }
                        let lv = (out & c.nkills[bi]) | c.gens[bi];
                        if lv != live_in[bi] {
                            live_in[bi] = lv;
                            changed = true;
                        }
                    }
                }
                if c.entry_idx >= 0 {
                    live_in[c.entry_idx as usize]
                } else {
                    FLAG_NZCV
                }
            };
            if (new_r & !entry_reads[fi]) != 0 {
                entry_reads[fi] |= new_r;
                for &caller in &callers_of[fi] {
                    if !queued[caller] {
                        queued[caller] = true;
                        worklist.push_back(caller);
                    }
                }
                if functions[fi].can_be_indirect_target && (new_r & !shared_entry_reads) != 0 {
                    shared_entry_reads |= new_r;
                    for &dep in &ind_any_deps {
                        if !queued[dep] {
                            queued[dep] = true;
                            worklist.push_back(dep);
                        }
                    }
                }
            }
        }

        // BI1b/BX3 Pass 2: Compute exact `returns_live` + `entry_live`.
        for li in &mut fn_live_in {
            li.fill(0);
        }
        let mut entry_live = vec![0u8; n_fns];
        let mut returns = vec![0u8; n_fns];
        for &t in external_call_targets {
            if let Some(&fi) = entry_to_idx.get(&t) {
                returns[root_of[fi]] = FLAG_NZCV;
            }
        }
        for fi in 0..n_fns {
            if may_return_elsewhere[fi] {
                returns[root_of[fi]] = FLAG_NZCV;
            }
        }

        let mut shared: u8 = if all_returns_live { FLAG_NZCV } else { 0 };
        let mut shared_mre_entry_live: u8 = if all_returns_live { FLAG_NZCV } else { 0 };
        let shared_dependents: Vec<usize> = (0..n_fns)
            .filter(|&fi| {
                (all_returns_live || group_can_be_indirect[root_of[fi]])
                    && (!compiled[fi].dyn_ret_idxs.is_empty()
                        || !compiled[fi].dyn_ind_tail_idxs.is_empty()
                        || !compiled[fi].dyn_tail_blocks.is_empty()
                        || !tail_targets[fi].is_empty()
                        || untracked_tail[fi])
            })
            .collect();
        worklist.clear();
        worklist.extend(0..n_fns);
        queued.fill(true);

        while let Some(fi) = worklist.pop_front() {
            queued[fi] = false;
            let r = root_of[fi];
            let own_returns = if all_returns_live {
                FLAG_NZCV
            } else {
                returns[r] | if group_can_be_indirect[r] { shared } else { 0 }
            };
            let ind_call_mask = shared_entry_reads | shared_mre_entry_live;
            let ind_tail_mask = ind_call_mask | own_returns;
            let c = &compiled[fi];
            let (new_entry, li0) = if c.n == 0 {
                (FLAG_NZCV, FLAG_NZCV)
            } else if c.n == 1 {
                let mut ex0 = c.static_exits[0];
                if !c.dyn_ret_idxs.is_empty() {
                    ex0 |= own_returns;
                }
                if ind_call_mask != 0 && !c.dyn_ind_call_idxs.is_empty() {
                    ex0 |= ind_call_mask;
                }
                if ind_tail_mask != 0 && !c.dyn_ind_tail_idxs.is_empty() {
                    ex0 |= ind_tail_mask;
                }
                if !c.dyn_call_er_blocks.is_empty() {
                    for &ci in &c.dyn_call_er_blocks[0].1 {
                        ex0 |= if may_return_elsewhere[ci] {
                            entry_live[ci]
                        } else {
                            entry_reads[ci]
                        };
                    }
                }
                if !c.dyn_call_el_blocks.is_empty() {
                    for &ci in &c.dyn_call_el_blocks[0].1 {
                        ex0 |= entry_live[ci];
                    }
                }
                if !c.dyn_tail_blocks.is_empty() {
                    for &ci in &c.dyn_tail_blocks[0].1 {
                        ex0 |= if may_return_elsewhere[ci] {
                            entry_live[ci]
                        } else {
                            entry_reads[ci] | (own_returns & !must_kill_flags[ci])
                        };
                    }
                }
                let l0 = (ex0 & c.nkills[0]) | c.gens[0];
                (if c.entry_idx == 0 { l0 } else { FLAG_NZCV }, l0)
            } else {
                let live_in = &mut fn_live_in[fi];
                exits_buf.clear();
                exits_buf.extend_from_slice(&c.static_exits);
                if own_returns != 0 {
                    for &bi in &c.dyn_ret_idxs {
                        exits_buf[bi] |= own_returns;
                    }
                }
                if ind_call_mask != 0 {
                    for &bi in &c.dyn_ind_call_idxs {
                        exits_buf[bi] |= ind_call_mask;
                    }
                }
                if ind_tail_mask != 0 {
                    for &bi in &c.dyn_ind_tail_idxs {
                        exits_buf[bi] |= ind_tail_mask;
                    }
                }
                for (bi, cs) in &c.dyn_call_er_blocks {
                    let mut m = exits_buf[*bi];
                    for &ci in cs {
                        m |= if may_return_elsewhere[ci] {
                            entry_live[ci]
                        } else {
                            entry_reads[ci]
                        };
                    }
                    exits_buf[*bi] = m;
                }
                for (bi, cs) in &c.dyn_call_el_blocks {
                    let mut m = exits_buf[*bi];
                    for &ci in cs {
                        m |= entry_live[ci];
                    }
                    exits_buf[*bi] = m;
                }
                for (bi, cs) in &c.dyn_tail_blocks {
                    let mut m = exits_buf[*bi];
                    for &ci in cs {
                        m |= if may_return_elsewhere[ci] {
                            entry_live[ci]
                        } else {
                            entry_reads[ci] | (own_returns & !must_kill_flags[ci])
                        };
                    }
                    exits_buf[*bi] = m;
                }
                let mut changed = true;
                while changed {
                    changed = false;
                    for bi in (0..c.n).rev() {
                        let mut out = exits_buf[bi];
                        let call_kill = c
                            .uncond_direct_callee[bi]
                            .filter(|&ci| !may_return_elsewhere[ci])
                            .map_or(0u8, |ci| must_kill_flags[ci]);
                        for &s in &c.succ_idxs[bi] {
                            out |= live_in[s] & !call_kill;
                        }
                        let lv = (out & c.nkills[bi]) | c.gens[bi];
                        if lv != live_in[bi] {
                            live_in[bi] = lv;
                            changed = true;
                        }
                    }
                }
                let ne = if c.entry_idx >= 0 {
                    live_in[c.entry_idx as usize]
                } else {
                    FLAG_NZCV
                };
                (ne, 0)
            };

            if (new_entry & !entry_live[fi]) != 0 {
                entry_live[fi] |= new_entry;
                for &caller in &callers_of[fi] {
                    if !queued[caller] {
                        queued[caller] = true;
                        worklist.push_back(caller);
                    }
                }
                if functions[fi].can_be_indirect_target
                    && may_return_elsewhere[fi]
                    && (new_entry & !shared_mre_entry_live) != 0
                {
                    shared_mre_entry_live |= new_entry;
                    for &dep in &ind_any_deps {
                        if !queued[dep] {
                            queued[dep] = true;
                            worklist.push_back(dep);
                        }
                    }
                }
            }

            let mut grew_shared = 0u8;
            let c_n = compiled[fi].n;
            for &(target_opt, r_idx) in &call_resumes[fi] {
                let needed = if c_n == 0 {
                    FLAG_NZCV
                } else if c_n == 1 {
                    if r_idx == 0 { li0 } else { FLAG_NZCV }
                } else if r_idx >= 0 {
                    fn_live_in[fi][r_idx as usize]
                } else {
                    FLAG_NZCV
                };
                match target_opt {
                    None => {
                        grew_shared |= needed & !shared;
                    }
                    Some(ti) => {
                        let g = root_of[ti];
                        if (needed & !returns[g]) != 0 {
                            returns[g] |= needed;
                            for &m in &members[g] {
                                if !queued[m] {
                                    queued[m] = true;
                                    worklist.push_back(m);
                                }
                            }
                        }
                    }
                }
            }
            for &ti in &tail_targets[fi] {
                let g = root_of[ti];
                if (own_returns & !returns[g]) != 0 {
                    returns[g] |= own_returns;
                    for &m in &members[g] {
                        if !queued[m] {
                            queued[m] = true;
                            worklist.push_back(m);
                        }
                    }
                }
            }
            if untracked_tail[fi] {
                grew_shared |= own_returns & !shared;
            }
            if grew_shared != 0 {
                shared |= grew_shared;
                for &other in &shared_dependents {
                    if !queued[other] {
                        queued[other] = true;
                        worklist.push_back(other);
                    }
                }
            }
        }

        (
            must_kill_flags,
            entry_reads,
            entry_live,
            returns,
            shared,
            shared_entry_reads,
            shared_mre_entry_live,
        )
    };

    // BN2: 47-bit interprocedural GPR (`r0..r14`) + VFP (`s0..s31`) liveness.
    let solve_regs = || -> (Vec<u64>, u64) {
        let mut reg_returns = vec![0u64; n_fns];
        let mut reg_shared: u64 = if all_returns_live { ALL_GPR_VFP_REGS } else { 0 };
        if all_returns_live {
            return (reg_returns, reg_shared);
        }
        let mut fn_reg_live_in: Vec<Vec<u64>> = compiled
            .iter()
            .map(|c| if c.n > 1 { vec![0u64; c.n] } else { Vec::new() })
            .collect();

        // BN2a: Monotone forward must-write fixpoint (leaf-first worklist).
        let mut must_write = vec![0u64; n_fns];
        let mut worklist: VecDeque<usize> = VecDeque::with_capacity(n_fns);
        let mut queued = vec![true; n_fns];
        for fi in 0..n_fns {
            if !compiled[fi].has_must_deps {
                worklist.push_back(fi);
            }
        }
        for fi in 0..n_fns {
            if compiled[fi].has_must_deps {
                worklist.push_back(fi);
            }
        }
        let mut mw_in_buf: Vec<u64> = Vec::new();
        let mut mw_reach_buf: Vec<bool> = Vec::new();
        while let Some(fi) = worklist.pop_front() {
            queued[fi] = false;
            if may_return_elsewhere[fi] {
                continue;
            }
            let c = &compiled[fi];
            if c.n == 0 || c.entry_idx < 0 {
                continue;
            }
            let eidx = c.entry_idx as usize;
            let new_mw = if c.n == 1 {
                let mut mw = ALL_GPR_VFP_REGS & !c.reg_nkills[0];
                if let Some(ci) = c.uncond_direct_callee[0] {
                    if !may_return_elsewhere[ci] {
                        mw |= must_write[ci];
                    }
                }
                if !c.reg_dyn_ret_idxs.is_empty() || c.has_other_ext_exit[0] {
                    mw
                } else if !c.direct_tail_callees[0].is_empty() {
                    let mut tail_mw = ALL_GPR_VFP_REGS;
                    for &ti in &c.direct_tail_callees[0] {
                        tail_mw &= mw
                            | if !may_return_elsewhere[ti] {
                                must_write[ti]
                            } else {
                                0
                            };
                    }
                    tail_mw
                } else {
                    0
                }
            } else {
                mw_in_buf.clear();
                mw_in_buf.resize(c.n, ALL_GPR_VFP_REGS);
                mw_reach_buf.clear();
                mw_reach_buf.resize(c.n, false);
                mw_in_buf[eidx] = 0;
                mw_reach_buf[eidx] = true;
                let mut changed = true;
                while changed {
                    changed = false;
                    for bi in 0..c.n {
                        if !mw_reach_buf[bi] {
                            continue;
                        }
                        let mut mw_out = mw_in_buf[bi] | (ALL_GPR_VFP_REGS & !c.reg_nkills[bi]);
                        if let Some(ci) = c.uncond_direct_callee[bi] {
                            if !may_return_elsewhere[ci] {
                                mw_out |= must_write[ci];
                            }
                        }
                        for &s in &c.succ_idxs[bi] {
                            if !mw_reach_buf[s] {
                                mw_reach_buf[s] = true;
                                mw_in_buf[s] = mw_out;
                                changed = true;
                            } else {
                                let nm = mw_in_buf[s] & mw_out;
                                if nm != mw_in_buf[s] {
                                    mw_in_buf[s] = nm;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
                let mut fn_mw = ALL_GPR_VFP_REGS;
                let mut any_exit = false;
                for &bi in &c.reg_dyn_ret_idxs {
                    if mw_reach_buf[bi] {
                        any_exit = true;
                        let mut mw_out = mw_in_buf[bi] | (ALL_GPR_VFP_REGS & !c.reg_nkills[bi]);
                        if let Some(ci) = c.uncond_direct_callee[bi] {
                            if !may_return_elsewhere[ci] {
                                mw_out |= must_write[ci];
                            }
                        }
                        fn_mw &= mw_out;
                    }
                }
                for &bi in &c.non_ret_exit_blocks {
                    if !mw_reach_buf[bi] {
                        continue;
                    }
                    let mut mw_out = mw_in_buf[bi] | (ALL_GPR_VFP_REGS & !c.reg_nkills[bi]);
                    if let Some(ci) = c.uncond_direct_callee[bi] {
                        if !may_return_elsewhere[ci] {
                            mw_out |= must_write[ci];
                        }
                    }
                    if c.has_other_ext_exit[bi] {
                        any_exit = true;
                        fn_mw &= mw_out;
                    }
                    for &ti in &c.direct_tail_callees[bi] {
                        any_exit = true;
                        fn_mw &= mw_out
                            | if !may_return_elsewhere[ti] {
                                must_write[ti]
                            } else {
                                0
                            };
                    }
                }
                if any_exit { fn_mw } else { 0 }
            };
            if (new_mw & !must_write[fi]) != 0 {
                must_write[fi] |= new_mw;
                for &caller in &callers_of[fi] {
                    if !queued[caller] {
                        queued[caller] = true;
                        worklist.push_back(caller);
                    }
                }
            }
        }

        let mut reg_entry_reads = vec![0u64; n_fns];
        let mut reg_shared_entry_reads: u64 = 0;
        for (fi, c) in compiled.iter().enumerate() {
            if functions[fi].can_be_indirect_target {
                reg_shared_entry_reads |= if c.n == 0 || c.entry_idx < 0 {
                    ALL_GPR_VFP_REGS
                } else {
                    c.reg_gens[c.entry_idx as usize]
                };
            }
        }
        let reg_ind_any_deps: Vec<usize> = (0..n_fns)
            .filter(|&fi| {
                !compiled[fi].reg_dyn_ind_call_idxs.is_empty()
                    || !compiled[fi].reg_dyn_ind_tail_idxs.is_empty()
            })
            .collect();
        let mut reg_exits_buf: Vec<u64> = Vec::new();
        worklist.clear();
        worklist.extend(0..n_fns);
        queued.fill(true);
        while let Some(fi) = worklist.pop_front() {
            queued[fi] = false;
            let c = &compiled[fi];
            let new_r = if c.n == 0 {
                ALL_GPR_VFP_REGS
            } else if c.n == 1 {
                let mut ex0 = c.reg_static_exits[0];
                if reg_shared_entry_reads != 0
                    && (!c.reg_dyn_ind_call_idxs.is_empty() || !c.reg_dyn_ind_tail_idxs.is_empty())
                {
                    ex0 |= reg_shared_entry_reads;
                }
                if !c.reg_dyn_call_er_blocks.is_empty() {
                    for &ci in &c.reg_dyn_call_er_blocks[0].1 {
                        ex0 |= reg_entry_reads[ci];
                    }
                }
                if !c.reg_dyn_call_el_blocks.is_empty() {
                    for &ci in &c.reg_dyn_call_el_blocks[0].1 {
                        ex0 |= reg_entry_reads[ci];
                    }
                }
                if !c.reg_dyn_tail_blocks.is_empty() {
                    for &ci in &c.reg_dyn_tail_blocks[0].1 {
                        ex0 |= reg_entry_reads[ci];
                    }
                }
                let l0 = (ex0 & c.reg_nkills[0]) | c.reg_gens[0];
                if c.entry_idx == 0 {
                    l0
                } else {
                    ALL_GPR_VFP_REGS
                }
            } else {
                let reg_live_in = &mut fn_reg_live_in[fi];
                reg_exits_buf.clear();
                reg_exits_buf.extend_from_slice(&c.reg_static_exits);
                if reg_shared_entry_reads != 0 {
                    for &bi in &c.reg_dyn_ind_call_idxs {
                        reg_exits_buf[bi] |= reg_shared_entry_reads;
                    }
                    for &bi in &c.reg_dyn_ind_tail_idxs {
                        reg_exits_buf[bi] |= reg_shared_entry_reads;
                    }
                }
                for (bi, cs) in &c.reg_dyn_call_er_blocks {
                    let mut m = reg_exits_buf[*bi];
                    for &ci in cs {
                        m |= reg_entry_reads[ci];
                    }
                    reg_exits_buf[*bi] = m;
                }
                for (bi, cs) in &c.reg_dyn_call_el_blocks {
                    let mut m = reg_exits_buf[*bi];
                    for &ci in cs {
                        m |= reg_entry_reads[ci];
                    }
                    reg_exits_buf[*bi] = m;
                }
                for (bi, cs) in &c.reg_dyn_tail_blocks {
                    let mut m = reg_exits_buf[*bi];
                    for &ci in cs {
                        m |= reg_entry_reads[ci];
                    }
                    reg_exits_buf[*bi] = m;
                }
                let mut changed = true;
                while changed {
                    changed = false;
                    for bi in (0..c.n).rev() {
                        let mut out = reg_exits_buf[bi];
                        let call_kill = c
                            .uncond_direct_callee[bi]
                            .filter(|&ci| !may_return_elsewhere[ci])
                            .map_or(0u64, |ci| must_write[ci]);
                        for &s in &c.succ_idxs[bi] {
                            out |= reg_live_in[s] & !call_kill;
                        }
                        let lv = (out & c.reg_nkills[bi]) | c.reg_gens[bi];
                        if lv != reg_live_in[bi] {
                            reg_live_in[bi] = lv;
                            changed = true;
                        }
                    }
                }
                if c.entry_idx >= 0 {
                    reg_live_in[c.entry_idx as usize]
                } else {
                    ALL_GPR_VFP_REGS
                }
            };
            if (new_r & !reg_entry_reads[fi]) != 0 {
                reg_entry_reads[fi] |= new_r;
                for &caller in &callers_of[fi] {
                    if !queued[caller] {
                        queued[caller] = true;
                        worklist.push_back(caller);
                    }
                }
                if functions[fi].can_be_indirect_target && (new_r & !reg_shared_entry_reads) != 0 {
                    reg_shared_entry_reads |= new_r;
                    for &dep in &reg_ind_any_deps {
                        if !queued[dep] {
                            queued[dep] = true;
                            worklist.push_back(dep);
                        }
                    }
                }
            }
        }

        for rli in &mut fn_reg_live_in {
            rli.fill(0);
        }
        let mut reg_entry_live = vec![0u64; n_fns];
        let no_indirect_sites = reg_ind_any_deps.is_empty();
        for &t in external_call_targets {
            if let Some(&fi) = entry_to_idx.get(&t) {
                reg_returns[root_of[fi]] = ALL_GPR_VFP_REGS;
            }
        }
        for fi in 0..n_fns {
            let r = root_of[fi];
            if may_return_elsewhere[fi]
                || (callers_of[fi].is_empty() && (!group_can_be_indirect[r] || no_indirect_sites))
            {
                reg_returns[r] = ALL_GPR_VFP_REGS;
            }
        }
        let mut reg_shared_mre_entry_live: u64 = 0;
        let reg_shared_dependents: Vec<usize> = (0..n_fns)
            .filter(|&fi| {
                group_can_be_indirect[root_of[fi]]
                    && (!compiled[fi].reg_dyn_ret_idxs.is_empty()
                        || !compiled[fi].reg_dyn_ind_tail_idxs.is_empty()
                        || !compiled[fi].reg_dyn_tail_blocks.is_empty()
                        || !tail_targets[fi].is_empty()
                        || untracked_tail[fi])
            })
            .collect();
        worklist.clear();
        worklist.extend(0..n_fns);
        queued.fill(true);

        while let Some(fi) = worklist.pop_front() {
            queued[fi] = false;
            let r = root_of[fi];
            let own_returns =
                reg_returns[r] | if group_can_be_indirect[r] { reg_shared } else { 0 };
            let ind_call_mask = reg_shared_entry_reads | reg_shared_mre_entry_live;
            let ind_tail_mask = ind_call_mask | own_returns;
            let c = &compiled[fi];
            let (new_entry, li0) = if c.n == 0 {
                (ALL_GPR_VFP_REGS, ALL_GPR_VFP_REGS)
            } else if c.n == 1 {
                let mut ex0 = c.reg_static_exits[0];
                if !c.reg_dyn_ret_idxs.is_empty() {
                    ex0 |= own_returns;
                }
                if ind_call_mask != 0 && !c.reg_dyn_ind_call_idxs.is_empty() {
                    ex0 |= ind_call_mask;
                }
                if ind_tail_mask != 0 && !c.reg_dyn_ind_tail_idxs.is_empty() {
                    ex0 |= ind_tail_mask;
                }
                if !c.reg_dyn_call_er_blocks.is_empty() {
                    for &ci in &c.reg_dyn_call_er_blocks[0].1 {
                        ex0 |= if may_return_elsewhere[ci] {
                            reg_entry_live[ci]
                        } else {
                            reg_entry_reads[ci]
                        };
                    }
                }
                if !c.reg_dyn_call_el_blocks.is_empty() {
                    for &ci in &c.reg_dyn_call_el_blocks[0].1 {
                        ex0 |= reg_entry_live[ci];
                    }
                }
                if !c.reg_dyn_tail_blocks.is_empty() {
                    for &ci in &c.reg_dyn_tail_blocks[0].1 {
                        ex0 |= if may_return_elsewhere[ci] {
                            reg_entry_live[ci]
                        } else {
                            reg_entry_reads[ci] | (own_returns & !must_write[ci])
                        };
                    }
                }
                let l0 = (ex0 & c.reg_nkills[0]) | c.reg_gens[0];
                (if c.entry_idx == 0 { l0 } else { ALL_GPR_VFP_REGS }, l0)
            } else {
                let reg_live_in = &mut fn_reg_live_in[fi];
                reg_exits_buf.clear();
                reg_exits_buf.extend_from_slice(&c.reg_static_exits);
                if own_returns != 0 {
                    for &bi in &c.reg_dyn_ret_idxs {
                        reg_exits_buf[bi] |= own_returns;
                    }
                }
                if ind_call_mask != 0 {
                    for &bi in &c.reg_dyn_ind_call_idxs {
                        reg_exits_buf[bi] |= ind_call_mask;
                    }
                }
                if ind_tail_mask != 0 {
                    for &bi in &c.reg_dyn_ind_tail_idxs {
                        reg_exits_buf[bi] |= ind_tail_mask;
                    }
                }
                for (bi, cs) in &c.reg_dyn_call_er_blocks {
                    let mut m = reg_exits_buf[*bi];
                    for &ci in cs {
                        m |= if may_return_elsewhere[ci] {
                            reg_entry_live[ci]
                        } else {
                            reg_entry_reads[ci]
                        };
                    }
                    reg_exits_buf[*bi] = m;
                }
                for (bi, cs) in &c.reg_dyn_call_el_blocks {
                    let mut m = reg_exits_buf[*bi];
                    for &ci in cs {
                        m |= reg_entry_live[ci];
                    }
                    reg_exits_buf[*bi] = m;
                }
                for (bi, cs) in &c.reg_dyn_tail_blocks {
                    let mut m = reg_exits_buf[*bi];
                    for &ci in cs {
                        m |= if may_return_elsewhere[ci] {
                            reg_entry_live[ci]
                        } else {
                            reg_entry_reads[ci] | (own_returns & !must_write[ci])
                        };
                    }
                    reg_exits_buf[*bi] = m;
                }
                let mut changed = true;
                while changed {
                    changed = false;
                    for bi in (0..c.n).rev() {
                        let mut out = reg_exits_buf[bi];
                        let call_kill = c
                            .uncond_direct_callee[bi]
                            .filter(|&ci| !may_return_elsewhere[ci])
                            .map_or(0u64, |ci| must_write[ci]);
                        for &s in &c.succ_idxs[bi] {
                            out |= reg_live_in[s] & !call_kill;
                        }
                        let lv = (out & c.reg_nkills[bi]) | c.reg_gens[bi];
                        if lv != reg_live_in[bi] {
                            reg_live_in[bi] = lv;
                            changed = true;
                        }
                    }
                }
                let ne = if c.entry_idx >= 0 {
                    reg_live_in[c.entry_idx as usize]
                } else {
                    ALL_GPR_VFP_REGS
                };
                (ne, 0)
            };

            if (new_entry & !reg_entry_live[fi]) != 0 {
                reg_entry_live[fi] |= new_entry;
                for &caller in &callers_of[fi] {
                    if !queued[caller] {
                        queued[caller] = true;
                        worklist.push_back(caller);
                    }
                }
                if functions[fi].can_be_indirect_target
                    && may_return_elsewhere[fi]
                    && (new_entry & !reg_shared_mre_entry_live) != 0
                {
                    reg_shared_mre_entry_live |= new_entry;
                    for &dep in &reg_ind_any_deps {
                        if !queued[dep] {
                            queued[dep] = true;
                            worklist.push_back(dep);
                        }
                    }
                }
            }

            let mut grew_reg_shared = 0u64;
            let c_n = compiled[fi].n;
            for &(target_opt, r_idx) in &call_resumes[fi] {
                let needed = if c_n == 0 {
                    ALL_GPR_VFP_REGS
                } else if c_n == 1 {
                    if r_idx == 0 { li0 } else { ALL_GPR_VFP_REGS }
                } else if r_idx >= 0 {
                    fn_reg_live_in[fi][r_idx as usize]
                } else {
                    ALL_GPR_VFP_REGS
                };
                match target_opt {
                    None => grew_reg_shared |= needed & !reg_shared,
                    Some(ti) => {
                        let g = root_of[ti];
                        if (needed & !reg_returns[g]) != 0 {
                            reg_returns[g] |= needed;
                            for &m in &members[g] {
                                if !queued[m] {
                                    queued[m] = true;
                                    worklist.push_back(m);
                                }
                            }
                        }
                    }
                }
            }
            for &ti in &tail_targets[fi] {
                let g = root_of[ti];
                if (own_returns & !reg_returns[g]) != 0 {
                    reg_returns[g] |= own_returns;
                    for &m in &members[g] {
                        if !queued[m] {
                            queued[m] = true;
                            worklist.push_back(m);
                        }
                    }
                }
            }
            if untracked_tail[fi] {
                grew_reg_shared |= own_returns & !reg_shared;
            }
            if grew_reg_shared != 0 {
                reg_shared |= grew_reg_shared;
                for &other in &reg_shared_dependents {
                    if !queued[other] {
                        queued[other] = true;
                        worklist.push_back(other);
                    }
                }
            }
        }
        (reg_returns, reg_shared)
    };

    let (
        (
            must_kill_flags,
            entry_reads,
            entry_live,
            returns,
            shared,
            shared_entry_reads,
            shared_mre_entry_live,
        ),
        (reg_returns, reg_shared),
    ) = if jobs > 1 && !all_returns_live && n_fns >= 64 {
        std::thread::scope(|scope| {
            let reg_handle = scope.spawn(solve_regs);
            let flag_res = solve_flags();
            (flag_res, reg_handle.join().expect("bn2 reg liveness thread"))
        })
    } else {
        (solve_flags(), solve_regs())
    };

    let mut el_map = fx_map_cap(n_fns);
    let mut ret_map = fx_map_cap(n_fns);
    let mut er_map = fx_map_cap(n_fns + external_access.len());
    let mut ret_gpr_map = fx_map_cap(n_fns);
    let mut ret_vfp_map = fx_map_cap(n_fns);
    let mut mk_map = fx_map_cap(n_fns);
    for (fi, f) in functions.iter().enumerate() {
        let r = root_of[fi];
        let fn_ret = if all_returns_live {
            FLAG_NZCV
        } else {
            returns[r] | if group_can_be_indirect[r] { shared } else { 0 }
        };
        let fn_reg_ret = if all_returns_live {
            ALL_GPR_VFP_REGS
        } else {
            reg_returns[r] | if group_can_be_indirect[r] { reg_shared } else { 0 }
        };
        el_map.insert(f.entry, entry_live[fi]);
        ret_map.insert(f.entry, fn_ret);
        er_map.insert(f.entry, entry_reads[fi]);
        ret_gpr_map.insert(f.entry, ((fn_reg_ret as u16) & 0x7FFF) | (1 << 13));
        ret_vfp_map.insert(f.entry, ((fn_reg_ret >> 16) & 0xFFFF_FFFF) as u32);
        if !all_returns_live && !may_return_elsewhere[fi] {
            mk_map.insert(f.entry, must_kill_flags[fi]);
        }
    }
    for (&t, ext) in external_access {
        er_map.entry(t).or_insert(if ext.in_flags { FLAG_NZCV } else { 0 });
    }
    InterproceduralFlags {
        entry_live: el_map,
        returns_live: ret_map,
        entry_reads: er_map,
        indirect_call_flags: if all_returns_live {
            FLAG_NZCV
        } else {
            shared_entry_reads | shared_mre_entry_live
        },
        indirect_tail_flags: if all_returns_live {
            FLAG_NZCV
        } else {
            shared_entry_reads | shared_mre_entry_live
        },
        return_live_gprs: ret_gpr_map,
        return_live_vfp: ret_vfp_map,
        all_returns_live,
        must_kill_flags: mk_map,
    }
}

pub struct FunctionLiveness {
    pub promoted_gprs: u16,
    pub promoted_flags: u8,
    pub required_by_pc: FxHashMap<u32, u8>,
    pub live_after_by_pc: FxHashMap<u32, u8>,
    pub block_live_in: FxHashMap<u32, u8>,
    pub block_live_out: FxHashMap<u32, u8>,
}

/// Exact port of `analyze_function_liveness_blocks_int`.
pub fn analyze_function_liveness(
    func: &IrFunction,
    ip: Option<&InterproceduralFlags>,
    use_entry_reads: bool,
) -> FunctionLiveness {
    let blocks = &func.blocks;
    let n = blocks.len();
    if n == 0 {
        return FunctionLiveness {
            promoted_gprs: 0,
            promoted_flags: 0,
            required_by_pc: fx_map(),
            live_after_by_pc: fx_map(),
            block_live_in: fx_map(),
            block_live_out: fx_map(),
        };
    }

    let mut idx_of: FxHashMap<u32, usize> = fx_map_cap(n);
    let mut total_insns = 0usize;
    for (i, b) in blocks.iter().enumerate() {
        idx_of.insert(b.pc, i);
        total_insns += b.insns.len();
    }
    let ip_ret_flags = ip
        .and_then(|p| p.returns_live.get(&func.entry).copied())
        .unwrap_or(FLAG_NZCV);

    let mut effs_flat: Vec<InsnEffects> = Vec::with_capacity(total_insns);
    let mut gens = vec![0u8; n];
    let mut nkills = vec![0xFFu8; n];
    let mut succ_pool: Vec<usize> = Vec::with_capacity(n.saturating_mul(2));
    let mut succ_ranges: Vec<(usize, usize)> = Vec::with_capacity(n);
    let mut exits = vec![0u8; n];
    let mut call_flag_kills = vec![0u8; n];

    for (bi, blk) in blocks.iter().enumerate() {
        let eff_start = effs_flat.len();
        for insn in &blk.insns {
            effs_flat.push(instruction_effects_raw(insn.raw));
        }
        let mut gen = 0u8;
        let mut kill = 0u8;
        for eff in effs_flat[eff_start..].iter().rev() {
            if eff.predicated {
                gen |= eff.flag_reads;
            } else {
                gen = (gen & !eff.flag_kills) | eff.flag_reads;
                kill |= eff.flag_kills;
            }
        }
        gens[bi] = gen;
        nkills[bi] = !kill;

        let s_start = succ_pool.len();
        if blk.successors.is_empty() {
            exits[bi] = FLAG_NZCV;
            succ_ranges.push((s_start, s_start));
            continue;
        }
        let is_ldr_pc_sp = block_last_is_ldr_pc_sp(blk);
        let is_lr_off_ret = block_last_is_lr_offset_return(blk);
        let is_bx_reg = block_last_is_bx_reg(blk);
        let is_noreturn_svc = use_entry_reads
            && ip.map_or(false, |p| !p.all_returns_live)
            && block_last_is_noreturn_svc(blk);
        let is_call_blk = blk.successors.iter().any(|e| {
            matches!(e.kind, EdgeKind::DirectCall | EdgeKind::Call | EdgeKind::IndirectCall)
        });
        let has_internal_resume = use_entry_reads
            && ip.is_some()
            && blk.successors.iter().any(|e| {
                matches!(e.kind, EdgeKind::Resume | EdgeKind::Fallthrough)
                    && e.target.map_or(false, |t| idx_of.contains_key(&t))
            });
        let mut ef = 0u8;
        let mut uncond_bl_target: Option<u32> = None;
        let mut ext_call_edges = 0usize;
        for e in &blk.successors {
            if is_noreturn_svc && e.kind == EdgeKind::Resume {
                continue;
            }
            let eff_kind = if e.kind == EdgeKind::IndirectBranch && (is_ldr_pc_sp || is_lr_off_ret) {
                EdgeKind::Return
            } else {
                e.kind
            };
            if let Some(t) = e.target {
                if let Some(&s_idx) = idx_of.get(&t) {
                    if !succ_pool[s_start..].contains(&s_idx) {
                        succ_pool.push(s_idx);
                    }
                    continue;
                }
            }
            ext_call_edges += 1;
            if ef == FLAG_NZCV {
                continue;
            }
            match ip {
                None => ef = FLAG_NZCV,
                Some(ip_info) => match eff_kind {
                    EdgeKind::DirectCall
                    | EdgeKind::Branch
                    | EdgeKind::Call
                    | EdgeKind::Fallthrough
                        if eff_kind != EdgeKind::Fallthrough || !is_call_blk =>
                    {
                        let is_tail = matches!(eff_kind, EdgeKind::Branch | EdgeKind::Fallthrough);
                        if let Some(t) = e.target {
                            if use_entry_reads {
                                if is_tail {
                                    if let Some(&mk) = ip_info.must_kill_flags.get(&t) {
                                        if let Some(&cf) = ip_info.entry_reads.get(&t) {
                                            ef |= cf | (ip_ret_flags & !mk);
                                        } else {
                                            ef = FLAG_NZCV;
                                        }
                                        continue;
                                    }
                                } else if has_internal_resume {
                                    if let Some(&mk) = ip_info.must_kill_flags.get(&t) {
                                        if let Some(&cf) = ip_info.entry_reads.get(&t) {
                                            ef |= cf;
                                            uncond_bl_target = Some(t);
                                            let _ = mk;
                                        } else {
                                            ef = FLAG_NZCV;
                                        }
                                        continue;
                                    }
                                }
                            }
                            if let Some(&cf) = ip_info.entry_live.get(&t) {
                                ef |= cf;
                            } else {
                                ef = FLAG_NZCV;
                            }
                        } else {
                            ef = FLAG_NZCV;
                        }
                    }
                    EdgeKind::Return => ef |= ip_ret_flags,
                    EdgeKind::IndirectCall if use_entry_reads && has_internal_resume => {
                        ef |= ip_info.indirect_call_flags;
                    }
                    EdgeKind::IndirectBranch if use_entry_reads && is_bx_reg => {
                        ef |= ip_info.indirect_tail_flags | ip_ret_flags;
                    }
                    EdgeKind::Svc if use_entry_reads && !ip_info.all_returns_live => {}
                    _ => ef = FLAG_NZCV,
                },
            }
        }
        let s_end = succ_pool.len();
        succ_ranges.push((s_start, s_end));
        if use_entry_reads
            && ext_call_edges == 1
            && (s_end - s_start) == 1
            && blk.insns.last().map_or(false, |i| {
                (i.raw >> 28) == 0xE && (i.raw & 0x0F00_0000) == 0x0B00_0000
            })
        {
            if let (Some(ip_info), Some(t)) = (ip, uncond_bl_target) {
                if let Some(&mk) = ip_info.must_kill_flags.get(&t) {
                    call_flag_kills[bi] = mk;
                }
            }
        }
        exits[bi] = ef;
    }

    let mut live_in = vec![0u8; n];
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..n).rev() {
            let mut out = exits[bi];
            let ck = call_flag_kills[bi];
            let (s_lo, s_hi) = succ_ranges[bi];
            for &s in &succ_pool[s_lo..s_hi] {
                out |= live_in[s] & !ck;
            }
            let lv = (out & nkills[bi]) | gens[bi];
            if lv != live_in[bi] {
                live_in[bi] = lv;
                changed = true;
            }
        }
    }

    let mut required_by_pc = fx_map_cap(total_insns);
    let mut live_after_by_pc = fx_map_cap(total_insns);
    let mut block_live_out = fx_map_cap(n);
    let mut block_live_in = fx_map_cap(n);
    let mut promoted_gprs = 0u16;
    let mut promoted_flags = 0u8;
    let mut eff_cursor = 0usize;
    for (bi, blk) in blocks.iter().enumerate() {
        block_live_in.insert(blk.pc, live_in[bi]);
        let mut live = exits[bi];
        let ck = call_flag_kills[bi];
        let (s_lo, s_hi) = succ_ranges[bi];
        for &s in &succ_pool[s_lo..s_hi] {
            live |= live_in[s] & !ck;
        }
        block_live_out.insert(blk.pc, live);
        let eff_slice = &effs_flat[eff_cursor..eff_cursor + blk.insns.len()];
        eff_cursor += blk.insns.len();
        for (insn, eff) in blk.insns.iter().zip(eff_slice.iter()).rev() {
            required_by_pc.insert(insn.pc, eff.flag_writes & live);
            live_after_by_pc.insert(insn.pc, live);
            if eff.predicated {
                live |= eff.flag_reads;
            } else {
                live = (live & !eff.flag_kills) | eff.flag_reads;
            }
            promoted_gprs |= eff.gpr_reads | eff.gpr_writes;
            promoted_flags |= eff.flag_reads | eff.flag_writes;
        }
    }

    FunctionLiveness {
        promoted_gprs,
        promoted_flags,
        required_by_pc,
        live_after_by_pc,
        block_live_in,
        block_live_out,
    }
}

/// CE1: Exact backward flag liveness for an inlined leaf function (`leaf.blocks`), seeded with
/// `ret_flags_live` (the caller's `block_live_in[return_pc]`, or `FLAG_NZCV` under entry hooks) on
/// every `EdgeKind::Return`.
pub fn compute_inline_leaf_liveness(blocks: &[IrBlock], ret_flags_live: u8) -> FunctionLiveness {
    let n = blocks.len();
    let mut pc_to_idx: FxHashMap<u32, usize> = fx_map_cap(n);
    let mut total_insns = 0usize;
    for (i, blk) in blocks.iter().enumerate() {
        pc_to_idx.insert(blk.pc, i);
        total_insns += blk.insns.len();
    }
    let mut gens = vec![0u8; n];
    let mut nkills = vec![FLAG_NZCV; n];
    let mut exits = vec![0u8; n];
    let mut succ_idxs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut effs_list: Vec<Vec<InsnEffects>> = Vec::with_capacity(n);

    for (bi, blk) in blocks.iter().enumerate() {
        let mut effs = Vec::with_capacity(blk.insns.len());
        let mut g = 0u8;
        let mut nk = FLAG_NZCV;
        for insn in &blk.insns {
            let eff = instruction_effects_raw(insn.raw);
            g |= eff.flag_reads & nk;
            if !eff.predicated {
                nk &= !eff.flag_kills;
            }
            effs.push(eff);
        }
        gens[bi] = g;
        nkills[bi] = nk;
        effs_list.push(effs);

        let mut ef = 0u8;
        for edge in &blk.successors {
            if edge.kind == EdgeKind::Return {
                ef |= ret_flags_live;
            } else if let Some(t) = edge.target {
                if let Some(&si) = pc_to_idx.get(&t) {
                    succ_idxs[bi].push(si);
                } else {
                    ef = FLAG_NZCV;
                }
            } else {
                ef = FLAG_NZCV;
            }
        }
        exits[bi] = ef;
    }

    let mut live_in = vec![0u8; n];
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..n).rev() {
            let mut out = exits[bi];
            for &s in &succ_idxs[bi] {
                out |= live_in[s];
            }
            let lv = (out & nkills[bi]) | gens[bi];
            if lv != live_in[bi] {
                live_in[bi] = lv;
                changed = true;
            }
        }
    }

    let mut required_by_pc = fx_map_cap(total_insns);
    let mut live_after_by_pc = fx_map_cap(total_insns);
    let mut block_live_out = fx_map_cap(n);
    let mut block_live_in = fx_map_cap(n);
    let mut promoted_gprs = 0u16;
    let mut promoted_flags = 0u8;
    for (bi, blk) in blocks.iter().enumerate() {
        let mut live = exits[bi];
        for &s in &succ_idxs[bi] {
            live |= live_in[s];
        }
        block_live_out.insert(blk.pc, live);
        block_live_in.insert(blk.pc, live_in[bi]);
        for (insn, eff) in blk.insns.iter().zip(effs_list[bi].iter()).rev() {
            required_by_pc.insert(insn.pc, eff.flag_writes & live);
            live_after_by_pc.insert(insn.pc, live);
            if eff.predicated {
                live |= eff.flag_reads;
            } else {
                live = (live & !eff.flag_kills) | eff.flag_reads;
            }
            promoted_gprs |= eff.gpr_reads | eff.gpr_writes;
            promoted_flags |= eff.flag_reads | eff.flag_writes;
        }
    }

    FunctionLiveness {
        promoted_gprs,
        promoted_flags,
        required_by_pc,
        live_after_by_pc,
        block_live_in,
        block_live_out,
    }
}

/// Exact port of `find_self_killing_flag_blocks`.
pub fn find_self_killing_flag_blocks(
    func: &IrFunction,
    required_by_pc: &FxHashMap<u32, u8>,
) -> FxHashSet<u32> {
    let mut res = fx_set();
    for blk in &func.blocks {
        for insn in &blk.insns {
            let eff = instruction_effects_raw(insn.raw);
            if eff.flag_reads != 0 || (insn.raw & 0x0FB0_FFF0) == 0x0120_F000 {
                break;
            }
            if !eff.predicated
                && (eff.flag_kills & FLAG_NZCV) == FLAG_NZCV
                && required_by_pc.get(&insn.pc).copied().unwrap_or(FLAG_NZCV) != 0
            {
                res.insert(blk.pc);
                break;
            }
        }
    }
    res
}

/// CD3: Backward transfer step for `FPSCR[31:28]` liveness within a single basic block.
/// Tracks unconditional liveness (`uncond_live`) plus a per-condition mask (`cond_live`) of
/// pending predicated `VMRS<c>` readers in the current flag-preserving region so same-condition
/// `VCMP<c> ... VMRS<c>` pairs kill their own `FPSCR[31:28]` dependency cleanly.
#[inline]
pub(crate) fn fpscr_nzcv_step_rev(
    raw: u32,
    uncond_live: &mut bool,
    cond_live: &mut u16,
    killed: &mut bool,
) {
    let cond = (raw >> 28) & 0xF;
    if cond != 0xF && (raw & 0x0FFF_0FFF) == 0x0EF1_0A10 {
        let writes_flags = ((raw >> 12) & 0xF) == 15;
        if writes_flags && *cond_live != 0 {
            *uncond_live = true;
            *cond_live = 0;
        }
        if cond == 0xE {
            *uncond_live = true;
        } else {
            *cond_live |= 1u16 << cond;
        }
    } else if cond != 0xF
        && ((raw & 0x0FBE_0E50) == 0x0EB4_0A40 || (raw & 0x0FFF_0FFF) == 0x0EE1_0A10)
    {
        if cond == 0xE {
            *uncond_live = false;
            *cond_live = 0;
            *killed = true;
        } else {
            *cond_live &= !(1u16 << cond);
        }
    } else if *cond_live != 0 && instruction_effects_raw(raw).flag_writes != 0 {
        *uncond_live = true;
        *cond_live = 0;
    }
}

/// CD3: Compute the set of `VMRS APSR_nzcv, FPSCR` (`0xEEF1_FA10`) PCs after which
/// `FPSCR[31:28]` is provably dead (killed by a later unconditional `VCMP`/`VCMPE`/`VMSR`
/// or dead at exits when `!any_return_fpscr_nzcv_live`), so fused `VCMP+VMRS` can skip
/// `mrs` + `FPSCR` RMW on the hot path.
pub fn compute_dead_fpscr_nzcv_after_vmrs(
    func: &IrFunction,
    any_return_fpscr_nzcv_live: bool,
) -> FxHashSet<u32> {
    let mut dead = fx_set();
    let nb = func.blocks.len();
    if nb == 0 {
        return dead;
    }
    let mut has_vmrs_apsr = false;
    for blk in &func.blocks {
        if blk.insns.iter().any(|i| (i.raw & 0x0FFF_FFFF) == 0x0EF1_FA10 && (i.raw >> 28) != 0xF) {
            has_vmrs_apsr = true;
            break;
        }
    }
    if !has_vmrs_apsr {
        return dead;
    }
    let mut idx_of: FxHashMap<u32, usize> = fx_map_cap(nb);
    for (bi, blk) in func.blocks.iter().enumerate() {
        idx_of.insert(blk.pc, bi);
    }
    let mut gen = vec![false; nb];
    let mut kill = vec![false; nb];
    let mut exits = vec![false; nb];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for (bi, blk) in func.blocks.iter().enumerate() {
        let mut uncond_live = false;
        let mut cond_live = 0u16;
        let mut k = false;
        for insn in blk.insns.iter().rev() {
            fpscr_nzcv_step_rev(insn.raw, &mut uncond_live, &mut cond_live, &mut k);
        }
        gen[bi] = uncond_live || cond_live != 0;
        kill[bi] = k;
        if blk.successors.is_empty() {
            exits[bi] = any_return_fpscr_nzcv_live;
            continue;
        }
        for e in &blk.successors {
            if let Some(t) = e.target {
                if let Some(&si) = idx_of.get(&t) {
                    if !succs[bi].contains(&si) {
                        succs[bi].push(si);
                    }
                    continue;
                }
            }
            if any_return_fpscr_nzcv_live || e.kind == EdgeKind::Unknown {
                exits[bi] = true;
            }
        }
    }
    let mut live_in = gen.clone();
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..nb).rev() {
            let mut out = exits[bi];
            if !out {
                for &si in &succs[bi] {
                    if live_in[si] {
                        out = true;
                        break;
                    }
                }
            }
            let lv = gen[bi] || (out && !kill[bi]);
            if lv != live_in[bi] {
                live_in[bi] = lv;
                changed = true;
            }
        }
    }
    for (bi, blk) in func.blocks.iter().enumerate() {
        let mut uncond_live = exits[bi];
        if !uncond_live {
            for &si in &succs[bi] {
                if live_in[si] {
                    uncond_live = true;
                    break;
                }
            }
        }
        let mut cond_live = 0u16;
        let mut dummy_k = false;
        for insn in blk.insns.iter().rev() {
            let raw = insn.raw;
            if (raw & 0x0FFF_FFFF) == 0x0EF1_FA10 && (raw >> 28) != 0xF && !uncond_live && cond_live == 0 {
                dead.insert(insn.pc);
            }
            fpscr_nzcv_step_rev(raw, &mut uncond_live, &mut cond_live, &mut dummy_k);
        }
    }
    dead
}
