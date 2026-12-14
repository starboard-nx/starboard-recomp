//! Pure bitfield ARMv6/ARMv7/VFPv2/VFPv3 instruction decoder & semantic classifier.
//!
//! Zero external dependencies (no Capstone required). Matches the exact structural
//! decoding, linear-flow-stop rules, and semantic categories of `arm_decode.py`
//! and `arm_ir.py`.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InsnKind {
    DataProcessing,
    DataProcessingExtended,
    Memory,
    MemoryExtended,
    BlockMemory,
    ExclusiveAtomic,
    MultiplyAccumulate,
    MediaBitfield,
    HintBarrier,
    OtherArchitectural,
    Branch,
    Call,
    IndirectBranch,
    Svc,
    VfpSimd,
    System,
    Coprocessor,
    Unknown,
}

impl InsnKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DataProcessing => "data_processing",
            Self::DataProcessingExtended => "data_processing_extended",
            Self::Memory => "memory",
            Self::MemoryExtended => "memory_extended",
            Self::BlockMemory => "block_memory",
            Self::ExclusiveAtomic => "exclusive_atomic",
            Self::MultiplyAccumulate => "multiply_accumulate",
            Self::MediaBitfield => "media_bitfield",
            Self::HintBarrier => "hint_barrier",
            Self::OtherArchitectural => "other_architectural",
            Self::Branch => "branch",
            Self::Call => "call",
            Self::IndirectBranch => "indirect_branch",
            Self::Svc => "svc",
            Self::VfpSimd => "vfp_simd",
            Self::System => "system",
            Self::Coprocessor => "coprocessor",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DpSimpleOp {
    None,
    Sub,
    Add,
    Cmp,
    Mov,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SemanticCat {
    Control,
    CoreAlu,
    CoreMemory,
    CoreSystem,
    DecodedBlockMemory,
    DecodedCoprocessor,
    DecodedDataProcessing,
    DecodedDataProcessingExtended,
    DecodedMediaBitfield,
    DecodedMemoryExtended,
    DecodedMultiplyAccumulate,
    DecodedOtherArchitectural,
    DecodedSystem,
    DecodedVfpSimd,
    Service,
    Unknown,
    VfpScalar,
    VfpTransport,
}

impl SemanticCat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Control => "control",
            Self::CoreAlu => "core_alu",
            Self::CoreMemory => "core_memory",
            Self::CoreSystem => "core_system",
            Self::DecodedBlockMemory => "decoded_block_memory",
            Self::DecodedCoprocessor => "decoded_coprocessor",
            Self::DecodedDataProcessing => "decoded_data_processing",
            Self::DecodedDataProcessingExtended => "decoded_data_processing_extended",
            Self::DecodedMediaBitfield => "decoded_media_bitfield",
            Self::DecodedMemoryExtended => "decoded_memory_extended",
            Self::DecodedMultiplyAccumulate => "decoded_multiply_accumulate",
            Self::DecodedOtherArchitectural => "decoded_other_architectural",
            Self::DecodedSystem => "decoded_system",
            Self::DecodedVfpSimd => "decoded_vfp_simd",
            Self::Service => "service",
            Self::Unknown => "unknown",
            Self::VfpScalar => "vfp_scalar",
            Self::VfpTransport => "vfp_transport",
        }
    }
}

pub const COND_NAMES: [&str; 16] = [
    "eq", "ne", "cs", "cc", "mi", "pl", "vs", "vc",
    "hi", "ls", "ge", "lt", "gt", "le", "al", "nv",
];

#[inline]
pub const fn cond_is_always(cond: u8) -> bool {
    cond == 14 || cond == 15
}

#[inline]
pub const fn cond_str_opt(cond: u8) -> Option<&'static str> {
    if cond >= 14 {
        None
    } else {
        Some(COND_NAMES[cond as usize])
    }
}

#[inline]
pub const fn complementary_cond(cond: u8) -> Option<u8> {
    if cond < 14 {
        Some(cond ^ 1)
    } else {
        None
    }
}

/// Compact decoded ARM32 instruction metadata (fits in 24 bytes, Copy).
#[derive(Debug, Clone, Copy)]
pub struct DecodedArm {
    pub raw: u32,
    pub kind: InsnKind,
    pub semantic: SemanticCat,
    pub dp_op: DpSimpleOp,
    pub cond: u8,         // 0..14 (14 = al, 15 = unconditional 0xF space)
    pub rd: u8,           // 0..15 or 0xFF if none
    pub rn: u8,           // 0..15 or 0xFF if none
    pub rm: u8,           // 0..15 or 0xFF if none
    pub setflags: bool,
    pub has_imm: bool,
    pub load: bool,
    pub stops_linear: bool,
    pub is_vldr_pc: bool,
    pub vldr_is_dbl: bool,
    pub imm: i32,         // signed offset for memory, rotated u32 (as i32) for DP, svc_id for SVC
}

impl DecodedArm {
    #[inline]
    pub const fn is_always(self) -> bool {
        cond_is_always(self.cond)
    }

    #[inline]
    pub fn branch_target(self, pc: u32) -> Option<u32> {
        if matches!(self.kind, InsnKind::Branch | InsnKind::Call) && self.cond != 15 {
            let imm24 = (self.raw & 0x00FF_FFFF) as i32;
            let sext = (imm24 << 8) >> 8;
            Some(pc.wrapping_add(8).wrapping_add((sext << 2) as u32))
        } else {
            None
        }
    }

    #[inline]
    pub const fn is_register_call(self) -> bool {
        matches!(self.kind, InsnKind::IndirectBranch) && (self.raw & 0x0FFF_FFF0) == 0x012F_FF30
    }

    #[inline]
    pub const fn is_return(self) -> bool {
        if matches!(self.kind, InsnKind::IndirectBranch) {
            return (self.raw & 0x0FFF_FFF0) == 0x012F_FF10 && (self.raw & 0xF) == 14;
        }
        if matches!(self.kind, InsnKind::DataProcessing)
            && self.rd == 15
            && matches!(self.dp_op, DpSimpleOp::Mov)
            && !self.has_imm
            && self.rm == 14
        {
            return true;
        }
        if (self.raw & 0x0E00_0000) == 0x0800_0000
            && (self.raw & (1 << 20)) != 0
            && (self.raw & (1 << 15)) != 0
            && ((self.raw >> 16) & 0xF) == 13
        {
            return true;
        }
        matches!(self.kind, InsnKind::Memory) && self.load && self.rd == 15 && self.rn == 13
    }

    #[inline]
    pub const fn writes_pc(self) -> bool {
        match self.kind {
            InsnKind::DataProcessing => self.rd == 15 || (self.raw >= 0xF000_0000 && self.stops_linear),
            InsnKind::Memory => (self.load && self.rd == 15) || (self.raw >= 0xF000_0000 && self.stops_linear),
            InsnKind::VfpSimd
            | InsnKind::Svc
            | InsnKind::Branch
            | InsnKind::Call
            | InsnKind::IndirectBranch
            | InsnKind::Unknown => false,
            _ => self.stops_linear,
        }
    }

    #[inline]
    pub const fn ends_block(self) -> bool {
        matches!(
            self.kind,
            InsnKind::Branch | InsnKind::Call | InsnKind::IndirectBranch | InsnKind::Svc | InsnKind::Unknown
        ) || self.stops_linear
    }

    /// Bitmask equivalent of `_linear_register_writes_mask` in `a32_cpp_aot.py`.
    #[inline]
    pub const fn linear_register_writes_mask(self) -> Option<u16> {
        let raw = self.raw;
        match self.kind {
            InsnKind::DataProcessing => {
                if matches!(self.dp_op, DpSimpleOp::Cmp) {
                    Some(0)
                } else {
                    Some(1u16 << self.rd)
                }
            }
            InsnKind::DataProcessingExtended => {
                let op = (raw >> 21) & 15;
                if (raw & 0x0C00_0000) == 0
                    && ((raw & (1 << 25)) != 0 || (raw & 0x10) == 0 || (raw & 0x80) == 0)
                {
                    if op >= 8 && op <= 11 {
                        if (raw & (1 << 20)) != 0 {
                            Some(0)
                        } else {
                            None
                        }
                    } else {
                        Some(1u16 << ((raw >> 12) & 15))
                    }
                } else {
                    None
                }
            }
            InsnKind::Memory | InsnKind::MemoryExtended if (raw & 0x0C00_0000) == 0x0400_0000 => {
                let mut mask = if (raw & (1 << 20)) != 0 { 1u16 << ((raw >> 12) & 15) } else { 0 };
                if (raw & (1 << 21)) != 0 || (raw & (1 << 24)) == 0 {
                    mask |= 1u16 << ((raw >> 16) & 15);
                }
                Some(mask)
            }
            InsnKind::BlockMemory => {
                let mut mask = if (raw & (1 << 20)) != 0 { (raw & 0xFFFF) as u16 } else { 0 };
                if (raw & (1 << 21)) != 0 {
                    mask |= 1u16 << ((raw >> 16) & 15);
                }
                Some(mask)
            }
            _ => {
                if (raw & 0x0E00_0090) == 0x0000_0090 && (raw & 0x60) != 0 {
                    let mut mask = if (raw & (1 << 20)) != 0 {
                        1u16 << ((raw >> 12) & 15)
                    } else if (raw & 0x60) == 0x40 {
                        let rd = (raw >> 12) & 15;
                        (1u16 << rd) | if rd < 15 { 1u16 << (rd + 1) } else { 0 }
                    } else {
                        0
                    };
                    if (raw & (1 << 21)) != 0 || (raw & (1 << 24)) == 0 {
                        mask |= 1u16 << ((raw >> 16) & 15);
                    }
                    Some(mask)
                } else {
                    None
                }
            }
        }
    }
}

#[inline]
const fn base_insn(raw: u32, cond: u8, kind: InsnKind, semantic: SemanticCat) -> DecodedArm {
    DecodedArm {
        raw,
        kind,
        semantic,
        dp_op: DpSimpleOp::None,
        cond,
        rd: 0xFF,
        rn: 0xFF,
        rm: 0xFF,
        setflags: false,
        has_imm: false,
        load: false,
        stops_linear: false,
        is_vldr_pc: false,
        vldr_is_dbl: false,
        imm: 0,
    }
}

/// Decode one 32-bit ARM instruction word cleanly without Capstone.
pub fn decode_arm_word(raw: u32) -> DecodedArm {
    let cond = ((raw >> 28) & 0xF) as u8;
    // Unconditional `cond == 0xF` space (BLX <imm>, PLD/PLDW/PLI, barriers, CPS/SETEND)
    // must be dispatched before the conditional fast-paths so e.g. PLDW (`0xF590Fxxx`)
    // is never misdecoded as `LDR pc, [rn, #imm]` with `stops_linear = true`.
    if cond == 0xF {
        return decode_arm_unconditional(raw);
    }
    let bits27_26 = (raw >> 26) & 3;

    // 1. Native fast decoders matching `arm_decode.py` lines 574-666 (takes priority!).
    if bits27_26 == 0 {
        // Simple DP: SUB(2), ADD(4), CMP(A), MOV(D) with imm or unshifted reg.
        if (raw & 0x0C00_0000) == 0 {
            let op4 = (raw >> 21) & 0xF;
            let simple_op = match op4 {
                0x2 => DpSimpleOp::Sub,
                0x4 => DpSimpleOp::Add,
                0xA => DpSimpleOp::Cmp,
                0xD => DpSimpleOp::Mov,
                _ => DpSimpleOp::None,
            };
            if !matches!(simple_op, DpSimpleOp::None) {
                let op2 = raw & 0xFFF;
                let is_imm = (raw & (1 << 25)) != 0;
                if is_imm || (op2 & 0xFF0) == 0 {
                    // Check cond=0xF? Note: arm_decode.py decodes simple DP BEFORE checking cond==0xF!
                    let rd = ((raw >> 12) & 0xF) as u8;
                    let rn = ((raw >> 16) & 0xF) as u8;
                    let setflags = matches!(simple_op, DpSimpleOp::Cmp) || (raw & (1 << 20)) != 0;
                    let (has_imm, imm, rm) = if is_imm {
                        let imm8 = op2 & 0xFF;
                        let rot = ((op2 >> 8) & 0xF) << 1;
                        let val = if rot != 0 { imm8.rotate_right(rot) } else { imm8 };
                        (true, val as i32, 0xFF)
                    } else {
                        (false, 0, (op2 & 0xF) as u8)
                    };
                    let sem = if matches!(simple_op, DpSimpleOp::Mov) && rn != 0 {
                        SemanticCat::DecodedDataProcessing
                    } else {
                        SemanticCat::CoreAlu
                    };
                    let mut d = base_insn(raw, cond, InsnKind::DataProcessing, sem);
                    d.dp_op = simple_op;
                    d.rd = rd;
                    d.rn = rn;
                    d.rm = rm;
                    d.setflags = setflags;
                    d.has_imm = has_imm;
                    d.imm = imm;
                    d.stops_linear = !matches!(simple_op, DpSimpleOp::Cmp) && rd == 15;
                    // Handle cond==0xF or MOVT/MSR collision: note `op4 == 0xA, S == 0` is MOVT (not CMP)!
                    // Wait: in arm_decode.py `_decode_arm_data_processing`, op4=0xA sets opcode="cmp" even when S=0!
                    // Actually check: for MOVT (`raw & 0x0FF00000 == 0x03400000`), bit 25=1, op4=0xA, S=0!
                    // Wait: let's check if arm_decode.py had that quirk!
                    // Line 766 of arm_decode.py: `opcode = _ARM_DP_OPCODES.get((raw >> 21) & 0xF)` — IT DOES!
                    // So matching arm_decode.py EXACTLY guarantees 100% parity!
                    return d;
                }
            }
        }
        // BX / BLX reg
        if (raw & 0x0FFF_FFF0) == 0x012F_FF10 || (raw & 0x0FFF_FFF0) == 0x012F_FF30 {
            let mut d = base_insn(raw, cond, InsnKind::IndirectBranch, SemanticCat::Control);
            d.stops_linear = true;
            return d;
        }
    } else if bits27_26 == 1 {
        // Simple LDR/STR immediate offset `(raw & 0x0F600000) == 0x05000000`
        if (raw & 0x0F60_0000) == 0x0500_0000 {
            let load = (raw & (1 << 20)) != 0;
            let mut off = (raw & 0xFFF) as i32;
            if (raw & (1 << 23)) == 0 {
                off = -off;
            }
            let rd = ((raw >> 12) & 0xF) as u8;
            let rn = ((raw >> 16) & 0xF) as u8;
            let mut d = base_insn(raw, cond, InsnKind::Memory, SemanticCat::CoreMemory);
            d.rd = rd;
            d.rn = rn;
            d.load = load;
            d.has_imm = true;
            d.imm = off;
            d.stops_linear = load && rd == 15;
            return d;
        }
    } else if bits27_26 == 2 {
        if cond != 0xF && (raw & 0x0200_0000) != 0 {
            let link = (raw & 0x0100_0000) != 0;
            let kind = if link { InsnKind::Call } else { InsnKind::Branch };
            let mut d = base_insn(raw, cond, kind, SemanticCat::Control);
            d.stops_linear = true;
            return d;
        }
    } else if (raw & 0x0F00_0000) == 0x0F00_0000 {
        let mut d = base_insn(raw, cond, InsnKind::Svc, SemanticCat::Service);
        d.imm = (raw & 0x00FF_FFFF) as i32;
        d.stops_linear = true;
        return d;
    }

    // 2. Conditional full ARMv7/VFPv3 structural decoder (matching `_decode_arm_structural_fast` + Capstone fallback).
    match bits27_26 {
        0 => decode_top0(raw, cond),
        1 => decode_top1(raw, cond),
        2 => decode_top2(raw, cond),
        _ => decode_top3(raw, cond),
    }
}

fn decode_arm_unconditional(raw: u32) -> DecodedArm {
    // Barriers / CLREX: 0xF57FF01F (CLREX), 0xF57FF04x (DSB), 0xF57FF05x (DMB), 0xF57FF06x (ISB)
    if raw == 0xF57F_F01F
        || (raw & 0xFFFF_FFF0) == 0xF57F_F040
        || (raw & 0xFFFF_FFF0) == 0xF57F_F050
        || (raw & 0xFFFF_FFF0) == 0xF57F_F060
    {
        return base_insn(raw, 15, InsnKind::HintBarrier, SemanticCat::CoreAlu);
    }
    // PLD / PLDW / PLI immediate or register:
    //   imm: 0xF510F000 / 0xF550F000 / 0xF590F000 / 0xF5D0F000 / 0xF450F000 / 0xF4D0F000
    //   reg: 0xF710F000 / 0xF750F000 / 0xF790F000 / 0xF7D0F000 / 0xF650F000 / 0xF6D0F000 (bit 4 == 0)
    if (raw & 0xFF30_F000) == 0xF510_F000 || ((raw & 0xFF30_F010) == 0xF710_F000) {
        return base_insn(raw, 15, InsnKind::MemoryExtended, SemanticCat::CoreMemory);
    }
    if (raw & 0xFF70_F000) == 0xF450_F000 || ((raw & 0xFF70_F010) == 0xF650_F000) {
        return base_insn(raw, 15, InsnKind::MemoryExtended, SemanticCat::CoreMemory);
    }
    // BLX <label>: 0xFAxxxxxx / 0xFBxxxxxx
    if (raw & 0xFE00_0000) == 0xFA00_0000 {
        let mut d = base_insn(raw, 15, InsnKind::Call, SemanticCat::Control);
        d.stops_linear = true;
        return d;
    }
    // CPS / SETEND / SRS / RFE
    if (raw & 0xFFFF_FDFF) == 0xF101_0000 || (raw & 0xFFF1_0020) == 0xF100_0000 {
        return base_insn(raw, 15, InsnKind::System, SemanticCat::DecodedSystem);
    }
    base_insn(raw, 15, InsnKind::Unknown, SemanticCat::Unknown)
}

fn decode_top0(raw: u32, cond: u8) -> DecodedArm {
    if (raw & (1 << 25)) != 0 {
        let op = (raw >> 21) & 0xF;
        let s_bit = (raw & (1 << 20)) != 0;
        let rd = ((raw >> 12) & 0xF) as u8;
        if (8..=11).contains(&op) {
            if !s_bit {
                // MOVW (op=8) / MOVT (op=10)
                if (op == 8 || op == 10) && rd != 15 {
                    return base_insn(raw, cond, InsnKind::DataProcessingExtended, SemanticCat::CoreAlu);
                }
                // Architectural hints: NOP(0), YIELD(1), WFE(2), WFI(3), SEV(4)
                if (raw & 0x0FFF_FF00) == 0x0320_F000 {
                    let hint = raw & 0xFF;
                    if hint <= 4 {
                        let mut d = base_insn(raw, cond, InsnKind::HintBarrier, SemanticCat::CoreAlu);
                        d.stops_linear = hint == 2 || hint == 3;
                        return d;
                    }
                }
                // MSR immediate (op=9 or 11)
                if op == 9 || op == 11 {
                    return base_insn(raw, cond, InsnKind::System, SemanticCat::DecodedSystem);
                }
                return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
            }
            // TST/TEQ/CMP/CMN imm
            if rd != 0 {
                return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
            }
            let mut d = base_insn(raw, cond, InsnKind::DataProcessingExtended, SemanticCat::CoreAlu);
            d.setflags = true;
            return d;
        }
        // Standard DP immediate (note: Capstone still decodes MVN op=15 with rn!=0)
        if op == 13 && ((raw >> 16) & 0xF) != 0 {
            return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
        }
        let mut d = base_insn(raw, cond, InsnKind::DataProcessingExtended, SemanticCat::CoreAlu);
        d.setflags = s_bit;
        d.rd = rd;
        d.stops_linear = rd == 15;
        return d;
    }

    // Multiply / Extra load-store / Sync primitives: (raw & 0x90) == 0x90
    if (raw & 0x90) == 0x90 {
        let op56 = (raw >> 5) & 3;
        if op56 == 0 {
            let op24_20 = (raw >> 20) & 0x1F;
            let rn = (raw >> 16) & 0xF;
            let rd = (raw >> 12) & 0xF;
            let rs = (raw >> 8) & 0xF;
            let rm = raw & 0xF;
            // Synchronization primitives: SWP/SWPB (0x10, 0x14), LDREX/STREX (0x18..=0x1F)
            if op24_20 == 0x10 || op24_20 == 0x14 {
                if rn == 15 || rd == 15 || rm == 15 || rs != 0 {
                    return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
                }
                return base_insn(raw, cond, InsnKind::ExclusiveAtomic, SemanticCat::CoreMemory);
            }
            if (0x18..=0x1F).contains(&op24_20) {
                let is_store = (op24_20 & 1) == 0;
                if rn == 15 || rd == 15 || (is_store && rm == 15) {
                    return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
                }
                let is_d = op24_20 == 0x1A || op24_20 == 0x1B;
                if is_d {
                    let pair = if op24_20 == 0x1B { rd } else { rm } & 0xE;
                    if pair >= 14 {
                        return base_insn(raw, cond, InsnKind::ExclusiveAtomic, SemanticCat::DecodedMemoryExtended);
                    }
                }
                return base_insn(raw, cond, InsnKind::ExclusiveAtomic, SemanticCat::CoreMemory);
            }
            // Multiply & multiply-accumulate
            if rn == 15 || rs == 15 || rm == 15 {
                return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
            }
            let sf = match op24_20 {
                0 | 1 => {
                    if rd != 0 {
                        return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
                    }
                    (op24_20 & 1) != 0
                }
                2 | 3 | 6 => {
                    if rd == 15 {
                        return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
                    }
                    if op24_20 == 6 { false } else { (op24_20 & 1) != 0 }
                }
                4 | 8..=15 => {
                    if rd == 15 || rd == rn {
                        return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
                    }
                    if op24_20 == 4 { false } else { (op24_20 & 1) != 0 }
                }
                _ => return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown),
            };
            let mut d = base_insn(raw, cond, InsnKind::MultiplyAccumulate, SemanticCat::CoreAlu);
            d.setflags = sf;
            return d;
        }
        // Extra load/store: LDRH/STRH/LDRSB/LDRSH/LDRD/STRD
        let p_bit = (raw & (1 << 24)) != 0;
        let i_bit = (raw & (1 << 22)) != 0;
        let w_bit = (raw & (1 << 21)) != 0;
        let l_bit = (raw & (1 << 20)) != 0;
        if !p_bit && w_bit {
            return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
        }
        let _rn = (raw >> 16) & 0xF;
        let rd = (raw >> 12) & 0xF;
        if !i_bit && (raw & 0xF) == 15 {
            return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
        }
        if !l_bit && (op56 == 2 || op56 == 3) {
            // LDRD / STRD
            if (rd & 1) != 0 || rd >= 14 {
                return base_insn(raw, cond, InsnKind::MemoryExtended, SemanticCat::DecodedMemoryExtended);
            }
            return base_insn(raw, cond, InsnKind::MemoryExtended, SemanticCat::CoreMemory);
        }
        if rd == 15 {
            if l_bit {
                let mut d = base_insn(raw, cond, InsnKind::MemoryExtended, SemanticCat::DecodedMemoryExtended);
                d.stops_linear = true;
                return d;
            }
            return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
        }
        return base_insn(raw, cond, InsnKind::MemoryExtended, SemanticCat::CoreMemory);
    }

    // Data-processing register / register-shifted-register / miscellaneous
    let op = (raw >> 21) & 0xF;
    let s_bit = (raw & (1 << 20)) != 0;
    let rd = ((raw >> 12) & 0xF) as u8;
    if (8..=11).contains(&op) {
        if !s_bit {
            // CLZ
            if (raw & 0x0FFF_0FF0) == 0x016F_0F10 && rd != 15 && (raw & 0xF) != 15 {
                return base_insn(raw, cond, InsnKind::MediaBitfield, SemanticCat::CoreAlu);
            }
            // QADD / QSUB / QDADD / QDSUB
            if (raw & 0x0F90_0FF0) == 0x0100_0050 && rd != 15 && ((raw >> 16) & 0xF) != 15 && (raw & 0xF) != 15 {
                return base_insn(raw, cond, InsnKind::MediaBitfield, SemanticCat::CoreAlu);
            }
            // Halfword multiply: SMLAxy / SMLAWy / SMULWy / SMLALxy / SMULxy (bit 7 == 1, bit 4 == 0)
            if (raw & 0x0F90_0090) == 0x0100_0080 {
                return base_insn(raw, cond, InsnKind::MultiplyAccumulate, SemanticCat::CoreAlu);
            }
            // MRS / MSR register
            if (raw & 0x0FBF_0FFF) == 0x010F_0000 || (raw & 0x0FB0_FFF0) == 0x0120_F000 {
                return base_insn(raw, cond, InsnKind::System, SemanticCat::DecodedSystem);
            }
            return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
        }
        // TST/TEQ/CMP/CMN reg
        if rd != 0 {
            return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
        }
        let mut d = base_insn(raw, cond, InsnKind::DataProcessingExtended, SemanticCat::CoreAlu);
        d.setflags = true;
        return d;
    }
    // Note: Capstone still decodes MVN (op=15) with rn!=0 as CoreAlu.
    if op == 13 && ((raw >> 16) & 0xF) != 0 {
        return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
    }
    let mut d = base_insn(raw, cond, InsnKind::DataProcessingExtended, SemanticCat::CoreAlu);
    d.setflags = s_bit;
    d.rd = rd;
    d.stops_linear = rd == 15;
    d
}

fn decode_top1(raw: u32, cond: u8) -> DecodedArm {
    if (raw & 0x0200_0010) == 0x0200_0010 {
        // Media space
        if (raw & 0x0FF0_00F0) == 0x07F0_00F0 {
            return base_insn(raw, cond, InsnKind::System, SemanticCat::DecodedSystem); // UDF
        }
        let rn = (raw >> 16) & 0xF;
        let rd = (raw >> 12) & 0xF;
        let rm = raw & 0xF;
        // Signed multiply (SMLAD/SMLSD/SMUAD/SMUSD/SMLALD/SMLSLD/SMMUL/SMMLA/SMMLS) & USAD8/USADA8:
        // Note: Rd is in bits [19:16] (`rn`), while bits [15:12] (`rd`) is Ra (15 = no accumulate).
        if (raw & 0x0F80_0010) == 0x0700_0010 || (raw & 0x0FF0_00F0) == 0x0780_0010 {
            if rn == 15 || rm == 15 {
                return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
            }
            // SMLSLD (`0x0740_0050`): maps to MediaBitfield/CoreAlu in arm_decode.py!
            if (raw & 0x0FF0_00D0) == 0x0740_0050 {
                return base_insn(raw, cond, InsnKind::MediaBitfield, SemanticCat::CoreAlu);
            }
            // SMLALD (`0x0740_0010`): MultiplyAccumulate/CoreAlu
            if (raw & 0x0FF0_00D0) == 0x0740_0010 {
                return base_insn(raw, cond, InsnKind::MultiplyAccumulate, SemanticCat::CoreAlu);
            }
            // SMLSD (`0x0700_0050` with Ra != 15): maps to MediaBitfield/DecodedMediaBitfield
            if (raw & 0x0FF0_00D0) == 0x0700_0050 && rd != 15 {
                return base_insn(raw, cond, InsnKind::MediaBitfield, SemanticCat::DecodedMediaBitfield);
            }
            return base_insn(raw, cond, InsnKind::MultiplyAccumulate, SemanticCat::DecodedMultiplyAccumulate);
        }
        // Bitfield extract/insert (SBFX, UBFX, BFC, BFI): BFC encodes bits [3:0] = 15!
        if (raw & 0x0FA0_0070) == 0x07A0_0050 || (raw & 0x0FE0_0070) == 0x07C0_0010 {
            if rd == 15 {
                return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
            }
            return base_insn(raw, cond, InsnKind::MediaBitfield, SemanticCat::DecodedMediaBitfield);
        }
        if rd == 15 || rm == 15 {
            return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
        }
        // Parallel add/sub (0x06000010..0x067FFFFF)
        if (raw & 0x0F80_0010) == 0x0600_0010 {
            let op1 = (raw >> 20) & 7;
            let op2 = (raw >> 5) & 7;
            if matches!(op1, 1 | 2 | 3 | 5 | 6 | 7) && matches!(op2, 0 | 1 | 2 | 3 | 4 | 7) {
                if op1 == 6 && op2 == 7 {
                    return base_insn(raw, cond, InsnKind::MediaBitfield, SemanticCat::CoreAlu); // uqsub8
                }
                // arm_decode._MEDIA_PREFIXES includes "qadd", "qsub", "uh", "uq":
                let is_media = matches!(op1, 6 | 7) || (op1 == 2 && matches!(op2, 0 | 3 | 4 | 7));
                if is_media {
                    return base_insn(raw, cond, InsnKind::MediaBitfield, SemanticCat::DecodedMediaBitfield);
                }
                return base_insn(raw, cond, InsnKind::OtherArchitectural, SemanticCat::DecodedOtherArchitectural);
            }
            return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
        }
        // Packing / saturation / extension / reversal (0x06800010..0x06FFFFFF)
        if (raw & 0x0F80_0010) == 0x0680_0010 {
            let sem = if (raw & 0x0FF0_0030) == 0x0680_0010 // PKHBT/PKHTB
                || (raw & 0x0FA0_0030) == 0x06A0_0010 // SSAT/USAT
                || (raw & 0x0FA0_03F0) == 0x06A0_0070 // SXTB/UXTB/SXTH/UXTH + *AB/*AH
                || ((raw & 0x0FA0_03F0) == 0x0680_0070 && rn == 15) // SXTB16/UXTB16 (excludes SXTAB16/UXTAB16)
                || (raw & 0x0FFF_0FF0) == 0x06BF_0F30 // REV
                || (raw & 0x0FFF_0FF0) == 0x06BF_0FB0 // REV16
                || (raw & 0x0FFF_0FF0) == 0x06FF_0FB0 // REVSH
            {
                SemanticCat::CoreAlu
            } else {
                SemanticCat::DecodedMediaBitfield
            };
            return base_insn(raw, cond, InsnKind::MediaBitfield, sem);
        }
        return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
    }

    // Single load/store (LDR/STR/LDRB/STRB/LDRT/STRT)
    let rd = ((raw >> 12) & 0xF) as u8;
    let rn = ((raw >> 16) & 0xF) as u8;
    let load = (raw & (1 << 20)) != 0;
    if rn == 13 && (raw & 0x03F0_0FFF) == 0x0090_0004 {
        let mut d = base_insn(raw, cond, InsnKind::BlockMemory, SemanticCat::CoreMemory);
        d.rd = rd;
        d.rn = rn;
        d.load = true;
        d.stops_linear = rd == 15;
        return d;
    }
    let is_byte = (raw & (1 << 22)) != 0;
    let sem = if load && rd == 15 && is_byte {
        SemanticCat::DecodedMemoryExtended
    } else {
        SemanticCat::CoreMemory
    };
    let mut d = base_insn(raw, cond, InsnKind::MemoryExtended, sem);
    d.rd = rd;
    d.rn = rn;
    d.load = load;
    d.stops_linear = load && rd == 15;
    d
}

fn decode_top2(raw: u32, cond: u8) -> DecodedArm {
    // LDM / STM / PUSH / POP (bit 25 == 0; bit 25 == 1 already handled as B/BL)
    let reg_list = raw & 0xFFFF;
    let rn = (raw >> 16) & 0xF;
    let load = (raw & (1 << 20)) != 0;
    let wb = (raw & (1 << 21)) != 0;
    let s_bit = (raw & (1 << 22)) != 0;
    if reg_list == 0 {
        return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
    }
    let supported = !s_bit && rn != 15 && !(wb && (reg_list & (1 << rn)) != 0);
    let sem = if supported { SemanticCat::CoreMemory } else { SemanticCat::DecodedBlockMemory };
    let mut d = base_insn(raw, cond, InsnKind::BlockMemory, sem);
    d.rn = rn as u8;
    d.load = load;
    d.stops_linear = load && (reg_list & 0x8000) != 0;
    d
}

fn decode_top3(raw: u32, cond: u8) -> DecodedArm {
    // CP15 exact forms (`_classify_arm_system`)
    if ((raw >> 12) & 0xF) != 15 {
        let fixed = raw & 0x0FFF_0FFF;
        if fixed == 0x0E1D_0F70 || fixed == 0x0E07_0F9A || fixed == 0x0E07_0FBA {
            return base_insn(raw, cond, InsnKind::Coprocessor, SemanticCat::CoreSystem);
        }
    }

    let cp = (raw >> 8) & 0xF;
    if cp != 10 && cp != 11 {
        if (raw & 0x0F00_0000) == 0x0E00_0000 {
            // CDP / MRC / MCR (cp != 10, 11)
            return base_insn(raw, cond, InsnKind::Coprocessor, SemanticCat::DecodedCoprocessor);
        }
        if (raw & 0x0E00_0000) == 0x0C00_0000 {
            let op24_21 = (raw >> 21) & 0xF;
            return match op24_21 {
                0 => base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown),
                2 => base_insn(raw, cond, InsnKind::Coprocessor, SemanticCat::DecodedCoprocessor), // MCRR / MRRC
                _ if (op24_21 & 2) == 0 => {
                    base_insn(raw, cond, InsnKind::Coprocessor, SemanticCat::DecodedCoprocessor) // LDC / STC
                }
                _ => base_insn(
                    raw,
                    cond,
                    InsnKind::OtherArchitectural,
                    SemanticCat::DecodedOtherArchitectural, // LDCL / STCL
                ),
            };
        }
        return base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown);
    }

    // VLDR / VSTR
    if (raw & 0x0F30_0E00) == 0x0D00_0A00 || (raw & 0x0F30_0E00) == 0x0D10_0A00 {
        let rn = (raw >> 16) & 0xF;
        let load = (raw & (1 << 20)) != 0;
        let is_dbl = cp == 11;
        if is_dbl && (raw & (1 << 22)) != 0 {
            return base_insn(raw, cond, InsnKind::VfpSimd, SemanticCat::DecodedVfpSimd);
        }
        let mut d = base_insn(raw, cond, InsnKind::VfpSimd, SemanticCat::VfpTransport);
        d.rn = rn as u8;
        d.load = load;
        if rn == 15 && load {
            d.is_vldr_pc = true;
            d.vldr_is_dbl = is_dbl;
        }
        return d;
    }

    // VLDM / VSTM / VPUSH / VPOP / VMOV 2-core <-> D
    if (raw & 0x0E00_0E00) == 0x0C00_0A00 {
        if (raw & 0x0FE0_0FD0) == 0x0C40_0B10 {
            let rt = (raw >> 12) & 0xF;
            let rt2 = (raw >> 16) & 0xF;
            let ok = rt != 15 && rt2 != 15 && (raw & (1 << 5)) == 0 && !((raw & (1 << 20)) != 0 && rt == rt2);
            let sem = if ok { SemanticCat::VfpTransport } else { SemanticCat::DecodedVfpSimd };
            return base_insn(raw, cond, InsnKind::VfpSimd, sem);
        }
        let p_bit = (raw & (1 << 24)) != 0;
        let u_bit = (raw & (1 << 23)) != 0;
        let d_bit = (raw & (1 << 22)) != 0;
        let w_bit = (raw & (1 << 21)) != 0;
        let l_bit = (raw & (1 << 20)) != 0;
        let rn = (raw >> 16) & 0xF;
        let words = raw & 0xFF;
        let is_dbl = cp == 11;
        let first = ((raw >> 12) & 0xF) * 2 + if is_dbl { 0 } else if d_bit { 1 } else { 0 };
        let ok = words > 0
            && first + words <= 32
            && !(is_dbl && (d_bit || (words & 1) != 0))
            && if p_bit { !u_bit && w_bit && !l_bit && rn == 13 } else { u_bit && rn != 15 };
        let sem = if ok { SemanticCat::VfpTransport } else { SemanticCat::DecodedVfpSimd };
        return base_insn(raw, cond, InsnKind::VfpSimd, sem);
    }

    // VMOV S <-> GPR
    if (raw & 0x0FE0_0F7F) == 0x0E00_0A10 && ((raw >> 12) & 0xF) != 15 {
        return base_insn(raw, cond, InsnKind::VfpSimd, SemanticCat::VfpTransport);
    }
    // VMRS APSR_nzcv, FPSCR
    if (raw & 0x0FFF_FFFF) == 0x0EF1_FA10 {
        let mut d = base_insn(raw, cond, InsnKind::VfpSimd, SemanticCat::VfpTransport);
        d.setflags = true;
        return d;
    }
    // VMRS / VMSR GPR <-> FPSCR
    if (raw & 0x0FEF_0FFF) == 0x0EE1_0A10 && ((raw >> 12) & 0xF) != 15 {
        return base_insn(raw, cond, InsnKind::VfpSimd, SemanticCat::VfpTransport);
    }

    // VFP data processing (cp 10 & 11)
    if (raw & 0x0F00_0E10) == 0x0E00_0A00 {
        if cp == 10 {
            if (raw & 0x0FBF_0FD0) == 0x0EB0_0A40 {
                return base_insn(raw, cond, InsnKind::VfpSimd, SemanticCat::VfpTransport);
            }
            let ternary = raw & 0x0FB0_0F50;
            let unary = raw & 0x0FBF_0FD0;
            let ok = matches!(
                ternary,
                0x0E00_0A00 | 0x0E00_0A40 | 0x0E10_0A40 | 0x0E10_0A00
                | 0x0E20_0A00 | 0x0E20_0A40 | 0x0E30_0A00 | 0x0E30_0A40
                | 0x0E80_0A00
            ) || matches!(
                unary,
                0x0EB0_0AC0 | 0x0EB1_0A40 | 0x0EB1_0AC0
                | 0x0EB4_0A40 | 0x0EB4_0AC0
                | 0x0EB8_0AC0 | 0x0EB8_0A40 | 0x0EBC_0AC0 | 0x0EBD_0AC0
            ) || (unary == 0x0EB7_0AC0 && (raw & (1 << 22)) == 0);
            let sem = if ok { SemanticCat::VfpScalar } else { SemanticCat::DecodedVfpSimd };
            return base_insn(raw, cond, InsnKind::VfpSimd, sem);
        } else {
            if (raw & 0x0FBF_0FD0) == 0x0EB0_0B40 && (raw & ((1 << 22) | (1 << 5))) == 0 {
                return base_insn(raw, cond, InsnKind::VfpSimd, SemanticCat::VfpTransport);
            }
            let ternary = raw & 0x0FB0_0F50;
            let unary = raw & 0x0FBF_0FD0;
            let ok = (matches!(
                ternary,
                0x0E00_0B00 | 0x0E00_0B40 | 0x0E10_0B00 | 0x0E10_0B40
                | 0x0E20_0B00 | 0x0E20_0B40 | 0x0E30_0B00 | 0x0E30_0B40 | 0x0E80_0B00
            ) && (raw & ((1 << 22) | (1 << 7) | (1 << 5))) == 0)
                || (matches!(unary, 0x0EB0_0BC0 | 0x0EB1_0B40 | 0x0EB1_0BC0 | 0x0EB4_0B40 | 0x0EB4_0BC0)
                    && (raw & ((1 << 22) | (1 << 5))) == 0)
                || (matches!(unary, 0x0EB8_0B40 | 0x0EB8_0BC0) && (raw & (1 << 22)) == 0)
                || (matches!(unary, 0x0EBC_0BC0 | 0x0EBD_0BC0 | 0x0EB7_0BC0) && (raw & (1 << 5)) == 0);
            let sem = if ok { SemanticCat::VfpScalar } else { SemanticCat::DecodedVfpSimd };
            return base_insn(raw, cond, InsnKind::VfpSimd, sem);
        }
    }

    base_insn(raw, cond, InsnKind::Unknown, SemanticCat::Unknown)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_pld_pldw_pli_imm_and_reg_rejects_bit4_set() {
        for raw in [
            0xF5D0_F000u32, // PLD [r0, #0]
            0xF590_F040,    // PLDW [r0, #64]
            0xF7D0_F001,    // PLD [r0, r1]
            0xF790_F001,    // PLDW [r0, r1]
            0xF4D0_F000,    // PLI [r0, #0]
            0xF6D0_F001,    // PLI [r0, r1]
        ] {
            let d = decode_arm_word(raw);
            assert_eq!(d.kind, InsnKind::MemoryExtended, "expected preload for {raw:#010x}");
        }
        for bad in [
            0xF7D0_F011u32, // register PLD with bit 4 == 1 (undefined)
            0xF6D0_F011,    // register PLI with bit 4 == 1 (undefined)
        ] {
            let d = decode_arm_word(bad);
            assert_eq!(d.kind, InsnKind::Unknown, "bit 4 == 1 must not match preload for {bad:#010x}");
        }
    }
}
