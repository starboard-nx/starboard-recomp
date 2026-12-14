//! Zero-dependency ARM32 -> portable C++20 AOT shard compiler (`--emit-cpp`).
//!
//! Replaces `whole_aot_cpp.py` (~5,500 lines of Python) with a clean, parallel
//! Rust emitter targeting `sm3dl_native_whole_aot_runtime.h` for desktop
//! (x86_64/arm64 Linux/macOS/Windows) regression gates and optional C++ builds.
//!
//! Uses the exact same `IrFunction`, `LiteralImage`, `liveness`, and sharding
//! pipeline as the direct AArch64 ELF64 `.o` backend.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use starboard_arm32::sha256::sha256_hex;

use crate::emitter::alu::has_unpredictable_operands;
use crate::ir::{EdgeKind, IrBlock, IrFunction, IrInsn, LiteralImage};
use crate::liveness::{
    analyze_function_liveness, compute_interprocedural_flags, InterproceduralFlags, FLAG_C, FLAG_N,
    FLAG_NZCV, FLAG_V, FLAG_Z,
};
use crate::registry::{
    build_dispatch_table_data, render_header, render_internal_header, render_manifest_json,
    DispatchTableData, ShardManifestRecord, HEADER_NAME, INTERNAL_HEADER_NAME, MANIFEST_NAME,
    SOURCE_NAME,
};
use crate::shard::partition_shards;

/// Options controlling ARM32 -> portable C++20 shard generation.
#[derive(Debug, Clone)]
pub struct CppCompileOptions {
    pub shard_count: usize,
    pub jobs: usize,
    pub fold_literals: bool,
    pub native_vfp_aarch64: bool,
    pub vfp_zero_aware: bool,
    pub allow_tail_calls: bool,
    pub block_entry_hooks: bool,
    pub huge_function_instructions: usize,
    pub giant_function_instructions: usize,
    pub excluded_literal_ranges: Vec<(u32, u32)>,
    pub code_base: u32,
}

impl Default for CppCompileOptions {
    fn default() -> Self {
        Self {
            shard_count: 16,
            jobs: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4),
            fold_literals: true,
            native_vfp_aarch64: false,
            vfp_zero_aware: false,
            allow_tail_calls: true,
            block_entry_hooks: true,
            huge_function_instructions: 4000,
            giant_function_instructions: 0,
            excluded_literal_ranges: Vec::new(),
            code_base: 0x0010_0000,
        }
    }
}

/// Output metrics of compiling a program to C++20 shards.
#[derive(Debug)]
pub struct CppCompileOutput {
    pub shard_files: Vec<PathBuf>,
    pub total_functions: usize,
    pub total_instructions: usize,
    pub total_cpp_bytes: usize,
    pub folded_literals: usize,
}

/// Map Rust `liveness.rs` flag bitmask (`N=1,Z=2,C=4,V=8`) to C++ `Sm3dlAotFlagMask`
/// (`N=8,Z=4,C=2,V=1`).
#[inline]
fn cpp_flag_mask(rust_flags: u8) -> u8 {
    let mut m = 0u8;
    if (rust_flags & FLAG_N) != 0 {
        m |= 8;
    }
    if (rust_flags & FLAG_Z) != 0 {
        m |= 4;
    }
    if (rust_flags & FLAG_C) != 0 {
        m |= 2;
    }
    if (rust_flags & FLAG_V) != 0 {
        m |= 1;
    }
    m
}

#[inline]
fn ror32(value: u32, amount: u32) -> u32 {
    let a = amount & 31;
    if a == 0 {
        value
    } else {
        value.rotate_right(a)
    }
}

#[inline]
fn is_prefetch(raw: u32) -> bool {
    (raw & 0xFF30_F000) == 0xF510_F000
        || (raw & 0xFF30_F010) == 0xF710_F000
        || (raw & 0xFF70_F000) == 0xF450_F000
        || (raw & 0xFF70_F010) == 0xF650_F000
}

#[inline]
fn branch_target(pc: u32, raw: u32) -> u32 {
    let mut disp = (raw & 0x00FF_FFFF) as i32;
    if (disp & 0x0080_0000) != 0 {
        disp -= 0x0100_0000;
    }
    pc.wrapping_add(8).wrapping_add((disp * 4) as u32)
}

#[inline]
fn vfp_lane(raw: u32, reg_shift: u32, ext_bit: u32) -> u32 {
    ((raw >> reg_shift) & 0xF) * 2 + ((raw >> ext_bit) & 1)
}

fn vfp_binary64_supported(raw: u32) -> bool {
    if (raw & 0xF000_0000) == 0xF000_0000 {
        return false;
    }
    let ternary = raw & 0x0FB0_0F50;
    if matches!(
        ternary,
        0x0E00_0B00 | 0x0E00_0B40 | 0x0E10_0B00 | 0x0E10_0B40
        | 0x0E20_0B00 | 0x0E20_0B40 | 0x0E30_0B00 | 0x0E30_0B40 | 0x0E80_0B00
    ) {
        return (raw & ((1 << 22) | (1 << 7) | (1 << 5))) == 0;
    }
    let unary = raw & 0x0FBF_0FD0;
    if matches!(unary, 0x0EB0_0BC0 | 0x0EB1_0B40 | 0x0EB1_0BC0 | 0x0EB4_0B40 | 0x0EB4_0BC0) {
        return (raw & ((1 << 22) | (1 << 5))) == 0;
    }
    if matches!(unary, 0x0EB8_0B40 | 0x0EB8_0BC0 | 0x0EB7_0AC0) {
        return (raw & (1 << 22)) == 0;
    }
    if matches!(unary, 0x0EBD_0BC0 | 0x0EBC_0BC0 | 0x0EB7_0BC0) {
        return (raw & (1 << 5)) == 0;
    }
    false
}

struct FnCppCtx<'a> {
    promoted_gprs: u16,
    use_flags_direct: bool,
    native_vfp: bool,
    vfp_zero_aware: bool,
    allow_tail_calls: bool,
    literal_image: Option<&'a LiteralImage<'a>>,
    function_symbols: &'a HashMap<u32, String>,
    external_entries: &'a HashSet<u32>,
    folded_literals: HashSet<u32>,
    referenced_callees: BTreeSet<u32>,
}

impl<'a> FnCppCtx<'a> {
    fn reg(&self, idx: u32, pc: Option<u32>) -> Result<String, String> {
        if idx == 15 {
            let p = pc.ok_or_else(|| "PC register requires instruction address".to_string())?;
            return Ok(format!("0x{:08X}U", p.wrapping_add(8)));
        }
        if idx < 15 {
            if (self.promoted_gprs & (1u16 << idx)) != 0 {
                Ok(format!("r{idx}"))
            } else {
                Ok(format!("state.R[{idx}]"))
            }
        } else {
            Err(format!("invalid core register {idx}"))
        }
    }

    #[inline]
    fn flag_arg(&self) -> &'static str {
        if self.use_flags_direct {
            "flags"
        } else {
            "state"
        }
    }

    #[inline]
    fn flags_obj(&self) -> &'static str {
        if self.use_flags_direct {
            "flags"
        } else {
            "state.Flags"
        }
    }

    #[inline]
    fn flags_c(&self) -> &'static str {
        if self.use_flags_direct {
            "flags.C()"
        } else {
            "state.Flags.C()"
        }
    }

    fn cond_header(&self, raw: u32) -> &'static str {
        let cond = (raw >> 28) & 0xF;
        if self.use_flags_direct {
            match cond {
                0x0 => "if (flags.Z()) {",
                0x1 => "if (!(flags.Z())) {",
                0x2 => "if (flags.C()) {",
                0x3 => "if (!(flags.C())) {",
                0x4 => "if (flags.N()) {",
                0x5 => "if (!(flags.N())) {",
                0x6 => "if (flags.V()) {",
                0x7 => "if (!(flags.V())) {",
                0x8 => "if ((flags.C()) && !(flags.Z())) {",
                0x9 => "if (!(flags.C()) || (flags.Z())) {",
                0xA => "if ((flags.N()) == (flags.V())) {",
                0xB => "if ((flags.N()) != (flags.V())) {",
                0xC => "if (!(flags.Z()) && ((flags.N()) == (flags.V()))) {",
                0xD => "if ((flags.Z()) || ((flags.N()) != (flags.V()))) {",
                0xE => "{",
                _ => "if (false) {",
            }
        } else {
            match cond {
                0x0 => "if (state.Flags.Z()) {",
                0x1 => "if (!(state.Flags.Z())) {",
                0x2 => "if (state.Flags.C()) {",
                0x3 => "if (!(state.Flags.C())) {",
                0x4 => "if (state.Flags.N()) {",
                0x5 => "if (!(state.Flags.N())) {",
                0x6 => "if (state.Flags.V()) {",
                0x7 => "if (!(state.Flags.V())) {",
                0x8 => "if ((state.Flags.C()) && !(state.Flags.Z())) {",
                0x9 => "if (!(state.Flags.C()) || (state.Flags.Z())) {",
                0xA => "if ((state.Flags.N()) == (state.Flags.V())) {",
                0xB => "if ((state.Flags.N()) != (state.Flags.V())) {",
                0xC => "if (!(state.Flags.Z()) && ((state.Flags.N()) == (state.Flags.V()))) {",
                0xD => "if ((state.Flags.Z()) || ((state.Flags.N()) != (state.Flags.V()))) {",
                0xE => "{",
                _ => "if (false) {",
            }
        }
    }

    fn emit_cond(&self, out: &mut String, raw: u32, body: &[String]) {
        let _ = writeln!(out, "        {}", self.cond_header(raw));
        for line in body {
            let _ = writeln!(out, "            {line}");
        }
        out.push_str("        }\n");
    }

    fn shifted_register(&self, raw: u32, pc: u32) -> Result<String, String> {
        let rm = raw & 0xF;
        let value = self.reg(rm, Some(pc))?;
        let shift_type = (raw >> 5) & 0x3;
        if (raw & (1 << 4)) != 0 {
            let rs = (raw >> 8) & 0xF;
            let rs_s = self.reg(rs, Some(pc))?;
            return Ok(format!(
                "Sm3dlAotShiftRegister({value}, {shift_type}U, {rs_s}, false).Value"
            ));
        }
        let amount = (raw >> 7) & 0x1F;
        if amount == 0 && shift_type == 0 {
            return Ok(value);
        }
        if amount == 0 && shift_type == 3 {
            return Ok(format!(
                "(({} ? 0x80000000U : 0U) | ({value} >> 1U))",
                self.flags_c()
            ));
        }
        let helper = match shift_type {
            0 => "Sm3dlAotLsl",
            1 => "Sm3dlAotLsr",
            2 => "Sm3dlAotAsr",
            _ => "Sm3dlAotRor",
        };
        Ok(format!("{helper}({value}, {amount}U)"))
    }

    fn operand2(&self, raw: u32, pc: u32) -> Result<String, String> {
        if (raw & (1 << 25)) != 0 {
            let imm = raw & 0xFF;
            let rot = ((raw >> 8) & 0xF) * 2;
            Ok(format!("0x{:08X}U", ror32(imm, rot)))
        } else {
            self.shifted_register(raw, pc)
        }
    }

    fn logical_operand2(&self, raw: u32, pc: u32) -> Result<(Vec<String>, String, String), String> {
        let old_c = self.flags_c();
        if (raw & (1 << 25)) != 0 {
            let imm = raw & 0xFF;
            let rot = ((raw >> 8) & 0xF) * 2;
            let val = ror32(imm, rot);
            let carry = if rot == 0 {
                old_c.to_string()
            } else {
                format!("(0x{val:08X}U & 0x80000000U) != 0U")
            };
            return Ok((Vec::new(), format!("0x{val:08X}U"), carry));
        }
        let rm = raw & 0xF;
        let rm_s = self.reg(rm, Some(pc))?;
        let shift_type = (raw >> 5) & 0x3;
        let setup = if (raw & (1 << 4)) != 0 {
            let rs = (raw >> 8) & 0xF;
            let rs_s = self.reg(rs, Some(pc))?;
            vec![format!(
                "const auto shifted = Sm3dlAotShiftRegister({rm_s}, {shift_type}U, {rs_s}, {old_c});"
            )]
        } else {
            let amount = (raw >> 7) & 0x1F;
            vec![format!(
                "const auto shifted = Sm3dlAotShiftImmediate({rm_s}, {shift_type}U, {amount}U, {old_c});"
            )]
        };
        Ok((setup, "shifted.Value".to_string(), "shifted.Carry".to_string()))
    }

    fn emit_data_processing(
        &self,
        out: &mut String,
        item: IrInsn,
        live_flags: u8,
    ) -> Result<(), String> {
        let raw = item.raw;
        let pc = item.pc;
        let opcode = (raw >> 21) & 0xF;
        let setflags = (raw & (1 << 20)) != 0;
        let imm = (raw & 0x0E00_0000) == 0x0200_0000;
        let imm_shift = (raw & 0x0E00_0010) == 0x0000_0000;
        let reg_shift = (raw & 0x0E00_0090) == 0x0000_0010;
        if !(imm || imm_shift || reg_shift) {
            return Err(format!("invalid data-processing encoding 0x{raw:08X} at 0x{pc:08X}"));
        }
        if (0x8..=0xB).contains(&opcode) && !setflags {
            return Err(format!("test data-processing opcode without S bit at 0x{pc:08X}"));
        }
        let rn = (raw >> 16) & 0xF;
        let rd = (raw >> 12) & 0xF;
        let live = format!("static_cast<Sm3dlAotFlagMask>(0x{:X}U)", cpp_flag_mask(live_flags));
        let farg = self.flag_arg();
        let fc = self.flags_c();
        let mut body: Vec<String> = Vec::with_capacity(4);

        match opcode {
            0x0 | 0x1 | 0xC | 0xD | 0xE | 0xF => {
                if rd == 15 {
                    return Err(format!("logical DP opcode {opcode} writes PC at 0x{pc:08X}"));
                }
                let (operand, carry) = if setflags {
                    let (setup, op, c) = self.logical_operand2(raw, pc)?;
                    body.extend(setup);
                    (op, Some(c))
                } else {
                    (self.operand2(raw, pc)?, None)
                };
                let rd_s = self.reg(rd, None)?;
                let expr = match opcode {
                    0x0 => format!("{} & {operand}", self.reg(rn, Some(pc))?),
                    0x1 => format!("{} ^ {operand}", self.reg(rn, Some(pc))?),
                    0xC => format!("{} | {operand}", self.reg(rn, Some(pc))?),
                    0xD => operand,
                    0xE => format!("{} & ~({operand})", self.reg(rn, Some(pc))?),
                    _ => format!("~({operand})"),
                };
                body.push(format!("{rd_s} = {expr};"));
                if let Some(c) = carry {
                    body.push(format!("Sm3dlAotSetLogicalFlags({farg}, {rd_s}, {c}, {live});"));
                }
            }
            0x2 | 0x3 | 0x4 => {
                if rd == 15 {
                    return Err(format!("arith DP opcode {opcode} writes PC at 0x{pc:08X}"));
                }
                let operand = self.operand2(raw, pc)?;
                let rn_s = self.reg(rn, Some(pc))?;
                let rd_s = self.reg(rd, None)?;
                body.push(format!("const uint32_t operand = {operand};"));
                if setflags {
                    match opcode {
                        0x2 => body.push(format!("Sm3dlAotSetSubtractFlags({farg}, {rn_s}, operand, {live});")),
                        0x3 => body.push(format!("Sm3dlAotSetSubtractFlags({farg}, operand, {rn_s}, {live});")),
                        _ => body.push(format!("Sm3dlAotSetAddFlags({farg}, {rn_s}, operand, {live});")),
                    }
                }
                match opcode {
                    0x2 => body.push(format!("{rd_s} = {rn_s} - operand;")),
                    0x3 => body.push(format!("{rd_s} = operand - {rn_s};")),
                    _ => body.push(format!("{rd_s} = {rn_s} + operand;")),
                }
            }
            0x5 | 0x6 | 0x7 => {
                if rd == 15 {
                    return Err(format!("carry DP opcode {opcode} writes PC at 0x{pc:08X}"));
                }
                let operand = self.operand2(raw, pc)?;
                let rn_s = self.reg(rn, Some(pc))?;
                let rd_s = self.reg(rd, None)?;
                let sf = if setflags { "true" } else { "false" };
                match opcode {
                    0x5 => body.push(format!("{rd_s} = Sm3dlAotAddWithCarry({farg}, {rn_s}, {operand}, {fc}, {sf}, {live});")),
                    0x6 => body.push(format!("{rd_s} = Sm3dlAotAddWithCarry({farg}, {rn_s}, ~({operand}), {fc}, {sf}, {live});")),
                    _ => body.push(format!("{rd_s} = Sm3dlAotAddWithCarry({farg}, {operand}, ~({rn_s}), {fc}, {sf}, {live});")),
                }
            }
            0x8 | 0x9 => {
                let (setup, operand, carry) = self.logical_operand2(raw, pc)?;
                body.extend(setup);
                let rn_s = self.reg(rn, Some(pc))?;
                let op = if opcode == 0x8 { "&" } else { "^" };
                body.push(format!("const uint32_t value = {rn_s} {op} {operand};"));
                body.push(format!("Sm3dlAotSetLogicalFlags({farg}, value, {carry}, {live});"));
            }
            0xA => {
                let operand = self.operand2(raw, pc)?;
                let rn_s = self.reg(rn, Some(pc))?;
                body.push(format!("Sm3dlAotSetSubtractFlags({farg}, {rn_s}, {operand}, {live});"));
            }
            0xB => {
                let operand = self.operand2(raw, pc)?;
                let rn_s = self.reg(rn, Some(pc))?;
                body.push(format!("Sm3dlAotSetAddFlags({farg}, {rn_s}, {operand}, {live});"));
            }
            _ => unreachable!(),
        }
        self.emit_cond(out, raw, &body);
        Ok(())
    }

    fn emit_saturating_arithmetic(&self, out: &mut String, item: IrInsn) -> Result<(), String> {
        let raw = item.raw;
        let pc = item.pc;
        let form = raw & 0x0FF0_00F0;
        let rn = (raw >> 16) & 0xF;
        let rd = (raw >> 12) & 0xF;
        let rm = raw & 0xF;
        if rn == 15 || rd == 15 || rm == 15 {
            return Err(format!("saturating arithmetic uses PC at 0x{pc:08X}"));
        }
        let double_right = matches!(form, 0x0140_0050 | 0x0160_0050);
        let subtract = matches!(form, 0x0120_0050 | 0x0160_0050);
        let mut body = vec![
            "bool saturated = false;".to_string(),
            format!("const int64_t left = static_cast<int32_t>({});", self.reg(rm, None)?),
            format!("int64_t right = static_cast<int32_t>({});", self.reg(rn, None)?),
        ];
        if double_right {
            body.push("right = static_cast<int32_t>(Sm3dlAotSaturateSigned32(right * 2, saturated));".to_string());
        }
        let op = if subtract { "-" } else { "+" };
        body.push(format!(
            "{} = Sm3dlAotSaturateSigned32(left {op} right, saturated);",
            self.reg(rd, None)?
        ));
        body.push("Sm3dlAotSetSaturationFlag(state, saturated);".to_string());
        self.emit_cond(out, raw, &body);
        Ok(())
    }

    fn emit_signed_half_multiply(&self, out: &mut String, item: IrInsn) -> Result<(), String> {
        let raw = item.raw;
        let pc = item.pc;
        let form = raw & 0x0FF0_0090;
        let dst_hi = (raw >> 16) & 0xF;
        let acc_lo = (raw >> 12) & 0xF;
        let rs = (raw >> 8) & 0xF;
        let rm = raw & 0xF;
        let is_smulw = form == 0x0120_0080 && (raw & (1 << 5)) != 0;
        if dst_hi == 15 || rs == 15 || rm == 15 || (form != 0x0160_0080 && !is_smulw && acc_lo == 15) {
            return Err(format!("signed half multiply uses PC at 0x{pc:08X}"));
        }
        let lsh = if (raw & (1 << 5)) != 0 { 16 } else { 0 };
        let rsh = if (raw & (1 << 6)) != 0 { 16 } else { 0 };
        if form == 0x0120_0080 {
            let mut body = vec![
                format!("const int64_t left = static_cast<int32_t>({});", self.reg(rm, Some(pc))?),
                format!("const int64_t right = static_cast<int16_t>({} >> {rsh}U);", self.reg(rs, Some(pc))?),
                "const int64_t product = (left * right) >> 16;".to_string(),
            ];
            if is_smulw {
                body.push(format!("{} = static_cast<uint32_t>(product);", self.reg(dst_hi, None)?));
            } else {
                body.push(format!(
                    "const int64_t value = product + static_cast<int32_t>({});",
                    self.reg(acc_lo, None)?
                ));
                body.push("const bool saturated = value < -INT64_C(2147483648) || value > INT64_C(2147483647);".to_string());
                body.push(format!("{} = static_cast<uint32_t>(value);", self.reg(dst_hi, None)?));
                body.push("Sm3dlAotSetSaturationFlag(state, saturated);".to_string());
            }
            self.emit_cond(out, raw, &body);
            return Ok(());
        }
        let mut body = vec![
            format!("const int32_t left = static_cast<int16_t>({} >> {lsh}U);", self.reg(rm, Some(pc))?),
            format!("const int32_t right = static_cast<int16_t>({} >> {rsh}U);", self.reg(rs, Some(pc))?),
        ];
        if form == 0x0160_0080 {
            body.push(format!("{} = static_cast<uint32_t>(left * right);", self.reg(dst_hi, None)?));
        } else if form == 0x0100_0080 {
            body.push(format!(
                "const int64_t value = static_cast<int64_t>(left) * right + static_cast<int32_t>({});",
                self.reg(acc_lo, None)?
            ));
            body.push("const bool saturated = value < -INT64_C(2147483648) || value > INT64_C(2147483647);".to_string());
            body.push(format!("{} = static_cast<uint32_t>(value);", self.reg(dst_hi, None)?));
            body.push("Sm3dlAotSetSaturationFlag(state, saturated);".to_string());
        } else {
            body.push("const int64_t product = static_cast<int64_t>(left) * right;".to_string());
            body.push(format!(
                "uint64_t value = (static_cast<uint64_t>({}) << 32U) | {};",
                self.reg(dst_hi, None)?,
                self.reg(acc_lo, None)?
            ));
            body.push("value += static_cast<uint64_t>(product);".to_string());
            body.push(format!("{} = static_cast<uint32_t>(value);", self.reg(acc_lo, None)?));
            body.push(format!("{} = static_cast<uint32_t>(value >> 32U);", self.reg(dst_hi, None)?));
        }
        self.emit_cond(out, raw, &body);
        Ok(())
    }

    fn emit_special_multiply(&self, out: &mut String, item: IrInsn) -> Result<(), String> {
        let raw = item.raw;
        let pc = item.pc;
        let form = raw & 0x0FF0_00F0;
        let rd_hi = (raw >> 16) & 0xF;
        let rd_lo = (raw >> 12) & 0xF;
        let rs = (raw >> 8) & 0xF;
        let rm = raw & 0xF;
        if rd_hi == 15 || rd_lo == 15 || rs == 15 || rm == 15 {
            return Err(format!("special multiply uses PC at 0x{pc:08X}"));
        }
        if form == 0x0060_0090 {
            let body = vec![
                format!(
                    "const uint32_t product = static_cast<uint32_t>(static_cast<uint64_t>({}) * {});",
                    self.reg(rm, None)?,
                    self.reg(rs, None)?
                ),
                format!("{} = {} - product;", self.reg(rd_hi, None)?, self.reg(rd_lo, None)?),
            ];
            self.emit_cond(out, raw, &body);
            Ok(())
        } else if form == 0x0040_0090 {
            let body = vec![
                format!(
                    "uint64_t value = static_cast<uint64_t>({}) * {} + {} + {};",
                    self.reg(rm, None)?,
                    self.reg(rs, None)?,
                    self.reg(rd_lo, None)?,
                    self.reg(rd_hi, None)?
                ),
                format!("{} = static_cast<uint32_t>(value);", self.reg(rd_lo, None)?),
                format!("{} = static_cast<uint32_t>(value >> 32U);", self.reg(rd_hi, None)?),
            ];
            self.emit_cond(out, raw, &body);
            Ok(())
        } else {
            Err(format!("special multiply 0x{raw:08X} at 0x{pc:08X} unsupported"))
        }
    }

    fn emit_multiply(&self, out: &mut String, item: IrInsn, live_flags: u8) -> Result<(), String> {
        let raw = item.raw;
        let pc = item.pc;
        let acc = (raw & (1 << 21)) != 0;
        let sf = (raw & (1 << 20)) != 0;
        let dst = (raw >> 16) & 0xF;
        let ra = (raw >> 12) & 0xF;
        let rs = (raw >> 8) & 0xF;
        let rm = raw & 0xF;
        if dst == 15 || rs == 15 || rm == 15 || (acc && ra == 15) {
            return Err(format!("multiply uses PC at 0x{pc:08X}"));
        }
        let mut expr = format!(
            "static_cast<uint64_t>({}) * {}",
            self.reg(rm, None)?,
            self.reg(rs, None)?
        );
        if acc {
            let _ = write!(expr, " + {}", self.reg(ra, None)?);
        }
        let dst_s = self.reg(dst, None)?;
        let mut body = vec![format!("{dst_s} = static_cast<uint32_t>({expr});")];
        if sf {
            body.push(format!(
                "Sm3dlAotSetNz({}, {dst_s}, static_cast<Sm3dlAotFlagMask>(0x{:X}U));",
                self.flag_arg(),
                cpp_flag_mask(live_flags)
            ));
        }
        self.emit_cond(out, raw, &body);
        Ok(())
    }

    fn emit_long_multiply(&self, out: &mut String, item: IrInsn, live_flags: u8) -> Result<(), String> {
        let raw = item.raw;
        let pc = item.pc;
        let rd_hi = (raw >> 16) & 0xF;
        let rd_lo = (raw >> 12) & 0xF;
        let rs = (raw >> 8) & 0xF;
        let rm = raw & 0xF;
        if rd_hi == 15 || rd_lo == 15 || rs == 15 || rm == 15 {
            return Err(format!("long multiply uses PC at 0x{pc:08X}"));
        }
        let signed = (raw & (1 << 22)) != 0;
        let acc = (raw & (1 << 21)) != 0;
        let sf = (raw & (1 << 20)) != 0;
        let mut body = vec![
            format!("const uint32_t leftValue = {};", self.reg(rm, Some(pc))?),
            format!("const uint32_t rightValue = {};", self.reg(rs, Some(pc))?),
        ];
        if signed {
            body.push(
                "const int64_t product = static_cast<int64_t>(static_cast<int32_t>(leftValue)) * static_cast<int64_t>(static_cast<int32_t>(rightValue));".to_string(),
            );
            body.push("uint64_t value = static_cast<uint64_t>(product);".to_string());
        } else {
            body.push("uint64_t value = static_cast<uint64_t>(leftValue) * rightValue;".to_string());
        }
        if acc {
            body.push(format!(
                "value += (static_cast<uint64_t>({}) << 32U) | {};",
                self.reg(rd_hi, Some(pc))?,
                self.reg(rd_lo, Some(pc))?
            ));
        }
        body.push(format!("{} = static_cast<uint32_t>(value);", self.reg(rd_lo, None)?));
        body.push(format!("{} = static_cast<uint32_t>(value >> 32U);", self.reg(rd_hi, None)?));
        if sf {
            body.push(format!(
                "Sm3dlAotSetNz64({}, value, static_cast<Sm3dlAotFlagMask>(0x{:X}U));",
                self.flag_arg(),
                cpp_flag_mask(live_flags)
            ));
        }
        self.emit_cond(out, raw, &body);
        Ok(())
    }

    fn emit_dual_signed_long_multiply(&self, out: &mut String, item: IrInsn) -> Result<(), String> {
        let raw = item.raw;
        let pc = item.pc;
        let rd_hi = (raw >> 16) & 0xF;
        let rd_lo = (raw >> 12) & 0xF;
        let rs = (raw >> 8) & 0xF;
        let rm = raw & 0xF;
        if rd_hi == 15 || rd_lo == 15 || rs == 15 || rm == 15 {
            return Err(format!("dual signed long multiply uses PC at 0x{pc:08X}"));
        }
        let exch = (raw & (1 << 5)) != 0;
        let lo_sh = if exch { 16 } else { 0 };
        let hi_sh = if exch { 0 } else { 16 };
        let op = if (raw & 0x0FF0_00D0) == 0x0740_0050 { "-" } else { "+" };
        let body = vec![
            format!("const uint32_t left = {};", self.reg(rm, None)?),
            format!("const uint32_t right = {};", self.reg(rs, None)?),
            format!("const int64_t lowProduct = static_cast<int16_t>(left) * static_cast<int16_t>(right >> {lo_sh}U);"),
            format!("const int64_t highProduct = static_cast<int16_t>(left >> 16U) * static_cast<int16_t>(right >> {hi_sh}U);"),
            format!(
                "uint64_t value = (static_cast<uint64_t>({}) << 32U) | {};",
                self.reg(rd_hi, None)?,
                self.reg(rd_lo, None)?
            ),
            format!("value += static_cast<uint64_t>(lowProduct {op} highProduct);"),
            format!("{} = static_cast<uint32_t>(value);", self.reg(rd_lo, None)?),
            format!("{} = static_cast<uint32_t>(value >> 32U);", self.reg(rd_hi, None)?),
        ];
        self.emit_cond(out, raw, &body);
        Ok(())
    }

    fn emit_dual_signed_multiply(&self, out: &mut String, item: IrInsn) -> Result<(), String> {
        let raw = item.raw;
        let pc = item.pc;
        let rd = (raw >> 16) & 0xF;
        let ra = (raw >> 12) & 0xF;
        let rm = (raw >> 8) & 0xF;
        let rn = raw & 0xF;
        if rd == 15 || rm == 15 || rn == 15 {
            return Err(format!("dual signed multiply uses PC at 0x{pc:08X}"));
        }
        let exch = (raw & (1 << 5)) != 0;
        let op = if (raw & (1 << 6)) != 0 { "-" } else { "+" };
        let mut body = vec![
            format!("const uint32_t left = {};", self.reg(rn, None)?),
            format!("const uint32_t right = {};", self.reg(rm, None)?),
            format!(
                "const int64_t lowProduct = static_cast<int64_t>(static_cast<int16_t>(left)) * static_cast<int16_t>(right >> {}U);",
                if exch { 16 } else { 0 }
            ),
            format!(
                "const int64_t highProduct = static_cast<int64_t>(static_cast<int16_t>(left >> 16U)) * static_cast<int16_t>(right >> {}U);",
                if exch { 0 } else { 16 }
            ),
            format!("int64_t result = lowProduct {op} highProduct;"),
        ];
        if ra != 15 {
            body.push(format!("result += static_cast<int32_t>({});", self.reg(ra, None)?));
        }
        body.push(format!("{} = static_cast<uint32_t>(result);", self.reg(rd, None)?));
        body.push("Sm3dlAotSetSaturationFlag(state, result != static_cast<int32_t>(static_cast<uint32_t>(result)));".to_string());
        self.emit_cond(out, raw, &body);
        Ok(())
    }

    /// SMMUL / SMMLA / SMMLS (bit 5 rounds): the top word of (ra << 32) +/- rn * rm.
    fn emit_most_significant_multiply(&self, out: &mut String, item: IrInsn) -> Result<(), String> {
        let raw = item.raw;
        let pc = item.pc;
        let rd = (raw >> 16) & 0xF;
        let ra = (raw >> 12) & 0xF;
        let rm = (raw >> 8) & 0xF;
        let rn = raw & 0xF;
        let sub = (raw & 0xC0) == 0xC0;
        if rd == 15 || rm == 15 || rn == 15 || (sub && ra == 15) {
            return Err(format!("most significant word multiply uses PC at 0x{pc:08X}"));
        }
        let mut body = vec![format!(
            "const int64_t product = static_cast<int64_t>(static_cast<int32_t>({})) * static_cast<int32_t>({});",
            self.reg(rn, None)?,
            self.reg(rm, None)?
        )];
        if ra == 15 {
            body.push("uint64_t result = static_cast<uint64_t>(product);".to_string());
        } else {
            body.push(format!(
                "uint64_t result = (static_cast<uint64_t>({}) << 32) {} static_cast<uint64_t>(product);",
                self.reg(ra, None)?,
                if sub { "-" } else { "+" }
            ));
        }
        if (raw & (1 << 5)) != 0 {
            body.push("result += 0x80000000ULL;".to_string());
        }
        body.push(format!("{} = static_cast<uint32_t>(result >> 32);", self.reg(rd, None)?));
        self.emit_cond(out, raw, &body);
        Ok(())
    }

    /// UBFX / SBFX / BFI / BFC (ARMv6T2: not on the 3DS's ARM11, but the decoder knows them).
    fn emit_bitfield(&self, out: &mut String, item: IrInsn) -> Result<(), String> {
        let raw = item.raw;
        let pc = item.pc;
        let rd = (raw >> 12) & 0xF;
        let rn = raw & 0xF;
        let lsb = (raw >> 7) & 31;
        let high = (raw >> 16) & 31; // widthminus1 for UBFX / SBFX, msb for BFI / BFC
        if rd == 15 {
            return Err(format!("bitfield instruction writes PC at 0x{pc:08X}"));
        }
        let body = if (raw & 0x0FA0_0070) == 0x07A0_0050 {
            let width = high + 1;
            if lsb + width > 32 || rn == 15 {
                return Err(format!("bitfield extract 0x{raw:08X} at 0x{pc:08X} unsupported"));
            }
            let value = self.reg(rn, None)?;
            if (raw & (1 << 22)) != 0 {
                vec![format!(
                    "{} = static_cast<uint32_t>(({value} >> {lsb}U) & {:#X}U);",
                    self.reg(rd, None)?,
                    if width == 32 { u32::MAX } else { (1u32 << width) - 1 }
                )]
            } else {
                vec![format!(
                    "{} = static_cast<uint32_t>(static_cast<int32_t>({value} << {}U) >> {}U);",
                    self.reg(rd, None)?,
                    32 - lsb - width,
                    32 - width
                )]
            }
        } else {
            if high < lsb {
                return Err(format!("bitfield insert 0x{raw:08X} at 0x{pc:08X} unsupported"));
            }
            let width = high - lsb + 1;
            let mask = (if width == 32 { u32::MAX } else { (1u32 << width) - 1 }) << lsb;
            let insert = if rn == 15 {
                "0U".to_string() // BFC
            } else {
                format!("(({} << {lsb}U) & {mask:#X}U)", self.reg(rn, None)?)
            };
            let dst = self.reg(rd, None)?;
            vec![format!("{dst} = ({dst} & {:#X}U) | {insert};", !mask)]
        };
        self.emit_cond(out, raw, &body);
        Ok(())
    }

    /// USAD8 / USADA8: the sum of the four absolute byte differences (+ ra).
    fn emit_sum_absolute_differences(&self, out: &mut String, item: IrInsn) -> Result<(), String> {
        let raw = item.raw;
        let pc = item.pc;
        let rd = (raw >> 16) & 0xF;
        let ra = (raw >> 12) & 0xF;
        let rm = (raw >> 8) & 0xF;
        let rn = raw & 0xF;
        if rd == 15 || rm == 15 || rn == 15 {
            return Err(format!("USAD8 uses PC at 0x{pc:08X}"));
        }
        let mut body = vec![
            format!("const uint32_t left = {};", self.reg(rn, None)?),
            format!("const uint32_t right = {};", self.reg(rm, None)?),
            "uint32_t sum = 0U;".to_string(),
            "for (uint32_t shift = 0U; shift < 32U; shift += 8U) { const int32_t a = static_cast<int32_t>((left >> shift) & 0xFFU), b = static_cast<int32_t>((right >> shift) & 0xFFU); sum += static_cast<uint32_t>(a > b ? a - b : b - a); }".to_string(),
        ];
        if ra != 15 {
            body.push(format!("sum += {};", self.reg(ra, None)?));
        }
        body.push(format!("{} = sum;", self.reg(rd, None)?));
        self.emit_cond(out, raw, &body);
        Ok(())
    }

    fn emit_exclusive(&self, out: &mut String, item: IrInsn) -> Result<(), String> {
        let raw = item.raw;
        let pc = item.pc;
        let opcode = (raw >> 20) & 0xFF;
        let load = (opcode & 1) != 0;
        let valid = if load {
            (raw & 0x0FF0_0FFF) == ((opcode << 20) | 0xF9F)
        } else {
            (raw & 0x0FF0_0FF0) == ((opcode << 20) | 0xF90)
        };
        if !valid {
            return Err(format!("malformed exclusive transfer 0x{raw:08X} at 0x{pc:08X}"));
        }
        let size: u32 = match opcode {
            0x18 | 0x19 => 4,
            0x1A | 0x1B => 8,
            0x1C | 0x1D => 1,
            0x1E | 0x1F => 2,
            _ => return Err(format!("unsupported exclusive opcode 0x{opcode:02X} at 0x{pc:08X}")),
        };
        let rn = (raw >> 16) & 0xF;
        let rd = (raw >> 12) & 0xF;
        let mut rt = if load { rd } else { raw & 0xF };
        if size == 8 {
            rt &= 0xE;
        }
        if rn == 15 || rd == 15 || rt == 15 || (size == 8 && rt >= 14) {
            return Err(format!("exclusive transfer uses PC at 0x{pc:08X}"));
        }
        let mut body = vec![format!("const uint32_t address = {};", self.reg(rn, Some(pc))?)];
        if load {
            body.push("uint64_t value = 0U;".to_string());
            body.push("uint64_t token = 0U;".to_string());
            body.push("uint32_t faultAddress = address;".to_string());
            body.push(format!(
                "if (!context.Memory.LoadExclusive(address, {size}U, &value, &token, &faultAddress)) {{"
            ));
            body.push(format!("    return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, faultAddress);"));
            body.push("}".to_string());
            body.push(format!("{} = static_cast<uint32_t>(value);", self.reg(rt, None)?));
            if size == 8 {
                body.push(format!("{} = static_cast<uint32_t>(value >> 32U);", self.reg(rt + 1, None)?));
            }
            body.push("frame.Guest.exclusive_address = address;".to_string());
            body.push("frame.Guest.exclusive_token = token;".to_string());
            body.push(format!("frame.Guest.exclusive_size = {size}U;"));
            body.push("frame.Guest.exclusive_valid = true;".to_string());
        } else {
            body.push("a32::ExclusiveStoreResult storeResult = a32::ExclusiveStoreResult::ReservationLost;".to_string());
            body.push(format!(
                "if (frame.Guest.exclusive_valid && frame.Guest.exclusive_address == address && frame.Guest.exclusive_size == {size}U) {{"
            ));
            body.push(format!("    uint64_t value = {};", self.reg(rt, Some(pc))?));
            if size == 8 {
                body.push(format!(
                    "    value |= static_cast<uint64_t>({}) << 32U;",
                    self.reg(rt + 1, Some(pc))?
                ));
            }
            body.push("    uint32_t faultAddress = address;".to_string());
            body.push(format!(
                "    storeResult = context.Memory.StoreExclusive(address, {size}U, value, frame.Guest.exclusive_token, &faultAddress);"
            ));
            body.push("    if (storeResult == a32::ExclusiveStoreResult::MemoryFault) {".to_string());
            body.push(format!("        return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, faultAddress);"));
            body.push("    }".to_string());
            body.push("}".to_string());
            body.push("const bool success = storeResult == a32::ExclusiveStoreResult::Success;".to_string());
            body.push(format!("{} = success ? 0U : 1U;", self.reg(rd, None)?));
            body.push("frame.Guest.exclusive_address = 0U;".to_string());
            body.push("frame.Guest.exclusive_token = 0U;".to_string());
            body.push("frame.Guest.exclusive_size = 0U;".to_string());
            body.push("frame.Guest.exclusive_valid = false;".to_string());
        }
        self.emit_cond(out, raw, &body);
        Ok(())
    }

    fn emit_extension(&self, out: &mut String, item: IrInsn) -> Result<(), String> {
        let raw = item.raw;
        let pc = item.pc;
        let rd = (raw >> 12) & 0xF;
        let rm = raw & 0xF;

        let rev = raw & 0x0FFF_0FF0;
        if matches!(rev, 0x06BF_0F30 | 0x06BF_0FB0 | 0x06FF_0FB0) {
            if rd == 15 || rm == 15 {
                return Err(format!("byte reversal uses PC at 0x{pc:08X}"));
            }
            let helper = match rev {
                0x06BF_0F30 => "Sm3dlAotRev32",
                0x06BF_0FB0 => "Sm3dlAotRev16",
                _ => "Sm3dlAotRevSh",
            };
            self.emit_cond(
                out,
                raw,
                &[format!("{} = {helper}({});", self.reg(rd, None)?, self.reg(rm, None)?)],
            );
            return Ok(());
        }

        let pack = raw & 0x0FF0_0070;
        if matches!(pack, 0x0680_0010 | 0x0680_0050) {
            let rn = (raw >> 16) & 0xF;
            if rn == 15 || rd == 15 || rm == 15 {
                return Err(format!("PKH uses PC at 0x{pc:08X}"));
            }
            let amount = (raw >> 7) & 0x1F;
            let shift_type = if pack == 0x0680_0010 { 0 } else { 2 };
            let (lo_m, hi_m) = if shift_type == 0 {
                ("0x0000FFFFU", "0xFFFF0000U")
            } else {
                ("0xFFFF0000U", "0x0000FFFFU")
            };
            let body = vec![
                format!(
                    "const auto shifted = Sm3dlAotShiftImmediate({}, {shift_type}U, {amount}U, {});",
                    self.reg(rm, None)?,
                    self.flags_c()
                ),
                format!(
                    "{} = ({} & {lo_m}) | (shifted.Value & {hi_m});",
                    self.reg(rd, None)?,
                    self.reg(rn, None)?
                ),
            ];
            self.emit_cond(out, raw, &body);
            return Ok(());
        }

        let sat = raw & 0x0FE0_0030;
        if matches!(sat, 0x06A0_0010 | 0x06E0_0010) {
            let signed = sat == 0x06A0_0010;
            if rd == 15 || rm == 15 {
                return Err(format!("SSAT/USAT uses PC at 0x{pc:08X}"));
            }
            let shift_type = if (raw & (1 << 6)) != 0 { 2 } else { 0 };
            let amount = (raw >> 7) & 0x1F;
            let bits = ((raw >> 16) & 0x1F) + u32::from(signed);
            let (low, high) = if signed {
                if bits == 32 {
                    ("-INT64_C(2147483648)".to_string(), "INT64_C(2147483647)".to_string())
                } else {
                    (
                        format!("-(INT64_C(1) << {}U)", bits - 1),
                        format!("(INT64_C(1) << {}U) - 1", bits - 1),
                    )
                }
            } else if bits == 0 {
                ("INT64_C(0)".to_string(), "INT64_C(0)".to_string())
            } else {
                ("INT64_C(0)".to_string(), format!("(INT64_C(1) << {bits}U) - 1"))
            };
            let body = vec![
                format!(
                    "const auto shifted = Sm3dlAotShiftImmediate({}, {shift_type}U, {amount}U, {});",
                    self.reg(rm, None)?,
                    self.flags_c()
                ),
                "const int64_t source = static_cast<int32_t>(shifted.Value);".to_string(),
                format!("constexpr int64_t low = {low};"),
                format!("constexpr int64_t high = {high};"),
                "const int64_t clamped = source < low ? low : source > high ? high : source;".to_string(),
                format!("{} = static_cast<uint32_t>(clamped);", self.reg(rd, None)?),
                "Sm3dlAotSetSaturationFlag(state, clamped != source);".to_string(),
            ];
            self.emit_cond(out, raw, &body);
            return Ok(());
        }

        if (raw & 0x0FF0_00F0) == 0x0660_00F0 {
            let rn = (raw >> 16) & 0xF;
            if rn == 15 || rd == 15 || rm == 15 {
                return Err(format!("UQSUB8 uses PC at 0x{pc:08X}"));
            }
            let body = vec![
                format!("const uint32_t left = {};", self.reg(rn, Some(pc))?),
                format!("const uint32_t right = {};", self.reg(rm, Some(pc))?),
                "uint32_t value = 0U;".to_string(),
                "for (unsigned lane = 0U; lane < 4U; ++lane) {".to_string(),
                "    const unsigned shift = lane * 8U;".to_string(),
                "    const unsigned a = (left >> shift) & 0xFFU;".to_string(),
                "    const unsigned b = (right >> shift) & 0xFFU;".to_string(),
                "    value |= (a > b ? a - b : 0U) << shift;".to_string(),
                "}".to_string(),
                format!("{} = value;", self.reg(rd, None)?),
            ];
            self.emit_cond(out, raw, &body);
            return Ok(());
        }

        if matches!(raw & 0x0FF0_0FF0, 0x06A0_0F30 | 0x06E0_0F30) {
            if rd == 15 || rm == 15 {
                return Err(format!("SSAT16/USAT16 uses PC at 0x{pc:08X}"));
            }
            let signed = (raw & 0x0FF0_0000) == 0x06A0_0000;
            let bits = ((raw >> 16) & 0xF) + u32::from(signed);
            let (low, high): (i32, i32) = if signed {
                (-(1i32 << (bits - 1)), (1i32 << (bits - 1)) - 1)
            } else {
                (0, (1i32 << bits) - 1)
            };
            let body = vec![
                format!("const uint32_t source = {};", self.reg(rm, None)?),
                format!("constexpr int32_t low = {low};"),
                format!("constexpr int32_t high = {high};"),
                "const int32_t lane0 = static_cast<int16_t>(source);".to_string(),
                "const int32_t lane1 = static_cast<int16_t>(source >> 16U);".to_string(),
                "const int32_t clamped0 = lane0 < low ? low : lane0 > high ? high : lane0;".to_string(),
                "const int32_t clamped1 = lane1 < low ? low : lane1 > high ? high : lane1;".to_string(),
                format!(
                    "{} = (static_cast<uint32_t>(clamped0) & 0xFFFFU) | (static_cast<uint32_t>(clamped1) << 16U);",
                    self.reg(rd, None)?
                ),
                "Sm3dlAotSetSaturationFlag(state, clamped0 != lane0 || clamped1 != lane1);".to_string(),
            ];
            self.emit_cond(out, raw, &body);
            return Ok(());
        }

        if (raw & 0x0F80_0010) == 0x0600_0010 {
            return self.emit_parallel_add_sub(out, item);
        }

        let ext = raw & 0x0FF0_00F0;
        let signed = matches!(ext, 0x0680_0070 | 0x06A0_0070 | 0x06B0_0070);
        let unsigned = matches!(ext, 0x06C0_0070 | 0x06E0_0070 | 0x06F0_0070);
        if !(signed || unsigned) {
            return Err(format!("media extension 0x{raw:08X} at 0x{pc:08X} unsupported"));
        }
        let rn = (raw >> 16) & 0xF;
        if rd == 15 {
            return Err(format!("extension writes PC at 0x{pc:08X}"));
        }
        let rot = ((raw >> 10) & 0x3) * 8;
        let byte16 = matches!(ext, 0x0680_0070 | 0x06C0_0070);
        if byte16 && rn != 15 {
            if rm == 15 {
                return Err(format!("SXTAB16/UXTAB16 uses PC at 0x{pc:08X}"));
            }
            let vt = if signed { "int8_t" } else { "uint8_t" };
            let body = vec![
                format!("const uint32_t source = Sm3dlAotRor({}, {rot}U);", self.reg(rm, None)?),
                format!("const uint32_t base = {};", self.reg(rn, None)?),
                format!("const uint32_t low = (base + static_cast<uint32_t>(static_cast<{vt}>(source))) & 0xFFFFU;"),
                format!("const uint32_t high = ((base >> 16U) + static_cast<uint32_t>(static_cast<{vt}>(source >> 16U))) & 0xFFFFU;"),
                format!("{} = low | (high << 16U);", self.reg(rd, None)?),
            ];
            self.emit_cond(out, raw, &body);
            return Ok(());
        }
        let is_byte = byte16 || matches!(ext, 0x06A0_0070 | 0x06E0_0070);
        let vt = match (unsigned, is_byte) {
            (false, true) => "int8_t",
            (false, false) => "int16_t",
            (true, true) => "uint8_t",
            (true, false) => "uint16_t",
        };
        let mut body = vec![format!(
            "const uint32_t source = Sm3dlAotRor({}, {rot}U);",
            self.reg(rm, Some(pc))?
        )];
        if byte16 {
            body.push(format!("const uint32_t low = static_cast<uint16_t>(static_cast<{vt}>(source));"));
            body.push(format!("const uint32_t high = static_cast<uint16_t>(static_cast<{vt}>(source >> 16U));"));
            body.push("uint32_t value = low | (high << 16U);".to_string());
        } else {
            body.push(format!("uint32_t value = static_cast<uint32_t>(static_cast<{vt}>(source));"));
        }
        if rn != 15 {
            body.push(format!("value += {};", self.reg(rn, Some(pc))?));
        }
        body.push(format!("{} = value;", self.reg(rd, None)?));
        self.emit_cond(out, raw, &body);
        Ok(())
    }

    fn emit_parallel_add_sub(&self, out: &mut String, item: IrInsn) -> Result<(), String> {
        let raw = item.raw;
        let pc = item.pc;
        let op1 = (raw >> 20) & 0x7;
        let op2 = (raw >> 5) & 0x7;
        let prefix = match op1 {
            1 => "S",
            2 => "Q",
            3 => "SH",
            5 => "U",
            6 => "UQ",
            7 => "UH",
            _ => return Err(format!("parallel op1={op1} at 0x{pc:08X} unsupported")),
        };
        let (width, lanes): (u32, &[(u32, u32, &str)]) = match op2 {
            0 => (16, &[(0, 0, "+"), (1, 1, "+")]),
            1 => (16, &[(0, 1, "-"), (1, 0, "+")]),
            2 => (16, &[(0, 1, "+"), (1, 0, "-")]),
            3 => (16, &[(0, 0, "-"), (1, 1, "-")]),
            4 => (8, &[(0, 0, "+"), (1, 1, "+"), (2, 2, "+"), (3, 3, "+")]),
            7 => (8, &[(0, 0, "-"), (1, 1, "-"), (2, 2, "-"), (3, 3, "-")]),
            _ => return Err(format!("parallel op2={op2} at 0x{pc:08X} unsupported")),
        };
        let rn = (raw >> 16) & 0xF;
        let rd = (raw >> 12) & 0xF;
        let rm = raw & 0xF;
        if rn == 15 || rd == 15 || rm == 15 {
            return Err(format!("parallel add/sub uses PC at 0x{pc:08X}"));
        }
        let signed = matches!(prefix, "S" | "Q" | "SH");
        let mask: u32 = (1u32 << width) - 1;
        let lane_ty = match (signed, width) {
            (true, 8) => "int8_t",
            (true, 16) => "int16_t",
            (false, 8) => "uint8_t",
            _ => "uint16_t",
        };
        let sets_ge = matches!(prefix, "S" | "U");
        let mut body = vec![
            format!("const uint32_t left = {};", self.reg(rn, None)?),
            format!("const uint32_t right = {};", self.reg(rm, None)?),
            "uint32_t value = 0U;".to_string(),
        ];
        if sets_ge {
            body.push("uint32_t ge = 0U;".to_string());
        }
        for (idx, &(ll, rl, op)) in lanes.iter().enumerate() {
            body.push(format!(
                "const int32_t lane{idx} = static_cast<int32_t>(static_cast<{lane_ty}>(left >> {}U)) {op} static_cast<int32_t>(static_cast<{lane_ty}>(right >> {}U));",
                ll * width,
                rl * width
            ));
            let res = match prefix {
                "Q" | "UQ" => {
                    let (lo, hi): (i32, i32) = if signed {
                        (-(1i32 << (width - 1)), (1i32 << (width - 1)) - 1)
                    } else {
                        (0, mask as i32)
                    };
                    format!("(lane{idx} < {lo} ? {lo} : lane{idx} > {hi} ? {hi} : lane{idx})")
                }
                "SH" | "UH" => format!("(lane{idx} >> 1)"),
                _ => format!("lane{idx}"),
            };
            body.push(format!(
                "value |= (static_cast<uint32_t>({res}) & 0x{mask:X}U) << {}U;",
                (idx as u32) * width
            ));
            if sets_ge {
                let threshold = if prefix == "U" && op == "+" { mask + 1 } else { 0 };
                let ge_bits = if width == 16 { 0x3u32 << (idx * 2) } else { 1u32 << idx };
                body.push(format!("ge |= lane{idx} >= {threshold} ? 0x{ge_bits:X}U : 0U;"));
            }
        }
        body.push(format!("{} = value;", self.reg(rd, None)?));
        if sets_ge {
            body.push("state.SetPreservedCpsrBits(0x000F0000U, ge << 16U);".to_string());
        }
        self.emit_cond(out, raw, &body);
        Ok(())
    }

    fn emit_extra_memory(&self, out: &mut String, item: IrInsn) -> Result<(), String> {
        let raw = item.raw;
        let pc = item.pc;
        let op = (raw >> 5) & 0x3;
        let encoded_load = (raw & (1 << 20)) != 0;
        if !matches!(op, 1 | 2 | 3) {
            return Err(format!("miscellaneous transfer 0x{raw:08X} at 0x{pc:08X} unsupported"));
        }
        let imm = (raw & (1 << 22)) != 0;
        let pre = (raw & (1 << 24)) != 0;
        let add = (raw & (1 << 23)) != 0;
        let wb = (raw & (1 << 21)) != 0 || !pre;
        let rn = (raw >> 16) & 0xF;
        let rd = (raw >> 12) & 0xF;
        let dbl = matches!(op, 2 | 3) && !encoded_load;
        let load = encoded_load || (op == 2 && dbl);
        if rd == 15 || (dbl && rd >= 14) {
            return Err(format!("extra memory uses PC at 0x{pc:08X}"));
        }
        if dbl && !pre && (raw & (1 << 21)) != 0 {
            return Err(format!("invalid doubleword T transfer at 0x{pc:08X}"));
        }
        let offset = if imm {
            format!("0x{:X}U", ((raw >> 4) & 0xF0) | (raw & 0xF))
        } else {
            self.reg(raw & 0xF, Some(pc))?
        };
        let base = self.reg(rn, Some(pc))?;
        let arith = if add { "+" } else { "-" };
        let mut body = vec![
            format!("const uint32_t updatedAddress = {base} {arith} {offset};"),
            format!("const uint32_t address = {};", if pre { "updatedAddress" } else { base.as_str() }),
        ];
        if dbl && load {
            body.push("uint64_t value = 0;".to_string());
            body.push("uint32_t faultAddress = address;".to_string());
            body.push("if (!context.Memory.ReadFast<uint64_t>(address, &value, &faultAddress)) {".to_string());
            body.push(format!("    return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, faultAddress);"));
            body.push("}".to_string());
            body.push(format!("{} = static_cast<uint32_t>(value);", self.reg(rd, None)?));
            body.push(format!("{} = static_cast<uint32_t>(value >> 32U);", self.reg(rd + 1, None)?));
        } else if dbl {
            body.push(format!(
                "const uint64_t value = (static_cast<uint64_t>({}) << 32U) | {};",
                self.reg(rd + 1, Some(pc))?,
                self.reg(rd, Some(pc))?
            ));
            body.push("uint32_t faultAddress = address;".to_string());
            body.push("if (!context.Memory.WriteFast<uint64_t>(address, value, &faultAddress)) {".to_string());
            body.push(format!("    return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, faultAddress);"));
            body.push("}".to_string());
        } else if load {
            let vty = if op == 2 { "uint8_t" } else { "uint16_t" };
            body.push(format!("{vty} value = 0;"));
            body.push(format!("if (!context.Memory.ReadFast<{vty}>(address, &value)) {{"));
            body.push(format!("    return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, address);"));
            body.push("}".to_string());
            if op == 1 {
                body.push(format!("{} = value;", self.reg(rd, None)?));
            } else {
                let sty = if op == 2 { "int8_t" } else { "int16_t" };
                body.push(format!(
                    "{} = static_cast<uint32_t>(static_cast<int32_t>(static_cast<{sty}>(value)));",
                    self.reg(rd, None)?
                ));
            }
        } else {
            body.push(format!(
                "if (!context.Memory.WriteFast<uint16_t>(address, static_cast<uint16_t>({}))) {{",
                self.reg(rd, Some(pc))?
            ));
            body.push(format!("    return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, address);"));
            body.push("}".to_string());
        }
        if wb {
            if rn == 15 {
                return Err(format!("extra memory writes PC base at 0x{pc:08X}"));
            }
            body.push(format!("{} = updatedAddress;", self.reg(rn, None)?));
        }
        self.emit_cond(out, raw, &body);
        Ok(())
    }

    fn emit_single_memory(
        &mut self,
        out: &mut String,
        item: IrInsn,
        allow_pc_load: bool,
        internal_pc_targets: Option<&[u32]>,
    ) -> Result<(), String> {
        let raw = item.raw;
        let pc = item.pc;
        let reg_off = (raw & (1 << 25)) != 0;
        let pre = (raw & (1 << 24)) != 0;
        let add = (raw & (1 << 23)) != 0;
        let is_byte = (raw & (1 << 22)) != 0;
        let wb = (raw & (1 << 21)) != 0 || !pre;
        let load = (raw & (1 << 20)) != 0;
        let rn = (raw >> 16) & 0xF;
        let rd = (raw >> 12) & 0xF;

        if rd == 15 && (!allow_pc_load || !load || is_byte) {
            return Err(format!("single transfer uses PC destination at 0x{pc:08X}"));
        }

        if let Some(lit_img) = self.literal_image {
            if load && rn == 15 && !reg_off && pre && !wb {
                let imm12 = raw & 0xFFF;
                let addr = if add {
                    pc.wrapping_add(8).wrapping_add(imm12)
                } else {
                    pc.wrapping_add(8).wrapping_sub(imm12)
                };
                let size = if is_byte { 1 } else { 4 };
                if let Some(lit) = lit_img.word(addr, size) {
                    self.folded_literals.insert(addr);
                    let vty = if is_byte { "uint8_t" } else { "uint32_t" };
                    let mut body = vec![format!("const {vty} value = 0x{lit:08X}U; // literal 0x{addr:08X}")];
                    if rd != 15 {
                        body.push(format!("{} = value;", self.reg(rd, None)?));
                    } else if let Some(targets) = internal_pc_targets {
                        if !targets.is_empty() {
                            body.push("switch (value) {".to_string());
                            for &t in targets {
                                body.push(format!("case 0x{t:08X}U: goto block_{t:08X};"));
                            }
                            body.push("default: return Sm3dlAotBranch(value);".to_string());
                            body.push("}".to_string());
                        } else {
                            body.push("return Sm3dlAotBranch(value);".to_string());
                        }
                    } else {
                        body.push("return Sm3dlAotBranch(value);".to_string());
                    }
                    self.emit_cond(out, raw, &body);
                    return Ok(());
                }
            }
        }

        let offset = if reg_off {
            self.shifted_register(raw, pc)?
        } else {
            format!("0x{:X}U", raw & 0xFFF)
        };
        let base = self.reg(rn, Some(pc))?;
        let arith = if add { "+" } else { "-" };
        let vty = if is_byte { "uint8_t" } else { "uint32_t" };
        let mut body = vec![
            format!("const uint32_t updatedAddress = {base} {arith} {offset};"),
            format!("const uint32_t address = {};", if pre { "updatedAddress" } else { base.as_str() }),
        ];
        if load {
            body.push(format!("{vty} value = 0;"));
            body.push(format!("if (!context.Memory.ReadFast<{vty}>(address, &value)) {{"));
            body.push(format!("    return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, address);"));
            body.push("}".to_string());
            if rd != 15 {
                body.push(format!("{} = value;", self.reg(rd, None)?));
            }
        } else {
            body.push(format!(
                "if (!context.Memory.WriteFast<{vty}>(address, static_cast<{vty}>({}))) {{",
                self.reg(rd, Some(pc))?
            ));
            body.push(format!("    return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, address);"));
            body.push("}".to_string());
        }
        if wb {
            if rn == 15 {
                return Err(format!("single transfer writes PC base at 0x{pc:08X}"));
            }
            body.push(format!("{} = updatedAddress;", self.reg(rn, None)?));
        }
        if load && rd == 15 {
            if let Some(targets) = internal_pc_targets {
                if !targets.is_empty() {
                    body.push("switch (value) {".to_string());
                    for &t in targets {
                        body.push(format!("case 0x{t:08X}U: goto block_{t:08X};"));
                    }
                    body.push("default: return Sm3dlAotBranch(value);".to_string());
                    body.push("}".to_string());
                } else {
                    body.push("return Sm3dlAotBranch(value);".to_string());
                }
            } else {
                body.push("return Sm3dlAotBranch(value);".to_string());
            }
        }
        self.emit_cond(out, raw, &body);
        Ok(())
    }

    fn emit_block_transfer(&self, out: &mut String, item: IrInsn) -> Result<(), String> {
        let raw = item.raw;
        let pc = item.pc;
        let pre = (raw & (1 << 24)) != 0;
        let add = (raw & (1 << 23)) != 0;
        let user = (raw & (1 << 22)) != 0;
        let wb = (raw & (1 << 21)) != 0;
        let load = (raw & (1 << 20)) != 0;
        let rn = (raw >> 16) & 0xF;
        let mut regs: Vec<u32> = Vec::with_capacity(16);
        for i in 0..16u32 {
            if (raw & (1 << i)) != 0 {
                regs.push(i);
            }
        }
        if user || rn == 15 || regs.is_empty() {
            return Err(format!("unsupported block transfer 0x{raw:08X} at 0x{pc:08X}"));
        }
        let count = regs.len() as u32;
        let byte_count = count * 4;
        let rn_s = self.reg(rn, None)?;
        let (first, updated) = if add {
            (
                if pre { format!("{rn_s} + 4U") } else { rn_s.clone() },
                format!("{rn_s} + {byte_count}U"),
            )
        } else {
            let adj = if pre { byte_count } else { byte_count - 4 };
            (format!("{rn_s} - {adj}U"), format!("{rn_s} - {byte_count}U"))
        };
        let mut body = vec![format!("const uint32_t firstAddress = {first};")];
        if count >= 2 {
            if load {
                body.push(format!("uint32_t spanWords[{count}];"));
                body.push(format!("if (!context.Memory.ReadWordsFast(firstAddress, spanWords, {count}U)) {{"));
                for idx in 0..count {
                    body.push(format!("    if (!context.Memory.ReadFast<uint32_t>(firstAddress + {}U, &spanWords[{idx}])) {{", idx * 4));
                    body.push(format!("        return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, firstAddress + {}U);", idx * 4));
                    body.push("    }".to_string());
                }
                body.push("}".to_string());
                for (idx, &r) in regs.iter().enumerate() {
                    if r != 15 {
                        body.push(format!("{} = spanWords[{idx}];", self.reg(r, None)?));
                    }
                }
            } else {
                let mut srcs = Vec::with_capacity(regs.len());
                for &r in &regs {
                    srcs.push(self.reg(r, Some(pc))?);
                }
                body.push(format!("const uint32_t spanWords[{count}] = {{{}}};", srcs.join(", ")));
                body.push(format!("if (!context.Memory.WriteWordsFast(firstAddress, spanWords, {count}U)) {{"));
                for idx in 0..count {
                    body.push(format!("    if (!context.Memory.WriteFast<uint32_t>(firstAddress + {}U, spanWords[{idx}])) {{", idx * 4));
                    body.push(format!("        return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, firstAddress + {}U);", idx * 4));
                    body.push("    }".to_string());
                }
                body.push("}".to_string());
            }
            if wb {
                body.push(format!("{rn_s} = {updated};"));
            }
            if load {
                if let Some(pos) = regs.iter().position(|&r| r == 15) {
                    body.push(format!("return Sm3dlAotReturned(spanWords[{pos}]);"));
                }
            }
        } else {
            let r = regs[0];
            if load {
                body.push("uint32_t value0 = 0;".to_string());
                body.push("if (!context.Memory.ReadFast<uint32_t>(firstAddress, &value0)) {".to_string());
                body.push(format!("    return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, firstAddress);"));
                body.push("}".to_string());
                if r != 15 {
                    body.push(format!("{} = value0;", self.reg(r, None)?));
                }
            } else {
                body.push(format!("if (!context.Memory.WriteFast<uint32_t>(firstAddress, {})) {{", self.reg(r, Some(pc))?));
                body.push(format!("    return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, firstAddress);"));
                body.push("}".to_string());
            }
            if wb {
                body.push(format!("{rn_s} = {updated};"));
            }
            if load && r == 15 {
                body.push("return Sm3dlAotReturned(value0);".to_string());
            }
        }
        self.emit_cond(out, raw, &body);
        Ok(())
    }

    fn emit_vfp(&self, out: &mut String, item: IrInsn) -> Result<(), String> {
        let raw = item.raw;
        let pc = item.pc;

        // VPUSH / VPOP
        let push = (raw & 0x0FBF_0E00) == 0x0D2D_0A00;
        let pop = (raw & 0x0FBF_0E00) == 0x0CBD_0A00;
        if push || pop {
            let words = raw & 0xFF;
            let dbl = (raw & (1 << 8)) != 0;
            let hi = (raw & (1 << 22)) != 0;
            let mut first = ((raw >> 12) & 0xF) * 2;
            if !dbl && hi {
                first += 1;
            }
            if words == 0 || (dbl && (hi || (words & 1) != 0)) || first + words > 32 {
                return Err(format!("invalid VFP push/pop 0x{raw:08X} at 0x{pc:08X}"));
            }
            let bytes = words * 4;
            let sp = self.reg(13, None)?;
            let mut body = Vec::new();
            if push {
                body.push(format!("{sp} -= {bytes}U;"));
                body.push(format!("const uint32_t firstAddress = {sp};"));
                if words >= 2 {
                    body.push(format!("if (!context.Memory.WriteWordsFast(firstAddress, &frame.Guest.vfp[{first}], {words}U)) {{"));
                    for i in 0..words {
                        body.push(format!("    if (!context.Memory.WriteFast<uint32_t>(firstAddress + {}U, frame.Guest.vfp[{}])) {{", i * 4, first + i));
                        body.push(format!("        return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, firstAddress + {}U);", i * 4));
                        body.push("    }".to_string());
                    }
                    body.push("}".to_string());
                } else {
                    body.push(format!("if (!context.Memory.WriteFast<uint32_t>(firstAddress, frame.Guest.vfp[{first}])) {{"));
                    body.push(format!("    return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, firstAddress);"));
                    body.push("}".to_string());
                }
            } else {
                body.push(format!("const uint32_t firstAddress = {sp};"));
                if words >= 2 {
                    body.push(format!("if (!context.Memory.ReadWordsFast(firstAddress, &frame.Guest.vfp[{first}], {words}U)) {{"));
                    for i in 0..words {
                        body.push(format!("    uint32_t value{i} = 0;"));
                        body.push(format!("    if (!context.Memory.ReadFast<uint32_t>(firstAddress + {}U, &value{i})) {{", i * 4));
                        body.push(format!("        return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, firstAddress + {}U);", i * 4));
                        body.push("    }".to_string());
                    }
                    for i in 0..words {
                        body.push(format!("    frame.Guest.vfp[{}] = value{i};", first + i));
                    }
                    body.push("}".to_string());
                } else {
                    body.push("uint32_t value0 = 0;".to_string());
                    body.push("if (!context.Memory.ReadFast<uint32_t>(firstAddress, &value0)) {".to_string());
                    body.push(format!("    return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, firstAddress);"));
                    body.push("}".to_string());
                    body.push(format!("frame.Guest.vfp[{first}] = value0;"));
                }
                body.push(format!("{sp} += {bytes}U;"));
            }
            self.emit_cond(out, raw, &body);
            return Ok(());
        }

        // VMOV (two ARM core registers <-> doubleword)
        if matches!(raw & 0x0FF0_0FD0, 0x0C40_0B10 | 0x0C50_0B10) {
            let to_core = (raw & (1 << 20)) != 0;
            let rt = (raw >> 12) & 0xF;
            let rt2 = (raw >> 16) & 0xF;
            let dreg = (raw & 0xF) + (((raw >> 5) & 1) * 16);
            if rt == 15 || rt2 == 15 || dreg >= 16 {
                return Err(format!("invalid VFP core-pair VMOV at 0x{pc:08X}"));
            }
            let lane = dreg * 2;
            let body = if to_core {
                vec![
                    format!("{} = frame.Guest.vfp[{lane}];", self.reg(rt, None)?),
                    format!("{} = frame.Guest.vfp[{}];", self.reg(rt2, None)?, lane + 1),
                ]
            } else {
                vec![
                    format!("frame.Guest.vfp[{lane}] = {};", self.reg(rt, Some(pc))?),
                    format!("frame.Guest.vfp[{}] = {};", lane + 1, self.reg(rt2, Some(pc))?),
                ]
            };
            self.emit_cond(out, raw, &body);
            return Ok(());
        }

        // VLDR / VSTR
        if matches!(raw & 0x0F30_0E00, 0x0D00_0A00 | 0x0D10_0A00) {
            let load = (raw & (1 << 20)) != 0;
            let add = (raw & (1 << 23)) != 0;
            let rn = (raw >> 16) & 0xF;
            let dbl = (raw & (1 << 8)) != 0;
            if (dbl && (raw & (1 << 22)) != 0) || (!load && rn == 15) {
                return Err(format!("invalid VLDR/VSTR at 0x{pc:08X}"));
            }
            let lane = vfp_lane(raw, 12, 22);
            let off = (raw & 0xFF) * 4;
            let base = if rn == 15 {
                format!("0x{:08X}U", pc.wrapping_add(8) & !3)
            } else {
                self.reg(rn, None)?
            };
            let op = if add { "+" } else { "-" };
            let mut body = vec![format!("const uint32_t address = {base} {op} {off}U;")];
            if dbl {
                if load {
                    body.push("uint64_t value = 0;".to_string());
                    body.push("if (!context.Memory.ReadFast<uint64_t>(address, &value)) {".to_string());
                    body.push(format!("    return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, address);"));
                    body.push("}".to_string());
                    body.push(format!("frame.Guest.vfp[{lane}] = static_cast<uint32_t>(value);"));
                    body.push(format!("frame.Guest.vfp[{}] = static_cast<uint32_t>(value >> 32U);", lane + 1));
                } else {
                    body.push(format!(
                        "const uint64_t value = static_cast<uint64_t>(frame.Guest.vfp[{lane}]) | (static_cast<uint64_t>(frame.Guest.vfp[{}]) << 32U);",
                        lane + 1
                    ));
                    body.push("if (!context.Memory.WriteFast<uint64_t>(address, value)) {".to_string());
                    body.push(format!("    return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, address);"));
                    body.push("}".to_string());
                }
            } else if load {
                body.push("uint32_t value = 0;".to_string());
                body.push("if (!context.Memory.ReadFast<uint32_t>(address, &value)) {".to_string());
                body.push(format!("    return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, address);"));
                body.push("}".to_string());
                body.push(format!("frame.Guest.vfp[{lane}] = value;"));
            } else {
                body.push(format!("if (!context.Memory.WriteFast<uint32_t>(address, frame.Guest.vfp[{lane}])) {{"));
                body.push(format!("    return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, address);"));
                body.push("}".to_string());
            }
            self.emit_cond(out, raw, &body);
            return Ok(());
        }

        // VLDM / VSTM
        if (raw & 0x0E00_0E00) == 0x0C00_0A00 {
            let pre = (raw & (1 << 24)) != 0;
            let add = (raw & (1 << 23)) != 0;
            let hi = (raw & (1 << 22)) != 0;
            let wb = (raw & (1 << 21)) != 0;
            let load = (raw & (1 << 20)) != 0;
            let rn = (raw >> 16) & 0xF;
            let dbl = (raw & (1 << 8)) != 0;
            let words = raw & 0xFF;
            let mut first = ((raw >> 12) & 0xF) * 2;
            if dbl {
                if hi || (words & 1) != 0 {
                    return Err(format!("unsupported VLDM/VSTM double list at 0x{pc:08X}"));
                }
            } else if hi {
                first += 1;
            }
            if rn == 15
                || words == 0
                || first + words > 32
                || !((!pre && add) || (pre && !add))
            {
                return Err(format!("invalid VLDM/VSTM at 0x{pc:08X}"));
            }
            let bytes = words * 4;
            let rn_s = self.reg(rn, None)?;
            let (first_addr, updated) = if add {
                (rn_s.clone(), format!("{rn_s} + {bytes}U"))
            } else {
                let f = format!("{rn_s} - {bytes}U");
                (f.clone(), f)
            };
            let mut body = vec![format!("const uint32_t firstAddress = {first_addr};")];
            if load {
                if words >= 2 {
                    body.push(format!("if (!context.Memory.ReadWordsFast(firstAddress, &frame.Guest.vfp[{first}], {words}U)) {{"));
                    for i in 0..words {
                        body.push(format!("    uint32_t value{i} = 0;"));
                        body.push(format!("    if (!context.Memory.ReadFast<uint32_t>(firstAddress + {}U, &value{i})) {{", i * 4));
                        body.push(format!("        return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, firstAddress + {}U);", i * 4));
                        body.push("    }".to_string());
                    }
                    for i in 0..words {
                        body.push(format!("    frame.Guest.vfp[{}] = value{i};", first + i));
                    }
                    body.push("}".to_string());
                } else {
                    body.push("uint32_t value0 = 0;".to_string());
                    body.push("if (!context.Memory.ReadFast<uint32_t>(firstAddress, &value0)) {".to_string());
                    body.push(format!("    return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, firstAddress);"));
                    body.push("}".to_string());
                    body.push(format!("frame.Guest.vfp[{first}] = value0;"));
                }
            } else if words >= 2 {
                body.push(format!("if (!context.Memory.WriteWordsFast(firstAddress, &frame.Guest.vfp[{first}], {words}U)) {{"));
                for i in 0..words {
                    body.push(format!("    if (!context.Memory.WriteFast<uint32_t>(firstAddress + {}U, frame.Guest.vfp[{}])) {{", i * 4, first + i));
                    body.push(format!("        return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, firstAddress + {}U);", i * 4));
                    body.push("    }".to_string());
                }
                body.push("}".to_string());
            } else {
                body.push(format!("if (!context.Memory.WriteFast<uint32_t>(firstAddress, frame.Guest.vfp[{first}])) {{"));
                body.push(format!("    return Sm3dlAotMemoryFault(context, 0x{pc:08X}U, firstAddress);"));
                body.push("}".to_string());
            }
            if wb {
                body.push(format!("{rn_s} = {updated};"));
            }
            self.emit_cond(out, raw, &body);
            return Ok(());
        }

        // VMOV register (f32 / f64)
        if (raw & 0x0FBF_0ED0) == 0x0EB0_0A40 {
            if (raw & (1 << 8)) != 0 {
                if (raw & ((1 << 22) | (1 << 5))) != 0 {
                    return Err(format!("binary64 VMOV uses D16-D31 at 0x{pc:08X}"));
                }
                let dst = ((raw >> 12) & 0xF) * 2;
                let src = (raw & 0xF) * 2;
                self.emit_cond(
                    out,
                    raw,
                    &[
                        format!("const uint32_t low = frame.Guest.vfp[{src}];"),
                        format!("const uint32_t high = frame.Guest.vfp[{}];", src + 1),
                        format!("frame.Guest.vfp[{dst}] = low;"),
                        format!("frame.Guest.vfp[{}] = high;", dst + 1),
                    ],
                );
            } else {
                let dst = vfp_lane(raw, 12, 22);
                let src = vfp_lane(raw, 0, 5);
                self.emit_cond(out, raw, &[format!("frame.Guest.vfp[{dst}] = frame.Guest.vfp[{src}];")]);
            }
            return Ok(());
        }

        // VMOV Sn, Rt / Rt, Sn
        if (raw & 0x0FF0_0F7F) == 0x0E00_0A10 {
            let rt = (raw >> 12) & 0xF;
            let dst = vfp_lane(raw, 16, 7);
            self.emit_cond(out, raw, &[format!("frame.Guest.vfp[{dst}] = {};", self.reg(rt, Some(pc))?)]);
            return Ok(());
        }
        if (raw & 0x0FF0_0F7F) == 0x0E10_0A10 {
            let rt = (raw >> 12) & 0xF;
            let src = vfp_lane(raw, 16, 7);
            self.emit_cond(out, raw, &[format!("{} = frame.Guest.vfp[{src}];", self.reg(rt, None)?)]);
            return Ok(());
        }

        // VMRS / VMSR
        if (raw & 0x0FFF_0FFF) == 0x0EF1_0A10 {
            let rt = (raw >> 12) & 0xF;
            if rt == 15 {
                self.emit_cond(out, raw, &[format!("{}.AssignPackedNzcv(frame.Guest.fpscr);", self.flags_obj())]);
            } else {
                let mut body = Vec::new();
                if self.native_vfp {
                    body.push("Sm3dlGuestFpFoldFlags(frame.Guest.fpscr);".to_string());
                }
                body.push(format!("{} = frame.Guest.fpscr;", self.reg(rt, None)?));
                self.emit_cond(out, raw, &body);
            }
            return Ok(());
        }
        if (raw & 0x0FFF_0FFF) == 0x0EE1_0A10 {
            let rt = (raw >> 12) & 0xF;
            if rt == 15 {
                return Err(format!("VMSR uses PC at 0x{pc:08X}"));
            }
            let mut body = vec![format!("frame.Guest.fpscr = {};", self.reg(rt, Some(pc))?)];
            if self.native_vfp {
                body.push("Sm3dlGuestFpLoadControl(frame.Guest.fpscr);".to_string());
            }
            self.emit_cond(out, raw, &body);
            return Ok(());
        }

        // Binary64 VFP
        if vfp_binary64_supported(raw) {
            self.emit_cond(
                out,
                raw,
                &[
                    format!("const auto vfpFlow = a32::ExecuteVfpBinary64(0x{raw:08X}U, 0x{pc:08X}U, frame.Guest);"),
                    format!("if (vfpFlow.kind != a32::ExitKind::Fallthrough || vfpFlow.pc != 0x{:08X}U) {{", pc.wrapping_add(4)),
                    format!("    return {{Sm3dlWholeAotFlowKind::Unsupported, vfpFlow.pc, 0x{raw:08X}U}};"),
                    "}".to_string(),
                ],
            );
            return Ok(());
        }

        // Binary32 VFP arithmetic / compare / convert
        let dst = vfp_lane(raw, 12, 22);
        let left = vfp_lane(raw, 16, 7);
        let right = vfp_lane(raw, 0, 5);
        let mut body = vec![
            "if ((frame.Guest.fpscr & 0x00379F00U) != 0U) {".to_string(),
            format!("    return {{Sm3dlWholeAotFlowKind::Unsupported, 0x{pc:08X}U, 0x{raw:08X}U}};"),
            "}".to_string(),
        ];
        let ternary = raw & 0x0FB0_0F50;
        let unary = raw & 0x0FBF_0FD0;

        if self.native_vfp {
            let za = self.vfp_zero_aware;
            let native_tern = match ternary {
                0x0E00_0A00 => Some(if za { "Sm3dlVfpZeroAwareMultiplyAccumulate" } else { "Sm3dlVfpNativeMultiplyAccumulate" }),
                0x0E00_0A40 => Some(if za { "Sm3dlVfpZeroAwareMultiplySubtract" } else { "Sm3dlVfpNativeMultiplySubtract" }),
                0x0E10_0A40 => Some(if za { "Sm3dlVfpZeroAwareNegativeMultiplyAccumulate" } else { "Sm3dlVfpNativeNegativeMultiplyAccumulate" }),
                0x0E10_0A00 => Some(if za { "Sm3dlVfpZeroAwareNegativeMultiplySubtract" } else { "Sm3dlVfpNativeNegativeMultiplySubtract" }),
                _ => None,
            };
            if let Some(op) = native_tern {
                body.push(format!("{op}(frame.Guest.vfp[{dst}], frame.Guest.vfp[{dst}], frame.Guest.vfp[{left}], frame.Guest.vfp[{right}], frame.Guest.fpscr);"));
                self.emit_cond(out, raw, &body);
                return Ok(());
            }
            let native_bin = match ternary {
                0x0E20_0A00 => Some(if za { "Sm3dlVfpZeroAwareMultiply" } else { "Sm3dlVfpNativeMultiply" }),
                0x0E20_0A40 => Some(if za { "Sm3dlVfpZeroAwareNegativeMultiply" } else { "Sm3dlVfpNativeNegativeMultiply" }),
                0x0E30_0A00 => Some(if za { "Sm3dlVfpZeroAwareAdd" } else { "Sm3dlVfpNativeAdd" }),
                0x0E30_0A40 => Some(if za { "Sm3dlVfpZeroAwareSubtract" } else { "Sm3dlVfpNativeSubtract" }),
                0x0E80_0A00 => Some(if za { "Sm3dlVfpZeroAwareDivide" } else { "Sm3dlVfpNativeDivide" }),
                _ => None,
            };
            if let Some(op) = native_bin {
                body.push(format!("{op}(frame.Guest.vfp[{dst}], frame.Guest.vfp[{left}], frame.Guest.vfp[{right}], frame.Guest.fpscr);"));
                self.emit_cond(out, raw, &body);
                return Ok(());
            }
            let native_un = match unary {
                0x0EB1_0AC0 => Some(if za { "Sm3dlVfpZeroAwareSquareRoot" } else { "Sm3dlVfpNativeSquareRoot" }),
                0x0EB8_0AC0 => Some("Sm3dlVfpNativeFromSigned"),
                0x0EB8_0A40 => Some("Sm3dlVfpNativeFromUnsigned"),
                0x0EBC_0AC0 => Some("Sm3dlVfpNativeToUnsigned"),
                0x0EBD_0AC0 => Some("Sm3dlVfpNativeToSigned"),
                _ => None,
            };
            if let Some(op) = native_un {
                body.push(format!("{op}(frame.Guest.vfp[{dst}], frame.Guest.vfp[{right}], frame.Guest.fpscr);"));
                self.emit_cond(out, raw, &body);
                return Ok(());
            }
            if matches!(unary, 0x0EB4_0A40 | 0x0EB4_0AC0) {
                let quiet_nan = if unary == 0x0EB4_0AC0 { "true" } else { "false" };
                body.push(format!("Sm3dlVfpNativeCompare(frame.Guest.vfp[{dst}], frame.Guest.vfp[{right}], {quiet_nan}, frame.Guest.fpscr);"));
                self.emit_cond(out, raw, &body);
                return Ok(());
            }
        }

        let soft_op = match ternary {
            0x0E00_0A00 => Some(("Sm3dlVfpMultiplyAccumulate", true)),
            0x0E00_0A40 => Some(("Sm3dlVfpMultiplySubtract", true)),
            0x0E10_0A40 => Some(("Sm3dlVfpNegativeMultiplyAccumulate", true)),
            0x0E10_0A00 => Some(("Sm3dlVfpNegativeMultiplySubtract", true)),
            0x0E20_0A00 => Some(("Sm3dlVfpMultiply", false)),
            0x0E20_0A40 => Some(("Sm3dlVfpNegativeMultiply", false)),
            0x0E30_0A00 => Some(("Sm3dlVfpAdd", false)),
            0x0E30_0A40 => Some(("Sm3dlVfpSubtract", false)),
            0x0E80_0A00 => Some(("a32::VfpBinary32Divide", false)),
            _ => None,
        };
        if let Some((op, is_tern)) = soft_op {
            if is_tern {
                body.push(format!(
                    "Sm3dlAotCommitVfp(frame.Guest.vfp[{dst}], frame.Guest.fpscr, {op}(frame.Guest.vfp[{dst}], frame.Guest.vfp[{left}], frame.Guest.vfp[{right}], frame.Guest.fpscr));"
                ));
            } else {
                body.push(format!(
                    "Sm3dlAotCommitVfp(frame.Guest.vfp[{dst}], frame.Guest.fpscr, {op}(frame.Guest.vfp[{left}], frame.Guest.vfp[{right}], frame.Guest.fpscr));"
                ));
            }
            self.emit_cond(out, raw, &body);
            return Ok(());
        }

        match unary {
            0x0EB0_0AC0 => body.push(format!("frame.Guest.vfp[{dst}] = frame.Guest.vfp[{right}] & 0x7FFFFFFFU;")),
            0x0EB1_0A40 => body.push(format!("frame.Guest.vfp[{dst}] = frame.Guest.vfp[{right}] ^ 0x80000000U;")),
            0x0EB1_0AC0 => body.push(format!(
                "Sm3dlAotCommitVfp(frame.Guest.vfp[{dst}], frame.Guest.fpscr, a32::VfpBinary32SquareRoot(frame.Guest.vfp[{right}], frame.Guest.fpscr));"
            )),
            0x0EB4_0A40 | 0x0EB4_0AC0 => {
                let quiet_nan = if unary == 0x0EB4_0AC0 { "true" } else { "false" };
                body.push(format!("const auto comparison = a32::VfpBinary32Compare(frame.Guest.vfp[{dst}], frame.Guest.vfp[{right}], {quiet_nan});"));
                body.push("frame.Guest.fpscr = (frame.Guest.fpscr & ~0xF0000000U) | (comparison.value & 0xF0000000U);".to_string());
                body.push("frame.Guest.fpscr |= comparison.exception_flags;".to_string());
            }
            0x0EB8_0AC0 => body.push(format!(
                "Sm3dlAotCommitVfp(frame.Guest.vfp[{dst}], frame.Guest.fpscr, Sm3dlVfpFromSigned(frame.Guest.vfp[{right}], frame.Guest.fpscr));"
            )),
            0x0EB8_0A40 => body.push(format!(
                "Sm3dlAotCommitVfp(frame.Guest.vfp[{dst}], frame.Guest.fpscr, a32::VfpBinary32FromUnsigned(frame.Guest.vfp[{right}], frame.Guest.fpscr));"
            )),
            0x0EBC_0AC0 => body.push(format!(
                "Sm3dlAotCommitVfp(frame.Guest.vfp[{dst}], frame.Guest.fpscr, a32::VfpBinary32ToUnsigned(frame.Guest.vfp[{right}], frame.Guest.fpscr));"
            )),
            0x0EBD_0AC0 => body.push(format!(
                "Sm3dlAotCommitVfp(frame.Guest.vfp[{dst}], frame.Guest.fpscr, a32::VfpBinary32ToSigned(frame.Guest.vfp[{right}], frame.Guest.fpscr));"
            )),
            _ => return Err(format!("VFP instruction 0x{raw:08X} at 0x{pc:08X} unsupported")),
        }
        self.emit_cond(out, raw, &body);
        Ok(())
    }

    /// One non-control instruction. One this emitter does not express (a media or
    /// coprocessor form, a user-mode LDM/STM, a data-processing write of PC, ..) goes to the
    /// runtime, which runs it and continues, as in the AArch64 emitter; before, the whole
    /// C++ build stopped with an error. SM3DL has none.
    fn emit_non_control(
        &mut self,
        out: &mut String,
        item: IrInsn,
        live_flags: u8,
    ) -> Result<(), String> {
        let mut text = String::new();
        match self.emit_non_control_inner(&mut text, item, live_flags) {
            Ok(()) => {
                out.push_str(&text);
                Ok(())
            }
            Err(reason) => {
                let _ = writeln!(out, "        // the runtime runs this one: {}", reason.replace('\n', " "));
                Self::emit_runtime_exit(out, item.pc, item.raw, self.cond_header(item.raw));
                Ok(())
            }
        }
    }

    /// `return {Unsupported, pc, raw}` when the instruction's condition holds (always for
    /// the unconditional space).
    fn emit_runtime_exit(out: &mut String, pc: u32, raw: u32, cond_header: &str) {
        let header = if (raw >> 28) == 0xF { "{" } else { cond_header };
        let _ = writeln!(out, "        {header}");
        let _ = writeln!(
            out,
            "            return Sm3dlWholeAotFlow{{Sm3dlWholeAotFlowKind::Unsupported, 0x{pc:08X}U, 0x{raw:08X}U}};"
        );
        out.push_str("        }\n");
    }

    fn emit_non_control_inner(
        &mut self,
        out: &mut String,
        item: IrInsn,
        live_flags: u8,
    ) -> Result<(), String> {
        let raw = item.raw;
        let pc = item.pc;
        if raw >= 0xF000_0000 {
            if raw == 0xF57F_F01F {
                out.push_str(
                    "        {\n\
                     \x20           frame.Guest.exclusive_address = 0U;\n\
                     \x20           frame.Guest.exclusive_token = 0U;\n\
                     \x20           frame.Guest.exclusive_size = 0U;\n\
                     \x20           frame.Guest.exclusive_valid = false;\n\
                     \x20       }\n",
                );
                return Ok(());
            }
            if is_prefetch(raw) || matches!(raw & 0xFFFF_FFF0, 0xF57F_F040 | 0xF57F_F050 | 0xF57F_F060) {
                return Ok(());
            }
        }
        // UNPREDICTABLE register operands (r15 bases, destinations and pairs): the runtime
        // takes them, as in the AArch64 emitter, instead of the whole build failing.
        if has_unpredictable_operands(raw) {
            Self::emit_runtime_exit(out, pc, raw, self.cond_header(raw));
            return Ok(());
        }

        let op26 = (raw >> 26) & 3;
        match op26 {
            0 => {
                if (raw & 0x0200_0000) != 0 {
                    if (raw & 0x0FFF_FFFF) == 0x0320_F000 {
                        return Ok(());
                    }
                    if matches!(raw & 0x0FF0_0000, 0x0300_0000 | 0x0340_0000) {
                        let rd = (raw >> 12) & 0xF;
                        if rd == 15 {
                            return Err(format!("MOVW/MOVT writes PC at 0x{pc:08X}"));
                        }
                        let imm16 = ((raw >> 4) & 0xF000) | (raw & 0xFFF);
                        let rd_s = self.reg(rd, None)?;
                        let stmt = if (raw & (1 << 22)) != 0 {
                            format!("{rd_s} = ({rd_s} & 0x0000FFFFU) | 0x{:08X}U;", imm16 << 16)
                        } else {
                            format!("{rd_s} = 0x{imm16:08X}U;")
                        };
                        self.emit_cond(out, raw, &[stmt]);
                        return Ok(());
                    }
                    return self.emit_data_processing(out, item, live_flags);
                }
                if (raw & 0x90) != 0x90 && (raw & 0x0190_0000) != 0x0100_0000 {
                    return self.emit_data_processing(out, item, live_flags);
                }
                let opcode = (raw >> 20) & 0xFF;
                if raw < 0xF000_0000 && (0x18..=0x1F).contains(&opcode) && (raw & 0x0000_0FF0) == 0x0000_0F90 {
                    return self.emit_exclusive(out, item);
                }
                if (raw & 0x0FBF_0FFF) == 0x010F_0000 {
                    // MRS Rd, CPSR
                    if (raw & (1 << 22)) != 0 {
                        return Err(format!("MRS SPSR at 0x{pc:08X} unsupported"));
                    }
                    let rd = (raw >> 12) & 0xF;
                    if rd == 15 {
                        return Err(format!("MRS writes PC at 0x{pc:08X}"));
                    }
                    self.emit_cond(
                        out,
                        raw,
                        &[format!("{} = {}.Materialize(state.PreservedCpsr());", self.reg(rd, None)?, self.flags_obj())],
                    );
                    return Ok(());
                }
                if (raw & 0x0FB0_FFF0) == 0x0120_F000 {
                    // MSR CPSR_f, Rm
                    if (raw & (1 << 22)) != 0 {
                        return Err(format!("MSR SPSR at 0x{pc:08X} unsupported"));
                    }
                    let fields = (raw >> 16) & 0xF;
                    if fields != 0x8 {
                        return Err(format!("MSR CPSR fields 0x{fields:X} at 0x{pc:08X} unsupported"));
                    }
                    let rm = raw & 0xF;
                    self.emit_cond(
                        out,
                        raw,
                        &[
                            format!("const uint32_t value = {};", self.reg(rm, Some(pc))?),
                            "state.SetPreservedCpsrBits(0xFF000000U, value);".to_string(),
                            format!("{}.AssignPackedNzcv(value);", self.flags_obj()),
                        ],
                    );
                    return Ok(());
                }
                if matches!(raw & 0x0FF0_00F0, 0x0100_0050 | 0x0120_0050 | 0x0140_0050 | 0x0160_0050) {
                    return self.emit_saturating_arithmetic(out, item);
                }
                if (raw & 0x0FFF_0FF0) == 0x016F_0F10 {
                    let rd = (raw >> 12) & 0xF;
                    let rm = raw & 0xF;
                    if rd == 15 {
                        return Err(format!("CLZ writes PC at 0x{pc:08X}"));
                    }
                    self.emit_cond(
                        out,
                        raw,
                        &[format!("{} = Sm3dlAotClz({});", self.reg(rd, None)?, self.reg(rm, Some(pc))?)],
                    );
                    return Ok(());
                }
                if matches!(raw & 0x0FF0_00F0, 0x0040_0090 | 0x0060_0090) {
                    return self.emit_special_multiply(out, item);
                }
                if matches!(raw & 0x0FE0_00F0, 0x0080_0090 | 0x00A0_0090 | 0x00C0_0090 | 0x00E0_0090) {
                    return self.emit_long_multiply(out, item, live_flags);
                }
                if (raw & 0x0FC0_00F0) == 0x0000_0090 {
                    return self.emit_multiply(out, item, live_flags);
                }
                if matches!(raw & 0x0FF0_0090, 0x0100_0080 | 0x0120_0080 | 0x0140_0080 | 0x0160_0080) {
                    return self.emit_signed_half_multiply(out, item);
                }
                if (raw & 0x0E00_0090) == 0x0000_0090 {
                    return self.emit_extra_memory(out, item);
                }
                self.emit_data_processing(out, item, live_flags)
            }
            1 => {
                if (raw & 0x0200_0010) == 0x0200_0010 {
                    if matches!(raw & 0x0FF0_00D0, 0x0740_0010 | 0x0740_0050) {
                        return self.emit_dual_signed_long_multiply(out, item);
                    }
                    if matches!(raw & 0x0FF0_00D0, 0x0700_0010 | 0x0700_0050) {
                        return self.emit_dual_signed_multiply(out, item);
                    }
                    if matches!(raw & 0x0FF0_00D0, 0x0750_0010 | 0x0750_00D0) {
                        return self.emit_most_significant_multiply(out, item);
                    }
                    if (raw & 0x0FF0_00F0) == 0x0780_0010 {
                        return self.emit_sum_absolute_differences(out, item);
                    }
                    if (raw & 0x0FA0_0070) == 0x07A0_0050 || (raw & 0x0FE0_0070) == 0x07C0_0010 {
                        return self.emit_bitfield(out, item);
                    }
                    if (raw & 0x0F00_0010) == 0x0600_0010 {
                        return self.emit_extension(out, item);
                    }
                    // Never a load or store (bits 25 and 4 set): an error, like the other
                    // instructions this emitter does not translate.
                    return Err(format!("media instruction 0x{raw:08X} at 0x{pc:08X} unsupported"));
                }
                self.emit_single_memory(out, item, false, None)
            }
            2 => {
                if (raw & 0x0200_0000) == 0 {
                    self.emit_block_transfer(out, item)
                } else if (raw >> 28) == 0xF {
                    // BLX <imm> to Thumb code: lr = the next instruction, then a branch to the
                    // target with bit 0 set, which the runtime runs in Thumb state (as in the
                    // AArch64 emitter).
                    let offset = (((raw & 0x00FF_FFFF) << 8) as i32 >> 6) as u32;
                    let target = pc.wrapping_add(8).wrapping_add(offset).wrapping_add((raw >> 23) & 2);
                    let lr = self.reg(14, None)?;
                    let _ = writeln!(out, "        {lr} = 0x{:08X}U;", pc.wrapping_add(4));
                    let _ = writeln!(out, "        return Sm3dlAotBranch(0x{:08X}U);", target | 1);
                    Ok(())
                } else {
                    Err(format!("unsupported op26=2 insn 0x{raw:08X} at 0x{pc:08X}"))
                }
            }
            _ => {
                let sys = raw & 0x0FFF_0FFF;
                if sys == 0x0E1D_0F70 && ((raw >> 28) & 0xF) != 0xF {
                    let rt = (raw >> 12) & 0xF;
                    if rt == 15 {
                        return Err(format!("MRC TPIDRURW writes PC at 0x{pc:08X}"));
                    }
                    self.emit_cond(out, raw, &[format!("{} = frame.Guest.thread_pointer;", self.reg(rt, None)?)]);
                    return Ok(());
                }
                if matches!(sys, 0x0E07_0F9A | 0x0E07_0FBA) && ((raw >> 28) & 0xF) != 0xF {
                    self.emit_cond(out, raw, &["std::atomic_thread_fence(std::memory_order_seq_cst);".to_string()]);
                    return Ok(());
                }
                if raw < 0xF000_0000
                    && (raw & 0x0F00_0000) != 0x0F00_0000
                    && !matches!((raw >> 8) & 0xF, 10 | 11)
                {
                    self.emit_cond(
                        out,
                        raw,
                        &[format!(
                            "return Sm3dlWholeAotFlow{{Sm3dlWholeAotFlowKind::Unsupported, 0x{pc:08X}U, 0x{raw:08X}U}};"
                        )],
                    );
                    return Ok(());
                }
                self.emit_vfp(out, item)
            }
        }
    }

    fn goto_stmt(target: u32, block_pcs: &HashSet<u32>) -> String {
        if block_pcs.contains(&target) {
            format!("goto block_{target:08X};")
        } else {
            format!("return Sm3dlAotBranch(0x{target:08X}U);")
        }
    }

    fn direct_branch_lines(&mut self, target: u32, block_pcs: &HashSet<u32>) -> Vec<String> {
        if block_pcs.contains(&target) {
            return vec![format!("goto block_{target:08X};")];
        }
        if self.allow_tail_calls {
            if let Some(sym) = self.function_symbols.get(&target) {
                self.referenced_callees.insert(target);
                return vec![
                    "if (Sm3dlAotCanTailCall()) [[likely]] {".to_string(),
                    "    Sm3dlAotTailCallScope tailScope;".to_string(),
                    "    SM3DL_AOT_STAT(context.Stats.DirectCalls);".to_string(),
                    format!("    return Execute_{sym}(frame, context, state, 0x{target:08X}U);"),
                    "}".to_string(),
                    format!("return Sm3dlAotBranch(0x{target:08X}U);"),
                ];
            }
        }
        vec![format!("return Sm3dlAotBranch(0x{target:08X}U);")]
    }

    fn emit_terminal(
        &mut self,
        out: &mut String,
        block: &IrBlock,
        block_pcs: &HashSet<u32>,
        sorted_block_pcs: &[u32],
        direct_calls: &HashMap<u32, u32>,
        live_flags: u8,
    ) -> Result<(), String> {
        let item = *block.insns.last().ok_or("empty block")?;
        let raw = item.raw;
        let pc = item.pc;

        // UNPREDICTABLE operands (LDM pc!, {.., pc}, LDRB pc, ..): the runtime takes the
        // instruction; when its condition fails, the code goes on after it.
        if has_unpredictable_operands(raw) {
            self.emit_non_control(out, item, live_flags)?;
            Self::emit_fallthrough_or_resume(out, block, pc, block_pcs);
            return Ok(());
        }

        // Architecturally inert hints overlapping loads to r15
        if raw == 0xF57F_F01F
            || is_prefetch(raw)
            || matches!(raw & 0xFFFF_FFF0, 0xF57F_F040 | 0xF57F_F050 | 0xF57F_F060)
        {
            self.emit_non_control(out, item, live_flags)?;
            Self::emit_fallthrough_or_resume(out, block, pc, block_pcs);
            return Ok(());
        }

        // B / BL
        if (raw & 0x0E00_0000) == 0x0A00_0000 && ((raw >> 28) & 0xF) != 0xF {
            let target = branch_target(pc, raw);
            if (raw & (1 << 24)) != 0 {
                // BL
                if direct_calls.get(&pc).copied() != Some(target) {
                    return Err(format!("direct call at 0x{pc:08X} has no matching edge"));
                }
                let ret_pc = pc.wrapping_add(4);
                let lr = self.reg(14, None)?;
                let mut body = vec![
                    "SM3DL_AOT_STAT(context.Stats.DirectCalls);".to_string(),
                    format!("{lr} = 0x{ret_pc:08X}U;"),
                ];
                if let Some(sym) = self.function_symbols.get(&target) {
                    self.referenced_callees.insert(target);
                    body.push("commitState();".to_string());
                    body.push(format!(
                        "const Sm3dlWholeAotFlow callFlow = Execute_{sym}(frame, context, state, 0x{target:08X}U);"
                    ));
                    body.push("reloadState();".to_string());
                } else if self.external_entries.contains(&target) {
                    body.push(format!(
                        "const Sm3dlWholeAotFlow callFlow = Sm3dlAotCallExternal(context, 0x{target:08X}U, frame, state, commitState, reloadState);"
                    ));
                } else {
                    // Neither compiled nor external: the runtime runs the call.
                    body.push(format!("return Sm3dlAotBranch(0x{target:08X}U);"));
                    self.emit_cond(out, raw, &body);
                    Self::emit_fallthrough_or_resume(out, block, pc, block_pcs);
                    return Ok(());
                }
                body.push(format!(
                    "if (callFlow.Kind != Sm3dlWholeAotFlowKind::Returned || callFlow.Pc != 0x{ret_pc:08X}U) {{ return callFlow; }}"
                ));
                self.emit_cond(out, raw, &body);
                let _ = writeln!(out, "        {}", Self::goto_stmt(ret_pc, block_pcs));
                return Ok(());
            }
            // B
            let lines = self.direct_branch_lines(target, block_pcs);
            let normalized_uncond = block
                .successors
                .iter()
                .any(|e| e.kind == EdgeKind::Branch && e.target == Some(target) && !e.has_cond)
                && !block.successors.iter().any(|e| e.kind == EdgeKind::Fallthrough);
            if ((raw >> 28) & 0xF) == 0xE || normalized_uncond {
                for l in lines {
                    let _ = writeln!(out, "        {l}");
                }
            } else {
                self.emit_cond(out, raw, &lines);
                let _ = writeln!(out, "        {}", Self::goto_stmt(pc.wrapping_add(4), block_pcs));
            }
            return Ok(());
        }

        // BX Rm
        if (raw & 0x0FFF_FFF0) == 0x012F_FF10 {
            let rm = raw & 0xF;
            let rm_s = self.reg(rm, Some(pc))?;
            let xfer = if rm == 14 {
                vec![format!("return Sm3dlAotReturned({rm_s});")]
            } else if self.allow_tail_calls {
                vec![
                    "if (Sm3dlAotCanTailCall()) [[likely]] {".to_string(),
                    "    Sm3dlAotTailCallScope tailScope;".to_string(),
                    format!("    return ExecuteSm3dlWholeAotTailIndirect({rm_s}, frame, context, state);"),
                    "}".to_string(),
                    format!("return Sm3dlAotBranch({rm_s});"),
                ]
            } else {
                vec![format!("return Sm3dlAotBranch({rm_s});")]
            };
            if ((raw >> 28) & 0xF) == 0xE {
                for l in xfer {
                    let _ = writeln!(out, "        {l}");
                }
            } else {
                self.emit_cond(out, raw, &xfer);
                let _ = writeln!(out, "        {}", Self::goto_stmt(pc.wrapping_add(4), block_pcs));
            }
            return Ok(());
        }

        // BLX Rm
        if (raw & 0x0FFF_FFF0) == 0x012F_FF30 {
            let rm = raw & 0xF;
            let rm_s = self.reg(rm, Some(pc))?;
            let ret_pc = pc.wrapping_add(4);
            let lr = self.reg(14, None)?;
            let body = vec![
                "SM3DL_AOT_STAT(context.Stats.IndirectCalls);".to_string(),
                format!("{lr} = 0x{ret_pc:08X}U;"),
                "commitState();".to_string(),
                format!("const Sm3dlWholeAotFlow callFlow = ExecuteSm3dlWholeAotIndirect({rm_s}, frame, context, state);"),
                "reloadState();".to_string(),
                format!("if (callFlow.Kind != Sm3dlWholeAotFlowKind::Returned || callFlow.Pc != 0x{ret_pc:08X}U) {{ return callFlow; }}"),
            ];
            self.emit_cond(out, raw, &body);
            let _ = writeln!(out, "        {}", Self::goto_stmt(ret_pc, block_pcs));
            return Ok(());
        }

        // ADD pc, Rn, op2
        if (raw & 0x0C00_0000) == 0 && ((raw >> 21) & 0xF) == 0x4 && ((raw >> 12) & 0xF) == 15 {
            if (raw & (1 << 20)) != 0 {
                // ADDS pc (an exception return, UNPREDICTABLE in user mode): the runtime.
                let _ = writeln!(out, "        // the runtime runs this one: ADDS pc");
                Self::emit_runtime_exit(out, pc, raw, self.cond_header(raw));
                Self::emit_fallthrough_or_resume(out, block, pc, block_pcs);
                return Ok(());
            }
            let target = format!("({} + {})", self.reg((raw >> 16) & 0xF, Some(pc))?, self.operand2(raw, pc)?);
            let is_icall = block.successors.iter().any(|e| e.kind == EdgeKind::IndirectCall);
            if is_icall {
                let ret_pc = block
                    .successors
                    .iter()
                    .find(|e| e.kind == EdgeKind::Resume)
                    .and_then(|e| e.target)
                    .ok_or_else(|| format!("computed call at 0x{pc:08X} has no resume edge"))?;
                let mut body = vec![
                    "SM3DL_AOT_STAT(context.Stats.IndirectCalls);".to_string(),
                    "commitState();".to_string(),
                    format!("const Sm3dlWholeAotFlow callFlow = ExecuteSm3dlWholeAotIndirect({target}, frame, context, state);"),
                    "reloadState();".to_string(),
                    format!("if (callFlow.Kind != Sm3dlWholeAotFlowKind::Returned || callFlow.Pc != 0x{ret_pc:08X}U) {{ return callFlow; }}"),
                ];
                if ((raw >> 28) & 0xF) == 0xE {
                    for l in body {
                        let _ = writeln!(out, "        {l}");
                    }
                    let _ = writeln!(out, "        {}", Self::goto_stmt(ret_pc, block_pcs));
                } else {
                    body.push(Self::goto_stmt(ret_pc, block_pcs));
                    self.emit_cond(out, raw, &body);
                    let _ = writeln!(out, "        {}", Self::goto_stmt(pc.wrapping_add(4), block_pcs));
                }
            } else {
                let xfer = format!("return Sm3dlAotBranch({target});");
                if ((raw >> 28) & 0xF) == 0xE {
                    let _ = writeln!(out, "        {xfer}");
                } else {
                    self.emit_cond(out, raw, &[xfer]);
                    let _ = writeln!(out, "        {}", Self::goto_stmt(pc.wrapping_add(4), block_pcs));
                }
            }
            return Ok(());
        }

        // MOV pc, op2
        if (raw & 0x0C00_0000) == 0 && ((raw >> 21) & 0xF) == 0xD && ((raw >> 12) & 0xF) == 15 {
            let target = self.operand2(raw, pc)?;
            let is_lr = (raw & 0x0200_0FFF) == 0x0000_000E;
            let xfer = if is_lr {
                format!("return Sm3dlAotReturned({target});")
            } else {
                format!("return Sm3dlAotBranch({target});")
            };
            if ((raw >> 28) & 0xF) == 0xE {
                let _ = writeln!(out, "        {xfer}");
            } else {
                self.emit_cond(out, raw, &[xfer]);
                let _ = writeln!(out, "        {}", Self::goto_stmt(pc.wrapping_add(4), block_pcs));
            }
            return Ok(());
        }

        // LDM {..., pc}
        if (raw & 0x0E00_0000) == 0x0800_0000 && (raw & (1 << 20)) != 0 && (raw & (1 << 15)) != 0 {
            self.emit_non_control(out, item, live_flags)?;
            if ((raw >> 28) & 0xF) != 0xE {
                let _ = writeln!(out, "        {}", Self::goto_stmt(pc.wrapping_add(4), block_pcs));
            }
            return Ok(());
        }

        // LDR pc, ... (not a media instruction: SMUAD / SMMUL / USAD8 have Ra = 15 in bits 15-12;
        // a load: STR pc at a block end goes the ordinary way)
        if (raw & 0x0C00_0000) == 0x0400_0000
            && (raw & 0x0200_0010) != 0x0200_0010
            && (raw & (1 << 20)) != 0
            && ((raw >> 12) & 0xF) == 15
        {
            self.emit_single_memory(out, item, true, Some(sorted_block_pcs))?;
            if ((raw >> 28) & 0xF) != 0xE {
                let _ = writeln!(out, "        {}", Self::goto_stmt(pc.wrapping_add(4), block_pcs));
            }
            return Ok(());
        }

        // SVC
        if (raw & 0x0F00_0000) == 0x0F00_0000 {
            self.emit_cond(
                out,
                raw,
                &[format!("return Sm3dlAotSvc(context, 0x{pc:08X}U, 0x{:06X}U);", raw & 0x00FF_FFFF)],
            );
            if ((raw >> 28) & 0xF) != 0xE {
                let _ = writeln!(out, "        {}", Self::goto_stmt(pc.wrapping_add(4), block_pcs));
            }
            return Ok(());
        }

        // Ordinary fallthrough block
        self.emit_non_control(out, item, live_flags)?;
        Self::emit_fallthrough_or_resume(out, block, pc, block_pcs);
        Ok(())
    }

    /// Continue at the block's fall-through. A block without one (a BLX to Thumb code, or
    /// code that runs off its function) resumes after its last instruction through the
    /// runtime's dispatch, as the AArch64 emitter does.
    fn emit_fallthrough_or_resume(out: &mut String, block: &IrBlock, pc: u32, block_pcs: &HashSet<u32>) {
        match block.successors.iter().find(|e| e.kind == EdgeKind::Fallthrough).and_then(|e| e.target) {
            Some(ft) => {
                let _ = writeln!(out, "        {}", Self::goto_stmt(ft, block_pcs));
            }
            None => {
                let _ = writeln!(out, "        return Sm3dlAotBranch(0x{:08X}U);", pc.wrapping_add(4));
            }
        }
    }
}

/// Render a single `IrFunction` to portable C++20 source.
pub fn render_function_cpp(
    func: &IrFunction,
    function_symbols: &HashMap<u32, String>,
    external_entries: &HashSet<u32>,
    literal_image: Option<&LiteralImage<'_>>,
    callee_flags: Option<&InterproceduralFlags>,
    opts: &CppCompileOptions,
    callees_out: &mut BTreeSet<u32>,
    folded_out: &mut HashSet<u32>,
) -> Result<String, String> {
    let liveness = analyze_function_liveness(func, callee_flags, true);
    let block_pcs: HashSet<u32> = func.blocks.iter().map(|b| b.pc).collect();
    let mut sorted_block_pcs: Vec<u32> = block_pcs.iter().copied().collect();
    sorted_block_pcs.sort_unstable();
    let direct_calls: HashMap<u32, u32> = func.direct_calls.iter().copied().collect();

    let mut ctx = FnCppCtx {
        promoted_gprs: liveness.promoted_gprs,
        use_flags_direct: liveness.promoted_flags != 0,
        native_vfp: opts.native_vfp_aarch64,
        vfp_zero_aware: opts.vfp_zero_aware,
        allow_tail_calls: opts.allow_tail_calls,
        literal_image,
        function_symbols,
        external_entries,
        folded_literals: HashSet::new(),
        referenced_callees: BTreeSet::new(),
    };

    let insn_count = func.insn_count();
    let attr = if opts.huge_function_instructions > 0 && insn_count >= opts.huge_function_instructions {
        "[[gnu::optimize(\"O1\")]] "
    } else if opts.giant_function_instructions > 0 && insn_count >= opts.giant_function_instructions {
        "[[gnu::optimize(\"no-schedule-insns\", \"no-gcse-after-reload\")]] "
    } else {
        ""
    };

    let mut out = String::with_capacity(insn_count * 120 + 512);
    let _ = writeln!(
        out,
        "{attr}Sm3dlWholeAotFlow Execute_{}(\n\
         \x20   Sm3dlWholeAotFrame& frame, Sm3dlWholeAotContext& context,\n\
         \x20   Sm3dlAotArchitecturalState& state,\n\
         \x20   uint32_t entryPc) {{",
        func.symbol
    );
    for i in 0..15u32 {
        if (ctx.promoted_gprs & (1u16 << i)) != 0 {
            let _ = writeln!(out, "    uint32_t& r{i} = state.R[{i}];");
        }
    }
    if ctx.use_flags_direct {
        out.push_str("    auto& flags = state.Flags;\n");
    }
    out.push_str(
        "    const auto commitState = [&]() noexcept {};\n\
         \x20   const auto reloadState = [&]() noexcept {};\n",
    );

    let dispatch = func.effective_dispatch_entries();
    let has_extra_entries = dispatch.iter().any(|&e| e != func.entry);
    if !has_extra_entries {
        let _ = writeln!(
            out,
            "    if (entryPc != 0x{:08X}U) [[unlikely]] {{\n\
             \x20       return {{Sm3dlWholeAotFlowKind::Unsupported, entryPc, 0U}};\n\
             \x20   }}\n\
             \x20   goto block_{:08X};",
            func.entry, func.entry
        );
    } else {
        let _ = writeln!(
            out,
            "    if (entryPc == 0x{:08X}U) [[likely]] {{\n\
             \x20       goto block_{:08X};\n\
             \x20   }}\n\
             \x20   switch (entryPc) {{",
            func.entry, func.entry
        );
        for &e in dispatch {
            let _ = writeln!(out, "    case 0x{e:08X}U: goto block_{e:08X};");
        }
        out.push_str(
            "    default:\n\
             \x20       return {Sm3dlWholeAotFlowKind::Unsupported, entryPc, 0U};\n\
             \x20   }\n",
        );
    }

    for blk in &func.blocks {
        let _ = writeln!(out, "block_{:08X}:\n    {{", blk.pc);
        let _ = writeln!(
            out,
            "        if (!Sm3dlAotEnterBlock(context, frame, state, 0x{:08X}U, commitState, reloadState)) {{\n\
             \x20           return Sm3dlAotBlockLimit(context, 0x{:08X}U);\n\
             \x20       }}",
            blk.pc, blk.pc
        );
        if let Some((last, prefix)) = blk.insns.split_last() {
            for &item in prefix {
                let lf = liveness.required_by_pc.get(&item.pc).copied().unwrap_or(FLAG_NZCV);
                ctx.emit_non_control(&mut out, item, lf)?;
            }
            let tf = liveness.required_by_pc.get(&last.pc).copied().unwrap_or(FLAG_NZCV);
            ctx.emit_terminal(&mut out, blk, &block_pcs, &sorted_block_pcs, &direct_calls, tf)?;
        }
        out.push_str("    }\n");
    }

    out.push_str("    return {Sm3dlWholeAotFlowKind::Unsupported, 0U, 0U};\n}\n\n");

    callees_out.extend(ctx.referenced_callees);
    folded_out.extend(ctx.folded_literals);
    Ok(out)
}

/// Render a full portable C++20 shard file (`sm3dl_whole_aot_shard_XX.cpp`).
pub fn render_shard_cpp(
    functions: &[IrFunction],
    indices: &[usize],
    function_symbols: &HashMap<u32, String>,
    external_entries: &HashSet<u32>,
    literal_image: Option<&LiteralImage<'_>>,
    callee_flags: Option<&InterproceduralFlags>,
    opts: &CppCompileOptions,
) -> Result<(String, HashSet<u32>), String> {
    let mut callees: BTreeSet<u32> = BTreeSet::new();
    let mut folded: HashSet<u32> = HashSet::new();
    let mut bodies: Vec<String> = Vec::with_capacity(indices.len());
    for &idx in indices {
        let f = &functions[idx];
        callees.insert(f.entry);
        let body = render_function_cpp(
            f,
            function_symbols,
            external_entries,
            literal_image,
            callee_flags,
            opts,
            &mut callees,
            &mut folded,
        )?;
        bodies.push(body);
    }

    let est_len: usize = bodies.iter().map(|b| b.len()).sum::<usize>() + callees.len() * 140 + 512;
    let mut out = String::with_capacity(est_len);
    out.push_str(
        "#include \"sm3dl_whole_aot_generated_internal.h\"\n\
         #include \"sm3dl_native_a32_memory.h\"\n\n\
         #include <atomic>\n\n\
         namespace Sm3dlNativeGame::GeneratedWholeAot {\n\
         namespace a32 = sm3dl::recomp::a32;\n\n",
    );
    for entry in &callees {
        if let Some(sym) = function_symbols.get(entry) {
            let _ = writeln!(
                out,
                "Sm3dlWholeAotFlow Execute_{sym}(\n\
                 \x20   Sm3dlWholeAotFrame& frame, Sm3dlWholeAotContext& context,\n\
                 \x20   Sm3dlAotArchitecturalState& state,\n\
                 \x20   uint32_t entryPc);"
            );
        }
    }
    out.push('\n');
    for b in bodies {
        out.push_str(&b);
    }
    out.push_str("} // namespace Sm3dlNativeGame::GeneratedWholeAot\n");
    Ok((out, folded))
}

/// Render portable C++20 `sm3dl_whole_aot_generated.cpp` containing inline
/// `kDispatchEntries`, `kDispatchPageOffsets`, and `kEntryPoints` (no ELF64 `.o` required).
pub fn render_portable_cpp_registry_source(
    functions: &[IrFunction],
    data: &DispatchTableData,
    native_vfp: bool,
) -> String {
    let fn_symbols: HashMap<u32, &str> = functions
        .iter()
        .map(|f| (f.entry, f.symbol.as_str()))
        .collect();
    let mut out = String::with_capacity(data.entries.len() * 72 + 8192);
    out.push_str(
        "#include \"sm3dl_whole_aot_generated.h\"\n\
         #include \"sm3dl_whole_aot_generated_internal.h\"\n\
         #include \"sm3dl_native_a32_memory.h\"\n\n\
         #include <algorithm>\n\
         #include <array>\n\
         #include <atomic>\n\n\
         namespace Sm3dlNativeGame {\n\
         namespace a32 = sm3dl::recomp::a32;\n\n\
         namespace GeneratedWholeAot {\n\n",
    );
    for f in functions {
        let _ = writeln!(
            out,
            "Sm3dlWholeAotFlow Execute_{}(\n\
             \x20   Sm3dlWholeAotFrame& frame, Sm3dlWholeAotContext& context,\n\
             \x20   Sm3dlAotArchitecturalState& state,\n\
             \x20   uint32_t entryPc);",
            f.symbol
        );
    }
    let _ = writeln!(
        out,
        "\nusing Function = Sm3dlWholeAotFlow (*)(\n\
         \x20   Sm3dlWholeAotFrame&, Sm3dlWholeAotContext&,\n\
         \x20   Sm3dlAotArchitecturalState&, uint32_t);\n\
         struct DispatchEntry {{\n\
         \x20   uint32_t Pc;\n\
         \x20   uint32_t OwnerEntry;\n\
         \x20   Function Execute;\n\
         }};\n\n\
         constexpr std::array<DispatchEntry, {}> kDispatchEntries{{{{",
        data.entries.len()
    );
    for &(pc, owner) in &data.entries {
        let sym = fn_symbols[&owner];
        let _ = writeln!(out, "    {{0x{pc:08X}U, 0x{owner:08X}U, Execute_{sym}}},");
    }
    out.push_str("}};\n\n");
    let _ = writeln!(out, "constexpr uint32_t kDispatchPageShift = {}U;", data.page_shift);
    let _ = writeln!(out, "constexpr uint32_t kDispatchBasePage = 0x{:08X}U;", data.base_page);
    let _ = writeln!(out, "constexpr uint32_t kDispatchLastPage = 0x{:08X}U;", data.last_page);
    let _ = writeln!(
        out,
        "constexpr std::array<uint32_t, {}> kDispatchPageOffsets{{{{",
        data.page_offsets.len()
    );
    for chunk in data.page_offsets.chunks(16) {
        out.push_str("    ");
        for (i, off) in chunk.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{off}U");
        }
        out.push_str(",\n");
    }
    out.push_str(
        "}};\n\n\
         const DispatchEntry* SearchDispatchEntry(uint32_t pc) noexcept {\n\
         \x20   if (kDispatchEntries.empty()) return nullptr;\n\
         \x20   const uint32_t page = pc >> kDispatchPageShift;\n\
         \x20   if (page < kDispatchBasePage || page > kDispatchLastPage) return nullptr;\n\
         \x20   const size_t pageIndex = page - kDispatchBasePage;\n\
         \x20   const auto begin = kDispatchEntries.begin() + kDispatchPageOffsets[pageIndex];\n\
         \x20   const auto end = kDispatchEntries.begin() + kDispatchPageOffsets[pageIndex + 1U];\n\
         \x20   const auto found = std::lower_bound(\n\
         \x20       begin, end, pc,\n\
         \x20       [](const DispatchEntry& entry, uint32_t target) { return entry.Pc < target; });\n\
         \x20   return found != end && found->Pc == pc ? &*found : nullptr;\n\
         }\n\n\
         constexpr uint32_t kDispatchCacheSetBits = 11U;\n\
         struct alignas(16) DispatchCacheSet {\n\
         \x20   std::atomic<uint64_t> Way[2];\n\
         };\n\
         std::array<DispatchCacheSet, size_t{1} << kDispatchCacheSetBits> gDispatchCache{};\n\n\
         const DispatchEntry* FindDispatchEntry(uint32_t pc) noexcept {\n\
         \x20   DispatchCacheSet& set = gDispatchCache[\n\
         \x20       static_cast<uint32_t>(pc * 0x9E3779B1U) >> (32U - kDispatchCacheSetBits)];\n\
         \x20   const uint64_t first = set.Way[0].load(std::memory_order_relaxed);\n\
         \x20   if (pc != 0U && static_cast<uint32_t>(first >> 32U) == pc) {\n\
         \x20       const uint32_t index = static_cast<uint32_t>(first);\n\
         \x20       return index != 0U ? &kDispatchEntries[index - 1U] : nullptr;\n\
         \x20   }\n\
         \x20   const uint64_t second = set.Way[1].load(std::memory_order_relaxed);\n\
         \x20   if (pc != 0U && static_cast<uint32_t>(second >> 32U) == pc) {\n\
         \x20       const uint32_t index = static_cast<uint32_t>(second);\n\
         \x20       return index != 0U ? &kDispatchEntries[index - 1U] : nullptr;\n\
         \x20   }\n\
         \x20   const DispatchEntry* entry = SearchDispatchEntry(pc);\n\
         \x20   const uint64_t index = entry != nullptr\n\
         \x20       ? static_cast<uint64_t>(entry - kDispatchEntries.data()) + 1U : 0U;\n\
         \x20   set.Way[1].store(first, std::memory_order_relaxed);\n\
         \x20   set.Way[0].store((static_cast<uint64_t>(pc) << 32U) | index, std::memory_order_relaxed);\n\
         \x20   return entry;\n\
         }\n\n\
         Sm3dlWholeAotFlow ExecuteSm3dlWholeAotIndirect(\n\
         \x20   uint32_t pc, Sm3dlWholeAotFrame& frame,\n\
         \x20   Sm3dlWholeAotContext& context, Sm3dlAotArchitecturalState& state) {\n\
         \x20   const DispatchEntry* entry = FindDispatchEntry(pc);\n\
         \x20   if (entry == nullptr) return Sm3dlAotCallExternal(context, pc, frame, state);\n\
         \x20   SM3DL_AOT_STAT(context.Stats.ResolvedIndirectCalls);\n\
         \x20   return entry->Execute(frame, context, state, pc);\n\
         }\n\n\
         Sm3dlWholeAotFlow ExecuteSm3dlWholeAotTailIndirect(\n\
         \x20   uint32_t pc, Sm3dlWholeAotFrame& frame,\n\
         \x20   Sm3dlWholeAotContext& context, Sm3dlAotArchitecturalState& state) {\n\
         \x20   const DispatchEntry* entry = FindDispatchEntry(pc);\n\
         \x20   if (entry == nullptr || entry->OwnerEntry != pc) return Sm3dlAotBranch(pc);\n\
         \x20   SM3DL_AOT_STAT(context.Stats.ResolvedIndirectCalls);\n\
         \x20   return entry->Execute(frame, context, state, pc);\n\
         }\n\n\
         } // namespace GeneratedWholeAot\n\n\
         namespace {\n",
    );
    let _ = write!(out, "constexpr std::array<uint32_t, {}> kEntryPoints{{", data.entries.len());
    for (i, &(pc, _)) in data.entries.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "0x{pc:08X}U");
    }
    out.push_str(
        "};\n} // namespace\n\n\
         std::span<const uint32_t> Sm3dlWholeAotEntryPoints() noexcept {\n\
         \x20   return kEntryPoints;\n\
         }\n\n\
         bool ExecuteSm3dlWholeAotFunction(\n\
         \x20   uint32_t pc, a32::GuestState& state, NativeA32Memory& memory,\n\
         \x20   a32::ExecutionResult* result, Sm3dlWholeAotStats* stats,\n\
         \x20   Sm3dlWholeAotExternalCall externalCall, uint32_t blockBudget,\n\
         \x20   uint32_t* blocksConsumed, a32::BlockEntryCallback blockEntry,\n\
         \x20   void* blockEntryUser, const uint32_t* blockEntryPcs,\n\
         \x20   size_t blockEntryPcCount,\n\
         \x20   const Sm3dlAotBlockEntryFilter* blockEntryFilter,\n\
         \x20   bool skipFirstBlockEntry, uint32_t stopPc) {\n\
         \x20   if (result == nullptr || stats == nullptr || blockBudget == 0U) return false;\n\
         \x20   if (blocksConsumed != nullptr) *blocksConsumed = 0U;\n\
         \x20   const GeneratedWholeAot::DispatchEntry* entry =\n\
         \x20       GeneratedWholeAot::FindDispatchEntry(pc);\n\
         \x20   if (entry == nullptr) return false;\n\
         \x20   Sm3dlWholeAotFrame frame(state);\n\
         \x20   Sm3dlAotArchitecturalState promotedState(state);\n\
         \x20   Sm3dlWholeAotContext context{\n\
         \x20       memory, memory, *stats, externalCall, blockEntry, blockEntryUser,\n\
         \x20       blockEntryPcs, blockEntryPcCount, blockEntryFilter,\n\
         \x20       skipFirstBlockEntry, blockBudget};\n\
         \x20   Sm3dlWholeAotFlow flow{};\n\
         \x20   a32::GuestState observableExitState{};\n\
         \x20   bool restoreObservableExitState = false;\n\
         \x20   try {\n\
         \x20       Sm3dlWholeAotExecutionScope executionScope;\n",
    );
    if native_vfp {
        out.push_str("        Sm3dlGuestFpScope guestFpScope(state.fpscr);\n");
    }
    out.push_str(
        "        flow = entry->Execute(frame, context, promotedState, pc);\n\
         \x20       while ((flow.Kind == Sm3dlWholeAotFlowKind::Returned ||\n\
         \x20               flow.Kind == Sm3dlWholeAotFlowKind::Branch) &&\n\
         \x20              flow.Pc != stopPc && context.BlocksRemaining != 0U) {\n\
         \x20           entry = GeneratedWholeAot::FindDispatchEntry(flow.Pc);\n\
         \x20           if (entry == nullptr) break;\n\
         \x20           flow = entry->Execute(frame, context, promotedState, flow.Pc);\n\
         \x20       }\n\
         \x20   } catch (const Sm3dlWholeAotObservableExit& exit) {\n\
         \x20       restoreObservableExitState =\n\
         \x20           Sm3dlWholeAotTakeObservableExitSnapshot(exit.Pc, &observableExitState);\n\
         \x20       flow = Sm3dlAotBranch(exit.Pc);\n\
         \x20   }\n\
         \x20   promotedState.Flush(0x7FFFU, true);\n\
         \x20   if (restoreObservableExitState) state = observableExitState;\n\
         \x20   ++stats->Calls;\n\
         \x20   state.r[15] = flow.Pc;\n\
         \x20   if (blocksConsumed != nullptr) {\n\
         \x20       *blocksConsumed = context.BlocksConsumed() != 0U ? context.BlocksConsumed() : 1U;\n\
         \x20   }\n\
         \x20   switch (flow.Kind) {\n\
         \x20   case Sm3dlWholeAotFlowKind::Returned:\n\
         \x20   case Sm3dlWholeAotFlowKind::Branch:\n\
         \x20       *result = {a32::ExitKind::Branch, flow.Pc, a32::FallbackReason::None, 0U};\n\
         \x20       return true;\n\
         \x20   case Sm3dlWholeAotFlowKind::Svc:\n\
         \x20       *result = {a32::ExitKind::Svc, flow.Pc, a32::FallbackReason::None, flow.Detail};\n\
         \x20       return true;\n\
         \x20   case Sm3dlWholeAotFlowKind::BlockLimit:\n\
         \x20       *result = {a32::ExitKind::BlockLimit, flow.Pc, a32::FallbackReason::None, context.BlocksConsumed()};\n\
         \x20       return true;\n\
         \x20   case Sm3dlWholeAotFlowKind::MemoryFault:\n\
         \x20       *result = {a32::ExitKind::MemoryFault, flow.Pc, a32::FallbackReason::None, flow.Detail};\n\
         \x20       return true;\n\
         \x20   case Sm3dlWholeAotFlowKind::Unsupported:\n\
         \x20       ++stats->UnsupportedExits;\n\
         \x20       *result = {a32::ExitKind::Unsupported, flow.Pc, a32::FallbackReason::Unsupported, flow.Detail};\n\
         \x20       return true;\n\
         \x20   }\n\
         \x20   return false;\n\
         }\n\n\
         } // namespace Sm3dlNativeGame\n",
    );
    out
}

/// Compile an entire program into portable C++20 shards (`sm3dl_whole_aot_shard_XX.cpp`)
/// plus `sm3dl_whole_aot_generated.{h,_internal.h,.cpp}` and `whole_aot_cpp_manifest.json`.
pub fn compile_program_to_cpp_dir(
    functions: &[IrFunction],
    external_entries: &[u32],
    code_bytes: &[u8],
    program_sha256: &str,
    selection_sha256: &str,
    out_dir: &Path,
    opts: &CppCompileOptions,
) -> Result<CppCompileOutput, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("create out_dir {}: {e}", out_dir.display()))?;

    let function_symbols: HashMap<u32, String> =
        functions.iter().map(|f| (f.entry, f.symbol.clone())).collect();
    let external_set: HashSet<u32> = external_entries.iter().copied().collect();

    let lit_img = if opts.fold_literals && !code_bytes.is_empty() {
        Some(LiteralImage::with_excluded(
            opts.code_base,
            code_bytes,
            opts.excluded_literal_ranges.clone(),
        ))
    } else {
        None
    };

    let callee_flags = compute_interprocedural_flags(functions, &external_set, opts.block_entry_hooks);
    let dispatch_data = build_dispatch_table_data(functions);

    let shard_count = opts.shard_count.max(1);
    let buckets = partition_shards(functions, shard_count);

    let mut order: Vec<usize> = (0..shard_count).collect();
    order.sort_by(|&a, &b| {
        let wa: usize = buckets[a].iter().map(|&i| functions[i].insn_count()).sum();
        let wb: usize = buckets[b].iter().map(|&i| functions[i].insn_count()).sum();
        wb.cmp(&wa).then_with(|| a.cmp(&b))
    });

    let num_workers = opts.jobs.max(1).min(shard_count);
    let next_task = AtomicUsize::new(0);
    let mut shard_results: Vec<Option<Result<(String, HashSet<u32>), String>>> =
        (0..shard_count).map(|_| None).collect();

    if num_workers == 1 {
        for &sidx in &order {
            shard_results[sidx] = Some(render_shard_cpp(
                functions,
                &buckets[sidx],
                &function_symbols,
                &external_set,
                lit_img.as_ref(),
                Some(&callee_flags),
                opts,
            ));
        }
    } else {
        let slot_mutexes: Vec<std::sync::Mutex<Option<Result<(String, HashSet<u32>), String>>>> =
            (0..shard_count).map(|_| std::sync::Mutex::new(None)).collect();
        std::thread::scope(|scope| {
            let order_ref = &order;
            let buckets_ref = &buckets;
            let syms_ref = &function_symbols;
            let ext_ref = &external_set;
            let lit_ref = lit_img.as_ref();
            let cf_ref = Some(&callee_flags);
            let next_ref = &next_task;
            let slots_ref = &slot_mutexes;
            for _ in 0..num_workers {
                scope.spawn(move || loop {
                    let pos = next_ref.fetch_add(1, Ordering::Relaxed);
                    if pos >= order_ref.len() {
                        break;
                    }
                    let sidx = order_ref[pos];
                    let res = render_shard_cpp(
                        functions,
                        &buckets_ref[sidx],
                        syms_ref,
                        ext_ref,
                        lit_ref,
                        cf_ref,
                        opts,
                    );
                    *slots_ref[sidx].lock().unwrap() = Some(res);
                });
            }
        });
        for (i, m) in slot_mutexes.into_iter().enumerate() {
            shard_results[i] = m.into_inner().unwrap();
        }
    }

    let mut file_hashes: BTreeMap<String, String> = BTreeMap::new();
    let mut shard_records: Vec<ShardManifestRecord> = Vec::with_capacity(shard_count);
    let mut shard_files: Vec<PathBuf> = Vec::with_capacity(shard_count);
    let mut total_cpp_bytes = 0usize;
    let mut folded_set: HashSet<u32> = HashSet::new();
    let mut total_instructions = 0usize;

    let width = shard_count.saturating_sub(1).to_string().len().max(2);
    let mut written_names: HashSet<String> = HashSet::with_capacity(shard_count);

    for sidx in 0..shard_count {
        let (cpp_text, folded) = shard_results[sidx].take().unwrap()?;
        let fname = format!("sm3dl_whole_aot_shard_{sidx:0width$}.cpp");
        let fpath = out_dir.join(&fname);
        write_if_changed(&fpath, cpp_text.as_bytes())?;
        written_names.insert(fname.clone());
        file_hashes.insert(fname.clone(), sha256_hex(cpp_text.as_bytes()));
        total_cpp_bytes += cpp_text.len();
        folded_set.extend(folded);

        let entries: Vec<u32> = buckets[sidx].iter().map(|&i| functions[i].entry).collect();
        let insns: usize = buckets[sidx].iter().map(|&i| functions[i].insn_count()).sum();
        total_instructions += insns;
        shard_records.push(ShardManifestRecord {
            file: fname,
            entries,
            instructions: insns,
        });
        shard_files.push(fpath);
    }

    // Remove any stale .o/.S/.cpp shards (including different shard-count widths) from previous runs.
    if let Ok(rd) = fs::read_dir(out_dir) {
        for ent in rd.flatten() {
            let name = ent.file_name();
            let Some(ns) = name.to_str() else { continue };
            if ns.starts_with("sm3dl_whole_aot_shard_") && !written_names.contains(ns) {
                let _ = fs::remove_file(ent.path());
            }
        }
    }

    let header_src = render_header();
    let internal_src = render_internal_header();
    let registry_src = render_portable_cpp_registry_source(functions, &dispatch_data, opts.native_vfp_aarch64);

    write_if_changed(&out_dir.join(HEADER_NAME), header_src.as_bytes())?;
    write_if_changed(&out_dir.join(INTERNAL_HEADER_NAME), internal_src.as_bytes())?;
    write_if_changed(&out_dir.join(SOURCE_NAME), registry_src.as_bytes())?;

    file_hashes.insert(HEADER_NAME.to_string(), sha256_hex(header_src.as_bytes()));
    file_hashes.insert(INTERNAL_HEADER_NAME.to_string(), sha256_hex(internal_src.as_bytes()));
    file_hashes.insert(SOURCE_NAME.to_string(), sha256_hex(registry_src.as_bytes()));

    let code_sha256 = if code_bytes.is_empty() {
        String::new()
    } else {
        sha256_hex(code_bytes)
    };
    let manifest_json = render_manifest_json(
        program_sha256,
        selection_sha256,
        &code_sha256,
        shard_count,
        &shard_records,
        functions,
        external_entries,
        &file_hashes,
        false,
        false,
    );
    write_if_changed(&out_dir.join(MANIFEST_NAME), manifest_json.as_bytes())?;

    Ok(CppCompileOutput {
        shard_files,
        total_functions: functions.len(),
        total_instructions,
        total_cpp_bytes,
        folded_literals: folded_set.len(),
    })
}

fn write_if_changed(path: &Path, data: &[u8]) -> Result<(), String> {
    if let Ok(existing) = fs::read(path) {
        if existing == data {
            return Ok(());
        }
    }
    fs::write(path, data).map_err(|e| format!("write {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::IrEdge;

    #[test]
    fn test_cpp_flag_mask_mapping() {
        assert_eq!(cpp_flag_mask(FLAG_N), 8);
        assert_eq!(cpp_flag_mask(FLAG_Z), 4);
        assert_eq!(cpp_flag_mask(FLAG_C), 2);
        assert_eq!(cpp_flag_mask(FLAG_V), 1);
        assert_eq!(cpp_flag_mask(FLAG_NZCV), 0xF);
    }

    #[test]
    fn test_emit_minimal_cpp_function() {
        let leaf = IrFunction {
            name: "fn_00100000".into(),
            symbol: "fn_00100000_00100000".into(),
            entry: 0x0010_0000,
            blocks: vec![IrBlock {
                pc: 0x0010_0000,
                end_pc: 0x0010_0008,
                insns: vec![
                    IrInsn { pc: 0x0010_0000, raw: 0xE290_0001 }, // adds r0, r0, #1
                    IrInsn { pc: 0x0010_0004, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    site: 0x0010_0004,
                    target: None,
                    has_cond: false,
                }],
            }],
            resume_entries: vec![0x0010_0000],
            dispatch_entries: vec![0x0010_0000],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let funcs = vec![leaf];
        let syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let exts = HashSet::new();
        let (cpp, folded) = render_shard_cpp(
            &funcs,
            &[0],
            &syms,
            &exts,
            None,
            None,
            &CppCompileOptions::default(),
        )
        .unwrap();
        assert!(folded.is_empty());
        assert!(cpp.contains("Sm3dlWholeAotFlow Execute_fn_00100000_00100000("));
        assert!(cpp.contains("Sm3dlAotSetAddFlags("));
        assert!(cpp.contains("Sm3dlAotReturned("));
    }
}
