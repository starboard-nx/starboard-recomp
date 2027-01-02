//! Exact ABI constants, struct offsets, symbol mangling, and register pools
//! matching `sm3dl_whole_aot_asm_helpers.cpp` `static_assert`s and
//! `whole_aot_aarch64_asm.py`.

use std::collections::HashMap;

// Mangled C++ symbols in sm3dl_whole_aot_generated.cpp (shared by static & plugin builds).
pub const MANGLED_INDIRECT: &str =
    "_ZN15Sm3dlNativeGame17GeneratedWholeAot28ExecuteSm3dlWholeAotIndirect\
EjRNS_18Sm3dlWholeAotFrameERNS_20Sm3dlWholeAotContextERNS_26Sm3dlAotArchitecturalStateE";

pub const MANGLED_TAIL_INDIRECT: &str =
    "_ZN15Sm3dlNativeGame17GeneratedWholeAot32ExecuteSm3dlWholeAotTailIndirect\
EjRNS_18Sm3dlWholeAotFrameERNS_20Sm3dlWholeAotContextERNS_26Sm3dlAotArchitecturalStateE";

// Exact byte offsets verified at compile time by static_assert in
// tools/sm3dl/native_game_runtime/sm3dl_whole_aot_asm_helpers.cpp.
pub const OFF_STATE_R: u32 = 0;
pub const OFF_STATE_FLAG_N: u32 = 60;
pub const OFF_STATE_FLAG_Z: u32 = 61;
pub const OFF_STATE_FLAG_C: u32 = 62;
pub const OFF_STATE_FLAG_V: u32 = 63;
pub const OFF_STATE_PRESERVED_CPSR: u32 = 72;

// ABI-v4 unified Sm3dlAotRunState offsets (x21 base, sizeof == 256).
// GuestState occupies +0..+223 (exact same offsets as v3 [x23, #off] for r[0..14],
// fpscr, tpidr, vfp[0..31], exclusive_*).
pub const OFF_V4_STATE_FLAG_N: u32 = 224;
pub const OFF_V4_STATE_FLAG_Z: u32 = 225;
pub const OFF_V4_STATE_FLAG_C: u32 = 226;
pub const OFF_V4_STATE_FLAG_V: u32 = 227;
pub const OFF_V4_STATE_PRESERVED_CPSR: u32 = 232;
pub const OFF_V4_RUNSTATE_CTX: u32 = 240;
pub const OFF_V4_RUNSTATE_WRITE_TABLE: u32 = 248;

// Sm3dlRustAotPluginV1::Flags capability bits.
pub const RUST_AOT_FLAG_NATIVE_VFP: u32 = 1 << 0;
pub const RUST_AOT_FLAG_SAMPLE_PROFILE: u32 = 1 << 1;
pub const RUST_AOT_FLAG_NO_ENTRY_POINTS_ARRAY: u32 = 1 << 2;
pub const RUST_AOT_FLAG_FLAT_WRITE_1G: u32 = 1 << 3;

pub const OFF_CTX_MEMORY: u32 = 0;
pub const OFF_CTX_STATS: u32 = 16;
pub const OFF_STATS_DIRECT_CALLS: u32 = 8;
pub const OFF_STATS_SVC_EXITS: u32 = 40;
pub const OFF_STATS_BLOCK_LIMIT_EXITS: u32 = 48;
pub const OFF_STATS_MEMORY_FAULTS: u32 = 56;
pub const OFF_CTX_BLOCKS_REM: u32 = 76;
pub const OFF_CTX_BLOCK_GATE: u32 = 88;

pub const OFF_GUEST_FPSCR: u32 = 68;
pub const OFF_GUEST_TPIDR: u32 = 72;
pub const OFF_GUEST_VFP: u32 = 76;
pub const OFF_GUEST_EXCL_ADDR: u32 = 204;
pub const OFF_GUEST_EXCL_TOKEN: u32 = 208;
pub const OFF_GUEST_EXCL_SIZE: u32 = 216;
pub const OFF_GUEST_EXCL_VALID: u32 = 217;

// NativeA32Memory fast-path layout (WriteObservationAbiVersion == 3, sizeof == 33248).
pub const OFF_MEM_RANGE_GEN: i32 = 56;
pub const OFF_MEM_RANGE_GEN_BIAS: i32 = 64;
pub const OFF_MEM_VERSIONS_VALID: i32 = 72;
pub const OFF_MEM_FLAT_READ: i32 = 80;
pub const OFF_MEM_FAST_GROUPS: i32 = 88;

// Signed unscaled offsets from x22 = &context.Memory.mFastPageGroups[0] (in [-256, 255]).
pub const OFF_MEM_REL_RANGE_GEN: i32 = OFF_MEM_RANGE_GEN - OFF_MEM_FAST_GROUPS; // -32
pub const OFF_MEM_REL_RANGE_GEN_BIAS: i32 = OFF_MEM_RANGE_GEN_BIAS - OFF_MEM_FAST_GROUPS; // -24
pub const OFF_MEM_REL_VERSIONS_VALID: i32 = OFF_MEM_VERSIONS_VALID - OFF_MEM_FAST_GROUPS; // -16
pub const OFF_MEM_REL_FLAT_READ: i32 = OFF_MEM_FLAT_READ - OFF_MEM_FAST_GROUPS; // -8

/// Callee-saved VFP promotion pool (`s8..s15`).
pub const VFP_PROMO_POOL: [u8; 8] = [8, 9, 10, 11, 12, 13, 14, 15];

/// Caller-saved VFP promotion pool (`s16..s31`, `s5..s7`).
pub const VFP_CALLER_SAVED_POOL: [u8; 19] = [
    16, 17, 18, 19, 20, 21, 22, 23,
    24, 25, 26, 27, 28, 29, 30, 31,
    5, 6, 7,
];

#[inline]
pub const fn is_callee_saved_vfp(reg: u8) -> bool {
    reg >= 8 && reg <= 15
}

#[inline]
pub const fn is_callee_saved_gpr(reg: u8) -> bool {
    reg >= 19 && reg <= 28
}

/// Itanium C++ ABI mangled name for
/// `Sm3dlWholeAotFlow Sm3dlNativeGame::GeneratedWholeAot::Execute_<symbol>(...)`.
pub fn mangle_execute_symbol(symbol: &str) -> String {
    let fn_name = format!("Execute_{symbol}");
    format!(
        "_ZN15Sm3dlNativeGame17GeneratedWholeAot{}{}\
ERNS_18Sm3dlWholeAotFrameERNS_20Sm3dlWholeAotContextERNS_26Sm3dlAotArchitecturalStateEj",
        fn_name.len(),
        fn_name
    )
}

/// Internal hidden fast-ABI entry point symbol (`sm3dl_afast_XXXXXXXX`).
pub fn fast_execute_symbol(entry_pc: u32) -> String {
    format!("sm3dl_afast_{entry_pc:08x}")
}

/// Matches `Sm3dlAotBlockEntryFilter::BitIndex(pc)` exactly.
#[inline]
pub const fn bit_index_for_pc(pc: u32) -> (u32, u8) {
    let insn_idx = pc >> 2;
    let hashed = insn_idx.wrapping_mul(2654435761);
    let bit = hashed >> 20;
    ((bit >> 6) * 8, (bit & 63) as u8)
}

#[inline]
pub const fn ror32(val: u32, amt: u32) -> u32 {
    val.rotate_right(amt & 31)
}

#[inline]
pub const fn branch_target(pc: u32, raw: u32) -> u32 {
    let disp = ((raw & 0x00FF_FFFF) as i32) << 8 >> 8;
    pc.wrapping_add(8).wrapping_add((disp << 2) as u32)
}

#[inline]
pub const fn is_prefetch(raw: u32) -> bool {
    (raw & 0xFF30_F000) == 0xF510_F000
        || (raw & 0xFF30_F010) == 0xF710_F000
        || (raw & 0xFF70_F000) == 0xF450_F000
        || (raw & 0xFF70_F010) == 0xF650_F000
}

/// Known native-override external function ABI access summary.
/// Passed in by the game-specific CLI so `starboard_arm32_to_a64` remains
/// 100% game-agnostic and reusable across all 3DS ports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExternalAccess {
    pub in_gpr_mask: u16,
    pub out_gpr_mask: u16,
    pub in_flags: bool,
    pub out_flags: bool,
    pub touches_vfp: bool,
}

/// SHA-256 of the `code.bin` the built-in SM3DL tables below describe
/// (Super Mario 3D Land, Europe v0, CTR-P-AREP).
pub const SM3DL_EU_V0_CODE_SHA256: &str =
    "e1d7e188ff88467df776c17cec45c44857fadf5b699944baa8cddcae7d939e64";

/// SHA-256 of Super Mario 3D Land, Japan v0 (CTR-P-AREJ): Europe v0 with three
/// words changed (the region string at 0x100698 and the title ID at 0x11AB80 and
/// 0x11B994), so every address the built-in tables name is the same.
pub const SM3DL_JP_V0_CODE_SHA256: &str =
    "885dcaed5994076732b1f99e452a6f06493c23464ae0509ebbf44b8c6fd614a7";

/// SHA-256 of Super Mario 3D Land, North America v3 (CTR-P-AREE, title version
/// 0.3.0): the same segment layout as Europe v0 with the text 8 bytes shorter
/// before 0x1CF4C0, so every code address the built-in tables name is 8 lower;
/// the read-only data (0x3CC430) is where it is in Europe v0.
pub const SM3DL_US_V3_CODE_SHA256: &str =
    "c705711154b1c514d7a0b5d133fabff42834110b198bd4cf86397d0d1c1597e9";

/// SHA-256 of Super Mario 3D Land, Korea (CTR-P-AREK, title 0004000000089D00).
pub const SM3DL_KR_V0_CODE_SHA256: &str =
    "820940dc19b86f8d47515973d9f1484c4efc0571a729c294e85b53e5097fda56";

/// SHA-256 of Super Mario 3D Land, Taiwan (CTR-P-AREW, title 0004000000089E00).
pub const SM3DL_TW_V0_CODE_SHA256: &str =
    "6207415ee0c6d2dff53d65b39cc2b05318a3b25e62e39639ab2a7243d96357f0";

/// SHA-256 of Super Mario 3D Land, China (CTR-N-JREC, title 0004000000089F00).
pub const SM3DL_CN_CODE_SHA256: &str =
    "11ca2f6fa7e8b9553737830899787e7236f4fdbf8b96ed03c99fbe6a8939b37d";

/// The external-access table and excluded literal ranges to use when no
/// `starboard-game.json` is given: SM3DL's built-in tables when `code` matches
/// a known SM3DL `code.bin` SHA-256, and `None` for empty or unrecognized `code`.
/// The tables name SM3DL guest addresses: on another game's code they would
/// mark unrelated functions external and keep unrelated words out of literal
/// folding.
pub fn builtin_title_tables_for_code(
    code: &[u8],
) -> Option<(HashMap<u32, ExternalAccess>, Vec<(u32, u32)>)> {
    if code.is_empty() {
        return None;
    }
    builtin_title_tables_for_sha256(&starboard_arm32::sha256::sha256_hex(code))
}

/// The built-in tables for the code.bin with this SHA-256 (hex): Europe and
/// Japan share one set, North America has its own, and Korea/Taiwan/China share one
/// set; None for other code.
pub fn builtin_title_tables_for_sha256(
    code_sha256_hex: &str,
) -> Option<(HashMap<u32, ExternalAccess>, Vec<(u32, u32)>)> {
    let is = |known: &str| code_sha256_hex.eq_ignore_ascii_case(known);
    if is(SM3DL_EU_V0_CODE_SHA256) || is(SM3DL_JP_V0_CODE_SHA256) {
        Some((sm3dl_default_external_access(), sm3dl_default_excluded_literal_ranges()))
    } else if is(SM3DL_US_V3_CODE_SHA256) {
        Some((sm3dl_us_v3_external_access(), sm3dl_us_v3_excluded_literal_ranges()))
    } else if is(SM3DL_KR_V0_CODE_SHA256) || is(SM3DL_TW_V0_CODE_SHA256)
        || is(SM3DL_CN_CODE_SHA256)
    {
        Some((sm3dl_kr_tw_external_access(), sm3dl_kr_tw_excluded_literal_ranges()))
    } else {
        None
    }
}

/// Korea (CTR-P-AREK), Taiwan (CTR-P-AREW) and China (CTR-N-JREC) native override access table.
pub fn sm3dl_kr_tw_external_access() -> HashMap<u32, ExternalAccess> {
    let mut m = HashMap::new();
    // AeabiF2ulz
    m.insert(0x003A_0094, ExternalAccess {
        in_gpr_mask: 0x4001, out_gpr_mask: 0x0003,
        in_flags: false, out_flags: false, touches_vfp: false,
    });
    m
}

/// Korea (CTR-P-AREK), Taiwan (CTR-P-AREW) and China (CTR-N-JREC) excluded literal ranges.
pub fn sm3dl_kr_tw_excluded_literal_ranges() -> Vec<(u32, u32)> {
    Vec::new()
}

/// Whether built-in SM3DL tables describe the code with this SHA-256 (hex).
pub fn builtin_title_tables_apply(code_sha256_hex: &str) -> bool {
    builtin_title_tables_for_sha256(code_sha256_hex).is_some()
}

/// North America v3: the Europe v0 table with each function 8 bytes lower
/// (located by its instruction words; the same functions and register use).
pub fn sm3dl_us_v3_external_access() -> HashMap<u32, ExternalAccess> {
    sm3dl_default_external_access()
        .into_iter()
        .map(|(address, access)| (address - 8, access))
        .collect()
}

/// North America v3: the two host-written words in the text 8 bytes lower; the
/// read-only data word and the five addresses past the end of code.bin (dead in
/// both builds) unchanged.
pub fn sm3dl_us_v3_excluded_literal_ranges() -> Vec<(u32, u32)> {
    sm3dl_default_excluded_literal_ranges()
        .into_iter()
        .map(|(start, len)| match start {
            0x002F_0404 | 0x002F_0410 => (start - 8, len),
            _ => (start, len),
        })
        .collect()
}

/// Default SM3DL native override access table (matches `Sm3dlAotExternalStateAccessFor`).
pub fn sm3dl_default_external_access() -> HashMap<u32, ExternalAccess> {
    let mut m = HashMap::new();
    // PicaCommandWriterWriteRegisterRange
    m.insert(0x0030_7BD8, ExternalAccess {
        in_gpr_mask: 0x600F, out_gpr_mask: 0x0000,
        in_flags: false, out_flags: false, touches_vfp: false,
    });
    // Mtx3x4Multiply
    m.insert(0x0036_C174, ExternalAccess {
        in_gpr_mask: 0x4007, out_gpr_mask: 0x0006,
        in_flags: false, out_flags: false, touches_vfp: false,
    });
    // Mtx3x4CopyIfDistinct
    m.insert(0x0037_2224, ExternalAccess {
        in_gpr_mask: 0x4003, out_gpr_mask: 0x0000,
        in_flags: false, out_flags: false, touches_vfp: false,
    });
    // RVCT __aeabi_f2ulz (CtrLibraryNative::AeabiF2ulz): reads r0+lr, writes r0:r1, no flags/VFP.
    m.insert(0x003A_0D38, ExternalAccess {
        in_gpr_mask: 0x4001, out_gpr_mask: 0x0003,
        in_flags: false, out_flags: false, touches_vfp: false,
    });
    m
}

/// Default SM3DL host-written `.text` ranges that must never be literal-folded
/// (matches `whole_aot_cpp.py::HOST_WRITTEN_TEXT_RANGES`, as `(start, length)`).
pub fn sm3dl_default_excluded_literal_ranges() -> Vec<(u32, u32)> {
    vec![
        (0x003C_C430, 4),
        (0x0046_73BC, 4),
        (0x0046_7688, 4),
        (0x002F_0404, 4),
        (0x002F_0410, 4),
        (0x0044_262C, 4),
        (0x0044_264C, 4),
        (0x0042_D9F0, 4),
    ]
}

/// Exact match to `a32::VfpBinary64Supported` in `a32_vfp_binary64.cpp`.
#[inline]
pub const fn is_vfp_binary64_supported(raw: u32) -> bool {
    if (raw & 0xF000_0000) == 0xF000_0000 {
        return false;
    }
    if (raw & 0x0F00_0E10) != 0x0E00_0A00 {
        return false;
    }
    let ternary = raw & 0x0FB0_0F50;
    if matches!(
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

/// True if `raw` is a guarded binary32 or binary64 VFP arithmetic/compare/convert instruction.
#[inline]
pub const fn is_guarded_vfp_op(raw: u32, vfp_mode: u8) -> bool {
    if (raw & 0x0C00_0000) != 0x0C00_0000 || (raw & 0x0F00_0E10) != 0x0E00_0A00 {
        return false;
    }
    let unary = raw & 0x0FBF_0FD0;
    if unary == 0x0EB0_0AC0 || unary == 0x0EB1_0A40 {
        return true;
    }
    if matches!(unary, 0x0EB0_0BC0 | 0x0EB1_0B40) && (raw & ((1 << 22) | (1 << 5))) == 0 {
        return true; // VABS.F64 / VNEG.F64
    }
    if vfp_mode == 0 {
        return false;
    }
    if is_vfp_binary64_supported(raw) {
        return true;
    }
    if (raw & 0x0F00_0F10) != 0x0E00_0A00 {
        return false;
    }
    if matches!(
        unary,
        0x0EB8_0AC0
            | 0x0EB8_0A40
            | 0x0EBC_0AC0
            | 0x0EBD_0AC0
            | 0x0EB4_0A40
            | 0x0EB4_0AC0
            | 0x0EB1_0AC0
    ) {
        return true;
    }
    let ternary = raw & 0x0FB0_0F50;
    matches!(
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
    )
}

/// True when lowering `raw` as a non-control body emits zero instructions that
/// clobber hardware NZCV, touch w24, or branch to cold stubs.
pub const fn cond_body_preserves_nzcv(raw: u32) -> bool {
    if (raw & 0x0FF0_0000) == 0x0300_0000 || (raw & 0x0FF0_0000) == 0x0340_0000 {
        return true; // MOVW / MOVT
    }
    if (raw & 0x0FFF_0FFF) == 0x0E1D_0F70 {
        return true; // MRC TPIDRURW
    }
    // Media / Extensions handled inline without helpers or flags.
    if (raw & 0x0F00_0010) == 0x0600_0010 {
        let rev = raw & 0x0FFF_0FF0;
        if rev == 0x06BF_0F30 || rev == 0x06BF_0FB0 || rev == 0x06FF_0FB0 {
            return true;
        }
        let xt = raw & 0x0FF0_00F0;
        if xt == 0x06A0_0070 || xt == 0x06B0_0070 || xt == 0x06E0_0070 || xt == 0x06F0_0070 {
            return true;
        }
        let pkh = raw & 0x0FF0_0070;
        if pkh == 0x0680_0010 || pkh == 0x0680_0050 {
            return true;
        }
        return false;
    }
    // Zero-flag VFP register moves.
    let cp = (raw >> 8) & 0xF;
    if (raw & 0x0C00_0000) == 0x0C00_0000 && (cp == 10 || cp == 11) {
        let m = raw & 0x0FF0_0F7F;
        if m == 0x0E00_0A10 || m == 0x0E10_0A10 {
            return true;
        }
        if (raw & 0x0FBF_0ED0) == 0x0EB0_0A40 {
            return (raw & (1 << 8)) == 0 || (raw & ((1 << 22) | (1 << 5))) == 0;
        }
        let m2 = raw & 0x0FF0_0FD0;
        if m2 == 0x0C40_0B10 || m2 == 0x0C50_0B10 {
            let first_core = (raw >> 12) & 0xF;
            let second_core = (raw >> 16) & 0xF;
            let dbl_reg = (raw & 0xF) + (((raw >> 5) & 1) * 16);
            return first_core != 15 && second_core != 15 && dbl_reg < 16;
        }
        return false;
    }
    if (raw & 0x0C00_0000) == 0 {
        let op8 = (raw >> 20) & 0xFF;
        if ((raw >> 28) & 0xF) != 0xF && op8 >= 0x18 && op8 <= 0x1F && (raw & 0x0000_0FF0) == 0x0000_0F90 {
            return false;
        }
        if (raw & 0x0FBF_0FFF) == 0x010F_0000
            || (raw & 0x0FB0_FFF0) == 0x0120_F000
            || matches!(raw & 0x0FF0_00F0, 0x0100_0050 | 0x0120_0050 | 0x0140_0050 | 0x0160_0050)
        {
            return false;
        }
        if (raw & 0x0FFF_0FF0) == 0x016F_0F10 {
            return true; // CLZ
        }
        if matches!(raw & 0x0FF0_00F0, 0x0060_0090 | 0x0040_0090) {
            return true; // MLS / UMAAL
        }
        if matches!(raw & 0x0FE0_00F0, 0x0080_0090 | 0x00A0_0090 | 0x00C0_0090 | 0x00E0_0090) {
            return (raw & (1 << 20)) == 0;
        }
        if (raw & 0x0FC0_00F0) == 0x0000_0090 {
            return (raw & (1 << 20)) == 0;
        }
        if (raw & 0x0FF0_0090) == 0x0160_0080 {
            return true; // SMULxy
        }
        if matches!(raw & 0x0FF0_0090, 0x0100_0080 | 0x0120_0080 | 0x0140_0080) {
            return false;
        }
        if (raw & 0x0E00_0090) == 0x0000_0090 {
            return false;
        }
        if (raw & (1 << 20)) != 0 {
            return false;
        }
        let opcode = (raw >> 21) & 0xF;
        if opcode >= 0x5 && opcode <= 0xB {
            return false;
        }
        if (raw & (1 << 25)) != 0 {
            return true;
        }
        if (raw & (1 << 4)) != 0 {
            return false;
        }
        let shift_type = (raw >> 5) & 3;
        let amount = (raw >> 7) & 0x1F;
        if shift_type == 3 && amount == 0 {
            return false; // RRX
        }
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_title_tables_only_for_sm3dl_code() {
        assert!(builtin_title_tables_apply(SM3DL_EU_V0_CODE_SHA256));
        assert!(builtin_title_tables_apply(&SM3DL_EU_V0_CODE_SHA256.to_ascii_uppercase()));
        assert!(builtin_title_tables_apply(SM3DL_JP_V0_CODE_SHA256));
        assert_eq!(SM3DL_JP_V0_CODE_SHA256.len(), 64);
        // North America v3: its own tables, each code address 8 lower than Europe v0's.
        let (us_external, us_excluded) =
            builtin_title_tables_for_sha256(SM3DL_US_V3_CODE_SHA256).expect("US tables");
        let mut us_entries: Vec<u32> = us_external.keys().copied().collect();
        us_entries.sort_unstable();
        assert_eq!(us_entries, vec![0x0030_7BD0, 0x0036_C16C, 0x0037_221C, 0x003A_0D30]);
        assert_eq!(us_external[&0x0036_C16C], sm3dl_default_external_access()[&0x0036_C174]);
        assert!(us_excluded.contains(&(0x002F_03FC, 4)) && us_excluded.contains(&(0x002F_0408, 4)));
        assert!(us_excluded.contains(&(0x003C_C430, 4)));
        assert!(!us_excluded.contains(&(0x002F_0404, 4)));
        assert_eq!(us_excluded.len(), sm3dl_default_excluded_literal_ranges().len());
        assert!(builtin_title_tables_apply(SM3DL_KR_V0_CODE_SHA256));
        assert!(builtin_title_tables_apply(SM3DL_TW_V0_CODE_SHA256));
        let (kr_ext, kr_excl) = builtin_title_tables_for_sha256(SM3DL_KR_V0_CODE_SHA256).unwrap();
        let (tw_ext, tw_excl) = builtin_title_tables_for_sha256(SM3DL_TW_V0_CODE_SHA256).unwrap();
        let (cn_ext, cn_excl) = builtin_title_tables_for_sha256(SM3DL_CN_CODE_SHA256).unwrap();
        assert_eq!(kr_ext, cn_ext);
        assert_eq!(kr_excl, cn_excl);
        assert_eq!(kr_ext, tw_ext);
        assert!(kr_ext.contains_key(&0x003A_0094));
        assert!(kr_excl.is_empty() && tw_excl.is_empty());
        assert!(!builtin_title_tables_apply(
            "0000000000000000000000000000000000000000000000000000000000000000"
        ));
        assert!(!builtin_title_tables_apply(""));
        assert_eq!(SM3DL_EU_V0_CODE_SHA256.len(), 64);

        // Another game's code (any bytes that are not SM3DL's) gets no SM3DL addresses.
        let other_code: Vec<u8> = (0u32..4096).flat_map(|i| (0xE1A0_0000u32 | i).to_le_bytes()).collect();
        assert!(builtin_title_tables_for_code(&other_code).is_none());

        // Empty code must not silently fall back to SM3DL addresses.
        assert!(builtin_title_tables_for_code(&[]).is_none());
    }
}
