//! Zero-dependency AArch64 instruction encoder, DWARF `.eh_frame` builder,
//! ELF64 relocatable object (`.o`) writer, and fast `.S` assembler.
//!
//! Designed as a reusable code-generation backend for Starboard Switch ports
//! (3DS, Wii, and future static AOT recompilers).

pub mod builder;
pub mod eh_frame;
pub mod elf64;
pub mod encode;
pub mod et_dyn;
pub mod fxhash;
pub mod gas_parser;

pub use builder::{A64ObjectBuilder, CompiledObjectUnit, LabelId, SymId};
pub use et_dyn::{link_aarch64_et_dyn, LinkedEtDynStats};
pub use gas_parser::assemble_gas_to_elf64;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_basic_instructions_match_arm64_spec() {
        assert_eq!(encode::INSN_NOP, 0xD503_201F);
        assert_eq!(encode::enc_br_blr_ret(2, 30), 0xD65F_03C0); // ret
        assert_eq!(encode::enc_add_sub_imm(0, 0, 0, 0, 1, 42, false).unwrap(), 0x1100_A820); // add w0, w1, #42
        assert_eq!(encode::enc_logical_imm(0, 0, 9, 10, 0xFFF).unwrap(), 0x1200_2D49); // and w9, w10, #0xfff
        assert_eq!(encode::enc_move_wide(0, 2, 0, 0x1234, 0).unwrap(), 0x5282_4680); // movz w0, #0x1234
        assert_eq!(encode::enc_fp_2src(0, 2, 0, 1, 2), 0x1E22_2820); // fadd s0, s1, s2
    }

    #[test]
    fn assemble_gas_produces_valid_elf64_with_eh_frame() {
        let src = r#"
.section .text.sample,"ax",@progbits
.align 2
.globl sample_fn
.hidden sample_fn
.type sample_fn, %function
sample_fn:
    .cfi_startproc
    stp x29, x30, [sp, #-16]!
    .cfi_def_cfa_offset 16
    .cfi_offset x29, -16
    .cfi_offset x30, -8
    mov x29, sp
    cbz w0, .Lzero
    add w0, w0, #1
    b .Ldone
.Lzero:
    mov w0, #7
.Ldone:
    ldp x29, x30, [sp], #16
    .cfi_def_cfa_offset 0
    ret
    .cfi_endproc
.size sample_fn, .-sample_fn
"#;
        let elf = assemble_gas_to_elf64(src).expect("assemble");
        assert_eq!(&elf[0..4], b"\x7fELF");
        assert_eq!(elf[4], 2); // ELFCLASS64
        assert_eq!(elf[5], 1); // ELFDATA2LSB
        assert_eq!(u16::from_le_bytes([elf[16], elf[17]]), 1); // ET_REL
        assert_eq!(u16::from_le_bytes([elf[18], elf[19]]), 183); // EM_AARCH64
        // Verify .eh_frame section name appears in shstrtab
        assert!(elf.windows(b".eh_frame".len()).any(|w| w == b".eh_frame"));
        assert!(elf.windows(b"sample_fn".len()).any(|w| w == b"sample_fn"));
    }

    #[test]
    fn builder_resolves_intra_section_hidden_calls() {
        let mut b = A64ObjectBuilder::new();
        b.resolve_hidden_intra_section = true;
        b.switch_section(".text", elf64::SHF_ALLOC | elf64::SHF_EXECINSTR, 4);
        let callee = b.define_func_sym("callee", true);
        b.emit_u32(encode::enc_br_blr_ret(2, 30));
        b.end_sym_size(callee);

        let caller = b.define_func_sym("caller", true);
        b.bl_sym(callee);
        b.emit_u32(encode::enc_br_blr_ret(2, 30));
        b.end_sym_size(caller);

        let elf = b.finish_elf64().expect("finish");
        assert_eq!(&elf[0..4], b"\x7fELF");
        // No .rela.text should be needed because `bl callee` was resolved internally!
        assert!(!elf.windows(b".rela.text".len()).any(|w| w == b".rela.text"));
    }

    #[test]
    fn encode_extended_a64_instructions_and_relocs() {
        use encode::{ExtendKind, ShiftKind};
        // Exact ARM64 encodings for Batch AF & core runtime sequences:
        assert_eq!(
            encode::enc_logical_shifted(0, 2, 0, 9, 3, 3, ShiftKind::Lsr, 11).unwrap(),
            0x4A43_2C69 // eor w9, w3, w3, lsr #11
        );
        assert_eq!(
            encode::enc_bitfield(0, 2, 9, 9, 2, 12),
            0x5302_3129 // ubfx w9, w9, #2, #11
        );
        assert_eq!(
            encode::enc_logical_imm(0, 0, 11, 11, 0xFFFF_FFFE).unwrap(),
            0x121F_796B // and w11, w11, #0xfffffffe
        );
        assert_eq!(
            encode::enc_add_sub_extended(1, 0, 0, 16, 10, 11, ExtendKind::Sxtw, 0).unwrap(),
            0x8B2B_C150 // add x16, x10, w11, sxtw
        );
        assert_eq!(
            encode::enc_add_sub_extended(1, 0, 0, 13, 12, 6, ExtendKind::Uxtw, 2).unwrap(),
            0x8B26_498D // add x13, x12, w6, uxtw #2
        );
        assert_eq!(
            encode::enc_logical_imm(0, 0, 11, 11, 0x0101_0101).unwrap(),
            0x1200_C16B // and w11, w11, #0x01010101
        );
        assert_eq!(
            encode::enc_logical_imm(0, 0, 24, 24, 0xF000_0000).unwrap(),
            0x1204_0F18 // and w24, w24, #0xf0000000
        );

        // Verify .data.rel.ro + ABS64 relocation + ADRP/ADD_LO12 relocations emit valid ELF64
        let mut b = A64ObjectBuilder::new();
        b.switch_data_rel_ro();
        b.align(8);
        let tab = b.define_object_sym("test_table", true);
        let fn_sym = b.intern_sym("test_target");
        b.emit_abs64_sym(fn_sym, 0);
        b.end_sym_size(tab);

        b.switch_text();
        b.align(4);
        let f = b.define_func_sym("test_target", true);
        b.cfi_startproc();
        b.adrp_sym(10, tab);
        b.add_lo12_sym(10, 10, tab);
        b.emit_u32(encode::enc_br_blr_ret(2, 30));
        b.cfi_endproc();
        b.end_sym_size(f);

        let elf = b.finish_elf64().expect("finish");
        assert_eq!(&elf[0..4], b"\x7fELF");
        assert!(elf.windows(b".data.rel.ro".len()).any(|w| w == b".data.rel.ro"));
        assert!(elf.windows(b".rela.data.rel.ro".len()).any(|w| w == b".rela.data.rel.ro"));
        assert!(elf.windows(b".eh_frame".len()).any(|w| w == b".eh_frame"));
    }

    #[test]
    fn a_branch_to_the_next_instruction_becomes_a_nop() {
        let mut b = A64ObjectBuilder::new();
        let text = b.switch_text();
        let f = b.define_func_sym("f", true);
        let next = |b: &mut A64ObjectBuilder, emit: &dyn Fn(&mut A64ObjectBuilder, LabelId)| {
            let l = b.new_label();
            emit(b, l);
            b.bind(l);
        };
        next(&mut b, &|b, l| b.b_cond_lbl(1, l)); // 0x00 b.ne <next>
        next(&mut b, &|b, l| b.cbnz_lbl(0, 12, l)); // 0x04 cbnz w12, <next>
        next(&mut b, &|b, l| b.cbz_lbl(1, 3, l)); // 0x08 cbz x3, <next>
        next(&mut b, &|b, l| b.tbz_lbl(24, 0, l)); // 0x0C tbz w24, #0, <next>
        next(&mut b, &|b, l| b.tbnz_lbl(24, 1, l)); // 0x10 tbnz w24, #1, <next>
        next(&mut b, &|b, l| b.b_lbl(l)); // 0x14 b <next>
        next(&mut b, &|b, l| b.bl_lbl(l)); // 0x18 bl <next>: sets x30, stays
        next(&mut b, &|b, l| b.adr_lbl(9, l)); // 0x1C adr x9, <next>: stays
        let skip = b.new_label();
        b.b_cond_lbl(0, skip); // 0x20 b.eq +8: stays
        b.emit_u32(encode::INSN_NOP);
        b.bind(skip);
        b.emit_u32(encode::enc_br_blr_ret(2, 30));
        b.end_sym_size(f);
        let unit = b.into_compiled_unit().expect("unit");
        let data = &unit.sections[text].data;
        let word = |i: usize| u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
        for i in 0..6 {
            assert_eq!(word(i), encode::INSN_NOP, "word {i}");
        }
        assert_eq!(word(6), encode::enc_b(true, 1));
        assert_eq!(word(7), encode::enc_adr(false, 9, 4));
        assert_eq!(word(8), encode::enc_b_cond(0, 2));
    }

    #[test]
    fn link_et_dyn_multi_unit_plt_relocs_bss_and_eh_frame() {
        // Unit 0: hidden callee calling external host helper + referencing .bss symbol
        let mut u0 = A64ObjectBuilder::new();
        u0.switch_text();
        let ext_helper = u0.intern_sym("host_helper");
        let bss_cache = u0.intern_sym("g_cache");
        let callee = u0.define_func_sym("internal_callee", true);
        u0.cfi_startproc();
        u0.adrp_sym(10, bss_cache);
        u0.add_lo12_sym(10, 10, bss_cache);
        u0.bl_sym(ext_helper);
        u0.emit_u32(encode::enc_br_blr_ret(2, 30));
        u0.cfi_endproc();
        u0.end_sym_size(callee);
        let unit0 = u0.into_compiled_unit().expect("unit0");

        // Unit 1: exported query fn + descriptor in .data.rel.ro + RO offset table + .bss
        let mut u1 = A64ObjectBuilder::new();
        u1.switch_bss(64);
        let sym_cache = u1.define_object_sym("g_cache", true);
        u1.emit_zero_bytes(32768);
        u1.end_sym_size(sym_cache);

        u1.switch_rodata();
        u1.align(4);
        let sym_callee = u1.intern_sym("internal_callee");
        let sym_offsets = u1.define_object_sym("g_offsets", true);
        u1.emit_abs32_sym(sym_callee, 0);
        u1.end_sym_size(sym_offsets);

        u1.switch_data_rel_ro();
        u1.align(8);
        let sym_desc = u1.define_object_sym("g_desc", true);
        u1.emit_relative_base(0);
        u1.emit_abs64_sym(sym_offsets, 0);
        u1.emit_abs64_sym(sym_cache, 0);
        u1.end_sym_size(sym_desc);

        u1.switch_text();
        u1.align(4);
        let query = u1.define_func_sym("my_export_query", false);
        u1.cfi_startproc();
        u1.adrp_sym(0, sym_desc);
        u1.add_lo12_sym(0, 0, sym_desc);
        u1.bl_sym(sym_callee);
        u1.emit_u32(encode::enc_br_blr_ret(2, 30));
        u1.cfi_endproc();
        u1.end_sym_size(query);
        let unit1 = u1.into_compiled_unit().expect("unit1");

        let (so, stats) = link_aarch64_et_dyn(&[unit0, unit1]).expect("link et_dyn");
        assert_eq!(&so[0..4], b"\x7fELF");
        assert_eq!(so[4], 2); // ELFCLASS64
        assert_eq!(so[5], 1); // ELFDATA2LSB
        assert_eq!(u16::from_le_bytes([so[16], so[17]]), elf64::ET_DYN);
        assert_eq!(u16::from_le_bytes([so[18], so[19]]), elf64::EM_AARCH64);
        assert_eq!(stats.export_count, 1);
        assert_eq!(stats.import_count, 1);
        assert_eq!(stats.rela_dyn_count, 3); // base + offsets + cache
        assert_eq!(stats.rela_plt_count, 1); // host_helper
        assert!(stats.rw_mem_bytes >= stats.rw_file_bytes + 32768);
        assert!(stats.eh_frame_bytes >= 8);
        assert!(so.windows(b"my_export_query\0".len()).any(|w| w == b"my_export_query\0"));
        assert!(so.windows(b"host_helper\0".len()).any(|w| w == b"host_helper\0"));
        // Verify internal_callee is NOT leaked into .dynstr (it's STV_HIDDEN).
        assert!(!so.windows(b"internal_callee\0".len()).any(|w| w == b"internal_callee\0"));
    }

    /// The destination of the B/BL at `vaddr` (and whether it is a BL).
    fn branch_at(so: &[u8], vaddr: u64) -> (u64, bool) {
        let w = u32::from_le_bytes(so[vaddr as usize..vaddr as usize + 4].try_into().unwrap());
        assert_eq!(w & 0x7C00_0000, 0x1400_0000, "not a B/BL at 0x{vaddr:x}: 0x{w:08x}");
        let imm = (((w & 0x03FF_FFFF) << 6) as i32 >> 4) as i64;
        ((vaddr as i64 + imm) as u64, (w & 0x8000_0000) != 0)
    }

    #[test]
    fn link_et_dyn_far_branches_go_through_a_branch_island() {
        // near_entry: `bl far_target; ret`. far_target, about 144 MiB later:
        // `bl host_helper` (PLT, before the text) and `b near_entry`.
        let mut u0 = A64ObjectBuilder::new();
        u0.switch_text();
        let far_sym = u0.intern_sym("far_target");
        let near = u0.define_func_sym("near_entry", false);
        u0.bl_sym(far_sym);
        u0.emit_u32(encode::enc_br_blr_ret(2, 30));
        u0.end_sym_size(near);
        let unit0 = u0.into_compiled_unit().expect("unit0");
        let filler = || CompiledObjectUnit {
            sections: vec![elf64::ElfSection {
                name: ".text".into(),
                sh_type: elf64::SHT_PROGBITS,
                sh_flags: elf64::SHF_ALLOC | elf64::SHF_EXECINSTR,
                align: 4,
                data: vec![0u8; 72 << 20],
                relocs: Vec::new(),
            }],
            symbols: Vec::new(),
            fdes: Vec::new(),
        };
        let mut u3 = A64ObjectBuilder::new();
        u3.switch_text();
        let helper = u3.intern_sym("host_helper");
        let back = u3.intern_sym("near_entry");
        let far = u3.define_func_sym("far_target", false);
        u3.bl_sym(helper);
        u3.b_sym(back);
        u3.end_sym_size(far);
        let unit3 = u3.into_compiled_unit().expect("unit3");

        let (so, stats) =
            link_aarch64_et_dyn(&[unit0, filler(), filler(), unit3]).expect("link with an island");
        assert_eq!(stats.rela_plt_count, 1);
        // .dynsym follows the ELF and program headers; exports are sorted by name.
        let dynsym = (64 + 3 * 56 + 7) / 8 * 8;
        let value = |i: usize| {
            u64::from_le_bytes(so[dynsym + 24 * i + 8..dynsym + 24 * i + 16].try_into().unwrap())
        };
        let (far_vaddr, near_vaddr) = (value(1), value(2));
        assert!(far_vaddr - near_vaddr > 128 << 20, "the test needs a far branch");

        // BL near -> island entry -> B far_target (x30 is the BL's own return address).
        let (entry, is_bl) = branch_at(&so, near_vaddr);
        assert!(is_bl && entry > near_vaddr && entry < far_vaddr);
        assert_eq!(branch_at(&so, entry), (far_vaddr, false));
        // BL host_helper -> island entry -> B to the PLT stub before the text.
        let (entry, is_bl) = branch_at(&so, far_vaddr);
        assert!(is_bl && entry > near_vaddr && entry < far_vaddr);
        let (stub, is_bl) = branch_at(&so, entry);
        assert!(!is_bl && stub < near_vaddr);
        // B near_entry -> island entry -> B near_entry.
        let (entry, is_bl) = branch_at(&so, far_vaddr + 4);
        assert!(!is_bl && entry > near_vaddr && entry < far_vaddr);
        assert_eq!(branch_at(&so, entry), (near_vaddr, false));
    }

    #[test]
    fn link_et_dyn_without_far_branches_has_no_island() {
        // The same calls 8 MiB apart: direct branches, and the text is the sections only.
        let mut u0 = A64ObjectBuilder::new();
        u0.switch_text();
        let far_sym = u0.intern_sym("far_target");
        let near = u0.define_func_sym("near_entry", false);
        u0.bl_sym(far_sym);
        u0.emit_u32(encode::enc_br_blr_ret(2, 30));
        u0.end_sym_size(near);
        let unit0 = u0.into_compiled_unit().expect("unit0");
        let filler = CompiledObjectUnit {
            sections: vec![elf64::ElfSection {
                name: ".text".into(),
                sh_type: elf64::SHT_PROGBITS,
                sh_flags: elf64::SHF_ALLOC | elf64::SHF_EXECINSTR,
                align: 4,
                data: vec![0u8; 8 << 20],
                relocs: Vec::new(),
            }],
            symbols: Vec::new(),
            fdes: Vec::new(),
        };
        let mut u2 = A64ObjectBuilder::new();
        u2.switch_text();
        let far = u2.define_func_sym("far_target", false);
        u2.emit_u32(encode::enc_br_blr_ret(2, 30));
        u2.end_sym_size(far);
        let unit2 = u2.into_compiled_unit().expect("unit2");
        let (so, _) = link_aarch64_et_dyn(&[unit0, filler, unit2]).expect("link");
        let dynsym = (64 + 3 * 56 + 7) / 8 * 8;
        let value = |i: usize| {
            u64::from_le_bytes(so[dynsym + 24 * i + 8..dynsym + 24 * i + 16].try_into().unwrap())
        };
        let (far_vaddr, near_vaddr) = (value(1), value(2));
        assert_eq!(branch_at(&so, near_vaddr), (far_vaddr, true));
        // No island between them: only the sections and their alignment.
        assert!(far_vaddr - near_vaddr < 8 + (8 << 20) + 16);
    }

    #[test]
    fn adrp_add_lo12_lbl_reaches_beyond_1mib_in_et_dyn_and_elf64() {
        let mut b = A64ObjectBuilder::new();
        b.switch_text();
        let entry = b.define_func_sym("big_fn", false);
        let tab = b.new_label();
        b.adrp_lbl(12, tab);
        b.add_lo12_lbl(12, 12, tab);
        b.emit_u32(encode::enc_br_blr_ret(2, 30));
        // Over 1 MiB of padding (exceeds ADR's ±1 MiB range, exercising ADRP+ADD).
        for _ in 0..300_000 {
            b.emit_u32(encode::INSN_NOP);
        }
        b.align(8);
        b.bind(tab);
        b.emit_data_u32(0xDEAD_BEEF);
        b.end_sym_size(entry);

        let unit = b.into_compiled_unit().expect("unit");
        let (so, _) = link_aarch64_et_dyn(&[unit.clone()]).expect("link et_dyn");
        let dynsym = (64 + 3 * 56 + 7) / 8 * 8;
        let entry_vaddr =
            u64::from_le_bytes(so[dynsym + 24 + 8..dynsym + 24 + 16].try_into().unwrap());
        let w_adrp =
            u32::from_le_bytes(so[entry_vaddr as usize..entry_vaddr as usize + 4].try_into().unwrap());
        let w_add = u32::from_le_bytes(
            so[entry_vaddr as usize + 4..entry_vaddr as usize + 8].try_into().unwrap(),
        );
        assert_eq!(w_adrp & 0x9F00_001F, 0x9000_000C, "expected ADRP x12");
        assert_eq!(w_add & 0xFFC0_03FF, 0x9100_018C, "expected ADD x12, x12, #lo12");
        let imm_raw = (((w_adrp >> 5) & 0x7_FFFF) << 2) | ((w_adrp >> 29) & 3);
        let imm_signed = ((imm_raw as i32) << 11) >> 11;
        let lo12 = ((w_add >> 10) & 0xFFF) as u64;
        let resolved = (((entry_vaddr & !0xFFF) as i64) + ((imm_signed as i64) << 12)) as u64 + lo12;
        let magic =
            u32::from_le_bytes(so[resolved as usize..resolved as usize + 4].try_into().unwrap());
        assert_eq!(magic, 0xDEAD_BEEF, "ADRP+ADD local label must resolve to table");

        // Also confirm ELF64 .o serialisation preserves the relocations cleanly.
        let mut b2 = A64ObjectBuilder::new();
        b2.switch_text();
        let tab2 = b2.new_label();
        b2.adrp_lbl(12, tab2);
        b2.add_lo12_lbl(12, 12, tab2);
        b2.bind(tab2);
        b2.emit_data_u32(0x1234_5678);
        let obj = b2.finish_elf64().expect("finish_elf64");
        assert_eq!(&obj[0..4], b"\x7fELF");
    }
}
