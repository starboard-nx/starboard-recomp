//! Zero-dependency 3DS ExHeader + `code.bin` CFG recovery and function discovery crate.

pub mod discover;
pub mod flow;
pub mod json_out;

pub use discover::{
    discover_program, discover_program_fast, discover_program_with_options,
    parse_exheader_segments, thumb_interworking_report, AotBlock, AotEdge, AotFunction, AotProgram,
    CodeSegments, DiscoverOptions, ThumbInterworkingReport,
};
pub use json_out::{
    render_closed_selection_json, render_inventory_csv, render_program_manifest_json,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn make_exheader(text_addr: u32, text_size: u32, ro_addr: u32, ro_size: u32) -> Vec<u8> {
        let mut ex = vec![0u8; 0x800];
        let text_pages = (text_size + 0xFFF) / 0x1000;
        let ro_pages = (ro_size + 0xFFF) / 0x1000;
        ex[0x10..0x14].copy_from_slice(&text_addr.to_le_bytes());
        ex[0x14..0x18].copy_from_slice(&text_pages.to_le_bytes());
        ex[0x18..0x1C].copy_from_slice(&text_size.to_le_bytes());
        ex[0x20..0x24].copy_from_slice(&ro_addr.to_le_bytes());
        ex[0x24..0x28].copy_from_slice(&ro_pages.to_le_bytes());
        ex[0x28..0x2C].copy_from_slice(&ro_size.to_le_bytes());
        ex
    }

    #[test]
    fn discovers_entry_callee_and_closed_cfg() {
        let base = 0x0010_0000u32;
        let mut code = vec![0u8; 0x1000];
        // 0x100000: bl 0x100010 ; bx lr
        // 0x100010: add r0, r0, #1 ; bx lr
        let words: &[(usize, u32)] = &[
            (0x00, 0xEB00_0002), // bl +8 -> 0x100010
            (0x04, 0xE12F_FF1E), // bx lr
            (0x10, 0xE280_0001), // add r0, r0, #1
            (0x14, 0xE12F_FF1E), // bx lr
        ];
        for &(off, w) in words {
            code[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        let ex = make_exheader(base, 0x20, base + 0x1000, 0);
        let segs = parse_exheader_segments(&ex).unwrap();
        assert_eq!(segs.text.address, base);
        let (prog, _) = discover_program(&code, &ex, "test").unwrap();
        assert_eq!(prog.functions.len(), 2);
        assert!(prog.functions.iter().all(|f| f.closed_static_cfg));
        let (sel, _, _) = render_closed_selection_json(&prog);
        assert!(sel.contains("sm3dl_whole_aot_function_selection_v1"));
    }

    #[test]
    fn discovers_switch_table_tail_call_literal_pool_and_cdp() {
        let base = 0x0010_0000u32;
        let mut code = vec![0u8; 0x1000];
        let mut put = |off: usize, w: u32| {
            code[off..off + 4].copy_from_slice(&w.to_le_bytes());
        };
        // Entry 0x100000: calls helper 0x100040 (which contains 0x3EFFFFED cp15 CDP),
        // loads a PC-rel literal, runs a 2-arm LDR pc switch table, and tail-calls 0x100060.
        put(0x00, 0xE92D_4010); // push {r4, lr}
        put(0x04, 0xEB00_000D); // bl 0x100040
        put(0x08, 0xE59F_1028); // ldr r1, [pc, #0x28] -> 0x100038 (literal pool)
        put(0x0C, 0xE350_0001); // cmp r0, #1
        put(0x10, 0x979F_F100); // ldrls pc, [pc, r0, lsl #2] -> table at 0x100018
        put(0x14, 0xEA00_0004); // b 0x10002C (default)
        put(0x18, 0x0010_0020); // case 0
        put(0x1C, 0x0010_0028); // case 1
        put(0x20, 0xE280_000A); // case 0: add r0, r0, #10
        put(0x24, 0xE8BD_8010); // pop {r4, pc}
        put(0x28, 0xE280_0014); // case 1: add r0, r0, #20
        put(0x2C, 0xE8BD_4010); // default: pop {r4, lr}
        put(0x30, 0xEA00_000A); // b 0x100060 (tail call)
        put(0x34, 0xE1A0_0000); // nop padding
        put(0x38, 0x1234_5678); // literal data word
                                // 0x100040: RVCT-style helper with conditional cp15 CDP (0x3EFFFFED) + BL to 0x100060
        put(0x40, 0xE92D_4010); // push {r4, lr}
        put(0x44, 0x3EFF_FFED); // cdplo p15, #0xf, c15, c15, c13, #7
        put(0x48, 0xEB00_0004); // bl 0x100060
        put(0x4C, 0xE8BD_8010); // pop {r4, pc}
                                // 0x100060: tail-called leaf
        put(0x60, 0xE080_0001); // add r0, r0, r1
        put(0x64, 0xE12F_FF1E); // bx lr

        let ex = make_exheader(base, 0x68, base + 0x1000, 0);
        let (prog, _) = discover_program(&code, &ex, "ctr_synth").unwrap();
        let entries: Vec<u32> = prog.functions.iter().map(|f| f.entry).collect();
        assert!(
            entries.contains(&0x0010_0000),
            "missing entry: {entries:x?}"
        );
        assert!(
            entries.contains(&0x0010_0040),
            "missing cdp helper: {entries:x?}"
        );
        assert!(
            entries.contains(&0x0010_0060),
            "missing tail callee: {entries:x?}"
        );
        let cdp_fn = prog
            .functions
            .iter()
            .find(|f| f.entry == 0x0010_0040)
            .unwrap();
        assert!(
            cdp_fn.closed_static_cfg,
            "0x3EFFFFED must keep closed_static_cfg=true"
        );
        let pjson = render_program_manifest_json(&prog);
        assert!(pjson.contains("\"functions\""));
        let csv = render_inventory_csv(&prog, "ctr_synth");
        assert!(csv.contains("0x00100040"));
    }

    #[test]
    fn discovers_bx_two_phase_roots_noreturn_bl_ldr_lr_and_add_pc_table() {
        let base = 0x0010_0000u32;
        let mut code = vec![0u8; 0x2000];
        let mut put = |off: usize, w: u32| {
            code[off..off + 4].copy_from_slice(&w.to_le_bytes());
        };
        // 0x100000 (ctr_entry): loads literal 0x00100088 (which collides mid-block inside
        // .rodata-reached 0x100080!), calls noreturn helper 0x100020 (with literal pool at +4),
        // and calls 0x100040 (which sets lr via `ldr lr, [pc, #imm]` before `bx r3`).
        put(0x00, 0xE59F_C010); // ldr r12, [pc, #0x10] -> 0x100018 (scalar 0x00100088!)
        put(0x04, 0xEB00_0005); // bl 0x100020
        put(0x08, 0xEB00_000C); // bl 0x100040
        put(0x0C, 0xEB00_0023); // bl 0x1000A0 (ADD pc, pc, r0, lsl #2 table)
        put(0x10, 0xEF00_0003); // svc #0x03 (ExitProcess)
        put(0x14, 0xE12F_FF1E); // bx lr
        put(0x18, 0x0010_0088); // literal word colliding mid-block inside 0x100080!

        // 0x100020: calls 0x100034 (svc #0x3c) via BL immediately followed by literal pool at 0x10002C
        put(0x20, 0xE59F_0004); // ldr r0, [pc, #4] -> 0x10002C
        put(0x24, 0xE350_0000); // cmp r0, #0
        put(0x28, 0xEB00_0001); // bl 0x100034 (fallthrough 0x10002C is literal_data!)
        put(0x2C, 0x1234_5678); // literal data word right after BL
        put(0x30, 0xE1A0_0000); // nop
        put(0x34, 0xEF00_003C); // svc #0x3c
        put(0x38, 0xE12F_FF1E); // bx lr

        // 0x100040: `ldr lr, [pc, #4]; bx r3` -> explicit_lr_returns to 0x100054!
        put(0x40, 0xE59F_E004); // ldr lr, [pc, #4] -> 0x10004C (= 0x00100054)
        put(0x44, 0xE12F_FF13); // bx r3
        put(0x48, 0xE1A0_0000); // nop
        put(0x4C, 0x0010_0054); // literal return target
        put(0x50, 0xE1A0_0000); // nop
        put(0x54, 0xEF00_0009); // svc #0x09 (ExitThread)
        put(0x58, 0xE12F_FF1E); // bx lr

        // 0x100080: virtual function referenced from .rodata (0x1000), containing mid-block 0x100088
        put(0x80, 0xE1B0_1000); // movs r1, r0
        put(0x84, 0xE3A0_2000); // mov r2, #0
        put(0x88, 0x0A00_0000); // beq 0x100090 (mid-block! must NOT become address_taken_00100088!)
        put(0x8C, 0xE282_2001); // add r2, r2, #1
        put(0x90, 0xE1A0_0002); // mov r0, r2
        put(0x94, 0xE12F_FF1E); // bx lr

        // 0x1000A0: unconditional `ADD pc, pc, r0, lsl #2; NOP; B ...; B ...` jump table
        put(0xA0, 0xE08F_F100); // add pc, pc, r0, lsl #2
        put(0xA4, 0xE1A0_0000); // nop
        put(0xA8, 0xEA00_0001); // b 0x1000B4
        put(0xAC, 0xEAFF_FFFF); // b 0x1000B0 (targets next word -> fallthrough arm!)
        put(0xB0, 0xE3A0_0001); // mov r0, #1
        put(0xB4, 0xE12F_FF1E); // bx lr

        // .rodata at file offset 0x1000: pointer to 0x00100080
        put(0x1000, 0x0010_0080);

        let ex = make_exheader(base, 0xB8, base + 0x1000, 4);
        let (prog, _) = discover_program(&code, &ex, "ctr_bx").unwrap();
        let by_entry: std::collections::HashMap<u32, &AotFunction> =
            prog.functions.iter().map(|f| (f.entry, f)).collect();

        // 1. Mid-block scalar literal 0x100088 must NOT split 0x100080 into a fake address_taken fn.
        assert!(
            by_entry.contains_key(&0x0010_0080),
            "missing .rodata virtual fn 0x100080"
        );
        assert!(
            !by_entry.contains_key(&0x0010_0088),
            "BX1: mid-block .text literal 0x100088 must not become a spurious function"
        );
        // 2. Noreturn BL followed by literal pool at 0x10002C keeps 0x100020 closed_static_cfg=true.
        assert!(
            by_entry[&0x0010_0020].closed_static_cfg,
            "BX1: BL followed by literal_data must keep closed_static_cfg=true"
        );
        // 3. `ldr lr, [pc, #4]; bx r3` resolves to indirect_call + resume (not untracked indirect_branch).
        let f40 = by_entry[&0x0010_0040];
        assert!(
            f40.indirect_sites
                .iter()
                .any(|&(_, k)| k == "indirect_call"),
            "BX1: ldr lr,[pc]; bx r3 must be indirect_call, got {:?}",
            f40.indirect_sites
        );
        assert!(
            !f40.indirect_sites
                .iter()
                .any(|&(_, k)| k == "indirect_branch"),
            "BX1: ldr lr,[pc]; bx r3 must not remain indirect_branch"
        );
        // 4. Unconditional `ADD pc, pc, r0, lsl #2` resolves as closed switch_case with 0 indirect_sites.
        let fa0 = by_entry[&0x0010_00A0];
        assert!(
            fa0.indirect_sites.is_empty(),
            "BX1: ADD pc, pc, Rm, lsl #2 table must resolve to switch_case, got {:?}",
            fa0.indirect_sites
        );
    }

    /// `add lr, pc, #imm` then a call through `mov pc, Rm` returns to the address the `add`
    /// names, also with a multiply between the two (seen in RVCT inline-sort sequences).
    #[test]
    fn a_return_address_set_before_a_multiply_is_a_block() {
        let base = 0x0010_0000u32;
        let words: [u32; 10] = [
            0xEB00_0002, // 0x00: bl 0x100010
            0xEF00_0003, // 0x04: svc #3
            0xE12F_FF1E, // 0x08: bx lr
            0xE1A0_0000, // 0x0C
            0xE92D_4010, // 0x10: push {r4, lr}
            0xE28F_E008, // 0x14: add lr, pc, #8 -> 0x100024
            0xE000_0091, // 0x18: mul r0, r1, r0
            0xE1A0_F003, // 0x1C: mov pc, r3
            0xE3A0_0001, // 0x20: mov r0, #1 (no path reaches it)
            0xE8BD_8010, // 0x24: pop {r4, pc}
        ];
        let mut code = vec![0u8; 0x1000];
        for (i, w) in words.iter().enumerate() {
            code[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let blocks_with = |code: &[u8]| {
            let ex = make_exheader(base, words.len() as u32 * 4, base + 0x1000, 4);
            let (prog, _) = discover_program(code, &ex, "ctr").unwrap();
            let f = prog
                .functions
                .iter()
                .find(|f| f.entry == 0x0010_0010)
                .unwrap();
            let starts: Vec<u32> = f.block_ids.iter().map(|&b| prog.blocks[b].pc).collect();
            (starts, f.indirect_sites.clone())
        };
        let (starts, sites) = blocks_with(&code);
        assert!(
            starts.contains(&0x0010_0024),
            "the return block is missing: {starts:x?}"
        );
        assert!(
            sites.iter().any(|&(_, k)| k == "indirect_call"),
            "{sites:?}"
        );
        // umull r0, r4, r1, r0 writes r4 and r0: lr is still found past it.
        code[0x18..0x1C].copy_from_slice(&0xE084_0091u32.to_le_bytes());
        assert!(blocks_with(&code).0.contains(&0x0010_0024));
        // A multiply that writes lr is not looked through.
        code[0x18..0x1C].copy_from_slice(&0xE00E_0091u32.to_le_bytes()); // mul lr, r1, r0
        assert!(!blocks_with(&code).0.contains(&0x0010_0024));
    }

    /// `lr` that the code reads as data is not a return address: e.g. code that walks a
    /// string whose address it put in `lr` and loops back with `bne`. Taken as a call,
    /// the string became a block and the function was left out with an open CFG.
    #[test]
    fn lr_read_as_data_is_not_a_return_address() {
        let base = 0x0010_0000u32;
        let words: [u32; 14] = [
            0xEB00_0002, // 0x00: bl 0x100010
            0xEF00_0003, // 0x04: svc #3
            0xE12F_FF1E, // 0x08: bx lr
            0xE1A0_0000, // 0x0C
            0xE92D_4010, // 0x10: push {r4, lr}
            0xE28F_E014, // 0x14: add lr, pc, #20 -> 0x100030 (the string)
            0xE1A0_000E, // 0x18: mov r0, lr
            0xE5D0_3000, // 0x1C: ldrb r3, [r0]
            0xE353_0000, // 0x20: cmp r3, #0
            0x1280_0001, // 0x24: addne r0, r0, #1
            0x1AFF_FFFB, // 0x28: bne 0x10001C
            0xE8BD_8010, // 0x2C: pop {r4, pc}
            0x0000_0059, // 0x30: "Y\0\0\0" (decodes as andeq r0, r0, r9, asr r0)
            0x0000_0000, // 0x34
        ];
        let mut code = vec![0u8; 0x1000];
        for (i, w) in words.iter().enumerate() {
            code[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let function = |code: &[u8]| {
            let ex = make_exheader(base, words.len() as u32 * 4, base + 0x1000, 4);
            let (prog, _) = discover_program(code, &ex, "ctr").unwrap();
            let f = prog
                .functions
                .iter()
                .find(|f| f.entry == 0x0010_0010)
                .unwrap();
            let starts: Vec<u32> = f.block_ids.iter().map(|&b| prog.blocks[b].pc).collect();
            (starts, f.closed_static_cfg)
        };
        let (starts, closed) = function(&code);
        assert!(
            closed && !starts.contains(&0x0010_0030),
            "the string is a block: {starts:x?}"
        );
        // A stored lr is still a return address (e.g. pushing the one set before `b`):
        // the branch is a call that returns there.
        code[0x18..0x1C].copy_from_slice(&0xE52D_E004u32.to_le_bytes()); // str lr, [sp, #-4]!
        assert!(function(&code).0.contains(&0x0010_0030));
    }

    /// A vtable entry for a method that an RVCT `this`-adjusting thunk falls into becomes an
    /// entry of its own; a pointer into the middle of reached code after other instructions
    /// still does not.
    #[test]
    fn vtable_method_after_this_adjust_thunk_is_an_entry() {
        let base = 0x0010_0000u32;
        let mut code = vec![0u8; 0x2000];
        let mut put = |off: usize, w: u32| {
            code[off..off + 4].copy_from_slice(&w.to_le_bytes());
        };
        // 0x100000 (ctr_entry): calls reach the thunks (and 0x100050) before the vtables
        // are read, so each method is already reached by falling through.
        put(0x00, 0xEB00_0002); // bl 0x100010
        put(0x04, 0xEB00_0009); // bl 0x100030
        put(0x08, 0xEB00_0010); // bl 0x100050
        put(0x0C, 0xE12F_FF1E); // bx lr
        put(0x10, 0xE280_0E69); // 0x100010: add r0, r0, #0x690 (thunk)
        put(0x14, 0xE1A0_0000); // mov r0, r0
        put(0x18, 0xE590_1000); // 0x100018: ldr r1, [r0] (the method)
        put(0x1C, 0xE591_3074); // ldr r3, [r1, #0x74]
        put(0x20, 0xE12F_FF13); // bx r3
        put(0x30, 0xE240_0008); // 0x100030: sub r0, r0, #8 (thunk)
        put(0x34, 0xE1A0_0000); // mov r0, r0
        put(0x38, 0xE3A0_0001); // 0x100038: mov r0, #1 (the method)
        put(0x3C, 0xE12F_FF1E); // bx lr
        put(0x50, 0xE3A0_1000); // 0x100050: mov r1, #0
        put(0x54, 0xE1A0_0000); // mov r0, r0
        put(0x58, 0xE3A0_0002); // 0x100058: mov r0, #2 (no thunk before the nop)
        put(0x5C, 0xE12F_FF1E); // bx lr
                                // .rodata vtables at file offset 0x1000.
        for (at, target) in [
            (0x1000, 0x0010_0010),
            (0x1004, 0x0010_0018),
            (0x1008, 0x0010_0030),
            (0x100C, 0x0010_0038),
            (0x1010, 0x0010_0050),
            (0x1014, 0x0010_0058),
        ] {
            put(at, target);
        }
        let ex = make_exheader(base, 0x60, base + 0x1000, 0x18);
        let (prog, _) = discover_program(&code, &ex, "ctr_thunk").unwrap();
        let entries: std::collections::BTreeSet<u32> =
            prog.functions.iter().map(|f| f.entry).collect();
        for entry in [
            0x0010_0010,
            0x0010_0018,
            0x0010_0030,
            0x0010_0038,
            0x0010_0050,
        ] {
            assert!(
                entries.contains(&entry),
                "missing entry {entry:#x}: {entries:x?}"
            );
        }
        assert!(
            !entries.contains(&0x0010_0058),
            "0x100058 follows no thunk: {entries:x?}"
        );
    }

    #[test]
    fn thumb_interworking_report_finds_blx_and_thumb_pointers() {
        use crate::discover::{thumb_interworking_report, CodeSegments, SegmentInfo};
        // .text 0x100000 (0x40 bytes) then .rodata 0x200000 (0x10 bytes) in one image.
        let mut code = vec![0u8; 0x50];
        let put32 = |code: &mut Vec<u8>, at: usize, v: u32| {
            code[at..at + 4].copy_from_slice(&v.to_le_bytes())
        };
        let put16 = |code: &mut Vec<u8>, at: usize, v: u16| {
            code[at..at + 2].copy_from_slice(&v.to_le_bytes())
        };
        put32(&mut code, 0x00, 0xE92D_4010); // push {r4, lr}
        put32(&mut code, 0x04, 0xFA00_0004); // blx #+0x10 (H=0): 0x100004 + 8 + 0x10 = 0x10001C
        put32(&mut code, 0x08, 0xFB00_0003); // blx #+0xC (H=1): 0x100008 + 8 + 0xC + 2 = 0x10001E
        put32(&mut code, 0x0C, 0xE8BD_8010); // pop {r4, pc}
        put16(&mut code, 0x1C, 0xB510); // Thumb push {r4, lr}
        put16(&mut code, 0x20, 0xE92D); // Thumb PUSH.W {r4-r11, lr}
        put16(&mut code, 0x22, 0x4FF0);
        put16(&mut code, 0x30, 0x4770); // Thumb bx lr (no push: not counted)
        put32(&mut code, 0x40, 0x0010_001D); // -> Thumb push at 0x10001C
        put32(&mut code, 0x44, 0x0010_0021); // -> Thumb PUSH.W at 0x100020
        put32(&mut code, 0x48, 0x0010_0031); // -> no push: ignored
        put32(&mut code, 0x4C, 0x0010_0000); // even (ARM) pointer: ignored
        let segs = CodeSegments {
            text: SegmentInfo {
                address: 0x0010_0000,
                offset: 0,
                size: 0x40,
            },
            ro: SegmentInfo {
                address: 0x0020_0000,
                offset: 0x40,
                size: 0x10,
            },
            data: SegmentInfo {
                address: 0x0030_0000,
                offset: 0x50,
                size: 0,
            },
        };
        let report = thumb_interworking_report(&code, &segs, [(0x0010_0000u32, 4usize)]);
        assert_eq!(
            report.blx_immediate_sites,
            vec![(0x0010_0004, 0x0010_001D), (0x0010_0008, 0x0010_001F)]
        );
        assert_eq!(
            report
                .thumb_function_pointers
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec![0x0010_001C, 0x0010_0020]
        );
        assert!(!report.is_empty());

        // Only discovered blocks are scanned for BLX, and a pure-ARM image reports nothing.
        let none = thumb_interworking_report(&code, &segs, [(0x0010_0000u32, 1usize)]);
        assert!(none.blx_immediate_sites.is_empty());
        let mut arm_only = code.clone();
        put32(&mut arm_only, 0x04, 0xEB00_0004); // bl, not blx
        put32(&mut arm_only, 0x08, 0xEB00_0003);
        for at in [0x40, 0x44] {
            put32(&mut arm_only, at, 0);
        }
        assert!(thumb_interworking_report(&arm_only, &segs, [(0x0010_0000u32, 4usize)]).is_empty());
        // Blocks that run past .text stop at its end.
        assert!(
            thumb_interworking_report(&arm_only, &segs, [(0x0010_0038u32, 64usize)]).is_empty()
        );
    }

    /// RVCT's C++ initializer table in .rodata: words holding offsets relative to their own
    /// address. Eight or more in a row that land on unconditional instructions in .text seed
    /// discovery; seven do not, and a conditional or misaligned target breaks a run.
    #[test]
    fn relative_tables_in_rodata_seed_their_targets() {
        use crate::discover::{data_relative_code_pointers, CodeSegments, SegmentInfo};
        use crate::flow::CodeImage;
        let put32 = |code: &mut Vec<u8>, at: usize, v: u32| {
            code[at..at + 4].copy_from_slice(&v.to_le_bytes())
        };
        // .text 0x100000: fifteen `mov r0, #1` and a `moveq` at 0x10003C; .rodata at 0x200000.
        let mut code = vec![0u8; 0x80];
        for i in 0..15 {
            put32(&mut code, i * 4, 0xE3A0_0001);
        }
        put32(&mut code, 0x3C, 0x03A0_0001);
        let ro = 0x0020_0000u32;
        let entry = |k: u32, at: u32, target: u32| {
            (
                0x40 + at as usize + k as usize * 4,
                target.wrapping_sub(ro + at + k * 4),
            )
        };
        for k in 0..8u32 {
            let (at, v) = entry(k, 0, 0x0010_0000 + k * 4); // eight: a table
            put32(&mut code, at, v);
        }
        for k in 0..7u32 {
            let (at, v) = entry(k, 0x24, 0x0010_0020 + k * 4); // seven after a zero: too short
            put32(&mut code, at, v);
        }
        let segs = CodeSegments {
            text: SegmentInfo {
                address: 0x0010_0000,
                offset: 0,
                size: 0x40,
            },
            ro: SegmentInfo {
                address: ro,
                offset: 0x40,
                size: 0x40,
            },
            data: SegmentInfo {
                address: 0x0030_0000,
                offset: 0x80,
                size: 0,
            },
        };
        let found = |code: &Vec<u8>| -> Vec<u32> {
            let img = CodeImage::new(code, 0x0010_0000, 0x40);
            data_relative_code_pointers(code, &segs, &img)
                .into_iter()
                .collect()
        };
        assert_eq!(
            found(&code),
            (0..8).map(|k| 0x0010_0000 + k * 4).collect::<Vec<u32>>()
        );
        for (what, target) in [("conditional", 0x0010_003Cu32), ("misaligned", 0x0010_000E)] {
            let mut broken = code.clone();
            let (at, v) = entry(3, 0, target);
            put32(&mut broken, at, v);
            assert!(
                found(&broken).is_empty(),
                "a {what} target must break the run into 3 + 4"
            );
        }
    }

    /// An ARM function that only Thumb code calls (with a BL/BLX pair) is discovered: the
    /// walk goes from the ARM `BLX <imm>` into the Thumb routine and on to its ARM callee.
    #[test]
    fn arm_functions_called_only_from_thumb_are_discovered() {
        use crate::discover::discover_program;
        let words: [u32; 13] = [
            0xE92D_4010, // 0x00: push {r4, lr}
            0xFA00_0002, // 0x04: blx 0x100014 (Thumb)
            0xE8BD_8010, // 0x08: pop {r4, pc}
            0xE1A0_0000, // 0x0C
            0xE1A0_0000, // 0x10
            0xF000_B500, // 0x14: (Thumb) push {lr}; 0x16: bl/blx prefix
            0xBD00_E80A, // 0x18: blx suffix -> (0x10001A + 0x14) & ~3 = 0x10002C (ARM); 0x1A: pop {pc}
            0,
            0,
            0,
            0,           // 0x1C..0x2B: data
            0xE3A0_0005, // 0x2C: (ARM, referenced by nothing else) mov r0, #5
            0xE12F_FF1E, // 0x30: bx lr
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut exheader = vec![0u8; 0x400];
        exheader[0x10..0x14].copy_from_slice(&0x0010_0000u32.to_le_bytes());
        exheader[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
        exheader[0x18..0x1C].copy_from_slice(&(code.len() as u32).to_le_bytes());
        let (prog, _) = discover_program(&code, &exheader, "ctr").unwrap();
        let f = prog
            .functions
            .iter()
            .find(|f| f.entry == 0x0010_002C)
            .expect("the Thumb-called ARM function");
        assert_eq!(f.origin, "thumb_call");
        assert!(
            !prog.functions.iter().any(|f| f.entry == 0x0010_0014),
            "Thumb code is not an ARM function"
        );
    }

    /// A Thumb entry in a relative initializer table (some titles' tables end with Thumb
    /// entries) starts a Thumb walk: the ARM function that only this Thumb initializer calls is
    /// discovered.
    #[test]
    fn thumb_entries_of_relative_initializer_tables_start_thumb_walks() {
        use crate::discover::{
            data_relative_thumb_pointers, discover_program, parse_exheader_segments,
        };
        use crate::flow::CodeImage;
        let text: [u32; 10] = [
            0xE12F_FF1E, // 0x00: entry: bx lr
            0xE3A0_0001, // 0x04: (initializer) mov r0, #1
            0xE12F_FF1E, // 0x08: bx lr
            0,           // 0x0C
            0xF000_B500, // 0x10: (Thumb initializer) push {lr}; 0x12: bl/blx prefix
            0xBD00_E806, // 0x14: blx suffix -> (0x100016 + 0xC) & ~3 = 0x100020 (ARM); 0x16: pop {pc}
            0,           // 0x18
            0,           // 0x1C
            0xE3A0_0005, // 0x20: (ARM, called only from the Thumb initializer) mov r0, #5
            0xE12F_FF1E, // 0x24: bx lr
        ];
        let ro = 0x0020_0000u32;
        let build = |thumb_entry: bool| -> Vec<u8> {
            let mut code = vec![0u8; 0x1020];
            for (i, w) in text.iter().enumerate() {
                code[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            for k in 0..8u32 {
                let target: u32 = if thumb_entry && k == 7 {
                    0x0010_0011
                } else {
                    0x0010_0004
                };
                let at = 0x1000 + k as usize * 4;
                code[at..at + 4].copy_from_slice(&target.wrapping_sub(ro + k * 4).to_le_bytes());
            }
            code
        };
        let ex = make_exheader(0x0010_0000, 0x28, ro, 0x20);
        let segs = parse_exheader_segments(&ex).unwrap();
        let code = build(true);
        let img = CodeImage::new(&code, 0x0010_0000, 0x28);
        assert_eq!(
            data_relative_thumb_pointers(&code, &segs, &img)
                .into_iter()
                .collect::<Vec<u32>>(),
            vec![0x0010_0010]
        );
        let (prog, _) = discover_program(&code, &ex, "ctr").unwrap();
        let f = prog
            .functions
            .iter()
            .find(|f| f.entry == 0x0010_0020)
            .expect("the ARM function the Thumb initializer calls");
        assert_eq!(f.origin, "thumb_call");
        let (without, _) = discover_program(&build(false), &ex, "ctr").unwrap();
        assert!(
            !without.functions.iter().any(|f| f.entry == 0x0010_0020),
            "only the Thumb entry reaches it"
        );
        // Seven entries are not a table.
        let mut short = code.clone();
        short[0x1000..0x1004].copy_from_slice(&0u32.to_le_bytes());
        let img = CodeImage::new(&short, 0x0010_0000, 0x28);
        assert!(data_relative_thumb_pointers(&short, &segs, &img).is_empty());

        // Interleaved ARM and Thumb entries inside a single >=8-entry table must still
        // seed the ARM entries even when no contiguous ARM-only sub-run reaches 8.
        {
            use crate::discover::data_relative_code_pointers;
            let mut mixed = vec![0u8; 0x1020];
            for (i, w) in text.iter().enumerate() {
                mixed[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            for k in 0..8u32 {
                let target: u32 = if k == 0 || k == 4 {
                    0x0010_0004 // ARM entry separated by Thumb entries
                } else {
                    0x0010_0011 // Thumb entry
                };
                let at = 0x1000 + k as usize * 4;
                mixed[at..at + 4].copy_from_slice(&target.wrapping_sub(ro + k * 4).to_le_bytes());
            }
            let mixed_img = CodeImage::new(&mixed, 0x0010_0000, 0x28);
            assert_eq!(
                data_relative_code_pointers(&mixed, &segs, &mixed_img)
                    .into_iter()
                    .collect::<Vec<u32>>(),
                vec![0x0010_0004]
            );
            assert_eq!(
                data_relative_thumb_pointers(&mixed, &segs, &mixed_img)
                    .into_iter()
                    .collect::<Vec<u32>>(),
                vec![0x0010_0010]
            );
        }
    }

    /// `cmp r1, #9; addlo pc, pc, r1, lsl #2`: every word of the table is an arm, also one
    /// that is not a `B` (e.g. when arm 0 is an inline return `pop {r4-r8, pc}`).
    #[test]
    fn a_bounded_add_pc_table_names_every_arm() {
        let table = |cmp: u32, add: u32| {
            let mut words = vec![cmp, add, 0xE8BD_81F0, 0xE8BD_81F0];
            for k in 0..8u32 {
                words.push(0xEA00_0000 | (8 - k)); // b to the returns after the table
            }
            words.extend([0xE12F_FF1E; 10]);
            words
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<u8>>()
        };
        let arms = |code: &[u8]| {
            let img = flow::CodeImage::new(code, 0x0010_0000, code.len() as u32);
            let reachable = vec![true; img.num_slots];
            flow::add_pc_branch_tables(&img, &reachable)
        };
        let expected: Vec<u32> = (0..9u32).map(|k| 0x0010_000C + k * 4).collect();
        // cmp r1, #9; addlo: arms 0-8.
        let lo = arms(&table(0xE351_0009, 0x308F_F101));
        assert_eq!(lo.get(&0x0010_0004), Some(&expected));
        // cmp r1, #8; addls: the same nine arms.
        let ls = arms(&table(0xE351_0008, 0x908F_F101));
        assert_eq!(ls.get(&0x0010_0004), Some(&expected));
        // No bound (cmp of another register) and other conditions: no table.
        assert!(arms(&table(0xE352_0009, 0x308F_F101)).is_empty());
        assert!(arms(&table(0xE351_0009, 0xC08F_F101)).is_empty());
    }

    /// A Thumb function that only follows a walked one (after its `POP {pc}` and a literal
    /// word) is walked too, so the ARM function only it calls is discovered.
    #[test]
    fn thumb_functions_next_to_walked_ones_are_walked() {
        use crate::discover::{
            discover_program, thumb_called_arm_functions, thumb_interworking_report,
        };
        let words: [u32; 13] = [
            0xE92D_4010, // 0x00: push {r4, lr}
            0xFA00_0002, // 0x04: blx 0x100014 (Thumb function A)
            0xE8BD_8010, // 0x08: pop {r4, pc}
            0xE1A0_0000, // 0x0C
            0xE1A0_0000, // 0x10
            0xBD00_B500, // 0x14: (A) push {lr}; 0x16: pop {pc}
            0x1234_5678, // 0x18: a literal word
            0xF000_B500, // 0x1C: (B, no reference) push {lr}; 0x1E: bl/blx prefix
            0xBD00_E806, // 0x20: blx suffix -> (0x100022 + 0xC) & ~3 = 0x10002C (ARM); 0x22: pop {pc}
            0,           // 0x24
            0,           // 0x28
            0xE3A0_0005, // 0x2C: (ARM, called only from B) mov r0, #5
            0xE12F_FF1E, // 0x30: bx lr
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut exheader = vec![0u8; 0x400];
        exheader[0x10..0x14].copy_from_slice(&0x0010_0000u32.to_le_bytes());
        exheader[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
        exheader[0x18..0x1C].copy_from_slice(&(code.len() as u32).to_le_bytes());
        let (prog, _) = discover_program(&code, &exheader, "ctr").unwrap();
        let f = prog
            .functions
            .iter()
            .find(|f| f.entry == 0x0010_002C)
            .expect("the ARM function B calls");
        assert_eq!(f.origin, "thumb_call");
        // Without the neighbour walk only A is walked.
        let segs = parse_exheader_segments(&exheader).unwrap();
        let report = thumb_interworking_report(&code, &segs, [(0x0010_0000u32, 3usize)]);
        assert!(thumb_called_arm_functions(&code, &segs, &report, None).is_empty());
        let none = |_: u32| false;
        assert_eq!(
            thumb_called_arm_functions(&code, &segs, &report, Some(&none))
                .into_iter()
                .collect::<Vec<u32>>(),
            vec![0x0010_002C]
        );
        // A PUSH inside ARM code already reached is not a Thumb function.
        let all = |_: u32| true;
        assert!(thumb_called_arm_functions(&code, &segs, &report, Some(&all)).is_empty());
    }

    /// A function only reached through an ADR whose result is stored (a handler table filled
    /// at run time) is discovered; an ADR to a literal word is not a function.
    #[test]
    fn adr_to_a_push_lr_prologue_is_a_root() {
        use crate::discover::{discover_program, pc_relative_code_pointers};
        let words: [u32; 13] = [
            0xE92D_4010, // 0x00: push {r4, lr}
            0xE28F_0010, // 0x04: add r0, pc, #0x10 -> 0x10001C (function)
            0xE28F_1020, // 0x08: add r1, pc, #0x20 -> 0x100030 (literal word)
            0xE884_0003, // 0x0C: stm r4, {r0, r1}
            0xE8BD_8010, // 0x10: pop {r4, pc}
            0xE1A0_0000, // 0x14
            0xE1A0_0000, // 0x18
            0xE92D_4000, // 0x1C: push {lr} (reached only through the ADR)
            0xE3A0_0005, // 0x20: mov r0, #5
            0xE8BD_8000, // 0x24: pop {pc}
            0xE1A0_0000, // 0x28
            0xE1A0_0000, // 0x2C
            0x1234_5678, // 0x30: a literal word
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut exheader = vec![0u8; 0x400];
        exheader[0x10..0x14].copy_from_slice(&0x0010_0000u32.to_le_bytes());
        exheader[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
        exheader[0x18..0x1C].copy_from_slice(&(code.len() as u32).to_le_bytes());
        let segs = parse_exheader_segments(&exheader).unwrap();
        assert_eq!(
            pc_relative_code_pointers(&code, &segs)
                .into_iter()
                .collect::<Vec<u32>>(),
            vec![0x0010_001C]
        );
        let (prog, _) = discover_program(&code, &exheader, "ctr").unwrap();
        let f = prog
            .functions
            .iter()
            .find(|f| f.entry == 0x0010_001C)
            .expect("the function the ADR names");
        assert_eq!(f.origin, "pc_relative");
        assert!(prog.functions.iter().all(|f| f.entry != 0x0010_0030));
    }

    /// ADRL, an ADR and a second ADD/SUB on the same register, names a function out of one
    /// immediate's reach (e.g. building two routine addresses this way and calling one
    /// with BLX). The ADR alone, and an ADD to another register, name no function.
    #[test]
    fn adrl_to_a_push_lr_prologue_is_a_root() {
        use crate::discover::pc_relative_code_pointers;
        let mut words: [u32; 15] = [0xE1A0_0000; 15];
        words[0] = 0xE92D_4010; // 0x00: push {r4, lr}
        words[1] = 0xE28F_4020; // 0x04: add r4, pc, #0x20 -> 0x10002C (a NOP)
        words[2] = 0xE284_4008; // 0x08: add r4, r4, #8 -> 0x100034 (the function)
        words[3] = 0xE12F_FF34; // 0x0C: blx r4
        words[4] = 0xE8BD_8010; // 0x10: pop {r4, pc}
        words[13] = 0xE92D_4001; // 0x34: push {r0, lr}
        words[14] = 0xE8BD_8001; // 0x38: pop {r0, pc}
        let code_of =
            |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
        let mut exheader = vec![0u8; 0x400];
        exheader[0x10..0x14].copy_from_slice(&0x0010_0000u32.to_le_bytes());
        exheader[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
        exheader[0x18..0x1C].copy_from_slice(&((words.len() * 4) as u32).to_le_bytes());
        let segs = parse_exheader_segments(&exheader).unwrap();
        let roots = |words: &[u32]| {
            pc_relative_code_pointers(&code_of(words), &segs)
                .into_iter()
                .collect::<Vec<u32>>()
        };
        assert_eq!(roots(&words), vec![0x0010_0034]);
        words[2] = 0xE285_4008; // add r4, r5, #8: not the ADR's register
        assert!(roots(&words).is_empty());
    }

    /// A load that reads its own function's first words: marking them as literal data hides
    /// the load, which drops the marks, and so on. Discovery stops at its iteration cap with
    /// the walk that keeps the code (it panicked before).
    #[test]
    fn literal_marks_that_hide_their_load_keep_the_code() {
        let words = [
            0xE1A0_0000u32, // nop
            0xE1A0_0000,
            0xE1A0_0000,
            0xE1A0_0000,
            0xE1A0_0000,
            0x5D1F_9B07, // vldrpl d9, [pc, #-28]: the first two words
            0xE12F_FF1E, // bx lr
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let ex = make_exheader(0x0010_0000, code.len() as u32, 0x0010_1000, 0);
        let (prog, _) = discover_program(&code, &ex, "test").unwrap();
        let reached: usize = prog.blocks.iter().map(|b| b.instruction_count).sum();
        assert_eq!(reached, words.len());
        assert_eq!(prog.literal_words_count, 0);
    }

    fn discover_words(words: &[u32]) -> crate::discover::AotProgram {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut exheader = vec![0u8; 0x400];
        exheader[0x10..0x14].copy_from_slice(&0x0010_0000u32.to_le_bytes());
        exheader[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
        exheader[0x18..0x1C].copy_from_slice(&(code.len() as u32).to_le_bytes());
        crate::discover::discover_program(&code, &exheader, "ctr")
            .unwrap()
            .0
    }

    /// A Thumb function that Thumb code names only through its literal pool
    /// (`LDR r0, [pc, #imm]; BLX r0`) is walked, and its ARM callee is found.
    #[test]
    fn thumb_literal_pool_pointers_start_thumb_walks() {
        let prog = discover_words(&[
            0xE92D_4010, // 0x00: push {r4, lr}
            0xFA00_0001, // 0x04: blx 0x100010 (Thumb A)
            0xE8BD_8010, // 0x08: pop {r4, pc}
            0xE1A0_0000, // 0x0C
            0x4801_B500, // 0x10: A: push {lr}; ldr r0, [pc, #4] (0x100018)
            0xBD00_4780, // 0x14: blx r0; pop {pc}
            0x0010_001D, // 0x18: B | 1
            0xF000_B500, // 0x1C: B: push {lr}; bl/blx prefix
            0xBD00_E802, // 0x20: blx suffix -> 0x100024 (ARM); pop {pc}
            0xE3A0_0005, // 0x24: C: mov r0, #5
            0xE12F_FF1E, // 0x28: bx lr
        ]);
        let c = prog
            .functions
            .iter()
            .find(|f| f.entry == 0x0010_0024)
            .expect("C, called from B");
        assert_eq!(c.origin, "thumb_call");
    }

    /// A BLX target inside an ARM block another function runs through becomes a
    /// function entry of its own.
    #[test]
    fn thumb_called_targets_inside_reached_blocks_become_entries() {
        let prog = discover_words(&[
            0xE92D_4010, // 0x00: push {r4, lr}
            0xEB00_0001, // 0x04: bl 0x100010 (F)
            0xFA00_0004, // 0x08: blx 0x100020 (Thumb T)
            0xE8BD_8010, // 0x0C: pop {r4, pc}
            0xE3A0_0001, // 0x10: F: mov r0, #1
            0xE3A0_0005, // 0x14: C: mov r0, #5 (inside F's block)
            0xE12F_FF1E, // 0x18: bx lr
            0xE1A0_0000, // 0x1C
            0xF7FF_B500, // 0x20: T: push {lr}; bl/blx prefix
            0xBD00_EFF8, // 0x24: blx suffix -> 0x100014 (ARM); pop {pc}
        ]);
        let c = prog
            .functions
            .iter()
            .find(|f| f.entry == 0x0010_0014)
            .expect("C as an entry");
        assert_eq!(c.origin, "thumb_call");
        assert!(
            prog.functions.iter().any(|f| f.entry == 0x0010_0010),
            "F is still a function"
        );
    }

    /// A call to a function that reads the word after the call (`LDR Rt, [LR], #4`)
    /// resumes past that word, which is not decoded as code.
    #[test]
    fn inline_argument_calls_resume_past_the_argument() {
        let prog = discover_words(&[
            0xE92D_4010, // 0x00: push {r4, lr}
            0xEB00_0003, // 0x04: bl 0x100018
            0x806D_B6DB, // 0x08: the argument word (decodes as nothing)
            0xE3A0_0007, // 0x0C: mov r0, #7
            0xE8BD_8010, // 0x10: pop {r4, pc}
            0xE1A0_0000, // 0x14
            0xE49E_1004, // 0x18: ldr r1, [lr], #4
            0xE12F_FF1E, // 0x1C: bx lr
        ]);
        let call = prog
            .blocks
            .iter()
            .find(|b| b.pc <= 0x0010_0004 && 0x0010_0004 < b.end_pc)
            .expect("the call block");
        assert!(
            call.successors
                .iter()
                .any(|e| e.kind == "resume" && e.target == Some(0x0010_000C)),
            "{:?}",
            call.successors
        );
        assert!(
            prog.blocks.iter().any(|b| b.pc == 0x0010_000C),
            "no block after the argument word"
        );
        assert!(
            !prog
                .blocks
                .iter()
                .any(|b| b.pc <= 0x0010_0008 && 0x0010_0008 < b.end_pc),
            "the argument word became code"
        );
        assert!(prog
            .functions
            .iter()
            .all(|f| f.unresolved_static_edges.is_empty()));
    }

    /// An indirect callback target reached by epilogue fallthrough (`POP {..., lr}; NOP`)
    /// from an operator-new wrapper still becomes a standalone function entry.
    #[test]
    fn literal_pool_pointer_after_epilogue_fallthrough_becomes_entry() {
        let prog = discover_words(&[
            0xE92D_4010, // 0x00: ctr_entry: push {r4, lr}
            0xEB00_0003, // 0x04: bl 0x100018 (wrapper)
            0xE59F_1004, // 0x08: ldr r1, [pc, #4] (0x100014 -> 0x100028)
            0xE12F_FF31, // 0x0C: blx r1
            0xE8BD_8010, // 0x10: pop {r4, pc}
            0x0010_0028, // 0x14: literal pool pointer to ctor at 0x100028
            0xE92D_4010, // 0x18: wrapper: push {r4, lr}
            0xE3A0_0001, // 0x1C: mov r0, #1
            0xE8BD_4010, // 0x20: pop {r4, lr}
            0xE1A0_0000, // 0x24: mov r0, r0 (alignment NOP)
            0xE3A0_3000, // 0x28: ctor: mov r3, #0 (entered by fallthrough AND indirect call!)
            0xE12F_FF1E, // 0x2C: bx lr
        ]);
        let ctor = prog
            .functions
            .iter()
            .find(|f| f.entry == 0x0010_0028)
            .expect("ctor after POP {r4, lr}; NOP must be discovered as a function entry");
        assert_eq!(ctor.origin, "address_taken");
        assert!(prog.blocks.iter().any(|b| b.pc == 0x0010_0028));
    }

    /// An ADR-referenced inline ASCII string placed in a function's `.text` literal pool
    /// immediately after an unconditional noreturn `BL` tail must be classified as literal
    /// data so CFG recovery stops at the call and keeps `closed_static_cfg == true`.
    #[test]
    fn adr_inline_string_after_noreturn_bl_keeps_closed_cfg() {
        // Multi-word inline string ("hello\0\0\0") + 1-word inline string ("%d\0\0"),
        // each placed immediately after an unconditional cold `BL` tail.
        let prog = discover_words(&[
            0xE92D_4010, // 0x00: push {r4, lr}
            0xE28F_1014, // 0x04: add r1, pc, #20 -> 0x100020 ("hello\0\0\0")
            0xE59F_0018, // 0x08: ldr r0, [pc, #24] -> 0x100028 (0x12345678)
            0xE350_0000, // 0x0C: cmp r0, #0
            0x1A00_0001, // 0x10: bne 0x10001C (cold noreturn tail)
            0xEB00_0007, // 0x14: bl 0x100038 (helper with 1-word "%d\0\0")
            0xE8BD_8010, // 0x18: pop {r4, pc}
            0xEB00_0003, // 0x1C: bl 0x100030 (immediately followed by "hello\0\0\0")
            0x6C6C_6568, // 0x20: "hell"
            0x0000_006F, // 0x24: "o\0\0\0"
            0x1234_5678, // 0x28: ldr literal word
            0xE1A0_0000, // 0x2C: nop
            0xEF00_003C, // 0x30: svc #0x3c
            0xE12F_FF1E, // 0x34: bx lr
            0xE92D_4010, // 0x38: helper: push {r4, lr}
            0xE28F_100C, // 0x3C: add r1, pc, #12 -> 0x100050 ("%d\0\0")
            0xE59F_000C, // 0x40: ldr r0, [pc, #12] -> 0x100054
            0xE350_0000, // 0x44: cmp r0, #0
            0x08BD_8010, // 0x48: popeq {r4, pc}
            0xEBFF_FFF7, // 0x4C: bl 0x100030 (immediately followed by "%d\0\0")
            0x0000_6425, // 0x50: "%d\0\0" (1-word inline string)
            0x8765_4321, // 0x54: ldr literal word
        ]);
        for addr in [0x0010_0000u32, 0x0010_0038u32] {
            let f = prog.functions.iter().find(|f| f.entry == addr).unwrap();
            assert!(
                f.closed_static_cfg && f.unresolved_static_edges.is_empty(),
                "fn {addr:#x} must keep closed_static_cfg=true, unresolved={:?}",
                f.unresolved_static_edges
            );
        }
        assert!(
            !prog
                .blocks
                .iter()
                .any(|b| (b.pc >= 0x0010_0020 && b.pc < 0x0010_0028) || b.pc == 0x0010_0050),
            "inline ASCII string words must not become executable blocks"
        );
    }

    #[test]
    fn discover_program_fast_matches_full_cfg_and_functions() {
        let base = 0x0010_0000u32;
        let words: &[u32] = &[
            0xE92D_4010, // push {r4, lr}
            0xEB00_0002, // bl 0x100014
            0xE350_0000, // cmp r0, #0
            0x0A00_0002, // beq 0x10001C
            0xE8BD_8010, // pop {r4, pc}
            0xE280_0001, // 0x14: add r0, r0, #1
            0xE12F_FF1E, // bx lr
            0xE280_0002, // 0x1C: add r0, r0, #2
            0xE8BD_8010, // pop {r4, pc}
        ];
        let mut code = vec![0u8; 0x1000];
        for (i, &w) in words.iter().enumerate() {
            code[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let ex = make_exheader(base, (words.len() * 4) as u32, base + 0x1000, 0);
        let (full, full_ptrs) = discover_program(&code, &ex, "ctr").unwrap();
        let (fast, fast_ptrs) = discover_program_fast(&code, &ex, "ctr").unwrap();
        assert_eq!(full_ptrs, fast_ptrs);
        assert_eq!(full.blocks.len(), fast.blocks.len());
        for (a, b) in full.blocks.iter().zip(fast.blocks.iter()) {
            assert_eq!(
                (a.id, a.pc, a.end_pc, a.instruction_count, &a.successors),
                (b.id, b.pc, b.end_pc, b.instruction_count, &b.successors)
            );
            assert_eq!(b.body_sha256, [0u8; 32]);
            assert_eq!(b.categories, [0; discover::NUM_SEMANTIC_CATS]);
        }
        assert_eq!(full.functions.len(), fast.functions.len());
        for (a, b) in full.functions.iter().zip(fast.functions.iter()) {
            assert_eq!(
                (
                    a.entry,
                    a.end,
                    &a.name,
                    a.origin,
                    &a.block_ids,
                    &a.direct_calls,
                    &a.tail_calls,
                    &a.indirect_sites,
                    &a.unresolved_static_edges,
                    a.closed_static_cfg
                ),
                (
                    b.entry,
                    b.end,
                    &b.name,
                    b.origin,
                    &b.block_ids,
                    &b.direct_calls,
                    &b.tail_calls,
                    &b.indirect_sites,
                    &b.unresolved_static_edges,
                    b.closed_static_cfg
                ),
            );
        }
    }

    #[test]
    fn semantic_category_table_is_sorted_and_indexed_consistently() {
        for (idx, &cat) in discover::ALL_SEMANTIC_CATS.iter().enumerate() {
            assert_eq!(discover::semantic_cat_index(cat), idx);
        }
        for pair in discover::ALL_SEMANTIC_CATS.windows(2) {
            assert!(
                pair[0].as_str() < pair[1].as_str(),
                "{} is not sorted before {}",
                pair[0].as_str(),
                pair[1].as_str()
            );
        }
    }

    #[test]
    fn extended_code_range_discovers_patched_data_functions_and_masks_bss_gaps() {
        // .text at 0x100000 (1 page), .ro at 0x101000 (1 page), .data at 0x102000 (3 pages).
        // Entry at 0x100000 branches to patched helper in extended .data at 0x103000,
        // followed by a zero-filled BSS gap before a second stub at 0x104000.
        let mut ex = make_exheader(0x0010_0000, 0x10, 0x0010_1000, 0x10);
        ex[0x30..0x34].copy_from_slice(&0x0010_2000u32.to_le_bytes());
        ex[0x34..0x38].copy_from_slice(&3u32.to_le_bytes());
        ex[0x38..0x3C].copy_from_slice(&0x3000u32.to_le_bytes());

        let mut code = vec![0u8; 0x5000];
        let put = |buf: &mut [u8], va: u32, w: u32| {
            let off = (va - 0x0010_0000) as usize;
            buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
        };
        // 0x100000: bl 0x103000 (offset = 0x3000 - 8 = 0x2FF8 -> imm24 = 0xBFE)
        put(&mut code, 0x0010_0000, 0xEB00_0BFE);
        put(&mut code, 0x0010_0004, 0xE12F_FF1E); // bx lr
        // 0x103000: mov r0, #1; bl 0x104000 (offset = 0x1000 - 12 = 0xFF4 -> imm24 = 0x3FD); bx lr
        put(&mut code, 0x0010_3000, 0xE3A0_0001);
        put(&mut code, 0x0010_3004, 0xEB00_03FD);
        put(&mut code, 0x0010_3008, 0xE12F_FF1E);
        // 0x10300C..0x104000 is zero-filled BSS gap (must be masked, never walked as ANDEQ).
        // 0x104000: mov r0, #2; bx lr
        put(&mut code, 0x0010_4000, 0xE3A0_0002);
        put(&mut code, 0x0010_4004, 0xE12F_FF1E);

        // Vanilla discovery (extended_code_range = None) stays inside .text.
        let (vanilla, _) = discover_program(&code, &ex, "ctr").unwrap();
        assert!(!vanilla.functions.iter().any(|f| f.entry == 0x0010_3000));

        // Extended discovery finds both 0x103000 and 0x104000 cleanly.
        let mut opts = DiscoverOptions::for_aot();
        opts.extended_code_range = Some((0x0010_3000, 0x0010_4008));
        let (patched, _) = discover_program_with_options(&code, &ex, "ctr", opts).unwrap();
        assert!(patched.functions.iter().any(|f| f.entry == 0x0010_3000 && f.closed_static_cfg));
        assert!(patched.functions.iter().any(|f| f.entry == 0x0010_4000 && f.closed_static_cfg));
        assert!(patched.blocks.iter().all(|b| b.instruction_count <= 4));
    }

    #[test]
    fn extended_code_range_excludes_rodata_data_gap_from_code_slots_and_phase2_roots() {
        // .text at 0x100000 (1 page), .ro at 0x101000 (1 page), .data at 0x102000 (3 pages).
        // Put a valid callback pointer in .rodata (0x101000 -> 0x100018), a mid-block control
        // target word in .data (0x102000 -> 0x10000C, which must NOT split 0x100000 via Phase 2),
        // and a literal-loaded data address (0x102010) inside 0x100000 that must never be
        // resolved as an executable code slot.
        let mut ex = make_exheader(0x0010_0000, 0x40, 0x0010_1000, 0x10);
        ex[0x30..0x34].copy_from_slice(&0x0010_2000u32.to_le_bytes());
        ex[0x34..0x38].copy_from_slice(&3u32.to_le_bytes());
        ex[0x38..0x3C].copy_from_slice(&0x3000u32.to_le_bytes());

        let mut code = vec![0u8; 0x5000];
        let put = |buf: &mut [u8], va: u32, w: u32| {
            let off = (va - 0x0010_0000) as usize;
            buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
        };
        // 0x100000: cmp r0, #0; beq 0x100014; add r0, r0, #1; add r0, r0, #2 (0x10000C mid-block);
        // 0x100010: bl 0x103000; 0x100014: ldr r1, [pc, #0x14] (0x100030); bx lr
        put(&mut code, 0x0010_0000, 0xE350_0000); // cmp r0, #0
        put(&mut code, 0x0010_0004, 0x0A00_0002); // beq 0x100014
        put(&mut code, 0x0010_0008, 0xE280_0001); // add r0, r0, #1
        put(&mut code, 0x0010_000C, 0xE280_0002); // add r0, r0, #2 (mid-block!)
        put(&mut code, 0x0010_0010, 0xEB00_0BFA); // bl 0x103000
        put(&mut code, 0x0010_0014, 0xE59F_1014); // ldr r1, [pc, #0x14] -> 0x100030
        put(&mut code, 0x0010_0018, 0xE12F_FF1E); // bx lr
        put(&mut code, 0x0010_001C, 0xE1A0_0000); // nop
        // 0x100020: callback only referenced from .rodata at 0x101000
        put(&mut code, 0x0010_0020, 0xE3A0_0007); // mov r0, #7
        put(&mut code, 0x0010_0024, 0xE12F_FF1E); // bx lr
        // 0x100030: literal pool holding .data address 0x102010
        put(&mut code, 0x0010_0030, 0x0010_2010);
        // .rodata callback table -> 0x100020
        put(&mut code, 0x0010_1000, 0x0010_0020);
        // .data word equal to mid-block address 0x10000C + valid ARM word at 0x102010
        put(&mut code, 0x0010_2000, 0x0010_000C);
        put(&mut code, 0x0010_2010, 0xE3A0_0001);
        // Extended patch code at 0x103000
        put(&mut code, 0x0010_3000, 0xE3A0_0001);
        put(&mut code, 0x0010_3004, 0xE12F_FF1E);

        let mut opts = DiscoverOptions::for_aot();
        opts.extended_code_range = Some((0x0010_3000, 0x0010_3008));
        let (patched, _) = discover_program_with_options(&code, &ex, "ctr", opts).unwrap();
        // .rodata callback 0x100020 must be discovered in Phase 1.
        assert!(patched.functions.iter().any(|f| f.entry == 0x0010_0020 && f.closed_static_cfg));
        // Mid-block address 0x10000C referenced only from .data must NOT split 0x100000.
        assert!(!patched.functions.iter().any(|f| f.entry == 0x0010_000C));
        // 0x100000 must remain closed and must not contain any block inside the .rodata/.data gap.
        let main_fn = patched.functions.iter().find(|f| f.entry == 0x0010_0000).unwrap();
        assert!(main_fn.closed_static_cfg);
        assert!(patched.blocks.iter().all(|b| b.pc < 0x0010_1000 || b.pc >= 0x0010_3000));
    }

    #[test]
    fn ascii_run_trims_trailing_non_nul_arm_branch_words() {
        // An unreachable vtable callback containing `vsublo.f32 s0, s2, s1`
        // (0x3E310A60 = "`\n1>") immediately followed by `bhs +0` (0x2A000000
        // = "\x00\x00\x00*") must NOT be poisoned as an embedded ASCII literal
        // before Phase 1 vtable discovery walks it. Meanwhile a genuine
        // NUL-terminated string ("HelloWorld\0\0") right before an unreachable
        // `bhs +0` still marks the string words without poisoning the branch.
        let ex = make_exheader(0x0010_0000, 0x60, 0x0010_1000, 0x10);
        let mut code = vec![0u8; 0x2000];
        let put = |buf: &mut [u8], va: u32, w: u32| {
            let off = (va - 0x0010_0000) as usize;
            buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
        };
        // 0x100000: entry returns immediately.
        put(&mut code, 0x0010_0000, 0xE12F_FF1E); // bx lr
        // 0x100010: vtable callback (unreachable during Phase 0)
        put(&mut code, 0x0010_0010, 0xEEB4_0A41); // vcmp.f32 s0, s2
        put(&mut code, 0x0010_0014, 0xEEF1_FA10); // vmrs APSR_nzcv, FPSCR
        put(&mut code, 0x0010_0018, 0x3E31_0A60); // vsublo.f32 s0, s2, s1 (bytes "`\n1>")
        put(&mut code, 0x0010_001C, 0x2A00_0000); // bhs 0x100024 (bytes "\x00\x00\x00*")
        put(&mut code, 0x0010_0020, 0xE3A0_0001); // mov r0, #1
        put(&mut code, 0x0010_0024, 0xE12F_FF1E); // bx lr
        // 0x100030: genuine NUL-terminated string ("HelloWorld\0\0") followed by `bhs +0`
        code[0x30..0x3C].copy_from_slice(b"HelloWorld\0\0");
        put(&mut code, 0x0010_003C, 0x2A00_0000); // bhs 0x100044
        put(&mut code, 0x0010_0040, 0xE12F_FF1E); // bx lr
        put(&mut code, 0x0010_0044, 0xE12F_FF1E); // bx lr
        // .rodata vtable pointing to 0x100010
        put(&mut code, 0x0010_1000, 0x0010_0010);

        let (prog, _) = discover_program_with_options(&code, &ex, "ctr", DiscoverOptions::for_aot()).unwrap();
        let cb = prog.functions.iter().find(|f| f.entry == 0x0010_0010).expect("vtable callback discovered");
        assert!(cb.closed_static_cfg, "vtable callback must have closed static CFG (not poisoned by ascii_runs)");
        assert!(prog.blocks.iter().any(|b| b.pc == 0x0010_0024));
    }

    /// GCC `libgcc` `__aeabi_uidiv` / `__aeabi_idiv` (`rsbs Rm, Rm, #31; addne Rm, Rm, Rm, lsl #1;
    /// mov Rx, #0; addne pc, pc, Rm, lsl #2; nop`) and 2-insn `lsl #3` modulo unrolls must
    /// recover all 32 step targets as closed `switch_case` block starts with zero `indirect_sites`.
    #[test]
    fn discovers_libgcc_strided_addne_pc_division_and_mod_tables() {
        // 0x0010_0000: GCC libgcc __aeabi_uidiv body (32 stride-3 steps = 12 bytes/step)
        let mut words: Vec<u32> = vec![
            0xE16F_3F10, // 0x00: clz r3, r0
            0xE16F_2F11, // 0x04: clz r2, r1
            0xE042_3003, // 0x08: sub r3, r2, r3
            0xE273_301F, // 0x0C: rsbs r3, r3, #31
            0x1083_3083, // 0x10: addne r3, r3, r3, lsl #1
            0xE3A0_2000, // 0x14: mov r2, #0
        ];
        let addne_uidiv_pc = 0x0010_0000u32 + (words.len() as u32) * 4; // 0x0010_0018
        words.push(0x108F_F103); // 0x18: addne pc, pc, r3, lsl #2
        words.push(0xE320_F000); // 0x1C: nop
        let uidiv_base = addne_uidiv_pc + 8; // 0x0010_0020
        for step in 0..32u32 {
            let sh = 31 - step;
            words.push(0xE150_0001 | (sh << 7)); // cmp r0, r1, lsl #sh
            words.push(0xE0A2_2002); // adc r2, r2, r2
            words.push(0x2040_0001 | (sh << 7)); // subhs r0, r0, r1, lsl #sh
        }
        words.push(0xE1A0_0002); // mov r0, r2
        words.push(0xE12F_FF1E); // bx lr

        // Second function: GCC libgcc 2-insn LSL #3 modulo unroll (8 bytes/step)
        let mod_entry = 0x0010_0000u32 + (words.len() as u32) * 4;
        words.push(0xE16F_3F10); // clz r3, r0
        words.push(0xE16F_2F11); // clz r2, r1
        words.push(0xE042_3003); // sub r3, r2, r3
        words.push(0xE273_301F); // rsbs r3, r3, #31
        let addne_mod_pc = 0x0010_0000u32 + (words.len() as u32) * 4;
        words.push(0x108F_F183); // addne pc, pc, r3, lsl #3
        words.push(0xE320_F000); // nop
        let mod_base = addne_mod_pc + 8;
        for step in 0..32u32 {
            let sh = 31 - step;
            words.push(0xE150_0001 | (sh << 7)); // cmp r0, r1, lsl #sh
            words.push(0x2040_0001 | (sh << 7)); // subhs r0, r0, r1, lsl #sh
        }
        words.push(0xE12F_FF1E); // bx lr

        let text_bytes = words.len() * 4;
        let text_pages = text_bytes.div_ceil(0x1000);
        let ro_addr = 0x0010_0000 + (text_pages as u32) * 0x1000;
        let mut code = vec![0u8; (text_pages + 1) * 0x1000];
        for (i, w) in words.iter().enumerate() {
            code[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        // Expose mod_entry via a .rodata function pointer so both functions are discovered.
        let ro_off = (ro_addr - 0x0010_0000) as usize;
        code[ro_off..ro_off + 4].copy_from_slice(&mod_entry.to_le_bytes());
        let ex = make_exheader(0x0010_0000, text_bytes as u32, ro_addr, 4);

        let (prog, _) = discover_program_with_options(&code, &ex, "ctr", DiscoverOptions::for_aot()).unwrap();

        let fn_div = prog.functions.iter().find(|f| f.entry == 0x0010_0000).expect("uidiv function");
        assert!(fn_div.closed_static_cfg, "uidiv must be closed_static_cfg");
        assert!(
            fn_div.indirect_sites.is_empty(),
            "uidiv addne pc must resolve as switch_case, got {:?}",
            fn_div.indirect_sites
        );
        let div_blk = prog
            .blocks
            .iter()
            .find(|b| b.successors.iter().any(|e| e.site == addne_uidiv_pc))
            .expect("uidiv addne block");
        let div_sw: Vec<u32> = div_blk
            .successors
            .iter()
            .filter(|e| e.kind == "switch_case")
            .filter_map(|e| e.target)
            .collect();
        let want_div: Vec<u32> = (0..32u32).map(|k| uidiv_base + k * 12).collect();
        assert_eq!(div_sw, want_div);
        for &t in &want_div {
            assert!(
                prog.blocks.iter().any(|b| b.pc == t),
                "uidiv step target 0x{t:08X} must be a discovered block start"
            );
        }

        let fn_mod = prog.functions.iter().find(|f| f.entry == mod_entry).expect("mod function");
        assert!(fn_mod.closed_static_cfg, "mod must be closed_static_cfg");
        assert!(
            fn_mod.indirect_sites.is_empty(),
            "mod addne pc lsl #3 must resolve as switch_case, got {:?}",
            fn_mod.indirect_sites
        );
        let mod_blk = prog
            .blocks
            .iter()
            .find(|b| b.successors.iter().any(|e| e.site == addne_mod_pc))
            .expect("mod addne block");
        let mod_sw: Vec<u32> = mod_blk
            .successors
            .iter()
            .filter(|e| e.kind == "switch_case")
            .filter_map(|e| e.target)
            .collect();
        let want_mod: Vec<u32> = (0..32u32).map(|k| mod_base + k * 8).collect();
        assert_eq!(mod_sw, want_mod);
        for &t in &want_mod {
            assert!(
                prog.blocks.iter().any(|b| b.pc == t),
                "mod step target 0x{t:08X} must be a discovered block start"
            );
        }
    }

    #[test]
    fn rank5_fallthrough_splits_into_tail_call_without_cloning() {
        let base = 0x0010_0000u32;
        let mut code = vec![0u8; 0x1000];
        let mut put = |off: usize, w: u32| {
            code[off..off + 4].copy_from_slice(&w.to_le_bytes());
        };
        // 0x100000 (entry): calls fn_a (0x100010) and fn_b (0x100018) directly.
        put(0x00, 0xEB00_0002); // bl 0x100010 (fn_a)
        put(0x04, 0xEB00_0003); // bl 0x100018 (fn_b)
        put(0x08, 0xE12F_FF1E); // bx lr
        put(0x0C, 0xE1A0_0000); // nop
        // 0x100010 (fn_a): adds r0, r0, #1; mov r1, #7 -> falls straight through into fn_b (0x100018)!
        put(0x10, 0xE290_0001); // adds r0, r0, #1
        put(0x14, 0xE3A0_1007); // mov r1, #7
        // 0x100018 (fn_b): self-contained direct call target!
        put(0x18, 0xE0A0_0001); // adc r0, r0, r1
        put(0x1C, 0xE280_0002); // add r0, r0, #2
        put(0x20, 0xE12F_FF1E); // bx lr

        let ex = make_exheader(base, 0x24, base + 0x1000, 0);
        let (prog, _) = discover_program_with_options(&code, &ex, "ctr", DiscoverOptions::for_aot()).unwrap();
        let by_entry: std::collections::HashMap<u32, &AotFunction> =
            prog.functions.iter().map(|f| (f.entry, f)).collect();
        let fn_a = by_entry.get(&0x0010_0010).expect("fn_a must be discovered");
        let fn_b = by_entry.get(&0x0010_0018).expect("fn_b must be discovered");
        let fn_a_pcs: Vec<u32> = fn_a.block_ids.iter().map(|&b| prog.blocks[b].pc).collect();
        assert!(
            !fn_a_pcs.contains(&0x0010_0018),
            "Rank 5: fn_a must not clone fn_b on fallthrough: {fn_a_pcs:x?}"
        );
        assert!(
            fn_a.tail_calls.iter().any(|&(_, tgt)| tgt == 0x0010_0018),
            "Rank 5: fn_a must record fallthrough tail_call to fn_b: {:?}",
            fn_a.tail_calls
        );
        let fn_b_pcs: Vec<u32> = fn_b.block_ids.iter().map(|&b| prog.blocks[b].pc).collect();
        assert!(fn_b_pcs.contains(&0x0010_0018), "fn_b must own its own entry block");
    }

    #[test]
    fn rank5_shared_tail_promotion_threshold_and_loop_preservation() {
        let base = 0x0010_0000u32;
        let mut code = vec![0u8; 0x2000];
        let mut put = |off: usize, w: u32| {
            code[off..off + 4].copy_from_slice(&w.to_le_bytes());
        };
        let b_rel = |from_off: usize, to_off: usize, cond: u32| -> u32 {
            let diff = (to_off as i32) - (from_off as i32 + 8);
            (cond << 28) | 0x0A00_0000 | (((diff >> 2) as u32) & 0x00FF_FFFF)
        };
        let bl_rel = |from_off: usize, to_off: usize| -> u32 {
            let diff = (to_off as i32) - (from_off as i32 + 8);
            0xEB00_0000 | (((diff >> 2) as u32) & 0x00FF_FFFF)
        };

        // Entry 0x100000 calls 5 callers (c1..c5) that all jump into a large shared PUSH {r4,lr}
        // tail at 0x100100 (10 insns * 4 clones = 40 >= 32 waste -> MUST promote to shared_tail!),
        // plus 2 callers (s1, s2) that share a tiny 2-insn epilogue at 0x100180 (must stay inline!),
        // plus a loop function at 0x100200 (loop header must NEVER be promoted!).
        put(0x00, bl_rel(0x00, 0x30));
        put(0x04, bl_rel(0x04, 0x40));
        put(0x08, bl_rel(0x08, 0x50));
        put(0x0C, bl_rel(0x0C, 0x60));
        put(0x10, bl_rel(0x10, 0x70));
        put(0x14, bl_rel(0x14, 0x80));
        put(0x18, bl_rel(0x18, 0x90));
        put(0x1C, bl_rel(0x1C, 0x200));
        put(0x20, 0xE12F_FF1E); // bx lr

        // 5 callers jumping to shared PUSH {r4, lr} tail at 0x100100.
        for (i, off) in [0x30usize, 0x40, 0x50, 0x60, 0x70].into_iter().enumerate() {
            put(off, 0xE3A0_1000 | (i as u32 + 1)); // mov r1, #(i+1)
            put(off + 4, b_rel(off + 4, 0x100, 0xE)); // b 0x100100
        }

        // 2 callers jumping to tiny 2-insn leaf tail at 0x100180 (below threshold -> stays inline).
        put(0x80, 0xE3A0_1001); // mov r1, #1
        put(0x84, b_rel(0x84, 0x180, 0xE));
        put(0x90, 0xE3A0_1002); // mov r1, #2
        put(0x94, b_rel(0x94, 0x180, 0xE));

        // 0x100100: 10-insn self-contained shared tail starting with PUSH {r4, lr}
        put(0x100, 0xE92D_4010); // push {r4, lr}
        put(0x104, 0xE080_4001); // add r4, r0, r1
        put(0x108, 0xE084_4002); // add r4, r4, r2
        put(0x10C, 0xE084_4003); // add r4, r4, r3
        put(0x110, 0xE284_4001); // add r4, r4, #1
        put(0x114, 0xE284_4002); // add r4, r4, #2
        put(0x118, 0xE284_4003); // add r4, r4, #3
        put(0x11C, 0xE284_4004); // add r4, r4, #4
        put(0x120, 0xE1A0_0004); // mov r0, r4
        put(0x124, 0xE8BD_8010); // pop {r4, pc}

        // 0x100180: tiny 2-insn shared leaf tail (MUST NOT promote).
        put(0x180, 0xE080_0001); // add r0, r0, r1
        put(0x184, 0xE12F_FF1E); // bx lr

        // 0x100200: function with a 12-insn loop at 0x100210 jumped to by 0x100200 and itself.
        put(0x200, 0xE3A0_2000); // mov r2, #0
        put(0x204, b_rel(0x204, 0x210, 0xE)); // b loop_hdr
        put(0x210, 0xE282_2001); // loop_hdr: add r2, r2, #1
        for k in 1..10usize {
            put(0x210 + k * 4, 0xE080_0002); // add r0, r0, r2
        }
        put(0x238, 0xE352_000A); // cmp r2, #10
        put(0x23C, b_rel(0x23C, 0x210, 0x1)); // bne loop_hdr
        put(0x240, 0xE12F_FF1E); // bx lr

        let ex = make_exheader(base, 0x244, base + 0x1000, 0);
        let (prog, _) = discover_program_with_options(&code, &ex, "ctr", DiscoverOptions::for_aot()).unwrap();
        let by_entry: std::collections::HashMap<u32, &AotFunction> =
            prog.functions.iter().map(|f| (f.entry, f)).collect();

        // 1. Large PUSH {lr} shared tail at 0x100100 MUST be promoted with origin == "shared_tail".
        let st = by_entry
            .get(&0x0010_0100)
            .expect("Rank 5: large shared PUSH {lr} tail 0x100100 must promote");
        assert_eq!(st.origin, "shared_tail");
        for caller_pc in [0x0010_0030u32, 0x0010_0040, 0x0010_0050, 0x0010_0060, 0x0010_0070] {
            let cf = by_entry[&caller_pc];
            let pcs: Vec<u32> = cf.block_ids.iter().map(|&b| prog.blocks[b].pc).collect();
            assert!(
                !pcs.contains(&0x0010_0100),
                "Rank 5: caller 0x{caller_pc:08X} must not clone promoted shared_tail 0x100100"
            );
            assert!(
                cf.tail_calls.iter().any(|&(_, t)| t == 0x0010_0100),
                "Rank 5: caller 0x{caller_pc:08X} must tail-call 0x100100"
            );
        }

        // 2. Tiny 2-insn shared tail at 0x100180 MUST stay inline (not promoted).
        assert!(
            !by_entry.contains_key(&0x0010_0180),
            "Rank 5: tiny 2-insn epilogue 0x100180 must stay inline"
        );

        // 3. Loop header 0x100210 MUST NOT be split out of 0x100200.
        assert!(
            !by_entry.contains_key(&0x0010_0210),
            "Rank 5: loop header 0x100210 must never be promoted"
        );
        let f_loop = by_entry[&0x0010_0200];
        let loop_pcs: Vec<u32> = f_loop.block_ids.iter().map(|&b| prog.blocks[b].pc).collect();
        assert!(loop_pcs.contains(&0x0010_0210));
    }

    #[test]
    fn rank5_subsumes_noisy_mid_function_address_taken_root() {
        let base = 0x0010_0000u32;
        let mut code = vec![0u8; 0x2000];
        let mut put = |off: usize, w: u32| {
            code[off..off + 4].copy_from_slice(&w.to_le_bytes());
        };
        // Entry 0x100000 calls fn_big at 0x100010.
        put(0x00, 0xEB00_0002); // bl 0x100010
        put(0x04, 0xE12F_FF1E); // bx lr

        // fn_big (0x100010): pushes {r4, lr}, branches to a mid-function join block at 0x100020
        // which exits with unmatched POP {r4, pc}. .rodata also contains a noisy pointer to 0x100020!
        put(0x10, 0xE92D_4010); // push {r4, lr}
        put(0x14, 0xE350_0000); // cmp r0, #0
        put(0x18, 0x0A00_0000); // beq 0x100020
        put(0x1C, 0xE280_0001); // add r0, r0, #1
        // 0x100020: mid-function block-start label referenced by noisy .rodata pointer (unmatched POP {r4, pc})!
        put(0x20, 0xE280_4002); // add r4, r0, #2
        put(0x24, 0xE080_0004); // add r0, r0, r4
        put(0x28, 0xE8BD_8010); // pop {r4, pc}

        // .rodata at offset 0x1000: noisy pointer to mid-function 0x00100020.
        put(0x1000, 0x0010_0020);

        let ex = make_exheader(base, 0x2C, base + 0x1000, 4);
        let (prog, _) = discover_program_with_options(&code, &ex, "ctr", DiscoverOptions::for_aot()).unwrap();
        let by_entry: std::collections::HashMap<u32, &AotFunction> =
            prog.functions.iter().map(|f| (f.entry, f)).collect();

        // Noisy mid-function root 0x100020 MUST be subsumed into 0x100010 (not cloned as its own fn),
        // while 0x100020 remains a block owned by 0x100010 (so dispatch resume still covers it!).
        assert!(
            !by_entry.contains_key(&0x0010_0020),
            "Rank 5: noisy mid-function address_taken root 0x100020 must be subsumed"
        );
        let f_big = by_entry[&0x0010_0010];
        let pcs: Vec<u32> = f_big.block_ids.iter().map(|&b| prog.blocks[b].pc).collect();
        assert!(
            pcs.contains(&0x0010_0020),
            "Rank 5: subsumed PC 0x100020 must remain covered by enclosing fn 0x100010: {pcs:x?}"
        );
    }
}
