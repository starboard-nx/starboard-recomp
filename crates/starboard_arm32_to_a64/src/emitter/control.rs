//! Control-flow, call/return, inline-leaf BL expansion, PC switch,
//! cold resume switch, and C++ helper call emission for `FnEmitter`.

use starboard_a64_elf::fxhash::{fx_map_cap, fx_set, FxHashMap, FxHashSet};

use starboard_a64_elf::builder::LabelId;
use starboard_a64_elf::encode::ShiftKind;

use crate::abi::*;
use crate::emit_ops::*;
use crate::emitter::alu::{has_unpredictable_operands, is_prefetch};
use crate::emitter::FnEmitter;
use crate::ir::{EdgeKind, IrBlock};
use crate::liveness::instruction_effects_raw;

impl<'a, 'b> FnEmitter<'a, 'b> {
    pub fn emit_exec_helper(
        &mut self,
        helper: &str,
        raw: u32,
        pc: u32,
        flush_flags: bool,
        reload_flags: bool,
        pass_native_vfp: bool,
    ) {
        let abi_v4 = self.is_abi_v4();
        let greg = self.guest_base_reg();
        let gpr_f = self.flush_promoted_gpr_items(self.written_promoted_gprs);
        Self::emit_paired_gpr_ops(&mut self.scratch.body, &gpr_f, false);
        if pass_native_vfp {
            let vfp_f = self.flush_promoted_vfp_items(self.written_promoted_vfp);
            Self::emit_paired_vfp_ops(&mut self.scratch.body, &vfp_f, false, greg);
        }
        self.clear_recent();
        if flush_flags && (self.ctx.cfg.block_entry_hooks || self.flags_dirty_in_block) {
            self.emit_flush_flags(false);
        }
        self.clear_mem_caches();
        self.w8_has_fpscr_bad = false;
        let restore_x3 = self.hoist_x3_gen && self.x3_gen_valid;
        if !restore_x3 {
            self.x3_gen_valid = false;
        }
        let vfp_mode = self.ctx.cfg.vfp_mode as u32;
        if abi_v4 {
            self.hot().ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
            self.hot().str_w(4, 9, OFF_CTX_BLOCKS_REM);
            self.hot().load_u32(0, raw);
            self.hot().load_u32(1, pc);
            self.hot().mov_x(2, 21);
            if pass_native_vfp {
                self.hot().movz_w(3, vfp_mode, 0);
            } else {
                self.emit_csvfp_flush_call_to(false);
            }
        } else {
            self.hot().str_w(4, 20, OFF_CTX_BLOCKS_REM);
            self.hot().load_u32(0, raw);
            self.hot().load_u32(1, pc);
            self.emit_load_frame_ptr(2, false);
            self.hot().mov_x(3, 20);
            self.hot().mov_x(4, 21);
            if pass_native_vfp {
                self.hot().movz_w(5, vfp_mode, 0);
            } else {
                self.emit_csvfp_flush_call_to(false);
            }
        }
        let sample_slot = if helper == "sm3dl_asm_exec_vfp" { 14 } else { 9 };
        self.emit_sample_helper_enter(sample_slot);
        let resolved_helper = if abi_v4 {
            match helper {
                "sm3dl_asm_exec_vfp" => "sm3dl_asm_v4_exec_vfp",
                "sm3dl_asm_exec_misc" => "sm3dl_asm_v4_exec_misc",
                other => other,
            }
        } else {
            helper
        };
        let sym = self.intern_sym(resolved_helper);
        self.hot().bl_sym(sym);
        self.hot().and_x_imm(0, 0, 0xFFFF_FFFF_0000_00FF);
        self.emit_sample_helper_leave();
        if abi_v4 {
            self.hot().ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
            self.hot().ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
        } else {
            self.hot().ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
        }
        let gpr_r = self.reload_promoted_gpr_items(0x7FFF);
        Self::emit_paired_gpr_ops(&mut self.scratch.body, &gpr_r, true);
        if pass_native_vfp {
            let vfp_r = self.flush_promoted_vfp_items(0xFFFF_FFFF);
            Self::emit_paired_vfp_ops(&mut self.scratch.body, &vfp_r, true, greg);
        } else {
            self.emit_csvfp_reload_call_to(false);
        }
        self.clear_recent();
        if reload_flags {
            self.emit_reload_flags(false);
            self.flags_dirty_in_block = true;
        }
        let err_epi = if reload_flags {
            self.epi_reached = true;
            self.epi_lbl
        } else {
            self.fault_epilogue_label()
        };
        self.hot().tst_w_imm(0, 0xFF);
        self.emit_cold_b(CC_NE, err_epi);
        if restore_x3 {
            self.hot().ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
        }
        if self.plan.needs_mem_reads {
            self.hot().movz_w(16, 0x2000, 0);
        }
        if self.plan.wcache_fp_reg.is_some() {
            self.hot().movz_w(17, 0x2000, 0);
        }
    }

    pub fn emit_direct_branch(&mut self, target: u32) {
        if self.block_pcs.contains(&target) {
            if !self.ctx.cfg.block_entry_hooks
                && self.in_cond_depth == 0
                && self.nzcv_in_hw_only
                && self.block_live_in.get(&target).copied().unwrap_or(0xF) == 0
            {
                self.nzcv_in_hw_only = false;
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
            }
            if self.in_cond_depth == 0 && self.next_block_pc == Some(target) {
                return;
            }
            let lbl = self.branch_target_label(target);
            self.hot().b_lbl(lbl);
        } else if !self.force_branch_returns && self.ctx.function_symbols.contains_key(&target) {
            let nf = self.uses_flags
                && !self.ctx.cfg.block_entry_hooks
                && (!self.flags_dirty_in_block || !self.callee_needs_flags(target));
            let tlbl = self.tail_label(target, nf);
            if nf {
                if self.in_cond_depth == 0 {
                    self.nzcv_in_hw_only = false;
                    self.hw_nzcv_valid = false;
                    self.hw_nz_valid = false;
                }
                self.hot().b_lbl(tlbl);
            } else {
                self.emit_materialize_nzcv();
                self.hot().b_lbl(tlbl);
            }
        } else {
            self.emit_return_flow_imm(1, target, 0);
        }
    }

    pub fn emit_pc_switch(&mut self, wreg: u32, targets: &[u32], default_branch: bool) {
        let default_kind = if default_branch { 1 } else { 5 };
        if targets.is_empty() {
            self.emit_return_flow_reg(default_kind, wreg);
            return;
        }

        if targets.len() >= 4 {
            self.emit_materialize_nzcv();
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            if !self.hoist_x3_gen {
                self.x3_gen_valid = false;
            }
            let tab_lbl = self.new_label();
            let loop_lbl = self.new_label();
            let hit_lbl = self.new_label();
            let miss_lbl = self.new_label();
            if self.small_function {
                self.hot().adr_lbl(12, tab_lbl);
            } else {
                self.hot().adrp_lbl(12, tab_lbl);
                self.hot().add_lo12_lbl(12, 12, tab_lbl);
            }
            self.hot().mov_w(9, WZR);
            self.hot().load_u32(11, targets.len() as u32);
            self.hot().bind(loop_lbl);
            self.hot().cmp_w(9, 11);
            self.hot().b_cond_lbl(CC_HS, miss_lbl);
            self.hot().add_w(13, 9, 11);
            self.hot().lsr_w_imm(13, 13, 1);
            self.hot().ldr_x_reg_lsl3(14, 12, 13);
            self.hot().cmp_w(wreg, 14);
            self.hot().b_cond_lbl(CC_EQ, hit_lbl);
            self.hot().add_w_imm(14, 13, 1);
            self.hot().csel_w(9, 14, 9, CC_HI);
            self.hot().csel_w(11, 13, 11, CC_LO);
            self.hot().b_lbl(loop_lbl);
            self.hot().bind(hit_lbl);
            self.hot().add_x_asr(12, 12, 14, 32);
            self.hot().br(12);
            self.hot().bind(miss_lbl);
            self.emit_return_flow_reg(default_kind, wreg);

            self.scratch.cold.align(8);
            self.scratch.cold.bind(tab_lbl);
            for &t in targets {
                let blbl = self.blk_label(t);
                self.scratch.cold.data_word(t);
                self.scratch.cold.word_label_diff(blbl, tab_lbl);
            }
            return;
        }

        for &t in targets {
            self.emit_materialize_nzcv();
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            let blbl = self.blk_label(t);
            self.hot().load_u32(9, t);
            self.hot().cmp_w(wreg, 9);
            if self.small_function {
                self.hot().b_cond_lbl(CC_EQ, blbl);
            } else {
                let skip = self.new_label();
                self.hot().b_cond_lbl(CC_NE, skip);
                self.hot().b_lbl(blbl);
                self.hot().bind(skip);
            }
        }
        self.emit_return_flow_reg(default_kind, wreg);
    }

    pub fn emit_cold_resume_switch(
        &mut self,
        resume_lbl: LabelId,
        fn_entry: u32,
        extra_entries: &[u32],
        load_entry: bool,
        main_entry_resume_lbl: Option<LabelId>,
    ) {
        let mut pairs: Vec<(u32, u32)> = extra_entries
            .iter()
            .map(|&t| (t.wrapping_sub(fn_entry), t))
            .collect();
        pairs.sort_unstable();
        let bad_pc_lbl = self.new_label();
        let need_resume_x3 = self.hoist_x3_gen
            && extra_entries.iter().any(|e| self.x3_need.contains(e));

        self.scratch.cold.bind(resume_lbl);
        // CY-1: For indirect-rejected functions (`OwnerEntry == fn_entry ^ 1`), `sm3dl_afast_run_loop`
        // and `sm3dl_afast_call_one` invoke the main entry with `w0 = 1, w3 = fn_entry`; bounce
        // straight back to `main_lbl` before mid-function resume reloads.
        if let Some(main_lbl) = main_entry_resume_lbl {
            self.scratch.cold.load_u32(9, fn_entry);
            self.scratch.cold.cmp_w(3, 9);
            if self.small_function {
                self.scratch.cold.b_cond_lbl(CC_EQ, main_lbl);
            } else {
                let not_main = self.new_label();
                self.scratch.cold.b_cond_lbl(CC_NE, not_main);
                self.scratch.cold.b_lbl(main_lbl);
                self.scratch.cold.bind(not_main);
            }
        }
        // CL-1: If a mid-function resume/dispatch target enters with `w4 == 0`, exit cleanly via
        // BlockLimit(w3) when any extra entry is an unchecked acyclic interior block (4 B via shared tail).
        if extra_entries.iter().any(|e| !self.blim_checked_blocks.contains(e)) {
            self.used_blim_raw_full = true;
            let lbl = self.blim_raw_full_lbl;
            if self.small_function {
                self.scratch.cold.cbz_lbl(0, 4, lbl);
            } else {
                let ok = self.new_label();
                self.scratch.cold.cbnz_lbl(0, 4, ok);
                self.scratch.cold.b_lbl(lbl);
                self.scratch.cold.bind(ok);
            }
        }
        if self.skipped_prologue_gprs != 0 {
            let g_items = self.reload_promoted_gpr_items(self.skipped_prologue_gprs);
            Self::emit_paired_gpr_ops(&mut self.scratch.cold, &g_items, true);
        }
        if self.plan.needs_guest && self.skipped_prologue_vfp != 0 {
            let v_items = self.flush_promoted_vfp_items(self.skipped_prologue_vfp);
            let greg = self.guest_base_reg();
            Self::emit_paired_vfp_ops(&mut self.scratch.cold, &v_items, true, greg);
        }
        if self.main_entry_flags_dead && !self.entry_flags_dead {
            self.emit_reload_flags(true);
        }
        if self.plan.needs_mem_reads {
            self.scratch.cold.movz_w(16, 0x2000, 0);
        }
        if self.plan.wcache_fp_reg.is_some() || self.plan.stream_read_bases[1].is_some() {
            self.scratch.cold.movz_w(17, 0x2000, 0);
        }
        if self.fn_wtlb_poison_mask != 0 {
            let mask = self.fn_wtlb_poison_mask;
            self.scratch.cold.movn_w(9, 0, 0);
            if (mask & 1) != 0 {
                self.scratch.cold.fmov_s_w(0, 9);
            }
            if (mask & 2) != 0 {
                self.scratch.cold.fmov_s_w(1, 9);
            }
            if (mask & 4) != 0 {
                self.scratch.cold.fmov_s_w(2, 9);
            }
            if (mask & 8) != 0 {
                self.scratch.cold.fmov_s_w(3, 9);
            }
        }
        if load_entry {
            self.scratch.cold.load_u32(9, fn_entry);
        }
        self.scratch.cold.sub_w(9, 3, 9);

        if pairs.len() >= 4 {
            let tab_lbl = self.new_label();
            let loop_lbl = self.new_label();
            let hit_lbl = self.new_label();
            if self.small_function {
                self.scratch.cold.adr_lbl(12, tab_lbl);
            } else {
                self.scratch.cold.adrp_lbl(12, tab_lbl);
                self.scratch.cold.add_lo12_lbl(12, 12, tab_lbl);
            }
            self.scratch.cold.mov_w(10, WZR);
            self.scratch.cold.load_u32(11, pairs.len() as u32);
            self.scratch.cold.bind(loop_lbl);
            self.scratch.cold.cmp_w(10, 11);
            self.scratch.cold.b_cond_lbl(CC_HS, bad_pc_lbl);
            self.scratch.cold.add_w(13, 10, 11);
            self.scratch.cold.lsr_w_imm(13, 13, 1);
            self.scratch.cold.ldr_x_reg_lsl3(14, 12, 13);
            self.scratch.cold.cmp_w(9, 14);
            self.scratch.cold.b_cond_lbl(CC_EQ, hit_lbl);
            self.scratch.cold.add_w_imm(14, 13, 1);
            self.scratch.cold.csel_w(10, 14, 10, CC_HI);
            self.scratch.cold.csel_w(11, 13, 11, CC_LO);
            self.scratch.cold.b_lbl(loop_lbl);
            self.scratch.cold.bind(hit_lbl);
            self.scratch.cold.add_x_asr(12, 12, 14, 32);
            if need_resume_x3 {
                self.scratch.cold.ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
            }
            self.scratch.cold.br(12);
            self.scratch.cold.bind(bad_pc_lbl);
            self.scratch.cold.mov_w(9, 3);
            self.scratch.cold.movz_x(0, 5, 0);
            self.scratch.cold.orr_x_lsl(0, 0, 9, 32);
            self.scratch.cold.mov_x(1, XZR);
            self.scratch.cold.b_lbl(self.epi_raw_lbl);
            self.scratch.cold.align(8);
            self.scratch.cold.bind(tab_lbl);
            for (delta, t) in pairs {
                let blbl = self.blk_label(t);
                self.scratch.cold.data_word(delta);
                self.scratch.cold.word_label_diff(blbl, tab_lbl);
            }
            return;
        }

        if need_resume_x3 {
            self.scratch.cold.mov_w(11, 3);
            self.scratch.cold.ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
        }
        for (delta, t) in pairs {
            let blbl = self.blk_label(t);
            if delta <= 4095 {
                self.scratch.cold.cmp_w_imm(9, delta);
            } else {
                self.scratch.cold.load_u32(10, delta);
                self.scratch.cold.cmp_w(9, 10);
            }
            self.emit_cold_b_to_cold(CC_EQ, blbl);
        }
        self.scratch.cold.bind(bad_pc_lbl);
        self.scratch.cold.mov_w(9, if need_resume_x3 { 11 } else { 3 });
        self.scratch.cold.movz_x(0, 5, 0);
        self.scratch.cold.orr_x_lsl(0, 0, 9, 32);
        self.scratch.cold.mov_x(1, XZR);
        self.scratch.cold.b_lbl(self.epi_raw_lbl);
    }

    pub fn emit_check_call_return(
        &mut self,
        return_pc: u32,
        abnormal_lbl: Option<LabelId>,
        may_be_zero_ret: bool,
    ) {
        // CH1: Expand compact `x0 == 0` normal leaf return (`pc == state.r[14]`) when calling
        // a compiled fast-ABI function without `skip_ret_pc_check`.
        if may_be_zero_ret && self.fast_abi && self.omit_cpp_wrapper {
            let got_x0 = self.new_label();
            self.hot().cbnz_lbl(1, 0, got_x0);
            self.hot().ldr_w(9, 21, OFF_STATE_R + 14 * 4);
            self.hot().lsl_x_imm(0, 9, 32);
            self.hot().bind(got_x0);
        }
        // AV4: Under fast_abi, all fast functions and C++ flow boundaries guarantee x0[31:8] == 0,
        // eliminating `and x9, x0, #0xFFFF_FFFF_0000_00FF` on every BL/BLX call site.
        // CF1: Route unmatched call returns through `epi_abn_lbl` so abnormal `Returned(0)`
        // exits are normalized to `Branch(1)` and never leak `w0 == 0` with `pc != entry_lr`.
        let cmp_reg = if self.fast_abi {
            0u32
        } else {
            self.hot().and_x_imm(9, 0, 0xFFFF_FFFF_0000_00FF);
            9u32
        };
        let lo = return_pc & 0xFFFF;
        let hi = (return_pc >> 16) & 0xFFFF;
        if hi == 0 {
            self.hot().movz_x(10, lo, 32);
        } else if lo == 0 {
            self.hot().movz_x(10, hi, 48);
        } else {
            self.hot().movz_x(10, lo, 32);
            self.hot().movk_x(10, hi, 48);
        }
        self.hot().cmp_x(cmp_reg, 10);
        let tgt = match abnormal_lbl {
            Some(lbl) => lbl,
            None => {
                self.epi_abn_reached = true;
                self.epi_abn_lbl
            }
        };
        self.emit_cold_b(CC_NE, tgt);
    }

    pub fn emit_terminal(&mut self, block: &IrBlock) {
        let item = *block.insns.last().unwrap();
        let raw = item.raw;
        let pc = item.pc;
        let cond = (raw >> 28) & 0xF;

        // Hints overlapping loads to r15
        if raw == 0xF57F_F01F
            || is_prefetch(raw)
            || matches!(raw & 0xFFFF_FFF0, 0xF57F_F040 | 0xF57F_F050 | 0xF57F_F060)
        {
            self.emit_non_control(raw, pc);
            match block.successors.iter().find(|e| e.kind == EdgeKind::Fallthrough).and_then(|e| e.target) {
                Some(ft) => self.emit_goto_or_branch(ft),
                // The last word of the code, or one before a word discovery could not decode
                None => self.emit_return_flow_imm(5, pc.wrapping_add(4), 0),
            }
            return;
        }

        // UNPREDICTABLE operands (LDM pc!, {.., pc}, LDRB pc, ..): the runtime executes the
        // instruction and resumes after it
        if has_unpredictable_operands(raw) {
            // Condition 0xF is the unconditional space here, not "never".
            let skip = if cond == 0xF { None } else { self.begin_cond(raw, false) };
            self.emit_exec_helper("sm3dl_asm_exec_misc", raw, pc, true, true, false);
            self.emit_return_flow_imm(5, pc.wrapping_add(4), 0);
            self.end_cond(skip);
            if cond < 0xE {
                self.emit_goto_or_branch(pc.wrapping_add(4));
            }
            return;
        }

        // B / BL
        if (raw & 0x0E00_0000) == 0x0A00_0000 && cond != 0xF {
            let target = branch_target(pc, raw);
            if (raw & (1 << 24)) != 0 {
                let return_pc = pc.wrapping_add(4);
                // Inline-leaf BL expansion
                if let Some(&leaf_tgt) = self.plan.inlined_bl_targets.get(&block.pc) {
                    if let Some(leaf) = self.ctx.program_info.and_then(|p| p.inline_leaves.get(&leaf_tgt)) {
                        self.emit_inlined_leaf_bl(leaf, return_pc);
                        return;
                    }
                }

                let live_after = self.block_live_in.get(&return_pc).copied().unwrap_or(0xF);
                let dead_flags_cond_bl = cond < 0xE
                    && live_after == 0
                    && !self.ctx.cfg.block_entry_hooks
                    && self.ctx.function_symbols.contains_key(&target)
                    && !self.callee_reads_flags(target);
                let skip = if dead_flags_cond_bl {
                    self.begin_cond_dead_flags(raw)
                } else {
                    self.begin_cond(raw, false)
                };
                self.x3_gen_valid = false;
                if !self.ctx.cfg.lean_stats {
                    if self.is_abi_v4() {
                        self.hot().ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                        self.hot().ldr_x(9, 9, OFF_CTX_STATS);
                    } else {
                        self.hot().ldr_x(9, 20, OFF_CTX_STATS);
                    }
                    self.hot().ldr_x(10, 9, OFF_STATS_DIRECT_CALLS);
                    self.hot().add_x_imm(10, 10, 1);
                    self.hot().str_x(10, 9, OFF_STATS_DIRECT_CALLS);
                }
                self.hot().load_u32(9, return_pc);
                self.emit_store_guest_reg(9, 14);

                let mut flush_gprs: Option<u16> = None;
                let mut reload_gprs: Option<u16> = None;
                let mut flush_vfp: Option<u32> = None;
                let mut reload_vfp: Option<u32> = None;
                let mut ext_flags_preserved = false;
                let mut ext_no_in_flags = false;
                let mut fpscr_preserved = false;

                let mut prom_gpr_mask = 0u16;
                for (r, h) in self.plan.reg_map.iter().enumerate() {
                    if h.is_some() { prom_gpr_mask |= 1 << r; }
                }
                let mut prom_vfp_mask = 0u32;
                for (l, h) in self.plan.vfp_map.iter().enumerate() {
                    if h.is_some() { prom_vfp_mask |= 1 << l; }
                }
                let mut csgpr_mask = 0u16;
                for &(r, _) in &self.csgpr_items { csgpr_mask |= 1 << r; }
                let mut csvfp_mask = 0u32;
                for &(l, _) in &self.csvfp_items { csvfp_mask |= 1 << l; }

                if cond != 0xF && !self.ctx.cfg.block_entry_hooks {
                    if self.ctx.function_symbols.contains_key(&target) {
                        if let Some(sm) = self.ctx.program_info.and_then(|p| p.callee_summaries.get(&target)) {
                            if !sm.writes_fpscr_mode {
                                fpscr_preserved = true;
                            }
                            if !sm.may_throw {
                                let gtouch = sm.gpr_reads | sm.gpr_writes | (1 << 14);
                                let vtouch = sm.vfp_reads | sm.vfp_writes;
                                flush_gprs = Some(prom_gpr_mask & gtouch);
                                reload_gprs = Some(prom_gpr_mask & (sm.gpr_writes & !sm.preserved_gprs));
                                flush_vfp = Some(prom_vfp_mask & vtouch);
                                reload_vfp = Some(prom_vfp_mask & (sm.vfp_writes & !sm.preserved_vfp));
                            } else {
                                // BJ3: Even when `callee` may_throw (e.g. contains `BLX`), any
                                // callee-saved GPR/VFP strictly preserved on normal return
                                // (`x0 == return_pc`) skips reloading into ARM64 callee-saved regs.
                                if (prom_gpr_mask & sm.preserved_gprs) != 0 {
                                    reload_gprs = Some(prom_gpr_mask & !sm.preserved_gprs);
                                }
                                if (prom_vfp_mask & sm.preserved_vfp) != 0 {
                                    reload_vfp = Some(prom_vfp_mask & !sm.preserved_vfp);
                                }
                            }
                        }
                    } else if let Some(ext) = self.ctx.external_access.get(&target) {
                        let gtouch = ext.in_gpr_mask | ext.out_gpr_mask | (1 << 14);
                        flush_gprs = Some(prom_gpr_mask & gtouch);
                        reload_gprs = Some(prom_gpr_mask & ext.out_gpr_mask);
                        if !ext.touches_vfp {
                            flush_vfp = Some(0);
                            reload_vfp = Some(0);
                            fpscr_preserved = true;
                        }
                        if !ext.in_flags {
                            ext_no_in_flags = true;
                        }
                        if !ext.in_flags && !ext.out_flags {
                            ext_flags_preserved = true;
                        }
                    }
                }

                if self.has_csgpr {
                    if let Some(m) = flush_gprs.as_mut() { *m |= csgpr_mask; }
                    if let Some(m) = reload_gprs.as_mut() { *m |= csgpr_mask; }
                }
                if self.has_csvfp {
                    if let Some(m) = flush_vfp.as_mut() { *m |= csvfp_mask; }
                    if let Some(m) = reload_vfp.as_mut() { *m |= csvfp_mask; }
                }

                // BS3: Intersect pre-call promoted register flushes with per-call-site forward dirty
                // masks so promoted regs unmodified since prologue or previous call skip redundant spills.
                let (dirty_g, dirty_v) = if self.fast_abi && !self.ctx.cfg.block_entry_hooks {
                    self.call_dirty_in
                        .get(&pc)
                        .copied()
                        .unwrap_or((self.written_promoted_gprs, self.written_promoted_vfp))
                } else {
                    (self.written_promoted_gprs, self.written_promoted_vfp)
                };
                let eff_fg = flush_gprs
                    .map_or(self.written_promoted_gprs, |m| m & self.written_promoted_gprs)
                    & dirty_g;
                let eff_fv = flush_vfp
                    .map_or(self.written_promoted_vfp, |m| m & self.written_promoted_vfp)
                    & dirty_v;
                let cs_gpr_full = self.has_csgpr
                    && (csgpr_mask & self.written_promoted_gprs) != 0
                    && eff_fg == (csgpr_mask & self.written_promoted_gprs);
                let cs_vfp_full = self.has_csvfp
                    && (csvfp_mask & self.written_promoted_vfp) != 0
                    && eff_fv == (csvfp_mask & self.written_promoted_vfp);
                let cs_flush_both = cs_gpr_full && cs_vfp_full;
                if cs_flush_both {
                    self.emit_cs_flush_call_to(false);
                } else {
                    if cs_gpr_full {
                        self.emit_csgpr_flush_call_to(false);
                    } else if eff_fg != 0 {
                        self.emit_flush_gpr_subset(eff_fg, false);
                        self.clear_recent();
                    }
                    if cs_vfp_full {
                        self.emit_csvfp_flush_call_to(false);
                    } else if eff_fv != 0 {
                        self.emit_flush_vfp_subset(eff_fv, false);
                        self.clear_recent();
                    }
                }

                let skip_pre_flags = cond != 0xF
                    && !self.ctx.cfg.block_entry_hooks
                    && (!self.flags_dirty_in_block
                        || (ext_no_in_flags && live_after == 0)
                        || (self.ctx.function_symbols.contains_key(&target)
                            && (!self.callee_needs_flags(target)
                                || (!self.callee_reads_flags(target) && live_after == 0))));
                let abn_flush_flags = ext_no_in_flags
                    && skip_pre_flags
                    && self.flags_dirty_in_block
                    && self.uses_flags;
                if skip_pre_flags {
                    if ext_flags_preserved || abn_flush_flags {
                        self.emit_materialize_nzcv();
                    } else {
                        self.nzcv_in_hw_only = false;
                    }
                    self.hw_nzcv_valid = false;
                    self.hw_nz_valid = false;
                    self.clear_mem_caches();
                } else {
                    self.emit_flush_flags(false);
                }

                let is_fast_call = self.fast_abi
                    && self.ctx.program_info.map_or(false, |p| p.asm_entries.contains(&target));
                if is_fast_call {
                    let fname = fast_execute_symbol(target);
                    let sym = self.intern_sym(&fname);
                    if self.ctx.program_info.map_or(true, |p| p.has_resume_entries.contains(&target)) {
                        self.hot().mov_w(0, WZR);
                    }
                    self.hot().bl_sym(sym);
                } else {
                    if self.is_abi_v4() {
                        self.hot().ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                        self.hot().str_w(4, 9, OFF_CTX_BLOCKS_REM);
                        if let Some(fn_sym_base) = self.ctx.function_symbols.get(&target) {
                            let callee = mangle_execute_symbol(fn_sym_base);
                            let sym = self.intern_sym(&callee);
                            self.hot().mov_x(0, XZR);
                            self.hot().mov_x(1, 9);
                            self.hot().mov_x(2, 21);
                            self.hot().load_u32(3, target);
                            self.hot().bl_sym(sym);
                            self.hot().and_x_imm(0, 0, 0xFFFF_FFFF_0000_00FF);
                        } else {
                            self.emit_sample_helper_enter(12);
                            let sym = self.intern_sym("sm3dl_asm_v4_call_external");
                            self.hot().mov_x(0, 21);
                            self.hot().load_u32(1, target);
                            self.hot().bl_sym(sym);
                            self.hot().and_x_imm(0, 0, 0xFFFF_FFFF_0000_00FF);
                            self.emit_sample_helper_leave();
                        }
                    } else {
                        self.hot().str_w(4, 20, OFF_CTX_BLOCKS_REM);
                        if let Some(fn_sym_base) = self.ctx.function_symbols.get(&target) {
                            let callee = mangle_execute_symbol(fn_sym_base);
                            let sym = self.intern_sym(&callee);
                            self.emit_load_frame_ptr(0, false);
                            self.hot().mov_x(1, 20);
                            self.hot().mov_x(2, 21);
                            self.hot().load_u32(3, target);
                            self.hot().bl_sym(sym);
                            self.hot().and_x_imm(0, 0, 0xFFFF_FFFF_0000_00FF);
                        } else {
                            self.emit_sample_helper_enter(12);
                            let sym = self.intern_sym("sm3dl_asm_call_external");
                            self.hot().mov_x(0, 20);
                            self.hot().load_u32(1, target);
                            self.emit_load_frame_ptr(2, false);
                            self.hot().mov_x(3, 21);
                            self.hot().bl_sym(sym);
                            self.hot().and_x_imm(0, 0, 0xFFFF_FFFF_0000_00FF);
                            self.emit_sample_helper_leave();
                        }
                    }
                }

                // AZ3 + CF1 + CG1: Every compiled fast-ABI main entry in `asm_entries` guarantees
                // `flow.pc == return_pc` whenever `flow.kind == 0` (`w0 == 0`).
                let skip_ret_pc_check = self.fast_abi
                    && !self.ctx.cfg.block_entry_hooks
                    && is_fast_call
                    && self
                        .ctx
                        .program_info
                        .map_or(false, |p| p.all_compiled_returns_entry_lr || p.returns_entry_lr.contains(&target));

                let kept_gprs = match flush_gprs {
                    Some(m) => self.written_promoted_gprs & !m,
                    None => 0,
                };
                let kept_vfp = match flush_vfp {
                    Some(m) => self.written_promoted_vfp & !m,
                    None => 0,
                };
                let abn_lbl = if kept_gprs != 0 || kept_vfp != 0 || abn_flush_flags {
                    let lbl = self.new_label();
                    self.scratch.cold.bind(lbl);
                    if abn_flush_flags {
                        self.emit_flush_flags(true);
                    }
                    if kept_gprs != 0 {
                        self.emit_flush_gpr_subset_to(kept_gprs, false, true);
                    }
                    if kept_vfp != 0 {
                        self.emit_flush_vfp_subset_to(kept_vfp, false, true);
                    }
                    if skip_ret_pc_check {
                        self.scratch.cold.b_lbl(self.epi_raw_lbl);
                    } else {
                        self.epi_abn_reached = true;
                        self.scratch.cold.b_lbl(self.epi_abn_lbl);
                    }
                    Some(lbl)
                } else {
                    None
                };

                if !is_fast_call && self.fast_abi {
                    if self.is_abi_v4() {
                        self.hot().ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                        self.hot().ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
                    } else {
                        self.hot().ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
                    }
                }
                if skip_ret_pc_check {
                    let tgt = abn_lbl.unwrap_or(self.epi_raw_lbl);
                    self.emit_cold_cbnz(0, 0, tgt);
                } else {
                    self.emit_check_call_return(return_pc, abn_lbl, is_fast_call);
                }
                if !self.fast_abi {
                    if self.is_abi_v4() {
                        self.hot().ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                        self.hot().ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
                    } else {
                        self.hot().ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
                    }
                }
                // BT2: Prune post-call reloads of promoted GPRs/VFP lanes proven dead at `return_pc`.
                let (live_g, live_v) = self.post_call_live_masks(cond, return_pc);
                if live_g != 0x7FFF {
                    reload_gprs = Some(reload_gprs.unwrap_or(0x7FFF) & live_g);
                }
                if live_v != 0xFFFF_FFFF {
                    reload_vfp = Some(reload_vfp.unwrap_or(0xFFFF_FFFF) & live_v);
                }
                let cs_reload_both = self.has_csgpr
                    && self.has_csvfp
                    && reload_gprs == Some(csgpr_mask)
                    && reload_vfp == Some(csvfp_mask);
                if cs_reload_both {
                    self.emit_cs_reload_call_to(false);
                } else {
                    match reload_gprs {
                        None => {
                            let items = self.reload_promoted_gpr_items(0x7FFF);
                            Self::emit_paired_gpr_ops(&mut self.scratch.body, &items, true);
                            self.clear_recent();
                        }
                        Some(m) if self.has_csgpr && m == csgpr_mask => self.emit_csgpr_reload_call_to(false),
                        Some(m) => {
                            self.emit_reload_gpr_subset(m, false);
                            self.clear_recent();
                        }
                    }
                    match reload_vfp {
                        None => {
                            let items = self.flush_promoted_vfp_items(0xFFFF_FFFF);
                            let greg = self.guest_base_reg();
                            Self::emit_paired_vfp_ops(&mut self.scratch.body, &items, true, greg);
                            self.clear_recent();
                        }
                        Some(m) if self.has_csvfp && m == csvfp_mask => self.emit_csvfp_reload_call_to(false),
                        Some(m) => {
                            self.emit_reload_vfp_subset(m, false);
                            self.clear_recent();
                        }
                    }
                }

                let skip_post_flags = cond != 0xF
                    && !self.ctx.cfg.block_entry_hooks
                    && (ext_flags_preserved
                        || live_after == 0
                        || self.clean_passthrough.contains(&return_pc));
                if skip_post_flags {
                    self.hw_nzcv_valid = false;
                    self.hw_nz_valid = false;
                    self.nzcv_in_hw_only = false;
                    self.clear_mem_caches();
                } else {
                    self.emit_reload_flags(false);
                }
                if !fpscr_preserved {
                    self.emit_refresh_fpscr_cache(false);
                } else {
                    self.w8_has_fpscr_bad = false;
                }
                if self.hoist_x3_gen && self.x3_need.contains(&return_pc) {
                    self.hot().ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
                }
                self.end_cond(skip);
                self.emit_resume_or_branch(return_pc);
                return;
            }

            // B (unconditional or conditional)
            let normalized_guaranteed = block
                .successors
                .iter()
                .any(|e| e.kind == EdgeKind::Branch && e.target == Some(target) && !e.has_cond)
                && !block.successors.iter().any(|e| e.kind == EdgeKind::Fallthrough);
            if cond == 0xE || normalized_guaranteed {
                self.emit_direct_branch(target);
                return;
            }
            if self.small_function && self.block_pcs.contains(&target) && cond < 0xE {
                let ft_pc = pc.wrapping_add(4);
                let cur_ord = self.block_order.get(&block.pc).copied().unwrap_or(usize::MAX);
                let ft_dead = !self.ctx.cfg.block_entry_hooks
                    && self.block_live_in.get(&ft_pc).copied().unwrap_or(0xF) == 0;
                let tgt_dead = !self.ctx.cfg.block_entry_hooks
                    && self.block_live_in.get(&target).copied().unwrap_or(0xF) == 0;
                let ft_hw = !self.ctx.cfg.block_entry_hooks
                    && !ft_dead
                    && self.hw_backedge_safe.contains(&ft_pc)
                    && self.single_infunc_pred_blocks.contains(&ft_pc)
                    && !self.loop_fwd_labels.contains_key(&ft_pc)
                    && self.block_order.get(&ft_pc).copied().unwrap_or(0) > cur_ord;
                let ft_hw_live = self.uses_flags
                    && !self.ctx.cfg.block_entry_hooks
                    && !ft_dead
                    && !ft_hw
                    && self.next_block_pc == Some(ft_pc)
                    && self.single_infunc_pred_blocks.contains(&ft_pc)
                    && !self.loop_fwd_labels.contains_key(&ft_pc)
                    && !self.stream_copy_blocks.contains_key(&ft_pc)
                    && !self.pipelined_copy_blocks.contains_key(&ft_pc)
                    && (!self.entry_flags_dead
                        || !self.func.effective_dispatch_entries().contains(&ft_pc))
                    && self.block_order.get(&ft_pc).map_or(false, |&ord| {
                        let fblk = &self.func.blocks[ord];
                        fblk.insns.first().map_or(false, |i0| {
                            let e0 = instruction_effects_raw(i0.raw);
                            e0.flag_reads != 0
                                || (e0.flag_writes == 0
                                    && fblk.insns.get(1).map_or(false, |i1| {
                                        instruction_effects_raw(i1.raw).flag_reads != 0
                                    }))
                        })
                    });

                if self.nzcv_in_hw_only
                    && !tgt_dead
                    && target <= block.pc
                    && self.hw_backedge_safe.contains(&target)
                    && !(self.loop_fwd_labels.contains_key(&target)
                        && cur_ord < self.block_order.get(&target).copied().unwrap_or(0))
                {
                    self.hw_entry_targets.insert(target);
                    let ft_lbl = self.new_label();
                    let blim_hw = self.blim_hw_label(target);
                    let body_lbl = self.blk_body_label(target);
                    self.scratch.body.b_cond_lbl(invert_cond(cond), ft_lbl);
                    self.scratch.body.cbz_lbl(0, 4, blim_hw);
                    self.scratch.body.sub_w_imm(4, 4, 1);
                    if self.ctx.cfg.block_entry_hooks {
                        let (word_off, bit_pos) = bit_index_for_pc(target);
                        let hook_hw = self.hook_hw_label(target);
                        let skip_h = self.new_label();
                        if self.is_abi_v4() {
                            self.scratch.body.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                            self.scratch.body.ldr_x(9, 9, OFF_CTX_BLOCK_GATE);
                        } else {
                            self.scratch.body.ldr_x(9, 20, OFF_CTX_BLOCK_GATE);
                        }
                        self.scratch.body.cbz_lbl(1, 9, body_lbl);
                        self.scratch.body.ldr_x(10, 9, word_off);
                        self.scratch.body.tbz_lbl(10, bit_pos as u32, skip_h);
                        self.scratch.body.b_lbl(hook_hw);
                        self.scratch.body.bind(skip_h);
                    }
                    self.scratch.body.b_lbl(body_lbl);
                    self.scratch.body.bind(ft_lbl);
                    self.clear_recent();
                    if ft_hw {
                        self.direct_hw_blim_blocks.insert(ft_pc);
                        self.hw_entry_targets.insert(ft_pc);
                        self.nzcv_in_hw_only = false;
                        self.hw_nzcv_valid = false;
                        self.hw_nz_valid = false;
                        if self.next_block_pc != Some(ft_pc) {
                            let hlbl = self.hw_entry_label(ft_pc);
                            self.hot().b_lbl(hlbl);
                            return;
                        }
                    } else if ft_hw_live {
                        self.hw_ft_in_blocks.insert(ft_pc);
                        self.hw_entry_targets.insert(ft_pc);
                        self.pass_hw_nzcv_to_next_block = true;
                        self.nzcv_in_hw_only = false;
                        self.hw_nzcv_valid = false;
                        self.hw_nz_valid = false;
                        return;
                    } else if ft_dead {
                        self.nzcv_in_hw_only = false;
                        self.hw_nzcv_valid = false;
                        self.hw_nz_valid = false;
                    } else {
                        self.scratch.body.mrs_nzcv(24);
                        self.touched_w24 = true;
                        self.nzcv_in_hw_only = false;
                        self.hw_nzcv_valid = true;
                        self.hw_nz_valid = false;
                    }
                    self.emit_goto_or_branch(ft_pc);
                    return;
                }
                if self.nzcv_in_hw_only && !self.ctx.cfg.block_entry_hooks {
                    let tgt_hw = !tgt_dead
                        && self.hw_backedge_safe.contains(&target)
                        && self.single_infunc_pred_blocks.contains(&target)
                        && !self.loop_fwd_labels.contains_key(&target)
                        && self.block_order.get(&target).copied().unwrap_or(0) > cur_ord;
                    let tgt_ok = tgt_hw || tgt_dead;
                    let ft_ok = ft_hw || ft_dead;
                    let tgt_lbl = if tgt_hw {
                        self.hw_entry_label(target)
                    } else {
                        self.branch_target_label(target)
                    };
                    if tgt_ok && ft_ok {
                        if tgt_hw {
                            self.direct_hw_blim_blocks.insert(target);
                            self.hw_entry_targets.insert(target);
                        }
                        if ft_hw {
                            self.direct_hw_blim_blocks.insert(ft_pc);
                            self.hw_entry_targets.insert(ft_pc);
                        }
                        self.scratch.body.b_cond_lbl(cond, tgt_lbl);
                        self.clear_recent();
                        self.nzcv_in_hw_only = false;
                        self.hw_nzcv_valid = false;
                        self.hw_nz_valid = false;
                        if ft_hw && self.next_block_pc != Some(ft_pc) {
                            let hlbl = self.hw_entry_label(ft_pc);
                            self.hot().b_lbl(hlbl);
                        } else {
                            self.emit_goto_or_branch(ft_pc);
                        }
                        return;
                    }
                    if tgt_ok && ft_hw_live {
                        // BI2b: Pass live HW NZCV directly across physical fallthrough (e.g. CMP; BHI; BEQ)!
                        if tgt_hw {
                            self.direct_hw_blim_blocks.insert(target);
                            self.hw_entry_targets.insert(target);
                        }
                        self.hw_ft_in_blocks.insert(ft_pc);
                        self.hw_entry_targets.insert(ft_pc);
                        self.pass_hw_nzcv_to_next_block = true;
                        self.scratch.body.b_cond_lbl(cond, tgt_lbl);
                        self.clear_recent();
                        self.nzcv_in_hw_only = false;
                        self.hw_nzcv_valid = false;
                        self.hw_nz_valid = false;
                        return;
                    }
                    if tgt_ok {
                        if tgt_hw {
                            self.direct_hw_blim_blocks.insert(target);
                            self.hw_entry_targets.insert(target);
                        }
                        self.scratch.body.b_cond_lbl(cond, tgt_lbl);
                        self.clear_recent();
                        self.emit_materialize_nzcv();
                        self.hw_nzcv_valid = false;
                        self.hw_nz_valid = false;
                        self.emit_goto_or_branch(ft_pc);
                        return;
                    }
                    if ft_ok {
                        if ft_hw {
                            self.direct_hw_blim_blocks.insert(ft_pc);
                            self.hw_entry_targets.insert(ft_pc);
                        }
                        let ft_lbl = if ft_hw {
                            self.hw_entry_label(ft_pc)
                        } else {
                            self.branch_target_label(ft_pc)
                        };
                        self.scratch.body.b_cond_lbl(invert_cond(cond), ft_lbl);
                        self.clear_recent();
                        self.emit_materialize_nzcv();
                        self.hw_nzcv_valid = false;
                        self.hw_nz_valid = false;
                        self.hot().b_lbl(tgt_lbl);
                        return;
                    }
                }
                self.emit_materialize_nzcv();
                let tgt_lbl = self.branch_target_label(target);
                if self.hw_nzcv_valid {
                    self.hot().b_cond_lbl(cond, tgt_lbl);
                } else if self.hw_nz_valid && matches!(cond, 0 | 1 | 4 | 5) {
                    self.hw_nz_valid = false;
                    self.hot().b_cond_lbl(cond, tgt_lbl);
                } else if let Some((cached_pair, even_cc, odd_cc)) = self.hw_cond_test {
                    if cached_pair == (cond >> 1) {
                        let cc = if (cond & 1) == 0 { even_cc } else { odd_cc };
                        self.hot().b_cond_lbl(cc, tgt_lbl);
                    } else {
                        self.emit_branch_w24_cond(cond, tgt_lbl, false, false);
                    }
                } else {
                    self.emit_branch_w24_cond(cond, tgt_lbl, false, false);
                }
                self.emit_goto_or_branch(ft_pc);
                return;
            }
            if !self.force_branch_returns
                && self.small_function
                && self.ctx.function_symbols.contains_key(&target)
                && cond < 0xE
            {
                let ft_pc = pc.wrapping_add(4);
                let nf = self.uses_flags
                    && !self.ctx.cfg.block_entry_hooks
                    && (!self.flags_dirty_in_block || !self.callee_needs_flags(target));
                let tail_lbl = self.tail_label(target, nf);
                if self.nzcv_in_hw_only && nf {
                    self.scratch.body.b_cond_lbl(cond, tail_lbl);
                    self.clear_recent();
                    let cur_ord = self.block_order.get(&block.pc).copied().unwrap_or(usize::MAX);
                    let ft_dead = !self.ctx.cfg.block_entry_hooks
                        && self.block_live_in.get(&ft_pc).copied().unwrap_or(0xF) == 0;
                    let ft_hw = !self.ctx.cfg.block_entry_hooks
                        && !ft_dead
                        && self.hw_backedge_safe.contains(&ft_pc)
                        && self.single_infunc_pred_blocks.contains(&ft_pc)
                        && !self.loop_fwd_labels.contains_key(&ft_pc)
                        && self.block_order.get(&ft_pc).copied().unwrap_or(0) > cur_ord;
                    let ft_hw_live = self.uses_flags
                        && !self.ctx.cfg.block_entry_hooks
                        && !ft_dead
                        && !ft_hw
                        && self.next_block_pc == Some(ft_pc)
                        && self.single_infunc_pred_blocks.contains(&ft_pc)
                        && !self.loop_fwd_labels.contains_key(&ft_pc)
                        && !self.stream_copy_blocks.contains_key(&ft_pc)
                        && !self.pipelined_copy_blocks.contains_key(&ft_pc)
                        && (!self.entry_flags_dead
                            || !self.func.effective_dispatch_entries().contains(&ft_pc))
                        && self.block_order.get(&ft_pc).map_or(false, |&ord| {
                            let fblk = &self.func.blocks[ord];
                            fblk.insns.first().map_or(false, |i0| {
                                let e0 = instruction_effects_raw(i0.raw);
                                e0.flag_reads != 0
                                    || (e0.flag_writes == 0
                                        && fblk.insns.get(1).map_or(false, |i1| {
                                            instruction_effects_raw(i1.raw).flag_reads != 0
                                        }))
                            })
                        });
                    if ft_hw {
                        self.direct_hw_blim_blocks.insert(ft_pc);
                        self.hw_entry_targets.insert(ft_pc);
                        self.nzcv_in_hw_only = false;
                        self.hw_nzcv_valid = false;
                        self.hw_nz_valid = false;
                        if self.next_block_pc != Some(ft_pc) {
                            let hlbl = self.hw_entry_label(ft_pc);
                            self.hot().b_lbl(hlbl);
                            return;
                        }
                    } else if ft_hw_live {
                        self.hw_ft_in_blocks.insert(ft_pc);
                        self.hw_entry_targets.insert(ft_pc);
                        self.pass_hw_nzcv_to_next_block = true;
                        self.nzcv_in_hw_only = false;
                        self.hw_nzcv_valid = false;
                        self.hw_nz_valid = false;
                        return;
                    } else if ft_dead {
                        self.nzcv_in_hw_only = false;
                        self.hw_nzcv_valid = false;
                        self.hw_nz_valid = false;
                    } else {
                        self.emit_materialize_nzcv();
                        self.hw_nzcv_valid = false;
                        self.hw_nz_valid = false;
                    }
                } else {
                    self.emit_materialize_nzcv();
                    if self.hw_nzcv_valid {
                        self.hot().b_cond_lbl(cond, tail_lbl);
                    } else if self.hw_nz_valid && matches!(cond, 0 | 1 | 4 | 5) {
                        self.hw_nz_valid = false;
                        self.hot().b_cond_lbl(cond, tail_lbl);
                    } else if let Some((cached_pair, even_cc, odd_cc)) = self.hw_cond_test {
                        if cached_pair == (cond >> 1) {
                            let cc = if (cond & 1) == 0 { even_cc } else { odd_cc };
                            self.hot().b_cond_lbl(cc, tail_lbl);
                        } else {
                            self.emit_branch_w24_cond(cond, tail_lbl, false, false);
                        }
                    } else {
                        self.emit_branch_w24_cond(cond, tail_lbl, false, false);
                    }
                }
                self.emit_goto_or_branch(ft_pc);
                return;
            }
            let skip = if self.terminal_outgoing_flags_dead(block) {
                self.begin_cond_dead_flags(raw)
            } else {
                self.begin_cond(raw, false)
            };
            self.emit_direct_branch(target);
            self.end_cond(skip);
            self.emit_goto_or_branch(pc.wrapping_add(4));
            return;
        }

        // BX Rm
        if (raw & 0x0FFF_FFF0) == 0x012F_FF10 {
            let rm = (raw & 0xF) as u8;
            // BK3b: When `BX{cond} lr` has live HW-only NZCV and flags are dead both on return
            // (`return_flags_dead`) and on fallthrough (`ft_dead`), branch directly without `mrs x24, NZCV`.
            if rm == 14
                && cond < 0xE
                && !self.ctx.cfg.block_entry_hooks
                && self.small_function
                && self.nzcv_in_hw_only
                && self.return_flags_dead
            {
                let ft_pc = pc.wrapping_add(4);
                if self.block_live_in.get(&ft_pc).copied().unwrap_or(0xF) == 0 {
                    let skip = self.new_label();
                    self.scratch.body.b_cond_lbl(invert_cond(cond), skip);
                    self.nzcv_in_hw_only = false;
                    self.hw_nzcv_valid = false;
                    self.hw_nz_valid = false;
                    self.hw_cond_test = None;
                    self.clear_recent();
                    self.emit_return_lr_fast(pc);
                    self.hot().bind(skip);
                    self.clear_recent();
                    self.emit_goto_or_branch(ft_pc);
                    return;
                }
            }
            let skip = if self.terminal_outgoing_flags_dead(block) {
                self.begin_cond_dead_flags(raw)
            } else {
                self.begin_cond(raw, false)
            };
            if rm == 14 {
                self.emit_return_lr_fast(pc);
            } else if self.force_branch_returns {
                self.emit_load_guest_reg(9, rm, pc);
                self.emit_return_flow_reg(1, 9);
            } else {
                self.emit_load_guest_reg(9, rm, pc);
                // BN4: Skip pre-tail flag flush when interprocedural liveness proves no indirect
                // tail target reads incoming flags and this function's return flags are dead.
                let ind_tail_flags_dead = self.fast_abi
                    && self.return_flags_dead
                    && self.ctx.callee_flags.map_or(false, |cf| cf.indirect_tail_flags == 0);
                let nf = self.uses_flags
                    && !self.ctx.cfg.block_entry_hooks
                    && (!self.flags_dirty_in_block || ind_tail_flags_dead);
                let tlbl = self.tail_ind_label(nf);
                if nf {
                    if self.in_cond_depth == 0 {
                        self.nzcv_in_hw_only = false;
                        self.hw_nzcv_valid = false;
                        self.hw_nz_valid = false;
                    }
                    self.hot().b_lbl(tlbl);
                } else {
                    self.emit_materialize_nzcv();
                    self.hot().b_lbl(tlbl);
                }
            }
            self.end_cond(skip);
            if cond != 0xE {
                self.emit_goto_or_branch(pc.wrapping_add(4));
            }
            return;
        }

        // BLX Rm
        if (raw & 0x0FFF_FFF0) == 0x012F_FF30 {
            let rm = (raw & 0xF) as u8;
            let return_pc = pc.wrapping_add(4);
            let skip = if self.terminal_outgoing_flags_dead(block) {
                self.begin_cond_dead_flags(raw)
            } else {
                self.begin_cond(raw, false)
            };
            if self.fast_indirect {
                self.x3_gen_valid = false;
                let rm_w = self.reg_or_load(3, rm, pc);
                if rm_w != 3 {
                    self.hot().mov_w(3, rm_w);
                }
            } else {
                let rm_w = self.reg_or_load(14, rm, pc);
                if rm_w != 14 {
                    self.hot().mov_w(14, rm_w);
                }
            }
            self.hot().load_u32(9, return_pc);
            self.emit_store_guest_reg(9, 14);
            let (dirty_g, dirty_v) = if self.fast_abi && !self.ctx.cfg.block_entry_hooks {
                self.call_dirty_in
                    .get(&pc)
                    .copied()
                    .unwrap_or((self.written_promoted_gprs, self.written_promoted_vfp))
            } else {
                (self.written_promoted_gprs, self.written_promoted_vfp)
            };
            let greg = self.guest_base_reg();
            let gpr_f = self.flush_promoted_gpr_items(self.written_promoted_gprs & dirty_g);
            let vfp_f = self.flush_promoted_vfp_items(self.written_promoted_vfp & dirty_v);
            Self::emit_paired_gpr_ops(&mut self.scratch.body, &gpr_f, false);
            Self::emit_paired_vfp_ops(&mut self.scratch.body, &vfp_f, false, greg);
            self.clear_recent();
            // BN4: Skip pre-call flag flush on unconditional `BLX Rm` when neither any indirect
            // callee nor this caller's resume block reads incoming NZCV flags.
            let ind_call_flags_dead = self.fast_abi
                && self.ctx.callee_flags.map_or(false, |cf| cf.indirect_call_flags == 0)
                && self.block_live_in.get(&return_pc).copied().unwrap_or(0xF) == 0;
            if cond != 0xF
                && !self.ctx.cfg.block_entry_hooks
                && (!self.flags_dirty_in_block || ind_call_flags_dead)
            {
                self.nzcv_in_hw_only = false;
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
                self.clear_mem_caches();
            } else {
                self.emit_flush_flags(false);
            }
            let mut ind_ret_checked = false;
            if self.fast_indirect {
                ind_ret_checked = self.emit_inline_fast_indirect_call(return_pc);
            } else {
                let sym_name = if self.ctx.cfg.lean_stats {
                    MANGLED_INDIRECT
                } else {
                    "sm3dl_asm_call_indirect"
                };
                let sym = self.intern_sym(sym_name);
                if self.is_abi_v4() {
                    self.hot().ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    self.hot().str_w(4, 9, OFF_CTX_BLOCKS_REM);
                    self.hot().mov_w(0, 14);
                    self.hot().mov_x(1, XZR);
                    self.hot().mov_x(2, 9);
                } else {
                    self.hot().str_w(4, 20, OFF_CTX_BLOCKS_REM);
                    self.hot().mov_w(0, 14);
                    self.emit_load_frame_ptr(1, false);
                    self.hot().mov_x(2, 20);
                }
                self.hot().mov_x(3, 21);
                self.hot().bl_sym(sym);
                self.hot().and_x_imm(0, 0, 0xFFFF_FFFF_0000_00FF);
                if self.fast_abi {
                    if self.is_abi_v4() {
                        self.hot().ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                        self.hot().ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
                    } else {
                        self.hot().ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
                    }
                }
            }
            if !ind_ret_checked {
                self.emit_check_call_return(return_pc, None, self.fast_indirect);
            }
            if !self.fast_abi {
                if self.is_abi_v4() {
                    self.hot().ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    self.hot().ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
                } else {
                    self.hot().ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
                }
            }
            let (mut live_g, mut live_v) = self.post_call_live_masks(cond, return_pc);
            // CY-1: Fast-checked indirect calls returning `w0 == 0` only ran compiled main entries
            // in `asm_entries ∩ returns_entry_lr`; skip reloading callee-saved host regs proven
            // preserved across all compiled entries.
            if ind_ret_checked && cond != 0xF {
                if let Some(p) = self.ctx.program_info {
                    let mut csgpr_mask = 0u16;
                    for &(r, _) in &self.csgpr_items {
                        csgpr_mask |= 1u16 << r;
                    }
                    let mut csvfp_mask = 0u32;
                    for &(l, _) in &self.csvfp_items {
                        csvfp_mask |= 1u32 << l;
                    }
                    live_g &= !(p.indirect_preserved_gprs & !csgpr_mask);
                    live_v &= !(p.indirect_preserved_vfp & !csvfp_mask);
                }
            }
            let gpr_r = self.reload_promoted_gpr_items(live_g);
            let vfp_r = self.flush_promoted_vfp_items(live_v);
            Self::emit_paired_gpr_ops(&mut self.scratch.body, &gpr_r, true);
            Self::emit_paired_vfp_ops(&mut self.scratch.body, &vfp_r, true, greg);
            self.clear_recent();
            if cond != 0xF
                && !self.ctx.cfg.block_entry_hooks
                && (self.block_live_in.get(&return_pc).copied().unwrap_or(0xF) == 0
                    || (cond == 0xE && self.clean_passthrough.contains(&return_pc)))
            {
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
                self.nzcv_in_hw_only = false;
                self.clear_mem_caches();
            } else {
                self.emit_reload_flags(false);
            }
            let ind_fpscr_preserved = cond != 0xF
                && !self.ctx.cfg.block_entry_hooks
                && self.ctx.program_info.map_or(false, |p| !p.any_indirect_writes_fpscr);
            if !ind_fpscr_preserved {
                self.emit_refresh_fpscr_cache(false);
            } else {
                self.w8_has_fpscr_bad = false;
            }
            if self.hoist_x3_gen && self.x3_need.contains(&return_pc) {
                self.hot().ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
            }
            self.end_cond(skip);
            self.emit_resume_or_branch(return_pc);
            return;
        }

        // ADD pc, rn, op2
        if (raw & 0x0C00_0000) == 0 && ((raw >> 21) & 0xF) == 0x4 && ((raw >> 12) & 0xF) == 15 {
            let rn = ((raw >> 16) & 0xF) as u8;
            let indirect_call = block.successors.iter().any(|e| e.kind == EdgeKind::IndirectCall);
            let skip = if self.terminal_outgoing_flags_dead(block) {
                self.begin_cond_dead_flags(raw)
            } else {
                self.begin_cond(raw, false)
            };
            if !indirect_call && self.try_emit_direct_add_pc_switch(block, raw, pc) {
                self.end_cond(skip);
                if cond != 0xE {
                    self.emit_goto_or_branch(pc.wrapping_add(4));
                }
                return;
            }
            self.emit_operand2(raw, pc, 10, None);
            self.emit_load_guest_reg(9, rn, pc);
            if indirect_call {
                let return_pc = block
                    .successors
                    .iter()
                    .find(|e| e.kind == EdgeKind::Resume)
                    .unwrap()
                    .target
                    .unwrap();
                let dst = if self.fast_indirect {
                    self.x3_gen_valid = false;
                    3
                } else {
                    14
                };
                self.hot().add_w(dst, 9, 10);
                self.emit_indirect_call_w14(pc, cond, return_pc);
            } else {
                self.hot().add_w(14, 9, 10);
                self.emit_return_flow_reg(1, 14);
            }
            self.end_cond(skip);
            if cond != 0xE {
                if indirect_call {
                    self.emit_resume_or_branch(pc.wrapping_add(4));
                } else {
                    self.emit_goto_or_branch(pc.wrapping_add(4));
                }
            }
            return;
        }

        // MOV pc, op2 (BE1a + CU-3: handle IndirectCall+Resume, BK3b cond LR return, and BN4 indirect tail)
        if (raw & 0x0C00_0000) == 0 && ((raw >> 21) & 0xF) == 0xD && ((raw >> 12) & 0xF) == 15 {
            let is_link_return = (raw & 0x0200_0FFF) == 0x0000_000E;
            if is_link_return
                && (raw & (1 << 20)) == 0
                && cond < 0xE
                && !self.ctx.cfg.block_entry_hooks
                && self.small_function
                && self.nzcv_in_hw_only
                && self.return_flags_dead
            {
                let ft_pc = pc.wrapping_add(4);
                if self.block_live_in.get(&ft_pc).copied().unwrap_or(0xF) == 0 {
                    let skip = self.new_label();
                    self.scratch.body.b_cond_lbl(invert_cond(cond), skip);
                    self.nzcv_in_hw_only = false;
                    self.hw_nzcv_valid = false;
                    self.hw_nz_valid = false;
                    self.hw_cond_test = None;
                    self.clear_recent();
                    self.emit_return_lr_fast(pc);
                    self.hot().bind(skip);
                    self.clear_recent();
                    self.emit_goto_or_branch(ft_pc);
                    return;
                }
            }
            let indirect_call = !is_link_return
                && (raw & (1 << 20)) == 0
                && block.successors.iter().any(|e| e.kind == EdgeKind::IndirectCall)
                && block.successors.iter().any(|e| e.kind == EdgeKind::Resume && e.target.is_some());
            let skip = if self.terminal_outgoing_flags_dead(block) {
                self.begin_cond_dead_flags(raw)
            } else {
                self.begin_cond(raw, false)
            };
            if indirect_call {
                let return_pc = block
                    .successors
                    .iter()
                    .find(|e| e.kind == EdgeKind::Resume)
                    .unwrap()
                    .target
                    .unwrap();
                // BR4: Place indirect target directly in `w3` when `fast_indirect`, skipping `mov w3, w14`.
                let dst = if self.fast_indirect {
                    self.x3_gen_valid = false;
                    3
                } else {
                    14
                };
                self.emit_operand2(raw, pc, dst, None);
                self.emit_indirect_call_w14(pc, cond, return_pc);
            } else if is_link_return {
                self.emit_return_lr_fast(pc);
            } else if self.force_branch_returns {
                self.emit_operand2(raw, pc, 9, None);
                self.emit_return_flow_reg(1, 9);
            } else {
                self.emit_operand2(raw, pc, 9, None);
                let ind_tail_flags_dead = self.fast_abi
                    && self.return_flags_dead
                    && self.ctx.callee_flags.map_or(false, |cf| cf.indirect_tail_flags == 0);
                let nf = self.uses_flags
                    && !self.ctx.cfg.block_entry_hooks
                    && (!self.flags_dirty_in_block || ind_tail_flags_dead);
                let tlbl = self.tail_ind_label(nf);
                if nf {
                    if self.in_cond_depth == 0 {
                        self.nzcv_in_hw_only = false;
                        self.hw_nzcv_valid = false;
                        self.hw_nz_valid = false;
                    }
                    self.hot().b_lbl(tlbl);
                } else {
                    self.emit_materialize_nzcv();
                    self.hot().b_lbl(tlbl);
                }
            }
            self.end_cond(skip);
            if cond != 0xE {
                if indirect_call {
                    self.emit_resume_or_branch(pc.wrapping_add(4));
                } else {
                    self.emit_goto_or_branch(pc.wrapping_add(4));
                }
            }
            return;
        }

        // LDM ..., {..., pc}
        if (raw & 0x0E00_0000) == 0x0800_0000 && (raw & (1 << 20)) != 0 && (raw & (1 << 15)) != 0 {
            if cond < 0xE
                && self.uses_flags
                && self.in_cond_depth == 0
                && self.hw_nzcv_valid
                && self.nzcv_in_hw_only
                && self.terminal_outgoing_flags_dead(block)
            {
                self.nzcv_in_hw_only = false;
                if !self.dirty_in.get(&self.cur_block_pc).copied().unwrap_or(true)
                    && !self.touched_w24
                {
                    self.flags_dirty_in_block = false;
                }
            }
            self.emit_non_control(raw, pc);
            if cond != 0xE {
                self.emit_goto_or_branch(pc.wrapping_add(4));
            }
            return;
        }

        // LDR pc, ... (not a media instruction, bits 25 and 4 set, whose bits 15-12 are Ra: 15 there
        // means no accumulator, as in SMUAD / SMMUL / USAD8 at the end of a block)
        // (a load: STR pc at a block end does not leave the block and goes the ordinary way)
        if (raw & 0x0C00_0000) == 0x0400_0000
            && (raw & 0x0200_0010) != 0x0200_0010
            && (raw & (1 << 20)) != 0
            && ((raw >> 12) & 0xF) == 15
        {
            let skip = if self.terminal_outgoing_flags_dead(block) {
                self.begin_cond_dead_flags(raw)
            } else {
                self.begin_cond(raw, false)
            };
            if !self.try_emit_direct_ldr_pc_switch(raw, pc) {
                let mode = crate::emitter::block_ldr_pc_mode(block, raw);
                self.emit_single_memory(raw, pc, mode);
            }
            self.end_cond(skip);
            if cond != 0xE {
                self.emit_goto_or_branch(pc.wrapping_add(4));
            }
            return;
        }

        // SVC #imm24
        if (raw & 0x0F00_0000) == 0x0F00_0000 {
            let skip = self.begin_cond(raw, false);
            let epi = self.fault_epilogue_label();
            if epi == self.epi_lbl {
                self.emit_materialize_nzcv();
            }
            if self.is_abi_v4() {
                self.hot().ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                self.hot().str_w(4, 9, OFF_CTX_BLOCKS_REM);
                self.hot().ldr_x(9, 9, OFF_CTX_STATS);
            } else {
                self.hot().str_w(4, 20, OFF_CTX_BLOCKS_REM);
                self.hot().ldr_x(9, 20, OFF_CTX_STATS);
            }
            self.hot().ldr_x(10, 9, OFF_STATS_SVC_EXITS);
            self.hot().add_x_imm(10, 10, 1);
            self.hot().str_x(10, 9, OFF_STATS_SVC_EXITS);
            self.hot().load_u32(9, pc);
            self.hot().movz_x(0, 2, 0);
            self.hot().orr_x_lsl(0, 0, 9, 32);
            self.hot().load_u32(1, raw & 0x00FF_FFFF);
            self.hot().b_lbl(epi);
            self.end_cond(skip);
            if cond != 0xE {
                self.emit_resume_or_branch(pc.wrapping_add(4));
            }
            return;
        }

        // Ordinary non-control terminal falling through (CE3b: apply CC2 dead-flag HW NZCV
        // consumption + drop dead HW-only NZCV before falling through to `ft`!).
        let Some(ft) = block.successors.iter().find(|e| e.kind == EdgeKind::Fallthrough).and_then(|e| e.target) else {
            // No fall-through edge: a BLX to Thumb code (cond 0xF, only a resume edge; mixed
            // ARM/Thumb titles have them) or code that runs off its function.
            if (raw & 0xFE00_0000) == 0xFA00_0000 {
                // BLX <imm>: lr = the next instruction (`sub lr, pc, #4`, pc reading this
                // instruction's address + 8), then a branch to the Thumb target with bit 0 set,
                // which the runtime runs in Thumb state; its return to lr resumes this function.
                let offset = (((raw & 0x00FF_FFFF) << 8) as i32 >> 6) as u32;
                let target = pc.wrapping_add(8).wrapping_add(offset).wrapping_add((raw >> 23) & 2);
                self.emit_non_control(0xE24F_E004, pc);
                self.emit_return_flow_imm(1, target | 1, 0);
                return;
            }
            // Anything else goes the way it goes elsewhere (the runtime takes what is not
            // translated), then the runtime resumes after it.
            self.emit_non_control(raw, pc);
            if self.uses_flags
                && !self.flags_dirty_in_block
                && crate::liveness::instruction_effects_raw(raw).flag_writes != 0
            {
                self.flags_dirty_in_block = true;
            }
            self.emit_return_flow_imm(5, pc.wrapping_add(4), 0);
            return;
        };
        if cond < 0xE
            && self.uses_flags
            && !self.ctx.cfg.block_entry_hooks
            && self.in_cond_depth == 0
            && self.hw_nzcv_valid
            && self.nzcv_in_hw_only
            && crate::emitter::cond_run_op_ok(raw, cond)
            && !crate::emitter::cond_run_writes_flags(raw)
            && !crate::emitter::cond_run_reads_other_flags(raw)
            && !crate::emitter::is_branchless_pred_op(raw)
            && self.live_after_by_pc.get(&pc).copied().unwrap_or(0xF) == 0
        {
            self.nzcv_in_hw_only = false;
            if !self.dirty_in.get(&self.cur_block_pc).copied().unwrap_or(true)
                && !self.touched_w24
            {
                self.flags_dirty_in_block = false;
            }
        }
        self.emit_non_control(raw, pc);
        if self.uses_flags
            && !self.flags_dirty_in_block
            && crate::liveness::instruction_effects_raw(raw).flag_writes != 0
        {
            self.flags_dirty_in_block = true;
        }
        if self.nzcv_in_hw_only
            && !self.ctx.cfg.block_entry_hooks
            && self.block_live_in.get(&ft).copied().unwrap_or(0xF) == 0
        {
            self.nzcv_in_hw_only = false;
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
        }
        self.emit_goto_or_branch(ft);
    }

    /// CE3b: True iff CPSR NZCV flags are provably dead along EVERY outgoing edge of `block`.
    fn terminal_outgoing_flags_dead(&self, block: &IrBlock) -> bool {
        if self.ctx.cfg.block_entry_hooks || !self.small_function || block.successors.is_empty() {
            return false;
        }
        block.successors.iter().all(|e| match e.kind {
            EdgeKind::Fallthrough | EdgeKind::Resume => e
                .target
                .is_some_and(|t| self.block_live_in.get(&t).copied().unwrap_or(0xF) == 0),
            EdgeKind::Branch => e.target.is_some_and(|t| {
                if self.block_pcs.contains(&t) {
                    self.block_live_in.get(&t).copied().unwrap_or(0xF) == 0
                } else {
                    !self.force_branch_returns
                        && self.ctx.function_symbols.contains_key(&t)
                        && self
                            .ctx
                            .callee_flags
                            .is_some_and(|cf| cf.entry_live.get(&t).copied().unwrap_or(0xF) == 0)
                }
            }),
            EdgeKind::Return => self.return_flags_dead,
            EdgeKind::IndirectCall => {
                self.fast_abi
                    && self
                        .ctx
                        .callee_flags
                        .is_some_and(|cf| cf.indirect_call_flags == 0)
            }
            EdgeKind::IndirectBranch => {
                self.fast_abi
                    && self.return_flags_dead
                    && self
                        .ctx
                        .callee_flags
                        .is_some_and(|cf| cf.indirect_tail_flags == 0)
            }
            EdgeKind::Call | EdgeKind::DirectCall => e.target.is_some_and(|t| {
                self.ctx
                    .callee_flags
                    .is_some_and(|cf| cf.entry_live.get(&t).copied().unwrap_or(0xF) == 0)
            }),
            _ => false,
        })
    }

    /// BP1 + CF1: Inline the 2-way `gSm3dlAotFastEntryCache` probe with a dedicated per-site `blr x16`
    /// so every virtual/function-pointer callsite gets its own hardware BTB slot instead of
    /// thrashing the single shared `br x16` inside `sm3dl_afast_indirect`.
    /// When `all_compiled_returns_entry_lr` holds, the hot main-entry `blr x16` checks `cbnz w0`
    /// directly and returns `true` (moving the full `return_pc` check into `.cold` `miss_lbl`).
    /// Input: `w3` = guest target PC (`x3[63:32] == 0`). Output: `x0` = fast-ABI return, `w4` = blocks_rem.
    fn emit_inline_fast_indirect_call(&mut self, return_pc: u32) -> bool {
        let sym_fcache = self.intern_sym("gSm3dlAotFastEntryCache");
        let sym_ind = self.intern_sym("sm3dl_afast_indirect");
        let miss_lbl = self.new_label();
        let done_lbl = self.new_label();
        if self.ctx.cfg.sample_profile {
            let sym_hc = self.intern_sym("gSm3dlAotHelperCounts");
            self.hot().adrp_sym(9, sym_hc);
            self.hot().add_lo12_sym(9, 9, sym_hc);
            self.hot().ldr_x(10, 9, 7 * 8);
            self.hot().add_x_imm(10, 10, 1);
            self.hot().str_x(10, 9, 7 * 8);
        }
        self.hot().eor_w_sh(9, 3, 3, ShiftKind::Lsr, 11);
        self.hot().ubfx_w(9, 9, 2, 11);
        self.hot().adrp_sym(10, sym_fcache);
        self.hot().add_x_lsl(13, 10, 9, 4);
        self.hot().ldp_x(11, 12, 13, 0);
        self.hot().cmp_x_sh(3, 11, ShiftKind::Lsr, 32);
        self.hot().csel_x(11, 11, 12, CC_EQ);
        let fast_ret_chk = self.fast_abi
            && !self.ctx.cfg.block_entry_hooks
            && self.ctx.program_info.map_or(false, |p| p.all_compiled_returns_entry_lr);
        if fast_ret_chk {
            // CX-2: Both host `Sm3dlHostRustAotFindEntry` and C++ `sm3dl_afast_find_entry` (BY4)
            // only cache main entries with `(delta & 3) == 0 && delta != 0`, so bit 0 is always 0
            // and tag+nonzero collapses from 3 serial insns (`eor+cmn+ccmp`) to 2 (`cmp+ccmp`).
            self.hot().cmp_x_sh(3, 11, ShiftKind::Lsr, 32);
            self.hot().ccmp_w_imm(11, 0, 4, CC_EQ);
            self.emit_cold_b(CC_EQ, miss_lbl);
            self.hot().mov_w(0, WZR);
            self.hot().add_x_sxtw(16, 10, 11, 0);
            self.hot().blr(16);
            self.emit_cold_cbnz(0, 0, self.epi_raw_lbl);
            self.hot().bind(done_lbl);

            self.scratch.cold.bind(miss_lbl);
            self.scratch.cold.bl_sym(sym_ind);
            if self.omit_cpp_wrapper {
                let got_x0 = self.new_label();
                self.scratch.cold.cbnz_lbl(1, 0, got_x0);
                self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + 14 * 4);
                self.scratch.cold.lsl_x_imm(0, 9, 32);
                self.scratch.cold.bind(got_x0);
            }
            let lo = return_pc & 0xFFFF;
            let hi = (return_pc >> 16) & 0xFFFF;
            if hi == 0 {
                self.scratch.cold.movz_x(10, lo, 32);
            } else if lo == 0 {
                self.scratch.cold.movz_x(10, hi, 48);
            } else {
                self.scratch.cold.movz_x(10, lo, 32);
                self.scratch.cold.movk_x(10, hi, 48);
            }
            self.scratch.cold.cmp_x(0, 10);
            self.epi_abn_reached = true;
            self.emit_cold_b_to_cold(CC_NE, self.epi_abn_lbl);
            self.scratch.cold.b_lbl(done_lbl);
            true
        } else {
            self.hot().cmp_x_sh(3, 11, ShiftKind::Lsr, 32);
            self.hot().ccmp_w_imm(11, 0, 4, CC_EQ);
            self.emit_cold_b(CC_EQ, miss_lbl);
            self.hot().and_w_imm(0, 11, 1);
            self.hot().and_w_imm(11, 11, 0xFFFF_FFFE);
            self.hot().add_x_sxtw(16, 10, 11, 0);
            self.hot().blr(16);
            self.hot().bind(done_lbl);

            self.scratch.cold.bind(miss_lbl);
            self.scratch.cold.bl_sym(sym_ind);
            self.scratch.cold.b_lbl(done_lbl);
            false
        }
    }

    /// BT2 + CA3 + CX-3: Exact `(live_gprs, live_vfp)` bitmasks at `return_pc` after a direct/indirect call.
    fn post_call_live_masks(&self, cond: u32, return_pc: u32) -> (u16, u32) {
        if cond != 0xF
            && self.fast_abi
            && !self.ctx.cfg.block_entry_hooks
        {
            let m = self
                .fn_reg_live_in
                .get(&return_pc)
                .copied()
                .unwrap_or(crate::liveness::ALL_GPR_VFP_REGS);
            (((m as u16) & 0x7FFF) | (1 << 13), ((m >> 16) & 0xFFFF_FFFF) as u32)
        } else {
            (0x7FFF, 0xFFFF_FFFF)
        }
    }

    /// BE1a + CZ-1: Shared indirect-call emission for `ADD pc, rn, op2`, `MOV pc, op2`, and
    /// `LDR pc, [rn, ...]` with `EdgeKind::IndirectCall` + `EdgeKind::Resume`. Caller places
    /// target PC in `w3` (when `fast_indirect`) or `w14`, and guest `r14` (`lr`) was already written.
    pub(crate) fn emit_indirect_call_w14(&mut self, pc: u32, cond: u32, return_pc: u32) {
        let (dirty_g, dirty_v) = if self.fast_abi && !self.ctx.cfg.block_entry_hooks {
            self.call_dirty_in
                .get(&pc)
                .copied()
                .unwrap_or((self.written_promoted_gprs, self.written_promoted_vfp))
        } else {
            (self.written_promoted_gprs, self.written_promoted_vfp)
        };
        let greg = self.guest_base_reg();
        let gpr_f = self.flush_promoted_gpr_items(self.written_promoted_gprs & dirty_g);
        let vfp_f = self.flush_promoted_vfp_items(self.written_promoted_vfp & dirty_v);
        Self::emit_paired_gpr_ops(&mut self.scratch.body, &gpr_f, false);
        Self::emit_paired_vfp_ops(&mut self.scratch.body, &vfp_f, false, greg);
        self.clear_recent();
        // BN4: Skip pre-call flag flush on unconditional indirect calls when neither any indirect
        // callee nor this caller's resume block reads incoming NZCV flags.
        let ind_call_flags_dead = self.fast_abi
            && self.ctx.callee_flags.map_or(false, |cf| cf.indirect_call_flags == 0)
            && self.block_live_in.get(&return_pc).copied().unwrap_or(0xF) == 0;
        if cond != 0xF
            && !self.ctx.cfg.block_entry_hooks
            && (!self.flags_dirty_in_block || ind_call_flags_dead)
        {
            self.nzcv_in_hw_only = false;
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            self.clear_mem_caches();
        } else {
            self.emit_flush_flags(false);
        }
        self.x3_gen_valid = false;
        let mut ind_ret_checked = false;
        if self.fast_indirect {
            ind_ret_checked = self.emit_inline_fast_indirect_call(return_pc);
        } else {
            let sym_name = if self.ctx.cfg.lean_stats {
                MANGLED_INDIRECT
            } else {
                "sm3dl_asm_call_indirect"
            };
            let sym = self.intern_sym(sym_name);
            if self.is_abi_v4() {
                self.hot().ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                self.hot().str_w(4, 9, OFF_CTX_BLOCKS_REM);
                self.hot().mov_w(0, 14);
                self.hot().mov_x(1, XZR);
                self.hot().mov_x(2, 9);
            } else {
                self.hot().str_w(4, 20, OFF_CTX_BLOCKS_REM);
                self.hot().mov_w(0, 14);
                self.emit_load_frame_ptr(1, false);
                self.hot().mov_x(2, 20);
            }
            self.hot().mov_x(3, 21);
            self.hot().bl_sym(sym);
            self.hot().and_x_imm(0, 0, 0xFFFF_FFFF_0000_00FF);
            if self.fast_abi {
                if self.is_abi_v4() {
                    self.hot().ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    self.hot().ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
                } else {
                    self.hot().ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
                }
            }
        }
        if !ind_ret_checked {
            self.emit_check_call_return(return_pc, None, self.fast_indirect);
        }
        if !self.fast_abi {
            if self.is_abi_v4() {
                self.hot().ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                self.hot().ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
            } else {
                self.hot().ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
            }
        }
        let (mut live_g, mut live_v) = self.post_call_live_masks(cond, return_pc);
        if ind_ret_checked && cond != 0xF {
            if let Some(p) = self.ctx.program_info {
                let mut csgpr_mask = 0u16;
                for &(r, _) in &self.csgpr_items {
                    csgpr_mask |= 1u16 << r;
                }
                let mut csvfp_mask = 0u32;
                for &(l, _) in &self.csvfp_items {
                    csvfp_mask |= 1u32 << l;
                }
                live_g &= !(p.indirect_preserved_gprs & !csgpr_mask);
                live_v &= !(p.indirect_preserved_vfp & !csvfp_mask);
            }
        }
        let gpr_r = self.reload_promoted_gpr_items(live_g);
        let vfp_r = self.flush_promoted_vfp_items(live_v);
        Self::emit_paired_gpr_ops(&mut self.scratch.body, &gpr_r, true);
        Self::emit_paired_vfp_ops(&mut self.scratch.body, &vfp_r, true, greg);
        self.clear_recent();
        if cond != 0xF
            && !self.ctx.cfg.block_entry_hooks
            && (self.block_live_in.get(&return_pc).copied().unwrap_or(0xF) == 0
                || (cond == 0xE && self.clean_passthrough.contains(&return_pc)))
        {
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            self.nzcv_in_hw_only = false;
            self.clear_mem_caches();
        } else {
            self.emit_reload_flags(false);
        }
        let ind_fpscr_preserved = cond != 0xF
            && !self.ctx.cfg.block_entry_hooks
            && self.ctx.program_info.map_or(false, |p| !p.any_indirect_writes_fpscr);
        if !ind_fpscr_preserved {
            self.emit_refresh_fpscr_cache(false);
        } else {
            self.w8_has_fpscr_bad = false;
        }
        if self.hoist_x3_gen && self.x3_need.contains(&return_pc) {
            self.hot().ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
        }
        self.emit_resume_or_branch(return_pc);
    }

    fn emit_inlined_leaf_bl(&mut self, leaf: &crate::program_info::InlineLeafInfo, return_pc: u32) {
        if !self.ctx.cfg.lean_stats {
            if self.is_abi_v4() {
                self.hot().ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                self.hot().ldr_x(9, 9, OFF_CTX_STATS);
            } else {
                self.hot().ldr_x(9, 20, OFF_CTX_STATS);
            }
            self.hot().ldr_x(10, 9, OFF_STATS_DIRECT_CALLS);
            self.hot().add_x_imm(10, 10, 1);
            self.hot().str_x(10, 9, OFF_STATS_DIRECT_CALLS);
        }
        self.hot().load_u32(9, return_pc);
        self.emit_store_guest_reg(9, 14);

        let l_blocks = &leaf.blocks;
        let n_lb = l_blocks.len();
        // CE1: Exact backward flag liveness over `leaf.blocks` seeded with `ret_flags_live`.
        let ret_flags_live = if self.ctx.cfg.block_entry_hooks {
            crate::liveness::FLAG_NZCV
        } else {
            self.block_live_in
                .get(&return_pc)
                .copied()
                .unwrap_or(crate::liveness::FLAG_NZCV)
        };
        let leaf_liv = crate::liveness::compute_inline_leaf_liveness(l_blocks, ret_flags_live);
        let entry_flags_live = leaf_liv
            .block_live_in
            .get(&l_blocks[0].pc)
            .copied()
            .unwrap_or(crate::liveness::FLAG_NZCV);
        if !self.ctx.cfg.block_entry_hooks && entry_flags_live == 0 {
            self.nzcv_in_hw_only = false;
        } else {
            self.emit_materialize_nzcv();
        }
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;
        self.hw_cond_test = None;
        self.clear_mem_caches();
        self.known_u5_regs = 0;

        let inl_done_lbl = self.new_label();
        let mut need_done_lbl = false;
        let mut lb_labels: FxHashMap<u32, LabelId> = fx_map_cap(n_lb);
        for lb in l_blocks {
            lb_labels.insert(lb.pc, self.new_label());
        }

        let pre_dirty = self.flags_dirty_in_block;
        let mut inl_dirty_in: FxHashMap<u32, bool> = l_blocks.iter().map(|lb| (lb.pc, false)).collect();
        inl_dirty_in.insert(l_blocks[0].pc, pre_dirty);
        let mut post_dirty = false;
        for lb in l_blocks {
            let lb_d = inl_dirty_in[&lb.pc];
            let lb_w = lb.insns.iter().any(|li| {
                instruction_effects_raw(li.raw).flag_writes != 0
                    || (((li.raw >> 26) & 3) == 0
                        && (li.raw & (1 << 20)) != 0
                        && (li.raw & 0x0FB0_0000) != 0x0300_0000
                        && (li.raw & 0x0190_0000) != 0x0100_0000)
            });
            let out_d = lb_d || lb_w;
            for edge in &lb.successors {
                if edge.kind == EdgeKind::Return {
                    if out_d {
                        post_dirty = true;
                    }
                } else if let Some(t) = edge.target {
                    if inl_dirty_in.contains_key(&t) && out_d {
                        inl_dirty_in.insert(t, true);
                    }
                }
            }
        }

        // Temporarily swap caller liveness tables with `leaf_liv` so `flags_needed`,
        // `try_emit_pred_ccmp_chain`, `try_emit_pred_if_else`, `try_emit_cond_run`, and CC2
        // see exact per-PC liveness inside the inlined leaf.
        let saved_req = std::mem::replace(&mut self.required_flags_by_pc, leaf_liv.required_by_pc);
        let saved_live_after = std::mem::replace(&mut self.live_after_by_pc, leaf_liv.live_after_by_pc);
        let saved_blk_in = std::mem::replace(&mut self.block_live_in, leaf_liv.block_live_in);
        let saved_blk_out = std::mem::replace(&mut self.block_live_out, leaf_liv.block_live_out);
        let saved_cur_bpc = self.cur_block_pc;

        // CL-1: Only emit `inlblim` on intra-leaf backedge targets (acyclic inlined leaves
        // cannot loop or recurse, so skipping `cbz w4; sub w4, #1` + 44 B cold stub per call
        // site saves hot branches and code size while keeping termination bounds intact).
        let lb_ord: FxHashMap<u32, usize> = l_blocks.iter().enumerate().map(|(i, b)| (b.pc, i)).collect();
        let mut leaf_blim_checked: FxHashSet<u32> = fx_set();
        if self.ctx.cfg.block_entry_hooks || !self.fast_abi {
            for lb in l_blocks {
                leaf_blim_checked.insert(lb.pc);
            }
        } else {
            for (src_i, lb) in l_blocks.iter().enumerate() {
                for edge in &lb.successors {
                    if let Some(ti) = edge.target {
                        if let Some(&dst_i) = lb_ord.get(&ti) {
                            if dst_i <= src_i || ti <= lb.pc {
                                leaf_blim_checked.insert(ti);
                            }
                        }
                    }
                }
            }
        }

        for (lb_idx, lb) in l_blocks.iter().enumerate() {
            let lb_pc = lb.pc;
            self.cur_block_pc = lb_pc;
            let next_lb_pc = l_blocks.get(lb_idx + 1).map(|b| b.pc);
            self.flags_dirty_in_block = inl_dirty_in[&lb_pc];
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            self.nzcv_in_hw_only = false;
            self.hw_cond_test = None;
            self.clear_mem_caches();
            self.known_u5_regs = 0;
            self.w8_has_fpscr_bad = false;
            if !self.hoist_x3_gen {
                self.x3_gen_valid = false;
            }
            if lb_idx > 0 {
                self.hot().bind(lb_labels[&lb_pc]);
            }
            if leaf_blim_checked.contains(&lb_pc) {
                let inlblim_lbl = self.new_label();
                self.emit_cold_cbz(0, 4, inlblim_lbl);
                self.hot().sub_w_imm(4, 4, 1);

                let fault_epi = self.fault_epilogue_label();
                self.scratch.cold.bind(inlblim_lbl);
                if self.is_abi_v4() {
                    self.scratch.cold.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                    self.scratch.cold.str_w(WZR, 9, OFF_CTX_BLOCKS_REM);
                    self.scratch.cold.ldr_x(9, 9, OFF_CTX_STATS);
                } else {
                    self.scratch.cold.str_w(WZR, 20, OFF_CTX_BLOCKS_REM);
                    self.scratch.cold.ldr_x(9, 20, OFF_CTX_STATS);
                }
                self.scratch.cold.ldr_x(10, 9, OFF_STATS_BLOCK_LIMIT_EXITS);
                self.scratch.cold.add_x_imm(10, 10, 1);
                self.scratch.cold.str_x(10, 9, OFF_STATS_BLOCK_LIMIT_EXITS);
                self.scratch.cold.load_u32(10, lb_pc);
                self.scratch.cold.movz_x(0, 3, 0);
                self.scratch.cold.orr_x_lsl(0, 0, 10, 32);
                self.scratch.cold.mov_x(1, XZR);
                self.scratch.cold.b_lbl(fault_epi);
            }

            let l_insns = &lb.insns;
            let term = *l_insns.last().unwrap();
            let traw = term.raw;
            let tcond = (traw >> 28) & 0xF;
            let is_ret_term = matches!(traw & 0x0FFF_FFFF, 0x012F_FF1E | 0x01A0_F00E);
            let is_br_term = (traw & 0x0F00_0000) == 0x0A00_0000;
            let n_non_ctrl = if is_ret_term || is_br_term {
                l_insns.len() - 1
            } else {
                l_insns.len()
            };
            let mut li = 0usize;
            let mut u5_stepped_to = 0usize;
            while li < n_non_ctrl {
                while u5_stepped_to < li {
                    self.known_u5_regs =
                        crate::emitter::step_known_u5(self.known_u5_regs, l_insns[u5_stepped_to].raw);
                    u5_stepped_to += 1;
                }
                let linsn = l_insns[li];
                let lraw = linsn.raw;
                if li + 1 < n_non_ctrl
                    && ((lraw & 0xFF60_0000) == 0xE500_0000
                        || (lraw & 0xFF20_0F00) == 0xED00_0A00
                        || (lraw & 0xFF60_0F00) == 0xED00_0B00
                        || (lraw & 0xFFE0_0FFF) == 0xE480_0004)
                {
                    let consumed = self.try_emit_coalesced_mem_run(l_insns, li, n_non_ctrl);
                    if consumed > 0 {
                        li += consumed;
                        continue;
                    }
                }
                if li + 1 < n_non_ctrl
                    && self.ctx.cfg.vfp_mode != 0
                    && self.plan.needs_guest
                    && matches!(crate::emitter::vfp::vfp_coalesce_kind(lraw), 1 | 2)
                {
                    let consumed = self.try_emit_coalesced_vfp_run(l_insns, li, n_non_ctrl);
                    if consumed > 0 {
                        li += consumed;
                        continue;
                    }
                }
                // CE1: AV2 complementary predicated DP pair (`MOVEQ #1; MOVNE #0 -> cset`)
                if li + 1 < n_non_ctrl
                    && (lraw >> 28) < 0xE
                    && ((lraw >> 26) & 3) == 0
                    && self.try_emit_complementary_pred_dp_pair(
                        lraw,
                        linsn.pc,
                        l_insns[li + 1].raw,
                        l_insns[li + 1].pc,
                    )
                {
                    li += 2;
                    continue;
                }
                // CE1 + CE2b: Predicated `CMPNE`/`CMPEQ` chain -> branchless `ccmp`
                if (lraw >> 28) <= 1 {
                    let consumed =
                        self.try_emit_pred_ccmp_chain(l_insns, li, n_non_ctrl, &mut u5_stepped_to);
                    if consumed > 0 {
                        li += consumed;
                        continue;
                    }
                }
                // CE1 + CD4a: Non-terminal predicated if-then-else diamond (e.g. `0x28a998`)
                if (lraw >> 28) < 0xE && li + 1 < n_non_ctrl {
                    let consumed =
                        self.try_emit_pred_if_else(l_insns, li, n_non_ctrl, &mut u5_stepped_to);
                    if consumed > 0 {
                        li += consumed;
                        continue;
                    }
                }
                // CE1 + BF4/BX6: Same-predicate run fusion
                if (lraw >> 28) < 0xE && li + 1 < n_non_ctrl {
                    let consumed =
                        self.try_emit_cond_run(l_insns, li, n_non_ctrl, &mut u5_stepped_to);
                    if consumed > 0 {
                        li += consumed;
                        continue;
                    }
                }
                // CE1 + CC2: Single predicated non-branchless op with dead outgoing flags (`0x105150`)
                let lcond = (lraw >> 28) & 0xF;
                if lcond < 0xE
                    && self.uses_flags
                    && !self.ctx.cfg.block_entry_hooks
                    && self.in_cond_depth == 0
                    && self.hw_nzcv_valid
                    && self.nzcv_in_hw_only
                    && crate::emitter::cond_run_op_ok(lraw, lcond)
                    && !crate::emitter::cond_run_writes_flags(lraw)
                    && !crate::emitter::cond_run_reads_other_flags(lraw)
                    && !crate::emitter::is_branchless_pred_op(lraw)
                    && self.live_after_by_pc.get(&linsn.pc).copied().unwrap_or(0xF) == 0
                {
                    self.nzcv_in_hw_only = false;
                }
                self.emit_non_control(lraw, linsn.pc);
                if self.uses_flags
                    && !self.flags_dirty_in_block
                    && (instruction_effects_raw(lraw).flag_writes != 0
                        || (((lraw >> 26) & 3) == 0
                            && (lraw & (1 << 20)) != 0
                            && (lraw & 0x0FB0_0000) != 0x0300_0000
                            && (lraw & 0x0190_0000) != 0x0100_0000))
                {
                    self.flags_dirty_in_block = true;
                }
                li += 1;
            }

            if is_ret_term {
                if tcond == 0xE {
                    if ret_flags_live != 0 {
                        self.emit_materialize_nzcv();
                    } else {
                        self.nzcv_in_hw_only = false;
                        self.hw_nzcv_valid = false;
                        self.hw_nz_valid = false;
                    }
                    if lb_idx + 1 < n_lb {
                        need_done_lbl = true;
                        self.hot().b_lbl(inl_done_lbl);
                    }
                } else {
                    need_done_lbl = true;
                    let ft_pc = term.pc.wrapping_add(4);
                    let ft_live = self.block_live_in.get(&ft_pc).copied().unwrap_or(0xF);
                    self.emit_inl_cond_branch(tcond, inl_done_lbl, ret_flags_live != 0 || ft_live != 0);
                    if next_lb_pc != Some(ft_pc) {
                        self.hot().b_lbl(lb_labels[&ft_pc]);
                    }
                }
            } else if is_br_term {
                let btarg = branch_target(term.pc, traw);
                let bt_live = self.block_live_in.get(&btarg).copied().unwrap_or(0xF);
                if tcond == 0xE {
                    if bt_live != 0 {
                        self.emit_materialize_nzcv();
                    } else {
                        self.nzcv_in_hw_only = false;
                        self.hw_nzcv_valid = false;
                        self.hw_nz_valid = false;
                    }
                    if next_lb_pc != Some(btarg) {
                        self.hot().b_lbl(lb_labels[&btarg]);
                    }
                } else {
                    let ft_pc = term.pc.wrapping_add(4);
                    let ft_live = self.block_live_in.get(&ft_pc).copied().unwrap_or(0xF);
                    self.emit_inl_cond_branch(tcond, lb_labels[&btarg], bt_live != 0 || ft_live != 0);
                    if next_lb_pc != Some(ft_pc) {
                        self.hot().b_lbl(lb_labels[&ft_pc]);
                    }
                }
            } else {
                let ft_pc = lb
                    .successors
                    .iter()
                    .find(|e| e.kind == EdgeKind::Fallthrough)
                    .unwrap()
                    .target
                    .unwrap();
                let ft_live = self.block_live_in.get(&ft_pc).copied().unwrap_or(0xF);
                if ft_live != 0 {
                    self.emit_materialize_nzcv();
                } else {
                    self.nzcv_in_hw_only = false;
                    self.hw_nzcv_valid = false;
                    self.hw_nz_valid = false;
                }
                if next_lb_pc != Some(ft_pc) {
                    self.hot().b_lbl(lb_labels[&ft_pc]);
                }
            }
        }

        self.required_flags_by_pc = saved_req;
        self.live_after_by_pc = saved_live_after;
        self.block_live_in = saved_blk_in;
        self.block_live_out = saved_blk_out;
        self.cur_block_pc = saved_cur_bpc;

        if need_done_lbl {
            self.hot().bind(inl_done_lbl);
        }
        self.flags_dirty_in_block = post_dirty;
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;
        self.nzcv_in_hw_only = false;
        self.clear_mem_caches();
        self.w8_has_fpscr_bad = false;
        if !self.hoist_x3_gen {
            self.x3_gen_valid = false;
        }
        self.emit_resume_or_branch(return_pc);
    }

    fn emit_inl_cond_branch(&mut self, tcond: u32, tgt_lbl: LabelId, need_mat: bool) {
        if need_mat {
            self.emit_materialize_nzcv();
        } else if self.hw_nzcv_valid || (self.hw_nz_valid && matches!(tcond, 0 | 1 | 4 | 5)) {
            self.nzcv_in_hw_only = false;
        } else {
            self.emit_materialize_nzcv();
        }
        if self.hw_nzcv_valid {
            self.hot().b_cond_lbl(tcond, tgt_lbl);
        } else if self.hw_nz_valid && matches!(tcond, 0 | 1 | 4 | 5) {
            self.hw_nz_valid = false;
            self.hot().b_cond_lbl(tcond, tgt_lbl);
        } else if let Some((cached_pair, even_cc, odd_cc)) = self.hw_cond_test {
            if cached_pair == (tcond >> 1) {
                let cc = if (tcond & 1) == 0 { even_cc } else { odd_cc };
                self.hot().b_cond_lbl(cc, tgt_lbl);
            } else {
                self.emit_branch_w24_cond(tcond, tgt_lbl, false, true);
            }
        } else {
            self.emit_branch_w24_cond(tcond, tgt_lbl, false, true);
        }
    }

    /// AF2: Direct O(1) jump table for `LDR{cond} pc, [pc, Rm, lsl #2]` when the
    /// ROM table at `pc + 8` is immutable (`fold_literals && literal_image`).
    fn try_emit_direct_ldr_pc_switch(&mut self, raw: u32, pc: u32) -> bool {
        if !self.small_function || !self.ctx.cfg.fold_literals || (raw & 0x0FFF_FFF0) != 0x079F_F100 {
            return false;
        }
        let Some(img) = self.ctx.literal_image else {
            return false;
        };
        let rm = (raw & 0xF) as u8;
        if rm == 15 {
            return false;
        }
        let table_base = pc.wrapping_add(8);
        let mut entries: Vec<u32> = Vec::new();
        for k in 0..512u32 {
            let Some(addr) = table_base.checked_add(k * 4) else {
                break;
            };
            let Some(target) = img.read_u32(addr) else {
                break;
            };
            if !self.block_pcs.contains(&target) {
                break;
            }
            entries.push(target);
        }
        if entries.len() < 2 {
            return false;
        }
        self.emit_materialize_nzcv();
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;
        if !self.hoist_x3_gen {
            self.x3_gen_valid = false;
        }
        let mut rm_w = self.reg_or_load(9, rm, pc);
        if rm_w == 12 {
            self.hot().mov_w(9, 12);
            rm_w = 9;
        }
        let fallback_lbl = self.new_label();
        let jtab_lbl = self.new_label();
        self.hot().cmp_w_imm(rm_w, entries.len() as u32);
        self.hot().b_cond_lbl(CC_HS, fallback_lbl);
        self.hot().adr_lbl(12, jtab_lbl);
        self.hot().ldr_w_uxtw_lsl2(13, 12, rm_w);
        self.hot().add_x_sxtw(12, 12, 13, 0);
        self.hot().br(12);
        self.hot().bind(fallback_lbl);
        self.clear_recent();
        self.clear_mem_caches();
        self.emit_single_memory(raw, pc, crate::emitter::LdrPcMode::PcSwitch);

        self.scratch.cold.align(4);
        self.scratch.cold.bind(jtab_lbl);
        for &t in &entries {
            let blbl = self.blk_label(t);
            self.scratch.cold.word_label_diff(blbl, jtab_lbl);
        }
        true
    }

    /// AF2: Direct O(1) in-function jump table for `ADD{cond} pc, pc, Rm, lsl #{2,3,4}`
    /// branch-table and strided unrolled switches (e.g. GCC `libgcc` `__aeabi_uidiv` /
    /// `__aeabi_idiv` / `__aeabi_uremod`), avoiding exiting to `sm3dl_afast_run_loop`.
    fn try_emit_direct_add_pc_switch(&mut self, block: &IrBlock, raw: u32, pc: u32) -> bool {
        if !self.small_function || self.ctx.cfg.block_entry_hooks {
            return false;
        }
        let Some(unit_bytes) = crate::emitter::add_pc_switch_unit_bytes(raw) else {
            return false;
        };
        let rm = (raw & 0xF) as u8;
        let base_pc = pc.wrapping_add(8);

        // Prefer discovered `SwitchCase` edges (which handle both contiguous 1-word tables
        // and strided unrolled tables like 3-word/12-byte GCC libgcc division steps),
        // falling back to a contiguous `block_pcs` scan when IR was built manually.
        let mut entries: Vec<Option<u32>> = Vec::new();
        let mut max_sw_idx: Option<u32> = None;
        let mut sw_pairs: Vec<(u32, u32)> = Vec::new();
        for e in &block.successors {
            if e.kind != EdgeKind::SwitchCase {
                continue;
            }
            let Some(target) = e.target else {
                continue;
            };
            if !self.block_pcs.contains(&target) || target < base_pc {
                continue;
            }
            let delta = target - base_pc;
            if (delta & (unit_bytes - 1)) != 0 {
                continue;
            }
            let idx = delta / unit_bytes;
            if idx < 512 {
                sw_pairs.push((idx, target));
                max_sw_idx = Some(max_sw_idx.map_or(idx, |m| m.max(idx)));
            }
        }
        if sw_pairs.len() >= 2 {
            let len = (max_sw_idx.unwrap() + 1) as usize;
            entries.resize(len, None);
            for (idx, target) in sw_pairs {
                entries[idx as usize] = Some(target);
            }
        } else {
            for k in 0..512u32 {
                let Some(target) = base_pc.checked_add(k * unit_bytes) else {
                    break;
                };
                if !self.block_pcs.contains(&target) {
                    break;
                }
                entries.push(Some(target));
            }
        }
        if entries.iter().filter(|e| e.is_some()).count() < 2 {
            return false;
        }

        self.emit_materialize_nzcv();
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;
        if !self.hoist_x3_gen {
            self.x3_gen_valid = false;
        }
        let mut rm_w = self.reg_or_load(9, rm, pc);
        if rm_w == 12 || rm_w == 13 {
            self.hot().mov_w(9, rm_w);
            rm_w = 9;
        }
        let fallback_lbl = self.new_label();
        let jtab_lbl = self.new_label();
        self.hot().cmp_w_imm(rm_w, entries.len() as u32);
        self.hot().b_cond_lbl(CC_HS, fallback_lbl);
        self.hot().adr_lbl(12, jtab_lbl);
        self.hot().ldr_w_uxtw_lsl2(13, 12, rm_w);
        self.hot().add_x_sxtw(12, 12, 13, 0);
        self.hot().br(12);
        self.hot().bind(fallback_lbl);
        self.clear_recent();
        self.clear_mem_caches();
        self.emit_operand2(raw, pc, 10, None);
        self.emit_load_guest_reg(9, 15, pc);
        self.hot().add_w(14, 9, 10);
        self.emit_return_flow_reg(1, 14);

        self.scratch.cold.align(4);
        self.scratch.cold.bind(jtab_lbl);
        for entry in &entries {
            let dst_lbl = match entry {
                Some(t) => self.blk_label(*t),
                None => fallback_lbl,
            };
            self.scratch.cold.word_label_diff(dst_lbl, jtab_lbl);
        }
        true
    }

    /// AF3 + AJ3 + BK1/BK2/BK3: Fuse penultimate unconditional zero/sign/single-bit test
    /// (`CMP/CMN/TEQ Rn, #0`, `TST Rn, Rn`, `MOVS Rd, Rm`, or `TST Rn, #(1<<k)`) with:
    /// - in-function `B.EQ`/`B.NE` (`CBZ`/`CBNZ` or `TBZ`/`TBNZ`) or `B.MI`/`B.PL`/`B.LT`/`B.GE`
    ///   when flags are dead at both successors (or `BK1` single-live-exit `CMP/CMN #0` with
    ///   `.cold` / constant `w24` materialization),
    /// - `BK2`: compiled external tail-call `B.EQ`/`B.NE` when flags are dead at both callee and ft,
    /// - `BK3a`: conditional return `BXEQ`/`BXNE lr` / `MOVEQ`/`MOVNE pc, lr` -> `CBZ`/`CBNZ` to
    ///   a `.cold` return stub when `return_flags_dead && ft_dead` (e.g. `#4 0x001F9A24`).
    pub fn try_emit_fused_cmp_branch(
        &mut self,
        block: &IrBlock,
        insn: crate::ir::IrInsn,
        term: crate::ir::IrInsn,
    ) -> bool {
        let tcond = (term.raw >> 28) & 0xF;
        let is_br = (term.raw & 0x0F00_0000) == 0x0A00_0000;
        let is_ret_lr = matches!(term.raw & 0x0FFF_FFFF, 0x012F_FF1E | 0x01A0_F00E);
        if !is_br && !is_ret_lr {
            return false;
        }
        if is_ret_lr && !matches!(tcond, 0 | 1 | 8 | 9) {
            return false;
        }
        if is_br && !matches!(tcond, 0 | 1 | 4 | 5 | 8 | 9 | 10 | 11) {
            return false;
        }
        if !block.successors.iter().any(|e| e.kind == EdgeKind::Fallthrough) {
            return false;
        }
        let raw = insn.raw;
        if (raw >> 28) != 0xE {
            return false;
        }
        let ft_pc = term.pc.wrapping_add(4);
        let ft_dead = self.block_live_in.get(&ft_pc).copied().unwrap_or(0xF) == 0;

        // Classify unconditional zero/sign-test penultimate instructions:
        // (src_reg, optional_mov_dst, clears_v_flag)
        let is_cmp0 = (raw & 0xFFF0_F0FF) == 0xE350_0000;
        let is_cmn0 = (raw & 0xFFF0_F0FF) == 0xE370_0000;
        // BL3: For `CMP Rn, #0` (Rn - 0), C is always 1, so unsigned `HI` (8: >0) <=> `NE` (1)
        // and unsigned `LS` (9: <=0) <=> `EQ` (0)!
        let eff_tcond = if is_cmp0 {
            match tcond {
                8 => 1,
                9 => 0,
                _ => tcond,
            }
        } else {
            if matches!(tcond, 8 | 9) {
                return false;
            }
            tcond
        };
        let test_info: Option<(u8, Option<u8>, bool)> =
            if is_cmp0 || is_cmn0 {
                // CMP/CMN Rn, #0 (V is always 0, so LT<=>MI and GE<=>PL)
                Some((((raw >> 16) & 0xF) as u8, None, true))
            } else if (raw & 0xFFF0_F0FF) == 0xE330_0000 {
                // TEQ Rn, #0 (preserves V)
                Some((((raw >> 16) & 0xF) as u8, None, false))
            } else if (raw & 0xFFF0_FFF0) == 0xE110_0000 && ((raw >> 16) & 0xF) == (raw & 0xF) {
                // TST Rn, Rn (unshifted, preserves V)
                Some(((raw & 0xF) as u8, None, false))
            } else if (raw & 0xFFFF_0FF0) == 0xE1B0_0000 {
                // MOVS Rd, Rm (unshifted, preserves V)
                let rd = ((raw >> 12) & 0xF) as u8;
                let rm = (raw & 0xF) as u8;
                if rd < 15 && rm < 15 {
                    Some((rm, if rd != rm { Some(rd) } else { None }, false))
                } else {
                    None
                }
            } else {
                None
            };

        // BK3a: Fused zero-test + `BXEQ/BXNE lr` (or `MOVEQ/MOVNE pc, lr`, plus `CMP #0; BXHI/BXLS lr`)
        // -> 1-insn hot `cbz/cbnz` to `.cold` return stub when `return_flags_dead && ft_dead`.
        if is_ret_lr {
            if !self.return_flags_dead || !ft_dead || !matches!(eff_tcond, 0 | 1) {
                return false;
            }
            if let Some((rn, mov_dst, _)) = test_info {
                if rn >= 15 {
                    return false;
                }
                self.nzcv_in_hw_only = false;
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
                self.hw_cond_test = None;
                let src_w = self.reg_or_load(9, rn, insn.pc);
                if let Some(rd) = mov_dst {
                    self.emit_store_guest_reg(src_w, rd);
                }
                let ret_lbl = self.new_label();
                if eff_tcond == 0 {
                    self.hot().cbz_lbl(0, src_w, ret_lbl);
                } else {
                    self.hot().cbnz_lbl(0, src_w, ret_lbl);
                }
                self.clear_recent();
                self.emit_goto_or_branch(ft_pc);
                self.scratch.cold.bind(ret_lbl);
                if self.can_emit_fast_zero_lr_ret() {
                    self.scratch.cold.mov_x(0, XZR);
                } else {
                    if let Some(hr) = self.plan.reg_map[14] {
                        self.scratch.cold.lsl_x_imm(0, hr as u32, 32);
                    } else {
                        self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + 14 * 4);
                        self.scratch.cold.lsl_x_imm(0, 9, 32);
                    }
                    if self.force_branch_returns {
                        self.scratch.cold.orr_x_imm(0, 0, 1);
                    }
                    if !(self.fast_abi && self.omit_cpp_wrapper) {
                        self.scratch.cold.mov_x(1, XZR);
                    }
                }
                self.epi_nf_reached = true;
                self.scratch.cold.b_lbl(self.epi_nf_lbl);
                return true;
            }
            return false;
        }

        let target = branch_target(term.pc, term.raw);
        let in_func = self.block_pcs.contains(&target);
        if !in_func {
            // BK2: Compiled external tail-call `B.EQ`/`B.NE` (or `CMP #0; B.HI/B.LS`) when flags are dead.
            if self.force_branch_returns
                || !matches!(eff_tcond, 0 | 1)
                || !ft_dead
                || !self.ctx.function_symbols.contains_key(&target)
                || (self.uses_flags && self.callee_needs_flags(target))
            {
                return false;
            }
            if let Some((rn, mov_dst, _)) = test_info {
                if rn >= 15 {
                    return false;
                }
                self.nzcv_in_hw_only = false;
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
                self.hw_cond_test = None;
                let src_w = self.reg_or_load(9, rn, insn.pc);
                if let Some(rd) = mov_dst {
                    self.emit_store_guest_reg(src_w, rd);
                }
                let tail_lbl = self.tail_label(target, self.uses_flags);
                if eff_tcond == 0 {
                    self.hot().cbz_lbl(0, src_w, tail_lbl);
                } else {
                    self.hot().cbnz_lbl(0, src_w, tail_lbl);
                }
                self.clear_recent();
                self.emit_goto_or_branch(ft_pc);
                return true;
            }
            return false;
        }

        let tgt_dead = self.block_live_in.get(&target).copied().unwrap_or(0xF) == 0;
        if !tgt_dead || !ft_dead {
            // BK1: Single-live-exit `CMP/CMN Rn, #0` + `B.EQ/B.NE` (or `CMP #0; B.HI/B.LS`) ->
            // `CBZ`/`CBNZ` with exact `.cold` or constant-NZCV (`0x6000_0000` CMP / `0x4000_0000` CMN)!
            if (is_cmp0 || is_cmn0) && matches!(eff_tcond, 0 | 1) {
                let rn = ((raw >> 16) & 0xF) as u8;
                if rn < 15 {
                    let zero_nzcv_hi16: u32 = if is_cmn0 { 0x4000 } else { 0x6000 };
                    if ft_dead && !tgt_dead {
                        self.nzcv_in_hw_only = false;
                        self.hw_nzcv_valid = false;
                        self.hw_nz_valid = false;
                        self.hw_cond_test = None;
                        let src_w = self.reg_or_load(9, rn, insn.pc);
                        let cold_lbl = self.new_label();
                        let tgt_lbl = self.branch_target_label(target);
                        if eff_tcond == 0 {
                            self.hot().cbz_lbl(0, src_w, cold_lbl);
                        } else {
                            self.hot().cbnz_lbl(0, src_w, cold_lbl);
                        }
                        self.clear_recent();
                        self.emit_goto_or_branch(ft_pc);
                        self.touched_w24 = true;
                        self.flags_dirty_in_block = true;
                        self.scratch.cold.bind(cold_lbl);
                        if eff_tcond == 0 {
                            self.scratch.cold.movz_w(24, zero_nzcv_hi16, 16);
                        } else {
                            if is_cmn0 {
                                self.scratch.cold.cmn_w_imm(src_w, 0);
                            } else {
                                self.scratch.cold.cmp_w_imm(src_w, 0);
                            }
                            self.scratch.cold.mrs_nzcv(24);
                        }
                        self.scratch.cold.b_lbl(tgt_lbl);
                        return true;
                    }
                    if tgt_dead && !ft_dead && eff_tcond == 1 {
                        self.nzcv_in_hw_only = false;
                        self.hw_nzcv_valid = false;
                        self.hw_nz_valid = false;
                        self.hw_cond_test = None;
                        let src_w = self.reg_or_load(9, rn, insn.pc);
                        let tgt_lbl = self.branch_target_label(target);
                        self.hot().cbnz_lbl(0, src_w, tgt_lbl);
                        self.clear_recent();
                        self.touched_w24 = true;
                        self.flags_dirty_in_block = true;
                        self.hot().movz_w(24, zero_nzcv_hi16, 16);
                        self.emit_goto_or_branch(ft_pc);
                        return true;
                    }
                }
            }
            return false;
        }

        if let Some((rn, mov_dst, clears_v)) = test_info {
            if rn >= 15 {
                return false;
            }
            if eff_tcond == 0 || eff_tcond == 1 {
                // Case 1: Zero test -> CBZ / CBNZ (safe for all small_function <= 3000 insns, ±1 MB range)
                self.nzcv_in_hw_only = false;
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
                let src_w = self.reg_or_load(9, rn, insn.pc);
                if let Some(rd) = mov_dst {
                    self.emit_store_guest_reg(src_w, rd);
                }
                let tgt_lbl = self.branch_target_label(target);
                if eff_tcond == 0 {
                    self.hot().cbz_lbl(0, src_w, tgt_lbl);
                } else {
                    self.hot().cbnz_lbl(0, src_w, tgt_lbl);
                }
                self.clear_recent();
                self.emit_goto_or_branch(ft_pc);
                return true;
            }
            // Case 2 (AJ3): Sign-bit test -> TBZ / TBNZ #31 (guarded by tiny_function for ±32 KB range)
            if self.tiny_function && (matches!(tcond, 4 | 5) || (clears_v && matches!(tcond, 10 | 11))) {
                self.nzcv_in_hw_only = false;
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
                let src_w = self.reg_or_load(9, rn, insn.pc);
                if let Some(rd) = mov_dst {
                    self.emit_store_guest_reg(src_w, rd);
                }
                let tgt_lbl = self.branch_target_label(target);
                if matches!(tcond, 5 | 10) {
                    // PL / GE -> sign bit == 0
                    self.hot().tbz_lbl(src_w, 31, tgt_lbl);
                } else {
                    // MI / LT -> sign bit == 1
                    self.hot().tbnz_lbl(src_w, 31, tgt_lbl);
                }
                self.clear_recent();
                self.emit_goto_or_branch(ft_pc);
                return true;
            }
        }

        // Case 3: Single-bit test `TST Rn, #(1 << k)` + B.EQ/B.NE -> TBZ / TBNZ
        // Guarded by tiny_function (<= 300 insns) so ±32 KB TBZ range can never overflow.
        if self.tiny_function && (tcond == 0 || tcond == 1) && (raw & 0xFFF0_F000) == 0xE310_0000 {
            let rn = ((raw >> 16) & 0xF) as u8;
            if rn >= 15 {
                return false;
            }
            let imm_val = (raw & 0xFF).rotate_right(((raw >> 8) & 0xF) * 2);
            if imm_val.is_power_of_two() {
                let bit = imm_val.trailing_zeros();
                self.nzcv_in_hw_only = false;
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
                let src_w = self.reg_or_load(9, rn, insn.pc);
                let tgt_lbl = self.branch_target_label(target);
                if tcond == 0 {
                    self.hot().tbz_lbl(src_w, bit, tgt_lbl);
                } else {
                    self.hot().tbnz_lbl(src_w, bit, tgt_lbl);
                }
                self.clear_recent();
                self.emit_goto_or_branch(ft_pc);
                return true;
            }
        }

        false
    }
}
