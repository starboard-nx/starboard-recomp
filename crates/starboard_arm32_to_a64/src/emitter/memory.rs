//! ARM32 single, extra (H/SB/SH/D), and block (LDM/STM) memory emitters,
//! fast flat-page read & write-page resolution, rcache, and shard helpers.

use starboard_a64_elf::builder::LabelId;
use starboard_a64_elf::encode::ShiftKind;

use crate::abi::*;
use crate::emit_ops::*;
use crate::emitter::{emit_a64_ldr_imm, emit_a64_str_imm, rcache_delta_ok, FnEmitter, LdrPcMode, WtlbSlot};
use crate::helpers::ShardHelper;

impl<'a, 'b> FnEmitter<'a, 'b> {
    pub fn emit_fast_read_check(
        &mut self,
        addr_w: u32,
        span: u32,
        slow_lbl: LabelId,
        off_reg: u32,
    ) {
        self.emit_fast_read_check_ex(addr_w, span, slow_lbl, off_reg, false);
    }

    pub fn emit_fast_read_check_ex(
        &mut self,
        addr_w: u32,
        span: u32,
        slow_lbl: LabelId,
        off_reg: u32,
        preserve_nzcv: bool,
    ) {
        if self.is_abi_v4() {
            // ABI-v4 Rank 3: Bit-0 tagged mFlatRead (`bit 0 == 0` proves interior page with
            // `r1 == r0 + 4096`, covering all spans <= 4096 with ZERO page-bounds compare and
            // ZERO HW NZCV clobbers!).
            let keep_nzcv = preserve_nzcv;
            if !keep_nzcv {
                self.emit_materialize_nzcv();
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
            }
            let rtab = self.plan.rtab_reg;
            let need_off = off_reg == 16 || off_reg == 17;
            if let Some(rt) = rtab {
                self.hot().lsr_w_imm(10, addr_w, 12);
                if need_off {
                    self.hot().and_w_imm(off_reg, addr_w, 0xFFF);
                }
                self.hot().ldr_x_reg_lsl3(11, rt as u32, 10);
            } else {
                self.hot().ldur_x(9, 22, OFF_MEM_REL_FLAT_READ);
                self.hot().lsr_w_imm(10, addr_w, 12);
                if need_off {
                    self.hot().and_w_imm(off_reg, addr_w, 0xFFF);
                }
                self.hot().ldr_x_reg_lsl3(11, 9, 10);
            }
            if !self.scratch.hot_cold.enabled && self.tiny_function {
                if keep_nzcv {
                    self.scratch.body.tbnz_lbl(11, 0, slow_lbl);
                } else {
                    self.hw_cond_test = None;
                    self.scratch.body.tbnz_lbl(11, 0, slow_lbl);
                }
            } else {
                self.hot().and_x_imm(10, 11, 1);
                if keep_nzcv {
                    self.emit_cold_cbnz_preserve_nzcv(1, 10, slow_lbl);
                } else {
                    self.emit_cold_cbnz(1, 10, slow_lbl);
                }
            }
            return;
        }
        let keep_nzcv = preserve_nzcv && (span == 1 || (self.nzcv_in_hw_only && span <= 4096));
        if !keep_nzcv {
            self.emit_materialize_nzcv();
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
        }
        let rtab = self.plan.rtab_reg;
        if span == 1 {
            if let Some(rt) = rtab {
                self.hot().lsr_w_imm(10, addr_w, 12);
                self.hot().ldr_x_reg_lsl3(11, rt as u32, 10);
            } else {
                self.hot().ldur_x(9, 22, OFF_MEM_REL_FLAT_READ);
                self.hot().lsr_w_imm(10, addr_w, 12);
                self.hot().ldr_x_reg_lsl3(11, 9, 10);
            }
            if keep_nzcv {
                self.emit_cold_cbz_preserve_nzcv(1, 11, slow_lbl);
            } else {
                self.emit_cold_cbz(1, 11, slow_lbl);
            }
            return;
        }
        if let Some(rt) = rtab {
            self.hot().lsr_w_imm(10, addr_w, 12);
            self.hot().and_w_imm(off_reg, addr_w, 0xFFF);
            self.hot().ldr_x_reg_lsl3(11, rt as u32, 10);
        } else {
            self.hot().ldur_x(9, 22, OFF_MEM_REL_FLAT_READ);
            self.hot().lsr_w_imm(10, addr_w, 12);
            self.hot().and_w_imm(off_reg, addr_w, 0xFFF);
            self.hot().ldr_x_reg_lsl3(11, 9, 10);
        }
        if keep_nzcv {
            // DA-5b: Flag-free page-bounds check (`off_reg in 0..=4095`):
            // `(off_reg + span - 1) >> 12 == 0` iff `off_reg <= 4096 - span`.
            debug_assert_ne!(off_reg, 10);
            self.emit_cold_cbz_preserve_nzcv(1, 11, slow_lbl);
            self.hot().add_w_imm(10, off_reg, span - 1);
            self.hot().lsr_w_imm(10, 10, 12);
            self.emit_cold_cbnz_preserve_nzcv(0, 10, slow_lbl);
        } else {
            self.hot().cmp_w_imm(off_reg, 4096 - span);
            self.hot().ccmp_x_imm(11, 0, 4, CC_LS);
            self.emit_cold_b(CC_EQ, slow_lbl);
        }
    }

    /// CP-3 / CR-3: Fast constant-address read-page check (`ldr x11, [rtab, #(page*8)]; cbz x11, slow_lbl`)
    /// when `caddr` is statically known to stay within one page in the first 16 MiB (`page < 4096`).
    pub fn emit_fast_read_check_const_addr(
        &mut self,
        caddr: u32,
        span: u32,
        slow_lbl: LabelId,
        off_reg: u32,
        need_off: bool,
    ) -> bool {
        self.emit_fast_read_check_const_addr_ex(caddr, span, slow_lbl, off_reg, need_off, false)
    }

    pub fn emit_fast_read_check_const_addr_ex(
        &mut self,
        caddr: u32,
        span: u32,
        slow_lbl: LabelId,
        off_reg: u32,
        need_off: bool,
        preserve_nzcv: bool,
    ) -> bool {
        let page = caddr >> 12;
        let off = caddr & 0xFFF;
        if page < 4096 && off <= 4096 - span {
            if !preserve_nzcv {
                self.emit_materialize_nzcv();
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
            }
            let base_x = if let Some(rt) = self.plan.rtab_reg {
                rt as u32
            } else {
                self.hot().ldur_x(9, 22, OFF_MEM_REL_FLAT_READ);
                9u32
            };
            self.hot().ldr_x(11, base_x, page * 8);
            if self.is_abi_v4() {
                if !self.scratch.hot_cold.enabled && self.tiny_function {
                    if !preserve_nzcv {
                        self.hw_cond_test = None;
                    }
                    self.scratch.body.tbnz_lbl(11, 0, slow_lbl);
                } else {
                    self.hot().and_x_imm(10, 11, 1);
                    if preserve_nzcv {
                        self.emit_cold_cbnz_preserve_nzcv(1, 10, slow_lbl);
                    } else {
                        self.emit_cold_cbnz(1, 10, slow_lbl);
                    }
                }
            } else if preserve_nzcv {
                self.emit_cold_cbz_preserve_nzcv(1, 11, slow_lbl);
            } else {
                self.emit_cold_cbz(1, 11, slow_lbl);
            }
            if need_off {
                self.hot().movz_w(off_reg, off, 0);
            }
            return true;
        }
        false
    }

    /// CP-3: Fast constant-address read-page check (`ldr x11, [x19, #(page*8)]; cbz x11, slow_lbl`)
    /// when `pc` has a statically known address in the first 16 MiB (`page < 4096`, no page cross).
    pub fn emit_fast_read_check_for_pc(
        &mut self,
        pc: u32,
        addr_w: u32,
        span: u32,
        slow_lbl: LabelId,
        off_reg: u32,
        need_off: bool,
    ) -> bool {
        self.emit_fast_read_check_for_pc_ex(pc, addr_w, span, slow_lbl, off_reg, need_off, false).0
    }

    pub fn emit_fast_read_check_for_pc_ex(
        &mut self,
        pc: u32,
        addr_w: u32,
        span: u32,
        slow_lbl: LabelId,
        off_reg: u32,
        need_off: bool,
        preserve_nzcv: bool,
    ) -> (bool, bool) {
        if self.in_cond_depth == 0 {
            if let Some(&caddr) = self.block_const_addrs.get(&pc) {
                if self.emit_fast_read_check_const_addr_ex(
                    caddr,
                    span,
                    slow_lbl,
                    off_reg,
                    need_off,
                    preserve_nzcv,
                ) {
                    return (true, preserve_nzcv);
                }
            }
        }
        let keep_nzcv = if self.is_abi_v4() {
            preserve_nzcv
        } else {
            preserve_nzcv && (span == 1 || (self.nzcv_in_hw_only && span <= 4096))
        };
        self.emit_fast_read_check_ex(addr_w, span, slow_lbl, off_reg, keep_nzcv);
        (false, keep_nzcv)
    }

    /// CP-3: Fast constant-address write-page resolve (`l1 < 4096`, `off <= 4096 - span`).
    pub fn emit_write_page_resolve_const(
        &mut self,
        caddr: u32,
        slow_lbl: LabelId,
        fp_scratch: u32,
        off_reg_opt: Option<u32>,
    ) -> (u32, u32) {
        self.emit_write_page_resolve_const_ex(caddr, slow_lbl, fp_scratch, off_reg_opt, false)
    }

    pub fn emit_write_page_resolve_const_ex(
        &mut self,
        caddr: u32,
        slow_lbl: LabelId,
        fp_scratch: u32,
        off_reg_opt: Option<u32>,
        preserve_nzcv: bool,
    ) -> (u32, u32) {
        if !preserve_nzcv {
            self.emit_materialize_nzcv();
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
        }
        let fp_reg = fp_scratch;
        let ptr_reg = 12u32;
        let l1 = caddr >> 20;
        let l2 = (caddr >> 12) & 0xFF;
        let off = caddr & 0xFFF;
        self.hot().ldr_x(fp_reg, 22, l1 * 8);
        if preserve_nzcv {
            self.emit_cold_cbz_preserve_nzcv(1, fp_reg, slow_lbl);
        } else {
            self.emit_cold_cbz(1, fp_reg, slow_lbl);
        }
        if l2 > 0 && l2 < 128 {
            self.hot().add_x_imm(fp_reg, fp_reg, l2 * 32);
        } else if l2 >= 128 {
            self.hot().movz_w(11, l2 * 32, 0);
            self.hot().add_x_uxtw(fp_reg, fp_reg, 11, 0);
        }
        self.hot().ldr_x(ptr_reg, fp_reg, 8);
        if preserve_nzcv {
            self.emit_cold_cbz_preserve_nzcv(1, ptr_reg, slow_lbl);
        } else {
            self.emit_cold_cbz(1, ptr_reg, slow_lbl);
        }
        if let Some(off_reg) = off_reg_opt {
            self.hot().movz_w(off_reg, off, 0);
        }
        if !self.x3_gen_valid || (self.in_cond_depth > 0 && !self.hoist_x3_gen) {
            self.hot().ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
        }
        if self.in_cond_depth == 0 {
            self.x3_gen_valid = true;
        }
        (fp_reg, ptr_reg)
    }

    /// Resolve writable fast page into `(fp_reg, ptr_reg=x12, x3=range_gen, off_reg=page_off)`.
    pub fn emit_write_page_resolve_into(
        &mut self,
        addr_w: u32,
        span: u32,
        slow_lbl: LabelId,
        fp_scratch: u32,
        off_reg: u32,
    ) -> (u32, u32) {
        self.emit_write_page_resolve_into_ex(addr_w, span, slow_lbl, fp_scratch, off_reg, false)
    }

    pub fn emit_write_page_resolve_into_ex(
        &mut self,
        addr_w: u32,
        span: u32,
        slow_lbl: LabelId,
        fp_scratch: u32,
        off_reg: u32,
        preserve_nzcv: bool,
    ) -> (u32, u32) {
        let keep_nzcv = preserve_nzcv && (span == 1 || (self.nzcv_in_hw_only && span <= 4096));
        if !keep_nzcv {
            self.emit_materialize_nzcv();
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
        }
        let fp_reg = fp_scratch;
        let ptr_reg = 12u32;
        self.hot().lsr_w_imm(11, addr_w, 20);
        self.hot().ldr_x_reg_lsl3(fp_reg, 22, 11);
        self.hot().and_w_imm(off_reg, addr_w, 0xFFF);
        if span > 1 {
            if keep_nzcv {
                debug_assert_ne!(off_reg, 11);
                self.emit_cold_cbz_preserve_nzcv(1, fp_reg, slow_lbl);
                self.hot().add_w_imm(11, off_reg, span - 1);
                self.hot().lsr_w_imm(11, 11, 12);
                self.emit_cold_cbnz_preserve_nzcv(0, 11, slow_lbl);
            } else {
                self.hot().cmp_w_imm(off_reg, 4096 - span);
                self.hot().ccmp_x_imm(fp_reg, 0, 4, CC_LS);
                self.emit_cold_b(CC_EQ, slow_lbl);
            }
        } else if keep_nzcv {
            self.emit_cold_cbz_preserve_nzcv(1, fp_reg, slow_lbl);
        } else {
            self.emit_cold_cbz(1, fp_reg, slow_lbl);
        }
        self.hot().ubfx_x(11, addr_w, 12, 8);
        self.hot().add_x_lsl(fp_reg, fp_reg, 11, 5);
        self.hot().ldr_x(ptr_reg, fp_reg, 8);
        if keep_nzcv {
            self.emit_cold_cbz_preserve_nzcv(1, ptr_reg, slow_lbl);
        } else {
            self.emit_cold_cbz(1, ptr_reg, slow_lbl);
        }
        if !self.x3_gen_valid || (self.in_cond_depth > 0 && !self.hoist_x3_gen) {
            self.hot().ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
        }
        if self.in_cond_depth == 0 {
            self.x3_gen_valid = true;
        }
        (fp_reg, ptr_reg)
    }

    /// Resolve writable fast page into `(fp_reg, ptr_reg=x12, x3=range_gen, w10=page_off)`.
    pub fn emit_write_page_resolve(
        &mut self,
        addr_w: u32,
        span: u32,
        slow_lbl: LabelId,
        fp_scratch: u32,
    ) -> (u32, u32) {
        self.emit_write_page_resolve_into(addr_w, span, slow_lbl, fp_scratch, 10)
    }

    /// CK-3: Emit `.cold` deferred stream-write page stamp when `w17` bit 13 is clear
    /// (meaning `fp_c` holds an active page written since the last stamp/poison).
    /// Preserves NZCV flags and all GPRs except `x3`.
    pub fn emit_cold_sw_deferred_flush(&mut self, fp_c: u32) {
        let skip = self.new_label();
        self.scratch.cold.tbnz_lbl(17, 13, skip);
        self.scratch.cold.add_x_imm(3, 3, 1);
        self.scratch.cold.stur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
        self.scratch.cold.str_x(3, fp_c, 16);
        self.scratch.cold.bind(skip);
    }

    /// CK-3: Emit inline `.hot` deferred stream-write page stamp on a loop fallthrough exit edge.
    /// Preserves NZCV flags and all GPRs except `x3`.
    pub fn emit_hot_sw_deferred_flush(&mut self, fp_c: u32) {
        let skip = self.new_label();
        self.hot().tbnz_lbl(17, 13, skip);
        self.hot().add_x_imm(3, 3, 1);
        self.hot().stur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
        self.hot().str_x(3, fp_c, 16);
        self.hot().bind(skip);
    }

    pub fn emit_write_gen_update(
        &mut self,
        fp_reg: u32,
        count: u32,
        resume_lbl: LabelId,
        emit_resume: bool,
    ) {
        // CM-1: 64-bit `mRangeGeneration` starts at 1 and increments by <=16 per store,
        // so u64 wraparound is unreachable (>500 years at 1e9 stores/s). Using `add` instead
        // of `adds` + branch + `.cold` wrap stub saves 56k+ hot branches, ~680 KB `.text`,
        // and preserves HW NZCV flags.
        self.hot().add_x_imm(3, 3, count);
        self.hot().stur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
        self.hot().str_x(3, fp_reg, 16);
        if emit_resume {
            self.hot().bind(resume_lbl);
        }
    }

    /// BU1: Emit `write_generation` update for a `wcache` hit (`fp_reg == fp_c`).
    /// When an earlier unconditional store in the same basic block already stamped this exact
    /// `wcache` page (and no host call/SVC/LDREX/exit intervened), skip the redundant `add/stur/str/cbz`
    /// + cold wrap stub completely (100% sound for both `RangeWriteGeneration` and `LDREX`/`STREX`).
    pub fn emit_wcache_hit_write_gen_update(
        &mut self,
        fp_reg: u32,
        count: u32,
        resume_lbl: LabelId,
        emit_resume: bool,
    ) {
        if self.wcache_gen_stamped {
            if emit_resume {
                self.hot().bind(resume_lbl);
            }
            return;
        }
        if !self.x3_gen_valid || (self.in_cond_depth > 0 && !self.hoist_x3_gen) {
            self.hot().ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
            if self.in_cond_depth == 0 {
                self.x3_gen_valid = true;
            }
        }
        self.emit_write_gen_update(fp_reg, count, resume_lbl, emit_resume);
        if self.in_cond_depth == 0 {
            self.wcache_gen_stamped = true;
        }
    }

    /// Append a cold call to a shard memory helper (handling hi16 trampolines & cs wrappers).
    /// CN-2: Poison active loop-carried write-page TLB VPNs in `.cold` after any cold helper call
    /// or `w1`/`w2`-clobbering cache miss inside a `wtlb` loop body. Clobbers only `w13` (always dead).
    pub fn emit_cold_wtlb_poison(&mut self) {
        let mask = self.cur_wtlb_poison_mask;
        if mask == 0 {
            return;
        }
        self.scratch.cold.movn_w(13, 0, 0);
        if (mask & 1) != 0 {
            self.scratch.cold.fmov_s_w(0, 13);
        }
        if (mask & 2) != 0 {
            self.scratch.cold.fmov_s_w(1, 13);
        }
        if (mask & 4) != 0 {
            self.scratch.cold.fmov_s_w(2, 13);
        }
        if (mask & 8) != 0 {
            self.scratch.cold.fmov_s_w(3, 13);
        }
    }

    #[inline]
    pub fn try_rd_helper(&self, size: u32) -> ShardHelper {
        let fast = self.fast_abi && self.plan.rtab_reg == Some(19) && self.plan.needs_mem_writes;
        match (size, fast) {
            (1, true) => ShardHelper::TryRd8Fast,
            (2, true) => ShardHelper::TryRd16Fast,
            (4, true) => ShardHelper::TryRd32Fast,
            (1, false) => ShardHelper::TryRd8,
            (2, false) => ShardHelper::TryRd16,
            _ => ShardHelper::TryRd32,
        }
    }

    pub fn append_shard_mem_call(&mut self, sh: ShardHelper, pc: u32, emit_cs_save: bool) {
        if self.cur_sw_deferred_hdr.is_some() && !self.skip_cold_sw_flush {
            let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
            self.emit_cold_sw_deferred_flush(fp_c);
        }
        let lo16 = pc & 0xFFFF;
        let hi16 = ((pc >> 16) & 0xFFFF) as u16;
        // Register shard helper + optional hi16 trampoline
        let sh_lbl = if hi16 == 0 {
            self.scratch.helpers.get_or_alloc(self.obj, sh)
        } else {
            self.scratch.helpers.get_or_alloc_hi16(self.obj, sh, hi16)
        };
        self.scratch.cold.movz_w(3, lo16, 0);
        let need_cs = emit_cs_save && !self.in_frameless && (self.has_cs_flush || self.has_cs_reload);
        if need_cs {
            let obj = &mut *self.obj;
            let entry = self
                .cs_shard_wrappers
                .entry((sh, hi16))
                .or_insert_with(|| (obj.new_label(), 0));
            entry.1 = entry.1.saturating_add(1);
            let wlbl = entry.0;
            self.scratch.cold.bl_lbl(wlbl);
        } else {
            self.scratch.cold.bl_lbl(sh_lbl);
        }
        self.emit_cold_wtlb_poison();
        if self.plan.wcache_ptr_reg == Some(15)
            && matches!(sh, ShardHelper::Ldm | ShardHelper::Stm | ShardHelper::Vldm | ShardHelper::Vstm)
        {
            self.scratch.cold.movz_w(17, 0x2000, 0);
        }
    }

    pub fn emit_memory_fault(&mut self, pc: u32, addr_w: u32) {
        let lbl = self.new_label();
        let epi = self.fault_epilogue_label();
        let mat = epi == self.epi_lbl && self.nzcv_in_hw_only;
        self.hot().b_lbl(lbl);
        self.scratch.cold.bind(lbl);
        if self.cur_sw_deferred_hdr.is_some() && !self.skip_cold_sw_flush {
            let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
            self.emit_cold_sw_deferred_flush(fp_c);
        }
        if mat {
            self.scratch.cold.mrs_nzcv(24);
            self.touched_w24 = true;
        }
        self.scratch.cold.mov_w(1, addr_w);
        if self.is_abi_v4() {
            self.scratch.cold.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
            self.scratch.cold.str_w(4, 9, OFF_CTX_BLOCKS_REM);
            self.scratch.cold.ldr_x(9, 9, OFF_CTX_STATS);
        } else {
            self.scratch.cold.str_w(4, 20, OFF_CTX_BLOCKS_REM);
            self.scratch.cold.ldr_x(9, 20, OFF_CTX_STATS);
        }
        self.scratch.cold.ldr_x(10, 9, OFF_STATS_MEMORY_FAULTS);
        self.scratch.cold.add_x_imm(10, 10, 1);
        self.scratch.cold.str_x(10, 9, OFF_STATS_MEMORY_FAULTS);
        self.scratch.cold.load_u32(10, pc);
        self.scratch.cold.movz_x(0, 4, 0);
        self.scratch.cold.orr_x_lsl(0, 0, 10, 32);
        self.scratch.cold.b_lbl(epi);
    }

    pub fn try_emit_cached_read(
        &mut self,
        size: u32,
        pc: u32,
        rn: u8,
        off: i32,
        dst_w: u32,
        dst_s: Option<u32>,
        signed: bool,
    ) -> bool {
        // BS4a: Allow read-only `rcache`/`wcache` hits even inside `in_cond_depth != 0`
        // (loop reseeds in `.cold` remain gated on `in_cond_depth == 0` so caches are never modified).
        let (is_wc_hit, c_off, off_reg, ptr_reg) = if let Some((rc_rn, rc_off)) = self.rcache {
            if rc_rn == rn && rcache_delta_ok(size, off - rc_off) {
                (false, rc_off, 16u32, 15u32)
            } else if let (Some(ptr_c), Some((wc_rn, wc_off))) = (self.plan.wcache_ptr_reg, self.wcache) {
                if wc_rn == rn && rcache_delta_ok(size, off - wc_off) {
                    (true, wc_off, 17u32, ptr_c as u32)
                } else {
                    return false;
                }
            } else {
                return false;
            }
        } else if let (Some(ptr_c), Some((wc_rn, wc_off))) = (self.plan.wcache_ptr_reg, self.wcache) {
            if wc_rn == rn && rcache_delta_ok(size, off - wc_off) {
                (true, wc_off, 17u32, ptr_c as u32)
            } else {
                return false;
            }
        } else {
            return false;
        };
        let delta = off - c_off;
        debug_assert!(self.plan.needs_mem_reads);
        let fast_rtab = self.plan.rtab_reg == Some(19);
        let (sh, rc_sh) = match (size, fast_rtab) {
            (1, true) => (ShardHelper::Rd8, ShardHelper::RcRd8Fast),
            (2, true) => (ShardHelper::Rd16, ShardHelper::RcRd16Fast),
            (4, true) => (ShardHelper::Rd32, ShardHelper::RcRd32Fast),
            (8, true) => (ShardHelper::Rd64, ShardHelper::RcRd64Fast),
            (1, false) => (ShardHelper::Rd8, ShardHelper::RcRd8),
            (2, false) => (ShardHelper::Rd16, ShardHelper::RcRd16),
            (4, false) => (ShardHelper::Rd32, ShardHelper::RcRd32),
            (8, false) => (ShardHelper::Rd64, ShardHelper::RcRd64),
            _ => unreachable!(),
        };
        let _ = self.scratch.helpers.get_or_alloc(self.obj, sh);
        let rc_lbl = self.scratch.helpers.get_or_alloc(self.obj, rc_sh);
        let had_w8 = self.w8_has_fpscr_bad;
        let done_lbl = self.new_label();
        let miss_lbl = self.new_label();
        let finish_lbl = self.new_label();

        let nzcv_cand = self.snapshot_nzcv_for_cold();
        let saved_nzcv = if let Some(cand) = nzcv_cand {
            let can_keep = if delta >= 0 {
                let k = delta as u32 + size - 1;
                k == 0 || (k <= 4095 && self.nzcv_in_hw_only)
            } else {
                let lo = (-delta) as u32;
                lo >= size - 1 && lo <= 4095
            };
            if can_keep { Some(cand) } else { None }
        } else {
            None
        };
        if saved_nzcv.is_none() {
            self.emit_materialize_nzcv();
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
        }
        let saved_w14 = if dst_w != 14 && self.in_cond_depth == 0 {
            self.recent_gpr.iter().position(|&h| h == 14)
        } else {
            None
        };
        let saved_w0 = if (dst_s.is_some() || dst_w != 0) && size < 8 && self.in_cond_depth == 0 {
            self.recent_gpr
                .iter()
                .position(|&h| h == 0)
                .filter(|&r| self.plan.reg_map[r].is_none())
        } else {
            None
        };
        // AJ1 + AW1a + DA-5b: Out-of-line cold miss path -> 2-3 straight-line hot insns, 0 taken
        // branches on hit, preserving HW NZCV via flag-free shift+cbnz when live.
        if saved_nzcv.is_some() {
            if delta >= 0 {
                let k = delta as u32 + size - 1;
                if k == 0 {
                    self.hot().lsr_w_imm(9, off_reg, 12);
                } else {
                    self.hot().add_w_imm(9, off_reg, k);
                    self.hot().lsr_w_imm(9, 9, 12);
                }
                self.emit_cold_cbnz_preserve_nzcv(0, 9, miss_lbl);
            } else {
                let lo = (-delta) as u32;
                self.hot().sub_w_imm(9, off_reg, lo);
                self.hot().lsr_w_imm(10, 9, 12);
                self.emit_cold_cbnz_preserve_nzcv(0, 10, miss_lbl);
            }
        } else {
            if delta >= 0 {
                let limit = 4096 - (delta as u32 + size);
                self.hot().cmp_w_imm(off_reg, limit);
            } else {
                let lo = (-delta) as u32;
                let hi = (4096 - size + lo).min(4095);
                let span_hi = hi - lo;
                self.hot().sub_w_imm(9, off_reg, lo);
                self.hot().cmp_w_imm(9, span_hi);
            }
            self.emit_cold_b(CC_HI, miss_lbl);
        }
        let (rt, is_fp) = if let Some(s) = dst_s {
            (s, true)
        } else if size == 8 {
            (0, false)
        } else {
            (dst_w, false)
        };
        let ok = emit_a64_ldr_imm(&mut self.hot(), rt, ptr_reg, size, delta, signed, is_fp);
        debug_assert!(ok);
        let saved_cs = self.snapshot_callee_saved_recent();
        if let Some(sn) = saved_nzcv {
            debug_assert!(self.hw_nzcv_valid);
            self.bind_cold_done_preserve_nzcv(done_lbl, sn);
        } else {
            self.hot().bind(done_lbl);
        }
        self.restore_callee_saved_recent(saved_cs);
        if let Some(r_w14) = saved_w14 {
            self.recent_gpr[r_w14] = 14;
        }
        if let Some(r_w0) = saved_w0 {
            self.recent_gpr[r_w0] = 0;
        }

        // Cold miss path: fast flat-read probe (RcRd*) falling straight through to C++ Rd* on miss,
        // then sharing one sign-ext / move tail before returning to done_lbl.
        let fault_epi = self.fault_epilogue_label();
        self.scratch.cold.bind(miss_lbl);
        self.emit_cold_nzcv_entry(saved_nzcv);
        if let Some(base_w) = self.plan.reg_map[rn as usize] {
            let bw = base_w as u32;
            if off == 0 {
                self.scratch.cold.mov_w(1, bw);
            } else if off > 0 {
                self.scratch.cold.add_w_imm(1, bw, off as u32);
            } else {
                self.scratch.cold.sub_w_imm(1, bw, (-off) as u32);
            }
        } else {
            self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rn as u32) * 4);
            if off > 0 {
                self.scratch.cold.add_w_imm(1, 1, off as u32);
            } else if off < 0 {
                self.scratch.cold.sub_w_imm(1, 1, (-off) as u32);
            }
        }
        self.scratch.cold.bl_lbl(rc_lbl);
        self.emit_cold_wtlb_poison();
        if !is_wc_hit && self.cur_in_loop && self.in_cond_depth == 0 {
            let cpp_lbl = self.new_label();
            self.scratch.cold.cbnz_lbl(0, 12, cpp_lbl);
            if delta == 0 {
                self.scratch.cold.and_w_imm(16, 1, 0xFFF);
                self.scratch.cold.add_x_uxtw(15, 11, 1, 0);
            } else {
                // BE2b: Also reseed x15/w16 on delta != 0 loop misses when the anchor `(w1 - delta)`
                // lies on the same 4 KiB page as `w1`, healing block_limit resumes immediately.
                self.scratch.cold.and_w_imm(9, 1, 0xFFF);
                if delta > 0 {
                    let d = delta as u32;
                    self.scratch.cold.subs_w_imm(9, 9, d);
                    self.scratch.cold.b_cond_lbl(CC_LO, finish_lbl);
                    self.scratch.cold.mov_w(16, 9);
                    self.scratch.cold.sub_w_imm(9, 1, d);
                    self.scratch.cold.add_x_uxtw(15, 11, 9, 0);
                } else {
                    let d = (-delta) as u32;
                    self.scratch.cold.add_w_imm(9, 9, d);
                    self.scratch.cold.cmp_w_imm(9, 4095);
                    self.scratch.cold.b_cond_lbl(CC_HI, finish_lbl);
                    self.scratch.cold.mov_w(16, 9);
                    self.scratch.cold.add_w_imm(9, 1, d);
                    self.scratch.cold.add_x_uxtw(15, 11, 9, 0);
                }
            }
            self.scratch.cold.b_lbl(finish_lbl);
            self.scratch.cold.bind(cpp_lbl);
        } else if is_wc_hit && self.cur_in_loop && self.in_cond_depth == 0 {
            // BP4: Reseed `wcache` (`fp_c`, `w17`, optional `ptr_c`) on loop read-miss through
            // `wcache` (e.g. `#2 0x001F9A24` after `block_limit` resume poisons `w17=0x2000`)
            // so the immediately following read/store hits `wcache` instead of missing twice.
            let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
            let cpp_lbl = self.new_label();
            self.scratch.cold.cbnz_lbl(0, 12, cpp_lbl);
            self.scratch.cold.lsr_w_imm(11, 1, 20);
            self.scratch.cold.ldr_x_reg_lsl3(9, 22, 11);
            self.scratch.cold.cbz_lbl(1, 9, finish_lbl);
            self.scratch.cold.ubfx_x(11, 1, 12, 8);
            self.scratch.cold.add_x_lsl(9, 9, 11, 5);
            self.scratch.cold.ldr_x(11, 9, 8);
            self.scratch.cold.cbz_lbl(1, 11, finish_lbl);
            if delta == 0 {
                self.scratch.cold.mov_x(fp_c, 9);
                self.scratch.cold.and_w_imm(17, 1, 0xFFF);
                if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                    self.scratch.cold.add_x_uxtw(ptr_c as u32, 11, 17, 0);
                }
            } else {
                self.scratch.cold.and_w_imm(10, 1, 0xFFF);
                if delta > 0 {
                    let d = delta as u32;
                    self.scratch.cold.subs_w_imm(10, 10, d);
                    self.scratch.cold.b_cond_lbl(CC_LO, finish_lbl);
                } else {
                    let d = (-delta) as u32;
                    self.scratch.cold.add_w_imm(10, 10, d);
                    self.scratch.cold.cmp_w_imm(10, 4095);
                    self.scratch.cold.b_cond_lbl(CC_HI, finish_lbl);
                }
                self.scratch.cold.mov_x(fp_c, 9);
                self.scratch.cold.mov_w(17, 10);
                if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                    self.scratch.cold.add_x_uxtw(ptr_c as u32, 11, 10, 0);
                }
            }
            if self.wcache_gen_stamped {
                // CQ-1: Keep loop-carried `wcache_gen_stamped` invariant exact after a `BP4`
                // read-miss reseed (e.g. post-block_limit resume) before a subsequent hot write hit.
                self.scratch.cold.ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
                self.scratch.cold.add_x_imm(3, 3, 1);
                self.scratch.cold.stur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
                self.scratch.cold.str_x(3, fp_c, 16);
            }
            self.scratch.cold.b_lbl(finish_lbl);
            self.scratch.cold.bind(cpp_lbl);
        } else {
            self.scratch.cold.cbz_lbl(0, 12, finish_lbl);
        }
        self.append_shard_mem_call(sh, pc, true);
        self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
        self.scratch.cold.bind(finish_lbl);
        if signed {
            if size == 1 {
                self.scratch.cold.sxtb_w(dst_w, 0);
            } else {
                self.scratch.cold.sxth_w(dst_w, 0);
            }
        } else if let Some(s) = dst_s {
            self.scratch.cold.fmov_s_w(s, 0);
        } else if size < 8 && dst_w != 0 {
            self.scratch.cold.mov_w(dst_w, 0);
        }
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        if let Some(r_w0) = saved_w0 {
            self.scratch.cold.ldr_w(0, 21, OFF_STATE_R + (r_w0 as u32) * 4);
        }
        self.emit_cold_nzcv_exit(saved_nzcv);
        self.scratch.cold.b_lbl(done_lbl);
        true
    }

    /// AS3b + AW1a + BH3: Register-indexed `LDR`/`LDRB rd, [rn, rm{, shift #amt}]` rcache/wcache hit
    /// when `self.rcache == Some((rn, 0))` (or `self.wcache == Some((rn, 0))` with `wcache_ptr_reg`).
    /// BH3: Inside loops with scaled indexing (`op2_amt > 0`) and a pinned `rtab_reg`, skip `rcache`
    /// so `emit_single_memory` emits a straight-line inline flat-read (0 `.cold` page-cross misses
    /// on multi-page table walks). For remaining sites with `rtab_reg`, resolve misses inline via
    /// `x[rt]` in `.cold` instead of calling `rc_rd*`.
    pub fn try_emit_cached_reg_read(
        &mut self,
        size: u32,
        pc: u32,
        rn: u8,
        rm: u8,
        op2_sh: ShiftKind,
        op2_amt: u32,
        dst_w: u32,
    ) -> bool {
        if self.in_cond_depth != 0 {
            return false;
        }
        if self.cur_in_loop && self.plan.rtab_reg.is_some() && op2_amt > 0 {
            return false;
        }
        let (off_reg, ptr_reg) = if self.rcache == Some((rn, 0)) {
            (16u32, 15u32)
        } else if let (Some(ptr_c), Some((wc_rn, 0))) = (self.plan.wcache_ptr_reg, self.wcache) {
            if wc_rn == rn {
                (17u32, ptr_c as u32)
            } else {
                return false;
            }
        } else {
            return false;
        };
        debug_assert!(self.plan.needs_mem_reads);
        debug_assert!(size == 1 || size == 4);
        let (sh, rc_sh) = if size == 1 {
            (ShardHelper::Rd8, ShardHelper::RcRd8)
        } else {
            (ShardHelper::Rd32, ShardHelper::RcRd32)
        };
        let _ = self.scratch.helpers.get_or_alloc(self.obj, sh);
        let rc_lbl = if self.plan.rtab_reg.is_none() {
            Some(self.scratch.helpers.get_or_alloc(self.obj, rc_sh))
        } else {
            None
        };
        let had_w8 = self.w8_has_fpscr_bad;
        let done_lbl = self.new_label();
        let miss_lbl = self.new_label();
        let finish_lbl = self.new_label();

        let nzcv_cand = self.snapshot_nzcv_for_cold();
        let saved_nzcv = if let Some(cand) = nzcv_cand {
            if size == 1 || self.nzcv_in_hw_only { Some(cand) } else { None }
        } else {
            None
        };
        if saved_nzcv.is_none() {
            self.emit_materialize_nzcv();
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
        }
        let mut rm_w = self.reg_or_load(10, rm, pc);
        if rm_w == 9 {
            self.hot().mov_w(10, 9);
            rm_w = 10;
        }
        let saved_w14 = if dst_w != 14 && self.in_cond_depth == 0 {
            self.recent_gpr.iter().position(|&h| h == 14)
        } else {
            None
        };
        let direct_scale = op2_sh == ShiftKind::Lsl && (op2_amt == 0 || (size == 4 && op2_amt == 2));
        if direct_scale {
            // `x[off_reg]` holds zero-extended page offset (`0..4095` or poisoned `0x2000`).
            // `x9 = u64(w[off_reg]) + (u64(rm_w) << op2_amt)` cannot wrap 64-bit, so `x9 <= 4096 - size`
            // guarantees valid cache, zero 32-bit shift overflow, and same-page bounds!
            self.hot().add_x_uxtw(9, off_reg, rm_w, op2_amt);
            if saved_nzcv.is_some() {
                if size > 1 {
                    self.hot().add_x_imm(9, 9, size - 1);
                }
                self.hot().lsr_x_imm(9, 9, 12);
                self.emit_cold_cbnz_preserve_nzcv(1, 9, miss_lbl);
            } else {
                self.hot().cmp_x_imm(9, 4096 - size);
                self.emit_cold_b(CC_HI, miss_lbl);
            }
            if size == 4 && op2_amt == 2 {
                self.hot().ldr_w_uxtw_lsl2(dst_w, ptr_reg, rm_w);
            } else if size == 4 {
                self.hot().ldr_w_uxtw(dst_w, ptr_reg, rm_w);
            } else {
                self.hot().ldrb_uxtw(dst_w, ptr_reg, rm_w);
            }
        } else {
            match op2_sh {
                ShiftKind::Lsl => self.hot().lsl_w_imm(10, rm_w, op2_amt),
                ShiftKind::Lsr => self.hot().lsr_w_imm(10, rm_w, op2_amt),
                ShiftKind::Asr => self.hot().asr_w_imm(10, rm_w, op2_amt),
                ShiftKind::Ror => unreachable!(),
            }
            self.hot().add_x_uxtw(9, off_reg, 10, 0);
            if saved_nzcv.is_some() {
                if size > 1 {
                    self.hot().add_x_imm(9, 9, size - 1);
                }
                self.hot().lsr_x_imm(9, 9, 12);
                self.emit_cold_cbnz_preserve_nzcv(1, 9, miss_lbl);
            } else {
                self.hot().cmp_x_imm(9, 4096 - size);
                self.emit_cold_b(CC_HI, miss_lbl);
            }
            if size == 4 {
                self.hot().ldr_w_uxtw(dst_w, ptr_reg, 10);
            } else {
                self.hot().ldrb_uxtw(dst_w, ptr_reg, 10);
            }
        }
        let saved_cs = self.snapshot_callee_saved_recent();
        if let Some(sn) = saved_nzcv {
            debug_assert!(self.hw_nzcv_valid);
            self.bind_cold_done_preserve_nzcv(done_lbl, sn);
        } else {
            self.hot().bind(done_lbl);
        }
        self.restore_callee_saved_recent(saved_cs);
        if let Some(r_w14) = saved_w14 {
            self.recent_gpr[r_w14] = 14;
        }

        let fault_epi = self.fault_epilogue_label();
        self.scratch.cold.bind(miss_lbl);
        self.emit_cold_nzcv_entry(saved_nzcv);
        if let Some(bw) = self.plan.reg_map[rn as usize] {
            self.scratch.cold.mov_w(1, bw as u32);
        } else {
            self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rn as u32) * 4);
        }
        if let Some(mw) = self.plan.reg_map[rm as usize] {
            self.scratch.cold.add_w_sh(1, 1, mw as u32, op2_sh, op2_amt);
        } else {
            self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (rm as u32) * 4);
            self.scratch.cold.add_w_sh(1, 1, 9, op2_sh, op2_amt);
        }
        if let Some(rt) = self.plan.rtab_reg {
            let slow_lbl = self.new_label();
            self.scratch.cold.lsr_w_imm(10, 1, 12);
            self.scratch.cold.ldr_x_reg_lsl3(11, rt as u32, 10);
            if self.is_abi_v4() {
                if size == 1 {
                    self.scratch.cold.cmp_x_imm(11, 1);
                    self.scratch.cold.b_cond_lbl(CC_LS, slow_lbl);
                    self.scratch.cold.bic_x_imm(11, 11, 1);
                    self.scratch.cold.ldrb_uxtw(dst_w, 11, 1);
                } else {
                    self.scratch.cold.and_w_imm(12, 1, 0xFFF);
                    self.scratch.cold.cmp_w_imm(12, 4096 - size);
                    self.scratch.cold.ccmp_x_imm(11, 1, 4, CC_LS);
                    self.scratch.cold.b_cond_lbl(CC_LS, slow_lbl);
                    self.scratch.cold.bic_x_imm(11, 11, 1);
                    self.scratch.cold.ldr_w_uxtw(dst_w, 11, 1);
                }
            } else if size == 1 {
                self.scratch.cold.cbz_lbl(1, 11, slow_lbl);
                self.scratch.cold.ldrb_uxtw(dst_w, 11, 1);
            } else {
                self.scratch.cold.and_w_imm(12, 1, 0xFFF);
                self.scratch.cold.cmp_w_imm(12, 4096 - size);
                self.scratch.cold.ccmp_x_imm(11, 0, 4, CC_LS);
                self.scratch.cold.b_cond_lbl(CC_EQ, slow_lbl);
                self.scratch.cold.ldr_w_uxtw(dst_w, 11, 1);
            }
            self.emit_cold_wtlb_poison();
            self.emit_cold_nzcv_exit(saved_nzcv);
            self.scratch.cold.b_lbl(done_lbl);
            self.scratch.cold.bind(slow_lbl);
            self.append_shard_mem_call(sh, pc, true);
            self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
            if dst_w != 0 {
                self.scratch.cold.mov_w(dst_w, 0);
            }
            if had_w8 {
                self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
            }
            self.emit_cold_nzcv_exit(saved_nzcv);
            self.scratch.cold.b_lbl(done_lbl);
        } else {
            self.scratch.cold.bl_lbl(rc_lbl.unwrap());
            self.emit_cold_wtlb_poison();
            self.scratch.cold.cbz_lbl(0, 12, finish_lbl);
            self.append_shard_mem_call(sh, pc, true);
            self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
            self.scratch.cold.bind(finish_lbl);
            if dst_w != 0 {
                self.scratch.cold.mov_w(dst_w, 0);
            }
            if had_w8 {
                self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
            }
            self.emit_cold_nzcv_exit(saved_nzcv);
            self.scratch.cold.b_lbl(done_lbl);
        }
        true
    }

    #[inline]
    pub fn can_hit_wcache(&self, size: u32, rn: u8, off: i32) -> bool {
        if self.plan.wcache_fp_reg.is_none() {
            return false;
        }
        let Some((wc_rn, wc_off)) = self.wcache else { return false };
        if wc_rn != rn {
            return false;
        }
        let delta = off - wc_off;
        if !rcache_delta_ok(size, delta) {
            return false;
        }
        if delta >= 0 {
            4096i32 - (size as i32) - delta >= 0
        } else {
            (-delta) <= 256
        }
    }

    pub fn try_emit_cached_write(
        &mut self,
        size: u32,
        pc: u32,
        rn: u8,
        off: i32,
        src_w: u32,
        src_s: Option<u32>,
    ) -> bool {
        if !self.can_hit_wcache(size, rn, off) {
            return false;
        }
        debug_assert!(src_s.is_some() || !matches!(src_w, 9 | 10));
        let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
        let ptr_c_opt = self.plan.wcache_ptr_reg;
        let (_, wc_off) = self.wcache.unwrap();
        let delta = off - wc_off;

        let nzcv_cand = self.snapshot_nzcv_for_cold();
        let saved_nzcv = if let Some(cand) = nzcv_cand {
            let can_keep = if delta >= 0 {
                let k = delta as u32 + size - 1;
                k == 0 || (k <= 4095 && self.nzcv_in_hw_only)
            } else {
                let lo = (-delta) as u32;
                lo >= size - 1 && lo <= 4095
            };
            if can_keep { Some(cand) } else { None }
        } else {
            None
        };
        if saved_nzcv.is_none() {
            self.emit_materialize_nzcv();
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
        }
        let had_w8 = self.w8_has_fpscr_bad;
        let miss_lbl = self.new_label();
        let done_lbl = self.new_label();
        let fault_epi = self.fault_epilogue_label();

        let saved_w14 = if self.in_cond_depth == 0 {
            self.recent_gpr.iter().position(|&h| h == 14)
        } else {
            None
        };
        let saved_w0 = if self.in_cond_depth == 0 {
            self.recent_gpr
                .iter()
                .position(|&h| h == 0)
                .filter(|&r| self.plan.reg_map[r].is_none())
        } else {
            None
        };
        if saved_nzcv.is_some() {
            if delta >= 0 {
                let k = delta as u32 + size - 1;
                if k == 0 {
                    self.hot().lsr_w_imm(9, 17, 12);
                } else {
                    self.hot().add_w_imm(9, 17, k);
                    self.hot().lsr_w_imm(9, 9, 12);
                }
                self.emit_cold_cbnz_preserve_nzcv(0, 9, miss_lbl);
            } else {
                // Keep `w9 = w17 - lo` intact for `ptr_c_opt.is_none()` below; shift into `w10`.
                let lo = (-delta) as u32;
                self.hot().sub_w_imm(9, 17, lo);
                self.hot().lsr_w_imm(10, 9, 12);
                self.emit_cold_cbnz_preserve_nzcv(0, 10, miss_lbl);
            }
        } else if delta >= 0 {
            let limit = (4096i32 - (size as i32) - delta) as u32;
            self.hot().cmp_w_imm(17, limit);
            self.emit_cold_b(CC_HI, miss_lbl);
        } else {
            // Keep 2-insn sub+cmp check so poisoned w17=0x2000 always misses.
            let lo = (-delta) as u32;
            let span_hi = (4096i32 - (size as i32)) as u32;
            self.hot().sub_w_imm(9, 17, lo);
            self.hot().cmp_w_imm(9, span_hi);
            self.emit_cold_b(CC_HI, miss_lbl);
        }

        if let Some(ptr_c) = ptr_c_opt {
            let ok = if let Some(sr) = src_s {
                emit_a64_str_imm(&mut self.hot(), sr, ptr_c as u32, size, delta, true)
            } else {
                emit_a64_str_imm(&mut self.hot(), src_w, ptr_c as u32, size, delta, false)
            };
            debug_assert!(ok);
        } else {
            self.hot().ldr_x(12, fp_c, 8);
            let idx_w = if delta == 0 {
                17u32
            } else if delta > 0 {
                self.hot().add_w_imm(9, 17, delta as u32);
                9u32
            } else {
                // w9 already holds `w17 - (-delta)` from the bounds check above.
                9u32
            };
            if let Some(sr) = src_s {
                self.hot().str_s_uxtw(sr, 12, idx_w);
            } else {
                match size {
                    1 => self.hot().strb_uxtw(src_w, 12, idx_w),
                    2 => self.hot().strh_uxtw(src_w, 12, idx_w),
                    4 => self.hot().str_w_uxtw(src_w, 12, idx_w),
                    8 => self.hot().str_x_uxtw(src_w, 12, idx_w),
                    _ => unreachable!(),
                }
            }
        }
        let saved_cs = self.snapshot_callee_saved_recent();
        if let Some(sn) = saved_nzcv {
            self.emit_wcache_hit_write_gen_update(fp_c, 1, done_lbl, false);
            debug_assert!(self.hw_nzcv_valid);
            self.bind_cold_done_preserve_nzcv(done_lbl, sn);
        } else {
            self.emit_wcache_hit_write_gen_update(fp_c, 1, done_lbl, true);
        }
        self.restore_callee_saved_recent(saved_cs);
        if let Some(r_w14) = saved_w14 {
            self.recent_gpr[r_w14] = 14;
        }
        if let Some(r_w0) = saved_w0 {
            self.recent_gpr[r_w0] = 0;
        }

        let cold_sh = match size {
            1 => ShardHelper::TryWr8,
            2 => ShardHelper::TryWr16,
            4 => ShardHelper::TryWr32,
            8 => ShardHelper::Wr64,
            _ => unreachable!(),
        };
        let _ = self.scratch.helpers.get_or_alloc(self.obj, cold_sh);
        self.scratch.cold.bind(miss_lbl);
        self.emit_cold_nzcv_entry(saved_nzcv);
        if let Some(sr) = src_s {
            self.scratch.cold.fmov_w_s(2, sr);
        } else if size < 8 && src_w != 2 {
            self.scratch.cold.mov_w(2, src_w);
        }
        if let Some(h) = self.plan.reg_map[rn as usize] {
            self.scratch.cold.mov_w(1, h as u32);
        } else {
            self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rn as u32) * 4);
        }
        if off > 0 {
            self.scratch.cold.add_w_imm(1, 1, off as u32);
        } else if off < 0 {
            self.scratch.cold.sub_w_imm(1, 1, (-off) as u32);
        }
        self.append_shard_mem_call(cold_sh, pc, true);
        self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
        if size < 8 && self.cur_in_loop && self.in_cond_depth == 0 {
            let skip_reseed = self.new_label();
            self.scratch.cold.cbz_lbl(1, 11, skip_reseed);
            if delta == 0 {
                self.scratch.cold.mov_x(fp_c, 0);
                self.scratch.cold.mov_w(17, 10);
                if let Some(ptr_c) = ptr_c_opt {
                    self.scratch.cold.add_x_uxtw(ptr_c as u32, 11, 10, 0);
                }
            } else {
                // BE2b: Same-page loop wcache reseed for delta != 0 misses.
                if delta > 0 {
                    let d = delta as u32;
                    self.scratch.cold.subs_w_imm(9, 10, d);
                    self.scratch.cold.b_cond_lbl(CC_LO, skip_reseed);
                } else {
                    let d = (-delta) as u32;
                    self.scratch.cold.add_w_imm(9, 10, d);
                    self.scratch.cold.cmp_w_imm(9, 4095);
                    self.scratch.cold.b_cond_lbl(CC_HI, skip_reseed);
                }
                self.scratch.cold.mov_x(fp_c, 0);
                self.scratch.cold.mov_w(17, 9);
                if let Some(ptr_c) = ptr_c_opt {
                    self.scratch.cold.add_x_uxtw(ptr_c as u32, 11, 9, 0);
                }
            }
            self.scratch.cold.bind(skip_reseed);
        }
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        if let Some(r_w0) = saved_w0 {
            self.scratch.cold.ldr_w(0, 21, OFF_STATE_R + (r_w0 as u32) * 4);
        }
        self.emit_cold_nzcv_exit(saved_nzcv);
        self.scratch.cold.b_lbl(done_lbl);
        true
    }

    /// AS3b: Register-indexed `STR`/`STRB rd, [rn, rm{, shift #amt}]` wcache hit when
    /// `self.wcache == Some((rn, 0))` (exact 64-bit bounds check against `w17`).
    pub fn try_emit_cached_reg_write(
        &mut self,
        size: u32,
        pc: u32,
        rn: u8,
        rm: u8,
        rd: u8,
        op2_sh: ShiftKind,
        op2_amt: u32,
    ) -> bool {
        if self.in_cond_depth != 0
            || self.plan.wcache_fp_reg.is_none()
            || self.wcache != Some((rn, 0))
        {
            return false;
        }
        debug_assert!(self.plan.needs_mem_writes);
        debug_assert!(size == 1 || size == 4);
        let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
        let ptr_c_opt = self.plan.wcache_ptr_reg;

        let nzcv_cand = self.snapshot_nzcv_for_cold();
        let saved_nzcv = if let Some(cand) = nzcv_cand {
            if size == 1 || self.nzcv_in_hw_only { Some(cand) } else { None }
        } else {
            None
        };
        if saved_nzcv.is_none() {
            self.emit_materialize_nzcv();
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
        }
        let had_w8 = self.w8_has_fpscr_bad;
        let miss_lbl = self.new_label();
        let done_lbl = self.new_label();
        let fault_epi = self.fault_epilogue_label();

        // BD1 + CW-1: Reuse live WZR/w0/w14 (and w12 when ptr_c_opt.is_some()) directly without `mov w2`!
        let mut src_w = self.reg_or_load_store_src(2, rd, pc, true, ptr_c_opt.is_some(), true);
        if matches!(src_w, 9 | 10 | 11) || (ptr_c_opt.is_none() && src_w == 12) {
            self.hot().mov_w(2, src_w);
            src_w = 2;
        }
        let mut rm_w = self.reg_or_load_ro(10, rm, pc);
        if rm_w == 9 || rm_w == 11 {
            self.hot().mov_w(10, rm_w);
            rm_w = 10;
        }
        let saved_w14 = if self.in_cond_depth == 0 {
            self.recent_gpr.iter().position(|&h| h == 14)
        } else {
            None
        };
        let saved_w0 = if self.in_cond_depth == 0 {
            self.recent_gpr
                .iter()
                .position(|&h| h == 0)
                .filter(|&r| self.plan.reg_map[r].is_none())
        } else {
            None
        };

        let direct_scale = op2_sh == ShiftKind::Lsl && (op2_amt == 0 || (size == 4 && op2_amt == 2));
        if direct_scale {
            self.hot().add_x_uxtw(9, 17, rm_w, op2_amt);
            if saved_nzcv.is_some() {
                if size > 1 {
                    self.hot().add_x_imm(11, 9, size - 1);
                    self.hot().lsr_x_imm(11, 11, 12);
                } else {
                    self.hot().lsr_x_imm(11, 9, 12);
                }
                self.emit_cold_cbnz_preserve_nzcv(1, 11, miss_lbl);
            } else {
                self.hot().cmp_x_imm(9, 4096 - size);
                self.emit_cold_b(CC_HI, miss_lbl);
            }
            if let Some(ptr_c) = ptr_c_opt {
                let ptr_c = ptr_c as u32;
                if size == 4 && op2_amt == 2 {
                    self.hot().str_w_uxtw_lsl2(src_w, ptr_c, rm_w);
                } else if size == 4 {
                    self.hot().str_w_uxtw(src_w, ptr_c, rm_w);
                } else {
                    self.hot().strb_uxtw(src_w, ptr_c, rm_w);
                }
            } else {
                self.hot().ldr_x(12, fp_c, 8);
                if size == 4 {
                    self.hot().str_w_uxtw(src_w, 12, 9);
                } else {
                    self.hot().strb_uxtw(src_w, 12, 9);
                }
            }
        } else {
            match op2_sh {
                ShiftKind::Lsl => self.hot().lsl_w_imm(10, rm_w, op2_amt),
                ShiftKind::Lsr => self.hot().lsr_w_imm(10, rm_w, op2_amt),
                ShiftKind::Asr => self.hot().asr_w_imm(10, rm_w, op2_amt),
                ShiftKind::Ror => unreachable!(),
            }
            self.hot().add_x_uxtw(9, 17, 10, 0);
            if saved_nzcv.is_some() {
                if size > 1 {
                    self.hot().add_x_imm(11, 9, size - 1);
                    self.hot().lsr_x_imm(11, 11, 12);
                } else {
                    self.hot().lsr_x_imm(11, 9, 12);
                }
                self.emit_cold_cbnz_preserve_nzcv(1, 11, miss_lbl);
            } else {
                self.hot().cmp_x_imm(9, 4096 - size);
                self.emit_cold_b(CC_HI, miss_lbl);
            }
            if let Some(ptr_c) = ptr_c_opt {
                let ptr_c = ptr_c as u32;
                if size == 4 {
                    self.hot().str_w_uxtw(src_w, ptr_c, 10);
                } else {
                    self.hot().strb_uxtw(src_w, ptr_c, 10);
                }
            } else {
                self.hot().ldr_x(12, fp_c, 8);
                if size == 4 {
                    self.hot().str_w_uxtw(src_w, 12, 9);
                } else {
                    self.hot().strb_uxtw(src_w, 12, 9);
                }
            }
        }
        let saved_cs = self.snapshot_callee_saved_recent();
        if let Some(sn) = saved_nzcv {
            self.emit_wcache_hit_write_gen_update(fp_c, 1, done_lbl, false);
            debug_assert!(self.hw_nzcv_valid);
            self.bind_cold_done_preserve_nzcv(done_lbl, sn);
        } else {
            self.emit_wcache_hit_write_gen_update(fp_c, 1, done_lbl, true);
        }
        self.restore_callee_saved_recent(saved_cs);
        if let Some(r_w14) = saved_w14 {
            self.recent_gpr[r_w14] = 14;
        }
        if let Some(r_w0) = saved_w0 {
            self.recent_gpr[r_w0] = 0;
        }

        let cold_sh = if size == 1 { ShardHelper::TryWr8 } else { ShardHelper::TryWr32 };
        let _ = self.scratch.helpers.get_or_alloc(self.obj, cold_sh);
        self.scratch.cold.bind(miss_lbl);
        self.emit_cold_nzcv_entry(saved_nzcv);
        if src_w != 2 {
            self.scratch.cold.mov_w(2, src_w);
        }
        if let Some(h) = self.plan.reg_map[rn as usize] {
            self.scratch.cold.mov_w(1, h as u32);
        } else {
            self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rn as u32) * 4);
        }
        if let Some(mw) = self.plan.reg_map[rm as usize] {
            self.scratch.cold.add_w_sh(1, 1, mw as u32, op2_sh, op2_amt);
        } else {
            self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (rm as u32) * 4);
            self.scratch.cold.add_w_sh(1, 1, 9, op2_sh, op2_amt);
        }
        self.append_shard_mem_call(cold_sh, pc, true);
        self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        if let Some(r_w0) = saved_w0 {
            self.scratch.cold.ldr_w(0, 21, OFF_STATE_R + (r_w0 as u32) * 4);
        }
        self.emit_cold_nzcv_exit(saved_nzcv);
        self.scratch.cold.b_lbl(done_lbl);
        true
    }

    pub fn emit_fast_read(
        &mut self,
        size: u32,
        pc: u32,
        addr_w: u32,
        dst_w: u32,
        dst_s: Option<u32>,
        seed_rcache: Option<(u8, i32)>,
        signed: bool,
    ) {
        debug_assert!(self.plan.needs_mem_reads);
        let sh = if self.is_abi_v4() {
            self.try_rd_helper(size)
        } else {
            match size {
                1 => ShardHelper::Rd8,
                2 => ShardHelper::Rd16,
                4 => ShardHelper::Rd32,
                _ => unreachable!(),
            }
        };
        let _ = self.scratch.helpers.get_or_alloc(self.obj, sh);
        let had_w8 = self.w8_has_fpscr_bad;
        let slow_lbl = self.new_label();
        let done_lbl = self.new_label();
        let seed = if self.in_cond_depth == 0 { seed_rcache } else { None };
        let off_reg = if seed.is_some() { 16 } else { 12 };
        let saved_w14 = if dst_w != 14 && addr_w != 14 && self.in_cond_depth == 0 {
            self.recent_gpr.iter().position(|&h| h == 14)
        } else {
            None
        };
        let saved_w0 = if (dst_s.is_some() || dst_w != 0) && addr_w != 0 && self.in_cond_depth == 0 {
            self.recent_gpr
                .iter()
                .position(|&h| h == 0)
                .filter(|&r| self.plan.reg_map[r].is_none())
        } else {
            None
        };
        let nzcv_cand = self.snapshot_nzcv_for_cold();
        let (const_ok, nzcv_kept) = self.emit_fast_read_check_for_pc_ex(
            pc,
            addr_w,
            size,
            slow_lbl,
            off_reg,
            seed.is_some(),
            nzcv_cand.is_some(),
        );
        let saved_nzcv = if nzcv_kept { nzcv_cand } else { None };
        if let Some(s) = seed {
            if !self.is_abi_v4() && !const_ok && size == 1 {
                self.hot().and_w_imm(16, addr_w, 0xFFF);
            }
            self.hot().add_x_uxtw(15, 11, addr_w, 0);
            if let Some(sr) = dst_s {
                self.hot().ldr_s(sr, 15, 0);
            } else {
                match (size, signed) {
                    (1, true) => self.hot().ldrsb_w(dst_w, 15, 0),
                    (1, false) => self.hot().ldrb(dst_w, 15, 0),
                    (2, true) => self.hot().ldrsh_w(dst_w, 15, 0),
                    (2, false) => self.hot().ldrh(dst_w, 15, 0),
                    _ => self.hot().ldr_w(dst_w, 15, 0),
                }
            }
            let saved_cs = self.snapshot_callee_saved_recent();
            if let Some(sn) = saved_nzcv {
                debug_assert!(self.hw_nzcv_valid);
                self.bind_cold_done_preserve_nzcv(done_lbl, sn);
            } else {
                self.hot().bind(done_lbl);
            }
            self.restore_callee_saved_recent(saved_cs);
            self.rcache = Some(s);
        } else {
            if let Some(sr) = dst_s {
                self.hot().ldr_s_uxtw(sr, 11, addr_w);
            } else {
                match (size, signed) {
                    (1, true) => self.hot().ldrsb_w_uxtw(dst_w, 11, addr_w),
                    (1, false) => self.hot().ldrb_uxtw(dst_w, 11, addr_w),
                    (2, true) => self.hot().ldrsh_w_uxtw(dst_w, 11, addr_w),
                    (2, false) => self.hot().ldrh_uxtw(dst_w, 11, addr_w),
                    _ => self.hot().ldr_w_uxtw(dst_w, 11, addr_w),
                }
            }
            let saved_cs = self.snapshot_callee_saved_recent();
            if let Some(sn) = saved_nzcv {
                debug_assert!(self.hw_nzcv_valid);
                self.bind_cold_done_preserve_nzcv(done_lbl, sn);
            } else {
                self.hot().bind(done_lbl);
            }
            self.restore_callee_saved_recent(saved_cs);
        }
        if let Some(r_w14) = saved_w14 {
            self.recent_gpr[r_w14] = 14;
        }
        if let Some(r_w0) = saved_w0 {
            self.recent_gpr[r_w0] = 0;
        }
        let fault_epi = self.fault_epilogue_label();
        self.scratch.cold.bind(slow_lbl);
        self.emit_cold_nzcv_entry(saved_nzcv);
        if addr_w != 1 {
            self.scratch.cold.mov_w(1, addr_w);
        }
        self.append_shard_mem_call(sh, pc, true);
        self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
        if let Some(sr) = dst_s {
            self.scratch.cold.fmov_s_w(sr, 0);
        } else if signed {
            if size == 1 {
                self.scratch.cold.sxtb_w(dst_w, 0);
            } else {
                self.scratch.cold.sxth_w(dst_w, 0);
            }
        } else if dst_w != 0 {
            self.scratch.cold.mov_w(dst_w, 0);
        }
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        if let Some(r_w0) = saved_w0 {
            self.scratch.cold.ldr_w(0, 21, OFF_STATE_R + (r_w0 as u32) * 4);
        }
        self.emit_cold_nzcv_exit(saved_nzcv);
        self.scratch.cold.b_lbl(done_lbl);
    }

    /// CM-2: Fast-read path for an RMW load that resolves `mFastPageGroups` directly into
    /// `wcache` (`fp_c`, optional `ptr_c`, `w17`) so a following same-base store hits `wcache`
    /// without a second page-table walk. On any non-writable/watched/cross-page miss, `.cold`
    /// calls the exact `Rd*` helper (which poisons `w17 = 0x2000`) and returns bit-exact bytes.
    pub fn emit_fast_read_seed_wcache(
        &mut self,
        size: u32,
        pc: u32,
        addr_w: u32,
        dst_w: u32,
        dst_s: Option<u32>,
        seed_wcache: (u8, i32),
        signed: bool,
    ) {
        debug_assert!(self.plan.needs_mem_reads && self.plan.wcache_fp_reg.is_some());
        let sh = if self.is_abi_v4() {
            self.try_rd_helper(size)
        } else {
            match size {
                1 => ShardHelper::Rd8,
                2 => ShardHelper::Rd16,
                4 => ShardHelper::Rd32,
                _ => unreachable!(),
            }
        };
        let _ = self.scratch.helpers.get_or_alloc(self.obj, sh);
        let had_w8 = self.w8_has_fpscr_bad;
        let slow_lbl = self.new_label();
        let done_lbl = self.new_label();
        let saved_w14 = if dst_w != 14 && addr_w != 14 && self.in_cond_depth == 0 {
            self.recent_gpr.iter().position(|&h| h == 14)
        } else {
            None
        };
        let saved_w0 = if (dst_s.is_some() || dst_w != 0) && addr_w != 0 && self.in_cond_depth == 0 {
            self.recent_gpr
                .iter()
                .position(|&h| h == 0)
                .filter(|&r| self.plan.reg_map[r].is_none())
        } else {
            None
        };
        let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
        let nzcv_cand = self.snapshot_nzcv_for_cold();
        let const_addr = if self.in_cond_depth == 0 {
            self.block_const_addrs
                .get(&pc)
                .copied()
                .filter(|&a| (a >> 20) < 4096 && (a & 0xFFF) <= 4096 - size)
        } else {
            None
        };
        let keep_nzcv = nzcv_cand.is_some() && (size == 1 || const_addr.is_some() || self.nzcv_in_hw_only);
        let saved_nzcv = if keep_nzcv { nzcv_cand } else { None };
        let (_, ptr_reg) = if let Some(caddr) = const_addr {
            self.emit_write_page_resolve_const_ex(caddr, slow_lbl, fp_c, Some(17), keep_nzcv)
        } else {
            self.emit_write_page_resolve_into_ex(addr_w, size, slow_lbl, fp_c, 17, keep_nzcv)
        };
        if let Some(ptr_c) = self.plan.wcache_ptr_reg {
            let ptr_c = ptr_c as u32;
            self.hot().add_x_uxtw(ptr_c, ptr_reg, 17, 0);
            if let Some(sr) = dst_s {
                self.hot().ldr_s(sr, ptr_c, 0);
            } else {
                match (size, signed) {
                    (1, true) => self.hot().ldrsb_w(dst_w, ptr_c, 0),
                    (1, false) => self.hot().ldrb(dst_w, ptr_c, 0),
                    (2, true) => self.hot().ldrsh_w(dst_w, ptr_c, 0),
                    (2, false) => self.hot().ldrh(dst_w, ptr_c, 0),
                    _ => self.hot().ldr_w(dst_w, ptr_c, 0),
                }
            }
        } else if let Some(sr) = dst_s {
            self.hot().ldr_s_uxtw(sr, ptr_reg, 17);
        } else {
            match (size, signed) {
                (1, true) => self.hot().ldrsb_w_uxtw(dst_w, ptr_reg, 17),
                (1, false) => self.hot().ldrb_uxtw(dst_w, ptr_reg, 17),
                (2, true) => self.hot().ldrsh_w_uxtw(dst_w, ptr_reg, 17),
                (2, false) => self.hot().ldrh_uxtw(dst_w, ptr_reg, 17),
                _ => self.hot().ldr_w_uxtw(dst_w, ptr_reg, 17),
            }
        }
        let saved_cs = self.snapshot_callee_saved_recent();
        if let Some(sn) = saved_nzcv {
            debug_assert!(self.hw_nzcv_valid);
            self.bind_cold_done_preserve_nzcv(done_lbl, sn);
        } else {
            self.hot().bind(done_lbl);
        }
        self.restore_callee_saved_recent(saved_cs);
        self.wcache = Some(seed_wcache);
        self.wcache_gen_stamped = false;
        if let Some(r_w14) = saved_w14 {
            self.recent_gpr[r_w14] = 14;
        }
        if let Some(r_w0) = saved_w0 {
            self.recent_gpr[r_w0] = 0;
        }
        let fault_epi = self.fault_epilogue_label();
        self.scratch.cold.bind(slow_lbl);
        self.emit_cold_nzcv_entry(saved_nzcv);
        if addr_w != 1 {
            self.scratch.cold.mov_w(1, addr_w);
        }
        self.append_shard_mem_call(sh, pc, true);
        self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
        if let Some(sr) = dst_s {
            self.scratch.cold.fmov_s_w(sr, 0);
        } else if signed {
            if size == 1 {
                self.scratch.cold.sxtb_w(dst_w, 0);
            } else {
                self.scratch.cold.sxth_w(dst_w, 0);
            }
        } else if dst_w != 0 {
            self.scratch.cold.mov_w(dst_w, 0);
        }
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        if let Some(r_w0) = saved_w0 {
            self.scratch.cold.ldr_w(0, 21, OFF_STATE_R + (r_w0 as u32) * 4);
        }
        self.emit_cold_nzcv_exit(saved_nzcv);
        self.scratch.cold.b_lbl(done_lbl);
    }

    /// CN-2: Loop-carried write-page TLB (`wtlb`) read for indexed RMW pairs (`LDR`/`LDRB`),
    /// eliminating per-iteration `mFlatRead` loads and pre-warming the writable page for the
    /// paired `STR`/`STRB` in the same slot (0 page-table loads per iteration on hit).
    pub fn emit_wtlb_read(
        &mut self,
        size: u32,
        pc: u32,
        addr_w: u32,
        dst_w: u32,
        slot: WtlbSlot,
    ) {
        debug_assert!(size == 1 || size == 4);
        debug_assert!(self.plan.needs_mem_writes);
        let sh = if size == 1 { ShardHelper::Rd8 } else { ShardHelper::Rd32 };
        let wtlb_lbl = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::WtlbResolve);
        let _ = self.scratch.helpers.get_or_alloc(self.obj, sh);
        let had_w8 = self.w8_has_fpscr_bad;
        self.emit_materialize_nzcv();
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;
        for r in &mut self.recent_gpr {
            if *r == 0 {
                *r = 0xFF;
            }
        }
        let reseed_lbl = self.new_label();
        let hot_ld_lbl = self.new_label();
        let slow_lbl = self.new_label();
        let done_lbl = self.new_label();
        let (vpn_s, gpr_base, base_d_opt) = match slot {
            WtlbSlot::GprX2 => (0u32, 2u32, None),
            WtlbSlot::GprX1 => (1u32, 1u32, None),
            WtlbSlot::Simd0 => (2u32, 12u32, Some(0u32)),
            WtlbSlot::Simd1 => (3u32, 12u32, Some(1u32)),
        };

        self.hot().and_w_imm(10, addr_w, 0xFFF);
        self.hot().lsr_w_imm(11, addr_w, 12);
        self.hot().fmov_w_s(9, vpn_s);
        // CP-2: Clear bit 30 (read-only resolved tag) so both read-resolved and write-stamped
        // VPNs hit on reads, while poisoned `0xFFFF_FFFF` (`0xBFFF_FFFF`) still always misses.
        self.hot().and_w_imm(9, 9, 0xBFFF_FFFF);
        if size > 1 {
            self.hot().cmp_w_imm(10, 4096 - size);
            self.hot().ccmp_w_reg(11, 9, 0, CC_LS);
        } else {
            self.hot().cmp_w(11, 9);
        }
        self.emit_cold_b(CC_NE, reseed_lbl);
        if let Some(base_d) = base_d_opt {
            self.hot().fmov_x_d(12, base_d);
        }
        let mut saved_cs = self.snapshot_callee_saved_recent();
        if dst_w < 31 {
            for slot in saved_cs.0.iter_mut() {
                if *slot == dst_w as u8 {
                    *slot = 0xFF;
                }
            }
        }
        self.hot().bind(hot_ld_lbl);
        if size == 1 {
            self.hot().ldrb_uxtw(dst_w, gpr_base, 10);
        } else {
            self.hot().ldr_w_uxtw(dst_w, gpr_base, 10);
        }
        self.hot().bind(done_lbl);
        self.restore_callee_saved_recent(saved_cs);

        let fault_epi = self.fault_epilogue_label();
        self.scratch.cold.bind(reseed_lbl);
        if size > 1 {
            self.scratch.cold.cmp_w_imm(10, 4096 - size);
            self.scratch.cold.b_cond_lbl(CC_HI, slow_lbl);
        }
        if addr_w != 13 {
            self.scratch.cold.mov_w(13, addr_w);
        }
        self.scratch.cold.bl_lbl(wtlb_lbl);
        self.scratch.cold.cbz_lbl(1, 12, slow_lbl);
        // CP-2: Mark read-resolved VPN with bit 30 so read-only pages never get false write stamps;
        // the first paired write to that page clears bit 30 and stamps `[fp, #0x10]` once.
        self.scratch.cold.orr_w_imm(11, 11, 0x4000_0000);
        match slot {
            WtlbSlot::GprX2 => {
                self.scratch.cold.mov_x(2, 12);
                self.scratch.cold.fmov_s_w(0, 11);
            }
            WtlbSlot::GprX1 => {
                self.scratch.cold.mov_x(1, 12);
                self.scratch.cold.fmov_s_w(1, 11);
            }
            WtlbSlot::Simd0 => {
                self.scratch.cold.fmov_d_x(0, 12);
                self.scratch.cold.fmov_s_w(2, 11);
            }
            WtlbSlot::Simd1 => {
                self.scratch.cold.fmov_d_x(1, 12);
                self.scratch.cold.fmov_s_w(3, 11);
            }
        }
        self.scratch.cold.b_lbl(hot_ld_lbl);

        self.scratch.cold.bind(slow_lbl);
        if addr_w != 1 {
            self.scratch.cold.mov_w(1, addr_w);
        }
        self.append_shard_mem_call(sh, pc, true);
        self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
        if dst_w != 0 {
            self.scratch.cold.mov_w(dst_w, 0);
        }
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        self.scratch.cold.b_lbl(done_lbl);
    }

    /// CN-2: Loop-carried write-page TLB (`wtlb`) write (`STR`/`STRB`/`STRH`), eliminating
    /// per-iteration 2-level `mFastPageGroups` walks (0 page-table loads per iteration on hit)
    /// while sharing per-shard `ShardHelper::WtlbResolve` for zero cold code bloat.
    pub fn emit_wtlb_write(
        &mut self,
        size: u32,
        pc: u32,
        addr_w: u32,
        src_w: u32,
        slot: WtlbSlot,
    ) {
        debug_assert!(matches!(size, 1 | 2 | 4));
        debug_assert!(self.plan.needs_mem_writes);
        debug_assert!(!matches!(addr_w, 0 | 1 | 2 | 9 | 10 | 11 | 12));
        debug_assert!(!matches!(src_w, 0 | 1 | 2 | 9 | 10 | 11 | 12 | 13));
        let sh = match size {
            1 => ShardHelper::Wr8,
            2 => ShardHelper::Wr16,
            4 => ShardHelper::Wr32,
            _ => unreachable!(),
        };
        let wtlb_lbl = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::WtlbResolveStamp);
        let _ = self.scratch.helpers.get_or_alloc(self.obj, sh);
        let had_w8 = self.w8_has_fpscr_bad;
        self.emit_materialize_nzcv();
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;
        for r in &mut self.recent_gpr {
            if *r == 0 {
                *r = 0xFF;
            }
        }
        let reseed_lbl = self.new_label();
        let hot_st_lbl = self.new_label();
        let slow_lbl = self.new_label();
        let done_lbl = self.new_label();
        let (vpn_s, gpr_base, base_d_opt) = match slot {
            WtlbSlot::GprX2 => (0u32, 2u32, None),
            WtlbSlot::GprX1 => (1u32, 1u32, None),
            WtlbSlot::Simd0 => (2u32, 12u32, Some(0u32)),
            WtlbSlot::Simd1 => (3u32, 12u32, Some(1u32)),
        };

        self.hot().and_w_imm(10, addr_w, 0xFFF);
        self.hot().lsr_w_imm(11, addr_w, 12);
        self.hot().fmov_w_s(9, vpn_s);
        if size > 1 {
            self.hot().cmp_w_imm(10, 4096 - size);
            self.hot().ccmp_w_reg(11, 9, 0, CC_LS);
        } else {
            self.hot().cmp_w(11, 9);
        }
        self.emit_cold_b(CC_NE, reseed_lbl);
        if let Some(base_d) = base_d_opt {
            self.hot().fmov_x_d(12, base_d);
        }
        let saved_cs = self.snapshot_callee_saved_recent();
        self.hot().bind(hot_st_lbl);
        match size {
            1 => self.hot().strb_uxtw(src_w, gpr_base, 10),
            2 => self.hot().strh_uxtw(src_w, gpr_base, 10),
            4 => self.hot().str_w_uxtw(src_w, gpr_base, 10),
            _ => unreachable!(),
        }
        self.hot().bind(done_lbl);
        self.restore_callee_saved_recent(saved_cs);

        let fault_epi = self.fault_epilogue_label();
        self.scratch.cold.bind(reseed_lbl);
        if size > 1 {
            self.scratch.cold.cmp_w_imm(10, 4096 - size);
            self.scratch.cold.b_cond_lbl(CC_HI, slow_lbl);
        }
        if addr_w != 13 {
            self.scratch.cold.mov_w(13, addr_w);
        }
        self.scratch.cold.bl_lbl(wtlb_lbl);
        self.scratch.cold.cbz_lbl(1, 12, slow_lbl);
        match slot {
            WtlbSlot::GprX2 => {
                self.scratch.cold.mov_x(2, 12);
                self.scratch.cold.fmov_s_w(0, 11);
            }
            WtlbSlot::GprX1 => {
                self.scratch.cold.mov_x(1, 12);
                self.scratch.cold.fmov_s_w(1, 11);
            }
            WtlbSlot::Simd0 => {
                self.scratch.cold.fmov_d_x(0, 12);
                self.scratch.cold.fmov_s_w(2, 11);
            }
            WtlbSlot::Simd1 => {
                self.scratch.cold.fmov_d_x(1, 12);
                self.scratch.cold.fmov_s_w(3, 11);
            }
        }
        self.scratch.cold.b_lbl(hot_st_lbl);

        self.scratch.cold.bind(slow_lbl);
        self.scratch.cold.mov_w(1, addr_w);
        self.scratch.cold.mov_w(2, src_w);
        self.append_shard_mem_call(sh, pc, true);
        self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        self.scratch.cold.b_lbl(done_lbl);
    }

    pub fn emit_fast_write(
        &mut self,
        size: u32,
        pc: u32,
        addr_w: u32,
        src_w: u32,
        src_s: Option<u32>,
        seed_wcache: Option<(u8, i32)>,
    ) {
        debug_assert!(self.plan.needs_mem_writes);
        let sh = match size {
            1 => ShardHelper::Wr8,
            2 => ShardHelper::Wr16,
            4 => ShardHelper::Wr32,
            _ => unreachable!(),
        };
        let _ = self.scratch.helpers.get_or_alloc(self.obj, sh);
        let had_w8 = self.w8_has_fpscr_bad;
        let slow_lbl = self.new_label();
        let done_lbl = self.new_label();
        let seed = if self.in_cond_depth == 0 && self.plan.wcache_fp_reg.is_some() {
            seed_wcache
        } else {
            None
        };
        let saved_w14 = if addr_w != 14 && self.in_cond_depth == 0 {
            self.recent_gpr.iter().position(|&h| h == 14)
        } else {
            None
        };
        let saved_w0 = if seed.is_some() && addr_w != 0 && self.in_cond_depth == 0 {
            self.recent_gpr
                .iter()
                .position(|&h| h == 0)
                .filter(|&r| self.plan.reg_map[r].is_none())
        } else {
            None
        };
        let const_addr = if self.in_cond_depth == 0 {
            self.block_const_addrs
                .get(&pc)
                .copied()
                .filter(|&a| (a >> 20) < 4096 && (a & 0xFFF) <= 4096 - size)
        } else {
            None
        };
        let const_direct_off = if seed.is_none() {
            const_addr
                .map(|a| a & 0xFFF)
                .filter(|&off| (off & (size - 1)) == 0)
        } else {
            None
        };
        let nzcv_cand = self.snapshot_nzcv_for_cold();
        let keep_nzcv = nzcv_cand.is_some() && (size == 1 || const_addr.is_some() || self.nzcv_in_hw_only);
        let saved_nzcv = if keep_nzcv { nzcv_cand } else { None };
        let (fp_reg, ptr_reg) = if seed.is_some() {
            let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
            if let Some(caddr) = const_addr {
                self.emit_write_page_resolve_const_ex(caddr, slow_lbl, fp_c, Some(17), keep_nzcv)
            } else {
                self.emit_write_page_resolve_into_ex(addr_w, size, slow_lbl, fp_c, 17, keep_nzcv)
            }
        } else if let Some(caddr) = const_addr {
            self.emit_write_page_resolve_const_ex(
                caddr,
                slow_lbl,
                0,
                if const_direct_off.is_some() { None } else { Some(10) },
                keep_nzcv,
            )
        } else {
            self.emit_write_page_resolve_into_ex(addr_w, size, slow_lbl, 0, 10, keep_nzcv)
        };
        if let Some(s) = seed {
            if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                let ptr_c = ptr_c as u32;
                self.hot().add_x_uxtw(ptr_c, ptr_reg, 17, 0);
                if let Some(sr) = src_s {
                    self.hot().str_s(sr, ptr_c, 0);
                } else {
                    match size {
                        1 => self.hot().strb(src_w, ptr_c, 0),
                        2 => self.hot().strh(src_w, ptr_c, 0),
                        _ => self.hot().str_w(src_w, ptr_c, 0),
                    }
                }
            } else if let Some(sr) = src_s {
                self.hot().str_s_uxtw(sr, ptr_reg, 17);
            } else {
                match size {
                    1 => self.hot().strb_uxtw(src_w, ptr_reg, 17),
                    2 => self.hot().strh_uxtw(src_w, ptr_reg, 17),
                    _ => self.hot().str_w_uxtw(src_w, ptr_reg, 17),
                }
            }
            let saved_cs = self.snapshot_callee_saved_recent();
            if let Some(sn) = saved_nzcv {
                self.emit_write_gen_update(fp_reg, 1, done_lbl, false);
                debug_assert!(self.hw_nzcv_valid);
                self.bind_cold_done_preserve_nzcv(done_lbl, sn);
            } else {
                self.emit_write_gen_update(fp_reg, 1, done_lbl, true);
            }
            self.restore_callee_saved_recent(saved_cs);
            self.wcache = Some(s);
            self.wcache_gen_stamped = self.in_cond_depth == 0;
        } else {
            if let Some(off) = const_direct_off {
                if let Some(sr) = src_s {
                    self.hot().str_s(sr, ptr_reg, off);
                } else {
                    match size {
                        1 => self.hot().strb(src_w, ptr_reg, off),
                        2 => self.hot().strh(src_w, ptr_reg, off),
                        _ => self.hot().str_w(src_w, ptr_reg, off),
                    }
                }
            } else if let Some(sr) = src_s {
                self.hot().str_s_uxtw(sr, ptr_reg, 10);
            } else {
                match size {
                    1 => self.hot().strb_uxtw(src_w, ptr_reg, 10),
                    2 => self.hot().strh_uxtw(src_w, ptr_reg, 10),
                    _ => self.hot().str_w_uxtw(src_w, ptr_reg, 10),
                }
            }
            let saved_cs = self.snapshot_callee_saved_recent();
            if let Some(sn) = saved_nzcv {
                self.emit_write_gen_update(fp_reg, 1, done_lbl, false);
                debug_assert!(self.hw_nzcv_valid);
                self.bind_cold_done_preserve_nzcv(done_lbl, sn);
            } else {
                self.emit_write_gen_update(fp_reg, 1, done_lbl, true);
            }
            self.restore_callee_saved_recent(saved_cs);
        }
        if let Some(r_w14) = saved_w14 {
            self.recent_gpr[r_w14] = 14;
        }
        if let Some(r_w0) = saved_w0 {
            self.recent_gpr[r_w0] = 0;
        }
        let fault_epi = self.fault_epilogue_label();
        self.scratch.cold.bind(slow_lbl);
        self.emit_cold_nzcv_entry(saved_nzcv);
        if let Some(sr) = src_s {
            self.scratch.cold.fmov_w_s(2, sr);
        } else if src_w != 2 {
            self.scratch.cold.mov_w(2, src_w);
        }
        if addr_w != 1 {
            self.scratch.cold.mov_w(1, addr_w);
        }
        self.append_shard_mem_call(sh, pc, true);
        self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        if let Some(r_w0) = saved_w0 {
            self.scratch.cold.ldr_w(0, 21, OFF_STATE_R + (r_w0 as u32) * 4);
        }
        self.emit_cold_nzcv_exit(saved_nzcv);
        self.scratch.cold.b_lbl(done_lbl);
    }

    pub fn emit_fast_read64(
        &mut self,
        pc: u32,
        addr_w: u32,
        seed_rcache: Option<(u8, i32)>,
    ) {
        debug_assert!(self.plan.needs_mem_reads);
        let _ = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Rd64);
        let had_w8 = self.w8_has_fpscr_bad;
        let slow_lbl = self.new_label();
        let done_lbl = self.new_label();
        let seed = if self.in_cond_depth == 0 { seed_rcache } else { None };
        let off_reg = if seed.is_some() { 16 } else { 12 };
        let nzcv_cand = self.snapshot_nzcv_for_cold();
        let (_, nzcv_kept) = self.emit_fast_read_check_for_pc_ex(
            pc,
            addr_w,
            8,
            slow_lbl,
            off_reg,
            seed.is_some(),
            nzcv_cand.is_some(),
        );
        let saved_nzcv = if nzcv_kept { nzcv_cand } else { None };
        if let Some(s) = seed {
            self.hot().add_x_uxtw(15, 11, addr_w, 0);
            self.hot().ldr_x(0, 15, 0);
            let saved_cs = self.snapshot_callee_saved_recent();
            if let Some(sn) = saved_nzcv {
                debug_assert!(self.hw_nzcv_valid);
                self.bind_cold_done_preserve_nzcv(done_lbl, sn);
            } else {
                self.hot().bind(done_lbl);
            }
            self.restore_callee_saved_recent(saved_cs);
            self.rcache = Some(s);
        } else {
            self.hot().ldr_x_uxtw(0, 11, addr_w);
            let saved_cs = self.snapshot_callee_saved_recent();
            if let Some(sn) = saved_nzcv {
                debug_assert!(self.hw_nzcv_valid);
                self.bind_cold_done_preserve_nzcv(done_lbl, sn);
            } else {
                self.hot().bind(done_lbl);
            }
            self.restore_callee_saved_recent(saved_cs);
        }
        let fault_epi = self.fault_epilogue_label();
        self.scratch.cold.bind(slow_lbl);
        self.emit_cold_nzcv_entry(saved_nzcv);
        if addr_w != 1 {
            self.scratch.cold.mov_w(1, addr_w);
        }
        self.append_shard_mem_call(ShardHelper::Rd64, pc, true);
        self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        self.emit_cold_nzcv_exit(saved_nzcv);
        self.scratch.cold.b_lbl(done_lbl);
    }

    /// CC3: Fast 64-bit `LDRD` pair load directly into `(dst0_w, dst1_w)` via `ldp w, w`,
    /// saving `lsr x9, x0, #32` + `mov` when either destination register is promoted.
    pub fn emit_fast_read64_pair(
        &mut self,
        pc: u32,
        addr_w: u32,
        dst0_w: u32,
        dst1_w: u32,
        seed_rcache: Option<(u8, i32)>,
    ) {
        debug_assert!(self.plan.needs_mem_reads);
        debug_assert_ne!(dst0_w, dst1_w);
        debug_assert!(dst0_w != 12 && dst1_w != 12 && dst1_w != 0);
        let _ = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Rd64);
        let had_w8 = self.w8_has_fpscr_bad;
        let slow_lbl = self.new_label();
        let done_lbl = self.new_label();
        let seed = if self.in_cond_depth == 0 { seed_rcache } else { None };
        let off_reg = if seed.is_some() { 16 } else { 12 };
        let nzcv_cand = self.snapshot_nzcv_for_cold();
        let (_, nzcv_kept) = self.emit_fast_read_check_for_pc_ex(
            pc,
            addr_w,
            8,
            slow_lbl,
            off_reg,
            seed.is_some(),
            nzcv_cand.is_some(),
        );
        let saved_nzcv = if nzcv_kept { nzcv_cand } else { None };
        if let Some(s) = seed {
            self.hot().add_x_uxtw(15, 11, addr_w, 0);
            self.hot().ldp_w(dst0_w, dst1_w, 15, 0);
            let saved_cs = self.snapshot_callee_saved_recent();
            if let Some(sn) = saved_nzcv {
                debug_assert!(self.hw_nzcv_valid);
                self.bind_cold_done_preserve_nzcv(done_lbl, sn);
            } else {
                self.hot().bind(done_lbl);
            }
            self.restore_callee_saved_recent(saved_cs);
            self.rcache = Some(s);
        } else {
            self.hot().add_x_uxtw(12, 11, addr_w, 0);
            self.hot().ldp_w(dst0_w, dst1_w, 12, 0);
            let saved_cs = self.snapshot_callee_saved_recent();
            if let Some(sn) = saved_nzcv {
                debug_assert!(self.hw_nzcv_valid);
                self.bind_cold_done_preserve_nzcv(done_lbl, sn);
            } else {
                self.hot().bind(done_lbl);
            }
            self.restore_callee_saved_recent(saved_cs);
        }
        let fault_epi = self.fault_epilogue_label();
        self.scratch.cold.bind(slow_lbl);
        self.emit_cold_nzcv_entry(saved_nzcv);
        if addr_w != 1 {
            self.scratch.cold.mov_w(1, addr_w);
        }
        self.append_shard_mem_call(ShardHelper::Rd64, pc, true);
        self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
        self.scratch.cold.lsr_x_imm(dst1_w, 0, 32);
        if dst0_w != 0 {
            self.scratch.cold.mov_w(dst0_w, 0);
        }
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        self.emit_cold_nzcv_exit(saved_nzcv);
        self.scratch.cold.b_lbl(done_lbl);
    }

    /// CC3: Commit 64-bit `x0` into guest GPR pair `(rd, rd+1)` with a single `str x0, [x21, #off]`
    /// when both registers are unpromoted (and `rd` is even < 14, so 8-byte aligned).
    fn emit_store_guest_reg_pair_x0(&mut self, rd: u8) {
        if (rd & 1) == 0
            && rd < 14
            && self.plan.reg_map[rd as usize].is_none()
            && self.plan.reg_map[(rd + 1) as usize].is_none()
        {
            self.invalidate_rcache_reg(rd);
            self.invalidate_rcache_reg(rd + 1);
            self.hot().str_x(0, 21, OFF_STATE_R + (rd as u32) * 4);
        } else {
            self.emit_store_guest_reg(0, rd);
            self.hot().lsr_x_imm(9, 0, 32);
            self.emit_store_guest_reg(9, rd + 1);
        }
    }

    /// CC3: Load guest GPR pair `(rd, rd+1)` into `x2` for `STRD`, using a single 64-bit
    /// `ldr x2, [x21, #off]` when both regs are unpromoted and neither was recently written in
    /// `recent_gpr` (avoiding partial store-to-load forwarding stalls).
    fn emit_load_guest_reg_pair_x2(&mut self, rd: u8, pc: u32) {
        if (rd & 1) == 0
            && rd < 14
            && self.plan.reg_map[rd as usize].is_none()
            && self.plan.reg_map[(rd + 1) as usize].is_none()
            && self.recent_gpr[rd as usize] == 0xFF
            && self.recent_gpr[(rd + 1) as usize] == 0xFF
        {
            self.hot().ldr_x(2, 21, OFF_STATE_R + (rd as u32) * 4);
            return;
        }
        let hi_in_9 = self.plan.reg_map[(rd + 1) as usize].is_none()
            && self.recent_gpr[(rd + 1) as usize] == 9;
        let (lo_w, hi_w) = if hi_in_9 {
            let h = self.reg_or_load_ro_w12(10, rd + 1, pc);
            let l = self.reg_or_load(9, rd, pc);
            (l, h)
        } else {
            let l = self.reg_or_load(9, rd, pc);
            let h = self.reg_or_load_ro_w12(10, rd + 1, pc);
            (l, h)
        };
        self.hot().orr_x_lsl(2, lo_w, hi_w, 32);
    }

    pub fn emit_fast_write64(
        &mut self,
        pc: u32,
        addr_w: u32,
        seed_wcache: Option<(u8, i32)>,
    ) {
        debug_assert!(self.plan.needs_mem_writes);
        let _ = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Wr64);
        let had_w8 = self.w8_has_fpscr_bad;
        let slow_lbl = self.new_label();
        let done_lbl = self.new_label();
        let seed = if self.in_cond_depth == 0 && self.plan.wcache_fp_reg.is_some() {
            seed_wcache
        } else {
            None
        };
        let nzcv_cand = self.snapshot_nzcv_for_cold();
        let keep_nzcv = nzcv_cand.is_some() && self.nzcv_in_hw_only;
        let saved_nzcv = if keep_nzcv { nzcv_cand } else { None };
        let (fp_reg, ptr_reg) = if seed.is_some() {
            let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
            self.emit_write_page_resolve_into_ex(addr_w, 8, slow_lbl, fp_c, 17, keep_nzcv)
        } else {
            self.emit_write_page_resolve_into_ex(addr_w, 8, slow_lbl, 0, 10, keep_nzcv)
        };
        if let Some(s) = seed {
            if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                let ptr_c = ptr_c as u32;
                self.hot().add_x_uxtw(ptr_c, ptr_reg, 17, 0);
                self.hot().str_x(2, ptr_c, 0);
            } else {
                self.hot().str_x_uxtw(2, ptr_reg, 17);
            }
            let saved_cs = self.snapshot_callee_saved_recent();
            if let Some(sn) = saved_nzcv {
                self.emit_write_gen_update(fp_reg, 1, done_lbl, false);
                debug_assert!(self.hw_nzcv_valid);
                self.bind_cold_done_preserve_nzcv(done_lbl, sn);
            } else {
                self.emit_write_gen_update(fp_reg, 1, done_lbl, true);
            }
            self.restore_callee_saved_recent(saved_cs);
            self.wcache = Some(s);
            self.wcache_gen_stamped = self.in_cond_depth == 0;
        } else {
            self.hot().str_x_uxtw(2, ptr_reg, 10);
            let saved_cs = self.snapshot_callee_saved_recent();
            if let Some(sn) = saved_nzcv {
                self.emit_write_gen_update(fp_reg, 1, done_lbl, false);
                debug_assert!(self.hw_nzcv_valid);
                self.bind_cold_done_preserve_nzcv(done_lbl, sn);
            } else {
                self.emit_write_gen_update(fp_reg, 1, done_lbl, true);
            }
            self.restore_callee_saved_recent(saved_cs);
        }
        let fault_epi = self.fault_epilogue_label();
        self.scratch.cold.bind(slow_lbl);
        self.emit_cold_nzcv_entry(saved_nzcv);
        if addr_w != 1 {
            self.scratch.cold.mov_w(1, addr_w);
        }
        self.append_shard_mem_call(ShardHelper::Wr64, pc, true);
        self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        self.emit_cold_nzcv_exit(saved_nzcv);
        self.scratch.cold.b_lbl(done_lbl);
    }

    /// BF2b: Read-only leaf streaming post-inc load (`LDR`/`LDRB`/`LDRH`/`LDRSB`/`LDRSH [rn], #imm`).
    /// Uses `(x15, w16)` for slot 0 and `(x5, w17)` for slot 1:
    /// - First unconditional load in `fn_entry` seeds inline with zero cold bounces;
    /// - Subsequent loads hit in 5 hot insns (`cmp; b.hi cold; ldr* [x_ptr], #imm; add w_off; add w_rn`)
    ///   with zero `flat_read` table lookups per element and a fast inline `.cold` page-cross reseed.
    pub fn try_emit_stream_read(
        &mut self,
        size: u32,
        signed: bool,
        pc: u32,
        rn: u8,
        rd: u8,
        imm: u32,
    ) -> bool {
        if self.in_cond_depth != 0 || rn >= 15 || rd >= 15 || rd == rn || imm == 0 || imm > 255 {
            return false;
        }
        let slot = if self.plan.stream_read_bases[0] == Some(rn) {
            0usize
        } else if self.plan.stream_read_bases[1] == Some(rn) {
            1usize
        } else {
            return false;
        };
        let Some(h_u8) = self.plan.reg_map[rn as usize] else {
            return false;
        };
        let h = h_u8 as u32;
        let (ptr_reg, off_reg) = if slot == 0 { (15u32, 16u32) } else { (5u32, 17u32) };
        let sh = match size {
            1 => ShardHelper::Rd8,
            2 => ShardHelper::Rd16,
            4 => ShardHelper::Rd32,
            _ => return false,
        };
        let _ = self.scratch.helpers.get_or_alloc(self.obj, sh);
        let had_w8 = self.w8_has_fpscr_bad;
        let dst_w = self.dst_reg(0, rd);
        let done_lbl = self.new_label();
        let slow_lbl = self.new_label();
        let fault_epi = self.fault_epilogue_label();

        let do_entry_seed = !self.stream_seeded[slot]
            && self.cur_block_pc == self.func.entry
            && self.entry_not_reentered;
        // BI4b: Store negative remaining page bytes `off_reg = (h & 0xFFF) - 4096` (in [-4096, 0]).
        // Then `adds off_reg, off_reg, #imm; b.gt reseed` fuses the page-bounds check and offset
        // advance into 2 instructions (and `0x2000` poison from Rd*/resume is +8192 > 0 -> always GT!).
        if do_entry_seed {
            self.stream_seeded[slot] = true;
            self.emit_fast_read_check(h, size, slow_lbl, off_reg);
            if !self.is_abi_v4() && size == 1 {
                self.hot().and_w_imm(off_reg, h, 0xFFF);
            }
            self.hot().add_x_uxtw(ptr_reg, 11, h, 0);
            match (size, signed) {
                (1, true) => self.hot().ldrsb_w_post(dst_w, ptr_reg, imm as i32),
                (1, false) => self.hot().ldrb_post(dst_w, ptr_reg, imm as i32),
                (2, true) => self.hot().ldrsh_w_post(dst_w, ptr_reg, imm as i32),
                (2, false) => self.hot().ldrh_post(dst_w, ptr_reg, imm as i32),
                _ => self.hot().ldr_w_post(dst_w, ptr_reg, imm as i32),
            }
            self.hot().sub_w_imm(off_reg, off_reg, 4096 - imm);
            self.hot().bind(done_lbl);
            self.commit_dst(dst_w, rd);
            self.hot().add_w_imm(h, h, imm);
        } else {
            let reseed_lbl = self.new_label();
            self.emit_materialize_nzcv();
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            if imm >= size {
                self.hot().adds_w_imm(off_reg, off_reg, imm);
                self.emit_cold_b(CC_GT, reseed_lbl);
                match (size, signed) {
                    (1, true) => self.hot().ldrsb_w_post(dst_w, ptr_reg, imm as i32),
                    (1, false) => self.hot().ldrb_post(dst_w, ptr_reg, imm as i32),
                    (2, true) => self.hot().ldrsh_w_post(dst_w, ptr_reg, imm as i32),
                    (2, false) => self.hot().ldrh_post(dst_w, ptr_reg, imm as i32),
                    _ => self.hot().ldr_w_post(dst_w, ptr_reg, imm as i32),
                }
            } else {
                self.hot().cmn_w_imm(off_reg, size);
                self.emit_cold_b(CC_GT, reseed_lbl);
                match (size, signed) {
                    (1, true) => self.hot().ldrsb_w_post(dst_w, ptr_reg, imm as i32),
                    (1, false) => self.hot().ldrb_post(dst_w, ptr_reg, imm as i32),
                    (2, true) => self.hot().ldrsh_w_post(dst_w, ptr_reg, imm as i32),
                    (2, false) => self.hot().ldrh_post(dst_w, ptr_reg, imm as i32),
                    _ => self.hot().ldr_w_post(dst_w, ptr_reg, imm as i32),
                }
                self.hot().add_w_imm(off_reg, off_reg, imm);
            }
            self.hot().bind(done_lbl);
            self.commit_dst(dst_w, rd);
            self.hot().add_w_imm(h, h, imm);

            // Cold inline 4 KiB page-crossing reseed (zero C++ call on normal page boundaries).
            self.scratch.cold.bind(reseed_lbl);
            if let Some(rt) = self.plan.rtab_reg {
                self.scratch.cold.lsr_w_imm(10, h, 12);
                self.scratch.cold.ldr_x_reg_lsl3(11, rt as u32, 10);
            } else {
                self.scratch.cold.ldur_x(9, 22, OFF_MEM_REL_FLAT_READ);
                self.scratch.cold.lsr_w_imm(10, h, 12);
                self.scratch.cold.ldr_x_reg_lsl3(11, 9, 10);
            }
            if self.is_abi_v4() {
                if size == 1 {
                    self.scratch.cold.cmp_x_imm(11, 1);
                    self.scratch.cold.b_cond_lbl(CC_LS, slow_lbl);
                    self.scratch.cold.bic_x_imm(11, 11, 1);
                    self.scratch.cold.and_w_imm(off_reg, h, 0xFFF);
                    self.scratch.cold.sub_w_imm(off_reg, off_reg, 4096 - imm);
                } else {
                    self.scratch.cold.and_w_imm(12, h, 0xFFF);
                    self.scratch.cold.cmp_w_imm(12, 4096 - size);
                    self.scratch.cold.ccmp_x_imm(11, 1, 4, CC_LS);
                    self.scratch.cold.b_cond_lbl(CC_LS, slow_lbl);
                    self.scratch.cold.bic_x_imm(11, 11, 1);
                    self.scratch.cold.sub_w_imm(off_reg, 12, 4096 - imm);
                }
            } else if size == 1 {
                self.scratch.cold.cbz_lbl(1, 11, slow_lbl);
                self.scratch.cold.and_w_imm(off_reg, h, 0xFFF);
                self.scratch.cold.sub_w_imm(off_reg, off_reg, 4096 - imm);
            } else {
                self.scratch.cold.and_w_imm(12, h, 0xFFF);
                self.scratch.cold.cmp_w_imm(12, 4096 - size);
                self.scratch.cold.ccmp_x_imm(11, 0, 4, CC_LS);
                self.scratch.cold.b_cond_lbl(CC_EQ, slow_lbl);
                self.scratch.cold.sub_w_imm(off_reg, 12, 4096 - imm);
            }
            self.scratch.cold.add_x_uxtw(ptr_reg, 11, h, 0);
            match (size, signed) {
                (1, true) => self.scratch.cold.ldrsb_w_post(dst_w, ptr_reg, imm as i32),
                (1, false) => self.scratch.cold.ldrb_post(dst_w, ptr_reg, imm as i32),
                (2, true) => self.scratch.cold.ldrsh_w_post(dst_w, ptr_reg, imm as i32),
                (2, false) => self.scratch.cold.ldrh_post(dst_w, ptr_reg, imm as i32),
                _ => self.scratch.cold.ldr_w_post(dst_w, ptr_reg, imm as i32),
            }
            self.scratch.cold.b_lbl(done_lbl);
        }

        // Cold C++ slow fallback (unmapped / MMIO / cross-page size > 1); Rd* poisons w16 & w17.
        self.scratch.cold.bind(slow_lbl);
        self.scratch.cold.mov_w(1, h);
        self.append_shard_mem_call(sh, pc, true);
        self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
        if signed {
            if size == 1 {
                self.scratch.cold.sxtb_w(dst_w, 0);
            } else {
                self.scratch.cold.sxth_w(dst_w, 0);
            }
        } else if dst_w != 0 {
            self.scratch.cold.mov_w(dst_w, 0);
        }
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        self.scratch.cold.b_lbl(done_lbl);
        true
    }

    /// CZ-1: Dispatch a loaded target PC in `w0` for `LDR{cond} pc, ...` (stack-pop return,
    /// fast indirect call, fast indirect tail via `gSm3dlAotFastEntryCache`, or PC switch).
    fn emit_ldr_pc_dispatch(
        &mut self,
        raw: u32,
        pc: u32,
        writeback: bool,
        rn: u8,
        ldr_pc_mode: LdrPcMode,
    ) {
        if writeback {
            self.emit_store_guest_reg(14, rn);
        }
        if crate::emitter::is_ldr_pc_stack_pop(raw) {
            // BE1b: `LDR{cond} pc, [sp], #imm` is a stack-pop return (Kind = 0),
            // not an intra-function PC switch.
            self.hot().mov_w(9, 0);
            self.emit_return_flow_reg(0, 9);
            return;
        }
        match ldr_pc_mode {
            LdrPcMode::IndirectCall(return_pc) => {
                let cond = (raw >> 28) & 0xF;
                if self.fast_indirect {
                    self.x3_gen_valid = false;
                    self.hot().mov_w(3, 0);
                } else {
                    self.hot().mov_w(14, 0);
                }
                self.emit_indirect_call_w14(pc, cond, return_pc);
            }
            LdrPcMode::IndirectTail { flags_tail_ok } => {
                self.hot().mov_w(9, 0);
                if self.force_branch_returns {
                    self.emit_return_flow_reg(1, 9);
                } else {
                    let ind_tail_flags_dead = flags_tail_ok
                        && self.fast_abi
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
            }
            LdrPcMode::PcSwitch | LdrPcMode::Disallowed => {
                self.hot().mov_w(10, 0);
                let mut targets: Vec<u32> = self.block_pcs.iter().copied().collect();
                targets.sort_unstable();
                self.emit_pc_switch(10, &targets, true);
            }
        }
    }

    pub fn emit_single_memory(&mut self, raw: u32, pc: u32, ldr_pc_mode: LdrPcMode) {
        let reg_offset = (raw & (1 << 25)) != 0;
        let pre_index = (raw & (1 << 24)) != 0;
        let add_offset = (raw & (1 << 23)) != 0;
        let byte_xfer = (raw & (1 << 22)) != 0;
        let writeback = (raw & (1 << 21)) != 0 || !pre_index;
        let load = (raw & (1 << 20)) != 0;
        let rn = ((raw >> 16) & 0xF) as u8;
        let rd = ((raw >> 12) & 0xF) as u8;

        // Fold immutable PC-relative literal loads
        if let Some(lit_img) = self.ctx.literal_image {
            if self.ctx.cfg.fold_literals
                && load
                && rn == 15
                && !reg_offset
                && pre_index
                && !writeback
                && !(rd == 15 && (ldr_pc_mode == LdrPcMode::Disallowed || byte_xfer))
            {
                let imm = raw & 0xFFF;
                let addr = if add_offset {
                    pc.wrapping_add(8).wrapping_add(imm)
                } else {
                    pc.wrapping_add(8).wrapping_sub(imm)
                };
                let size = if byte_xfer { 1 } else { 4 };
                if let Some(literal) = lit_img.word(addr, size) {
                    let lit32 = literal as u32;
                    self.scratch.folded_literals.insert(addr);
                    if rd != 15 {
                        if lit32 == 0 && self.plan.reg_map[rd as usize].is_none() {
                            self.invalidate_rcache_reg(rd);
                            self.hot().str_w(WZR, 21, OFF_STATE_R + (rd as u32) * 4);
                        } else {
                            let dst_w = self.dst_reg(10, rd);
                            self.hot().load_u32(dst_w, lit32);
                            self.commit_dst(dst_w, rd);
                        }
                    } else {
                        self.emit_resume_or_branch(lit32);
                    }
                    return;
                }
            }
        }

        if !reg_offset
            && pre_index
            && !writeback
            && rn != 15
            && (rd != 15 || (load && !byte_xfer && ldr_pc_mode != LdrPcMode::Disallowed))
        {
            let imm = (raw & 0xFFF) as i32;
            let off = if add_offset { imm } else { -imm };
            let size = if byte_xfer { 1 } else { 4 };
            // BR2 + BS4b: Use surviving `MOV`/`ADD`/`SUB #imm` alias base when total offset fits 12-bit imm.
            let (cache_rn, cache_off) = self
                .cache_alias_base
                .get(&pc)
                .copied()
                .filter(|&(_, d)| (-4095..=4095).contains(&(off + d)))
                .map_or((rn, off), |(ar, d)| (ar, off + d));
            if load {
                let dst_w = if rd == 15 { 0 } else { self.pick_load_dst_scratch(rd) };
                if self.try_emit_cached_read(size, pc, cache_rn, cache_off, dst_w, None, false) {
                    if rd == 15 {
                        self.emit_ldr_pc_dispatch(raw, pc, false, rn, ldr_pc_mode);
                    } else {
                        self.commit_dst(dst_w, rd);
                    }
                    return;
                }
            } else if self.can_hit_wcache(size, cache_rn, cache_off) {
                // BD1 + CW-1: Reuse live WZR/w0/w14 (and w12 when wcache_ptr_reg is dedicated) without `mov w2`.
                let src_w = self.reg_or_load_store_src(
                    2,
                    rd,
                    pc,
                    true,
                    self.plan.wcache_ptr_reg.is_some(),
                    true,
                );
                if self.try_emit_cached_write(size, pc, cache_rn, cache_off, src_w, None) {
                    return;
                }
            }
        }

        // AS3b: Register-indexed `LDR/LDRB/STR/STRB rd, [rn, +rm{, shift #amt}]` rcache/wcache hit.
        if reg_offset
            && pre_index
            && !writeback
            && add_offset
            && rn != 15
            && rd != 15
            && self.in_cond_depth == 0
        {
            let rm = (raw & 0xF) as u8;
            let shift_type = (raw >> 5) & 0x3;
            let amount = (raw >> 7) & 0x1F;
            let can_fuse = (raw & (1 << 4)) == 0
                && (shift_type == 0 || ((shift_type == 1 || shift_type == 2) && amount != 0));
            if rm != 15 && can_fuse {
                let size = if byte_xfer { 1 } else { 4 };
                let op2_sh = shift_from_u32(shift_type);
                if load {
                    let dst_w = self.pick_load_dst_scratch(rd);
                    if self.try_emit_cached_reg_read(size, pc, rn, rm, op2_sh, amount, dst_w) {
                        self.commit_dst(dst_w, rd);
                        return;
                    }
                } else if self.try_emit_cached_reg_write(size, pc, rn, rm, rd, op2_sh, amount) {
                    return;
                }
            }
        }

        // BS5b: Streaming post-increment `STR`/`STRB rt, [rn], #+imm` self-loop write cache
        // (e.g. `#13 0x0010C474` Yaz0 decompressor, `memset`, buffer fills): 0 page-table loads
        // per iteration after iter 0 with `.cold` 4 KiB page reseeds!
        if !reg_offset
            && !pre_index
            && writeback
            && add_offset
            && (raw & (1 << 21)) == 0
            && !load
            && rn != 15
            && rd != 15
            && rd != rn
            && self.in_cond_depth == 0
            && self.cur_is_sw_block
            && self.stream_write_insns.contains(&pc)
            && self.plan.wcache_fp_reg.is_some()
            && self.plan.wcache_ptr_reg.is_some()
        {
            let imm = raw & 0xFFF;
            let size = if byte_xfer { 1u32 } else { 4u32 };
            if (1..=255).contains(&imm) {
                let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
                let ptr_c = self.plan.wcache_ptr_reg.unwrap() as u32;
                let had_w8 = self.w8_has_fpscr_bad;
                let reseed_lbl = self.new_label();
                let ok_lbl = self.new_label();
                let slow_lbl = self.new_label();
                let done_lbl = self.new_label();
                let (sh, wr_sz_bytes) = if byte_xfer {
                    (ShardHelper::Wr8, 1u32)
                } else {
                    (ShardHelper::Wr32, 4u32)
                };
                let _ = self.scratch.helpers.get_or_alloc(self.obj, sh);

                self.invalidate_rcache_reg(rn);
                self.wcache = None;
                self.wcache_gen_stamped = false;
                self.emit_materialize_nzcv();
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
                let src_w = self.reg_or_load_store_src(2, rd, pc, true, false, true);
                self.hot().cmp_w_imm(17, 4096 - wr_sz_bytes);
                self.emit_cold_b(CC_HI, reseed_lbl);
                self.hot().bind(ok_lbl);
                if byte_xfer {
                    self.hot().strb_post(src_w, ptr_c, imm as i32);
                } else {
                    self.hot().str_w_post(src_w, ptr_c, imm as i32);
                }
                self.hot().add_w_imm(17, 17, imm);
                if let Some(h) = self.plan.reg_map[rn as usize] {
                    self.hot().add_w_imm(h as u32, h as u32, imm);
                } else {
                    self.hot().ldr_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                    self.hot().add_w_imm(9, 9, imm);
                    self.hot().str_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                }
                let defer_sw_gen = self.cur_sw_deferred_hdr.is_some();
                if defer_sw_gen {
                    self.hot().bind(done_lbl);
                } else {
                    if !self.x3_gen_valid {
                        self.hot().ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
                        self.x3_gen_valid = true;
                    }
                    self.emit_write_gen_update(fp_c, 1, done_lbl, true);
                }
                self.clear_recent();

                // Cold fast-reseed for write page (preserves src_w, x3)
                self.scratch.cold.bind(reseed_lbl);
                if defer_sw_gen {
                    self.emit_cold_sw_deferred_flush(fp_c);
                }
                let dst_w_cold = if let Some(h) = self.plan.reg_map[rn as usize] {
                    h as u32
                } else {
                    self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                    9u32
                };
                self.scratch.cold.lsr_w_imm(11, dst_w_cold, 20);
                self.scratch.cold.ldr_x_reg_lsl3(fp_c, 22, 11);
                self.scratch.cold.and_w_imm(17, dst_w_cold, 0xFFF);
                self.scratch.cold.cmp_w_imm(17, 4096 - wr_sz_bytes);
                self.scratch.cold.ccmp_x_imm(fp_c, 0, 4, CC_LS);
                self.emit_cold_b_to_cold(CC_EQ, slow_lbl);
                self.scratch.cold.ubfx_x(11, dst_w_cold, 12, 8);
                self.scratch.cold.add_x_lsl(fp_c, fp_c, 11, 5);
                self.scratch.cold.ldr_x(12, fp_c, 8);
                Self::append_cold_cbz_to(&mut self.scratch.cold, self.obj, self.small_function, 1, 12, slow_lbl);
                self.scratch.cold.add_x_uxtw(ptr_c, 12, 17, 0);
                self.scratch.cold.b_lbl(ok_lbl);

                // Cold C++ fallback (cross-page / unmapped / fault)
                let fault_epi = self.fault_epilogue_label();
                self.scratch.cold.bind(slow_lbl);
                if let Some(h) = self.plan.reg_map[rn as usize] {
                    self.scratch.cold.mov_w(1, h as u32);
                } else {
                    self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rn as u32) * 4);
                }
                if let Some(h) = self.plan.reg_map[rd as usize] {
                    self.scratch.cold.mov_w(2, h as u32);
                } else {
                    self.scratch.cold.ldr_w(2, 21, OFF_STATE_R + (rd as u32) * 4);
                }
                if size == 1 {
                    self.scratch.cold.and_w_imm(2, 2, 0xFF);
                }
                self.skip_cold_sw_flush = defer_sw_gen;
                self.append_shard_mem_call(sh, pc, true);
                self.skip_cold_sw_flush = false;
                self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
                self.scratch.cold.movz_w(17, 0x2000, 0);
                if let Some(h) = self.plan.reg_map[rn as usize] {
                    self.scratch.cold.add_w_imm(h as u32, h as u32, imm);
                } else {
                    self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                    self.scratch.cold.add_w_imm(9, 9, imm);
                    self.scratch.cold.str_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                }
                if had_w8 {
                    self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
                }
                self.scratch.cold.b_lbl(done_lbl);
                return;
            }
        }

        // BF2b: Read-only leaf streaming post-inc load (`LDR`/`LDRB rd, [rn], #imm`).
        if !reg_offset
            && !pre_index
            && writeback
            && add_offset
            && (raw & (1 << 21)) == 0
            && load
            && rn != 15
            && rd != 15
            && rd != rn
            && self.in_cond_depth == 0
        {
            let imm = raw & 0xFFF;
            let size = if byte_xfer { 1 } else { 4 };
            if self.try_emit_stream_read(size, false, pc, rn, rd, imm) {
                return;
            }
        }

        // AJ2d + AK2d + AP2: Post-index `[rn], #±imm` and pre-index writeback `[rn, #±imm]!`
        // `LDR/LDRB` and `STR/STRB` rcache/wcache hit + shift.
        if !reg_offset
            && writeback
            && rn != 15
            && rd != 15
            && (rd != rn || (!pre_index && !load))
            && self.in_cond_depth == 0
        {
            let imm = raw & 0xFFF;
            if imm <= 4095 {
                let signed_imm = if add_offset { imm as i32 } else { -(imm as i32) };
                let access_off = if pre_index { signed_imm } else { 0 };
                let size = if byte_xfer { 1 } else { 4 };
                if load {
                    let saved_rc = self.rcache;
                    let saved_wc = self.wcache;
                    let saved_wc_stamped = self.wcache_gen_stamped;
                    let dst_w = self.dst_reg(0, rd);
                    if self.try_emit_cached_read(size, pc, rn, access_off, dst_w, None, false) {
                        self.commit_dst(dst_w, rd);
                        let (wc_after_rd, wc_stamped_after) = if let Some((w_rn, _)) = saved_wc {
                            if w_rn == rd { (None, false) } else { (saved_wc, saved_wc_stamped) }
                        } else {
                            (None, false)
                        };
                        if imm != 0 {
                            if let Some(h) = self.plan.reg_map[rn as usize] {
                                let h = h as u32;
                                if add_offset {
                                    self.hot().add_w_imm(h, h, imm);
                                } else {
                                    self.hot().sub_w_imm(h, h, imm);
                                }
                            } else {
                                let base = self.reg_or_load(14, rn, pc);
                                if add_offset {
                                    self.hot().add_w_imm(14, base, imm);
                                } else {
                                    self.hot().sub_w_imm(14, base, imm);
                                }
                                self.emit_store_guest_reg(14, rn);
                            }
                        }
                        self.rcache = saved_rc;
                        self.wcache = wc_after_rd;
                        self.wcache_gen_stamped = wc_stamped_after;
                        self.shift_caches_on_rn_delta(rn, signed_imm);
                        return;
                    }
                } else if self.can_hit_wcache(size, rn, access_off) {
                    let saved_rc = self.rcache;
                    let saved_wc = self.wcache;
                    let src_w = self.reg_or_load_store_src(
                        2,
                        rd,
                        pc,
                        true,
                        self.plan.wcache_ptr_reg.is_some(),
                        true,
                    );
                    if self.try_emit_cached_write(size, pc, rn, access_off, src_w, None) {
                        let post_wc_stamped = self.wcache_gen_stamped;
                        if imm != 0 {
                            if let Some(h) = self.plan.reg_map[rn as usize] {
                                let h = h as u32;
                                if add_offset {
                                    self.hot().add_w_imm(h, h, imm);
                                } else {
                                    self.hot().sub_w_imm(h, h, imm);
                                }
                            } else {
                                let base = self.reg_or_load(14, rn, pc);
                                if add_offset {
                                    self.hot().add_w_imm(14, base, imm);
                                } else {
                                    self.hot().sub_w_imm(14, base, imm);
                                }
                                self.emit_store_guest_reg(14, rn);
                            }
                        }
                        self.rcache = saved_rc;
                        self.wcache = saved_wc;
                        self.wcache_gen_stamped = post_wc_stamped;
                        self.shift_caches_on_rn_delta(rn, signed_imm);
                        return;
                    }
                }
            }
        }

        let mut seed_rcache: Option<(u8, i32)> = None;
        let mut postinc_rcache_shift: Option<(u8, i32)> = None;
        let mut seed_wcache: Option<(u8, i32)> = None;
        let mut postinc_wcache_shift: Option<(u8, i32)> = None;
        let mut deferred_postinc: Option<(u8, u32, bool)> = None;
        let addr_w = if !reg_offset {
            let imm = raw & 0xFFF;
            if pre_index && !writeback {
                // BR2 + BS4b: Seed under surviving `MOV` copy-alias base (`alias_off == 0`, `rd == rn` ok when `cache_rn != rd`!).
                let cache_rn = self
                    .cache_alias_base
                    .get(&pc)
                    .copied()
                    .filter(|&(_, d)| d == 0)
                    .map_or(rn, |(ar, _)| ar);
                if load
                    && cache_rn != 15
                    && rd != 15
                    && rd != cache_rn
                    && self.in_cond_depth == 0
                    && self.plan.wcache_fp_reg.is_some()
                    && self.wcache_seed_pcs.contains(&pc)
                {
                    let off = if add_offset { imm as i32 } else { -(imm as i32) };
                    seed_wcache = Some((cache_rn, off));
                } else if load
                    && cache_rn != 15
                    && rd != 15
                    && rd != cache_rn
                    && self.in_cond_depth == 0
                    && self.rcache_seed_pcs.contains(&pc)
                {
                    let off = if add_offset { imm as i32 } else { -(imm as i32) };
                    seed_rcache = Some((cache_rn, off));
                } else if !load
                    && cache_rn != 15
                    && rd != 15
                    && self.in_cond_depth == 0
                    && self.plan.wcache_fp_reg.is_some()
                    && self.wcache_seed_pcs.contains(&pc)
                {
                    let off = if add_offset { imm as i32 } else { -(imm as i32) };
                    seed_wcache = Some((cache_rn, off));
                }
                // BR3: Zero-copy `recent_gpr` base register (eliminates `mov w13, w14` & `mov w9, w14`).
                if imm == 0 {
                    if load {
                        self.reg_or_load_ro(13, rn, pc)
                    } else {
                        self.reg_or_load_ro_w14(13, rn, pc)
                    }
                } else {
                    let base = self.reg_or_load_ro(9, rn, pc);
                    if add_offset {
                        self.hot().add_w_imm(13, base, imm);
                    } else {
                        self.hot().sub_w_imm(13, base, imm);
                    }
                    13
                }
            } else if pre_index {
                // AP2: Pre-index writeback seeding (`addr_w == w14 == new_rn + 0`).
                if load
                    && rn != 15
                    && rd != 15
                    && rd != rn
                    && imm <= 4095
                    && self.in_cond_depth == 0
                    && self.rcache_seed_pcs.contains(&pc)
                {
                    seed_rcache = Some((rn, 0));
                    postinc_rcache_shift = Some((rn, 0));
                } else if !load
                    && rn != 15
                    && rd != 15
                    && rd != rn
                    && imm <= 4095
                    && self.in_cond_depth == 0
                    && self.plan.wcache_fp_reg.is_some()
                    && self.wcache_seed_pcs.contains(&pc)
                {
                    seed_wcache = Some((rn, 0));
                    postinc_wcache_shift = Some((rn, 0));
                }
                let base = self.reg_or_load_ro(9, rn, pc);
                if imm == 0 {
                    self.hot().mov_w(14, base);
                } else if add_offset {
                    self.hot().add_w_imm(14, base, imm);
                } else {
                    self.hot().sub_w_imm(14, base, imm);
                }
                14
            } else {
                if load
                    && writeback
                    && rn != 15
                    && rd != 15
                    && rd != rn
                    && imm <= 4095
                    && self.in_cond_depth == 0
                    && self.rcache_seed_pcs.contains(&pc)
                {
                    let signed_imm = if add_offset { imm as i32 } else { -(imm as i32) };
                    seed_rcache = Some((rn, 0));
                    postinc_rcache_shift = Some((rn, -signed_imm));
                } else if !load
                    && writeback
                    && rn != 15
                    && rd != 15
                    && imm <= 4095
                    && self.in_cond_depth == 0
                    && self.plan.wcache_fp_reg.is_some()
                    && self.wcache_seed_pcs.contains(&pc)
                {
                    let signed_imm = if add_offset { imm as i32 } else { -(imm as i32) };
                    seed_wcache = Some((rn, 0));
                    postinc_wcache_shift = Some((rn, -signed_imm));
                }
                // BF2a: When `rn` is promoted and `rd != rn` (or store), read directly from `h`
                // and increment `h` in place after `done_lbl`, avoiding `add w14` + `mov h, w14`.
                if writeback
                    && rn != 15
                    && self.plan.reg_map[rn as usize].is_some()
                    && (!load || (rd != 15 && rd != rn))
                {
                    deferred_postinc = Some((rn, imm, add_offset));
                    self.plan.reg_map[rn as usize].unwrap() as u32
                } else {
                    let aw = self.reg_or_load(13, rn, pc);
                    if imm == 0 {
                        self.hot().mov_w(14, aw);
                    } else if add_offset {
                        self.hot().add_w_imm(14, aw, imm);
                    } else {
                        self.hot().sub_w_imm(14, aw, imm);
                    }
                    aw
                }
            }
        } else {
            let rm = (raw & 0xF) as u8;
            let shift_type = (raw >> 5) & 0x3;
            let amount = (raw >> 7) & 0x1F;
            let can_fuse = (raw & (1 << 4)) == 0
                && (shift_type == 0 || ((shift_type == 1 || shift_type == 2) && amount != 0));
            let (base, op2_reg, op2_sh, op2_amt) = if can_fuse {
                let rm_w = self.reg_or_load(10, rm, pc);
                let b = self.reg_or_load(9, rn, pc);
                (b, rm_w, shift_from_u32(shift_type), amount)
            } else {
                self.emit_shifted_register(raw, pc, 10, None);
                let b = self.reg_or_load(9, rn, pc);
                (b, 10, ShiftKind::Lsl, 0)
            };
            if pre_index && !writeback {
                if add_offset {
                    self.hot().add_w_sh(13, base, op2_reg, op2_sh, op2_amt);
                } else {
                    self.hot().sub_w_sh(13, base, op2_reg, op2_sh, op2_amt);
                }
                13
            } else if pre_index {
                if add_offset {
                    self.hot().add_w_sh(14, base, op2_reg, op2_sh, op2_amt);
                } else {
                    self.hot().sub_w_sh(14, base, op2_reg, op2_sh, op2_amt);
                }
                14
            } else {
                if add_offset {
                    self.hot().add_w_sh(14, base, op2_reg, op2_sh, op2_amt);
                } else {
                    self.hot().sub_w_sh(14, base, op2_reg, op2_sh, op2_amt);
                }
                if base == 9 {
                    self.hot().mov_w(13, 9);
                    13
                } else {
                    base
                }
            }
        };

        if load {
            let dst_w = if rd == 15 {
                0
            } else if (!writeback || deferred_postinc.is_some()) && addr_w != 14 {
                self.pick_load_dst_scratch(rd)
            } else {
                self.dst_reg(0, rd)
            };
            let wtlb_slot = if self.in_cond_depth == 0
                && !writeback
                && seed_wcache.is_none()
                && seed_rcache.is_none()
                && rd != 15
            {
                self.wtlb_insns.get(&pc).copied()
            } else {
                None
            };
            if let Some(wc_seed) = seed_wcache {
                self.emit_fast_read_seed_wcache(
                    if byte_xfer { 1 } else { 4 },
                    pc,
                    addr_w,
                    dst_w,
                    None,
                    wc_seed,
                    false,
                );
            } else if let Some(slot) = wtlb_slot {
                let eff_addr_w = if matches!(addr_w, 0 | 1 | 2 | 9 | 10 | 11 | 12) {
                    self.hot().mov_w(13, addr_w);
                    13
                } else {
                    addr_w
                };
                self.emit_wtlb_read(if byte_xfer { 1 } else { 4 }, pc, eff_addr_w, dst_w, slot);
            } else {
                self.emit_fast_read(if byte_xfer { 1 } else { 4 }, pc, addr_w, dst_w, None, seed_rcache, false);
            }
            if rd != 15 {
                self.commit_dst(dst_w, rd);
                if let Some((prn, pimm, padd)) = deferred_postinc {
                    self.invalidate_rcache_reg(prn);
                    if pimm != 0 {
                        let h = self.plan.reg_map[prn as usize].unwrap() as u32;
                        if padd {
                            self.hot().add_w_imm(h, h, pimm);
                        } else {
                            self.hot().sub_w_imm(h, h, pimm);
                        }
                    }
                    if let Some(rc) = postinc_rcache_shift {
                        self.rcache = Some(rc);
                    }
                } else if writeback {
                    self.emit_store_guest_reg(14, rn);
                    if let Some(rc) = postinc_rcache_shift {
                        self.rcache = Some(rc);
                    }
                }
            } else {
                self.emit_ldr_pc_dispatch(raw, pc, writeback, rn, ldr_pc_mode);
            }
        } else {
            // BD1: Reuse w0/w14 directly on seeding writes (fp_c != x0), or w14 on non-seeding writes
            // (where emit_write_page_resolve clobbers x0). Note track_emitted_word already cleared w14
            // if writeback computed the new rn into w14 above.
            let will_seed = seed_wcache.is_some()
                && self.in_cond_depth == 0
                && self.plan.wcache_fp_reg.is_some();
            let wtlb_slot = if self.in_cond_depth == 0 && !writeback && !will_seed {
                self.wtlb_insns.get(&pc).copied()
            } else {
                None
            };
            if let Some(slot) = wtlb_slot {
                let need_addr_move = matches!(addr_w, 0 | 1 | 2 | 9 | 10 | 11 | 12)
                    || (addr_w == 14 && (rd >= 15 || self.plan.reg_map[rd as usize].is_none()));
                let eff_addr_w = if need_addr_move {
                    self.hot().mov_w(13, addr_w);
                    13
                } else {
                    addr_w
                };
                let src_w = self.reg_or_load_store_src(14, rd, pc, false, false, true);
                self.emit_wtlb_write(if byte_xfer { 1 } else { 4 }, pc, eff_addr_w, src_w, slot);
            } else {
                let src_w = self.reg_or_load_store_src(
                    2,
                    rd,
                    pc,
                    addr_w != 14 && will_seed,
                    false,
                    addr_w != 14,
                );
                self.emit_fast_write(if byte_xfer { 1 } else { 4 }, pc, addr_w, src_w, None, seed_wcache);
            }
            if let Some((prn, pimm, padd)) = deferred_postinc {
                self.invalidate_rcache_reg(prn);
                if pimm != 0 {
                    let h = self.plan.reg_map[prn as usize].unwrap() as u32;
                    if padd {
                        self.hot().add_w_imm(h, h, pimm);
                    } else {
                        self.hot().sub_w_imm(h, h, pimm);
                    }
                }
                if let Some(wc) = postinc_wcache_shift {
                    self.wcache = Some(wc);
                    self.wcache_gen_stamped = self.in_cond_depth == 0;
                }
            } else if writeback {
                let post_wc_stamped = self.wcache_gen_stamped;
                self.emit_store_guest_reg(14, rn);
                if let Some(wc) = postinc_wcache_shift {
                    self.wcache = Some(wc);
                    self.wcache_gen_stamped = post_wc_stamped;
                }
            }
        }
    }

    pub fn emit_extra_memory(&mut self, raw: u32, pc: u32) {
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

        if let Some(lit_img) = self.ctx.literal_image {
            if self.ctx.cfg.fold_literals
                && load
                && rn == 15
                && immediate
                && pre_index
                && !writeback
                && rd != 15
                && (!dbl || rd < 14)
            {
                let imm = ((raw >> 4) & 0xF0) | (raw & 0xF);
                let addr = if add_offset {
                    pc.wrapping_add(8).wrapping_add(imm)
                } else {
                    pc.wrapping_add(8).wrapping_sub(imm)
                };
                let size = if dbl { 8 } else if op == 2 { 1 } else { 2 };
                if let Some(literal) = lit_img.word(addr, size) {
                    self.scratch.folded_literals.insert(addr);
                    if dbl {
                        let lo = literal as u32;
                        let hi = (literal >> 32) as u32;
                        let dst_lo = self.dst_reg(9, rd);
                        self.hot().load_u32(dst_lo, lo);
                        self.commit_dst(dst_lo, rd);
                        let dst_hi = self.dst_reg(10, rd + 1);
                        self.hot().load_u32(dst_hi, hi);
                        self.commit_dst(dst_hi, rd + 1);
                    } else {
                        let val = if op == 2 && (literal & 0x80) != 0 {
                            (literal as i8) as i32 as u32
                        } else if op == 3 && (literal & 0x8000) != 0 {
                            (literal as i16) as i32 as u32
                        } else {
                            literal as u32
                        };
                        if val == 0 && self.plan.reg_map[rd as usize].is_none() {
                            self.invalidate_rcache_reg(rd);
                            self.hot().str_w(WZR, 21, OFF_STATE_R + (rd as u32) * 4);
                        } else {
                            let dst_w = self.dst_reg(10, rd);
                            self.hot().load_u32(dst_w, val);
                            self.commit_dst(dst_w, rd);
                        }
                    }
                    return;
                }
            }
        }

        if immediate
            && pre_index
            && !writeback
            && rn != 15
            && rd != 15
            && (!dbl || (rd < 14 && (rd & 1) == 0))
            && (load || self.in_cond_depth == 0)
        {
            let imm = (((raw >> 4) & 0xF0) | (raw & 0xF)) as i32;
            let off = if add_offset { imm } else { -imm };
            let (cache_rn, cache_off) = self
                .cache_alias_base
                .get(&pc)
                .copied()
                .filter(|&(_, d)| (-4095..=4095).contains(&(off + d)))
                .map_or((rn, off), |(ar, d)| (ar, off + d));
            if load {
                if dbl {
                    if self.try_emit_cached_read(8, pc, cache_rn, cache_off, 0, None, false) {
                        self.emit_store_guest_reg_pair_x0(rd);
                        return;
                    }
                } else {
                    let size = if op == 2 { 1 } else { 2 };
                    let signed = matches!(op, 2 | 3);
                    let dst_w = self.pick_load_dst_scratch(rd);
                    if self.try_emit_cached_read(size, pc, cache_rn, cache_off, dst_w, None, signed) {
                        self.commit_dst(dst_w, rd);
                        return;
                    }
                }
            } else if dbl {
                if self.can_hit_wcache(8, cache_rn, cache_off) {
                    self.emit_load_guest_reg_pair_x2(rd, pc);
                    if self.try_emit_cached_write(8, pc, cache_rn, cache_off, 2, None) {
                        return;
                    }
                }
            } else if self.can_hit_wcache(2, cache_rn, cache_off) {
                let src_w = self.reg_or_load_store_src(
                    2,
                    rd,
                    pc,
                    true,
                    self.plan.wcache_ptr_reg.is_some(),
                    true,
                );
                if self.try_emit_cached_write(2, pc, cache_rn, cache_off, src_w, None) {
                    return;
                }
            }
        }

        // BF2b: Read-only leaf streaming post-inc load (`LDRH`/`LDRSB`/`LDRSH rd, [rn], #imm`).
        if immediate
            && !pre_index
            && writeback
            && add_offset
            && (raw & (1 << 21)) == 0
            && load
            && !dbl
            && rn != 15
            && rd != 15
            && rd != rn
            && self.in_cond_depth == 0
        {
            let imm = ((raw >> 4) & 0xF0) | (raw & 0xF);
            let (sz, signed) = match op {
                1 => (2u32, false),
                2 => (1u32, true),
                _ => (2u32, true),
            };
            if self.try_emit_stream_read(sz, signed, pc, rn, rd, imm) {
                return;
            }
        }

        // AQ2: Post-index `[rn], #±imm` and pre-index writeback `[rn, #±imm]!`
        // `LDRH/LDRSB/LDRSH/LDRD` and `STRH/STRD` rcache/wcache hit + shift.
        if immediate
            && writeback
            && (pre_index || (raw & (1 << 21)) == 0)
            && rn != 15
            && rd != 15
            && (!dbl || (rd < 14 && (rd & 1) == 0))
            && self.in_cond_depth == 0
        {
            let aliases_rn = rd == rn || (dbl && rd + 1 == rn);
            if !aliases_rn || (!pre_index && !load) {
                let imm = ((raw >> 4) & 0xF0) | (raw & 0xF);
                let signed_imm = if add_offset { imm as i32 } else { -(imm as i32) };
                let access_off = if pre_index { signed_imm } else { 0 };
                if load {
                    let saved_rc = self.rcache;
                    let saved_wc = self.wcache;
                    let saved_wc_stamped = self.wcache_gen_stamped;
                    let hit = if dbl {
                        if self.try_emit_cached_read(8, pc, rn, access_off, 0, None, false) {
                            self.emit_store_guest_reg_pair_x0(rd);
                            true
                        } else {
                            false
                        }
                    } else {
                        let size = if op == 2 { 1 } else { 2 };
                        let signed = matches!(op, 2 | 3);
                        let dst_w = self.dst_reg(0, rd);
                        if self.try_emit_cached_read(size, pc, rn, access_off, dst_w, None, signed) {
                            self.commit_dst(dst_w, rd);
                            true
                        } else {
                            false
                        }
                    };
                    if hit {
                        let (wc_after_rd, wc_stamped_after) = if let Some((w_rn, _)) = saved_wc {
                            if w_rn == rd || (dbl && w_rn == rd + 1) { (None, false) } else { (saved_wc, saved_wc_stamped) }
                        } else {
                            (None, false)
                        };
                        if imm != 0 {
                            if let Some(h) = self.plan.reg_map[rn as usize] {
                                let h = h as u32;
                                if add_offset {
                                    self.hot().add_w_imm(h, h, imm);
                                } else {
                                    self.hot().sub_w_imm(h, h, imm);
                                }
                            } else {
                                let base = self.reg_or_load(14, rn, pc);
                                if add_offset {
                                    self.hot().add_w_imm(14, base, imm);
                                } else {
                                    self.hot().sub_w_imm(14, base, imm);
                                }
                                self.emit_store_guest_reg(14, rn);
                            }
                        }
                        self.rcache = saved_rc;
                        self.wcache = wc_after_rd;
                        self.wcache_gen_stamped = wc_stamped_after;
                        self.shift_caches_on_rn_delta(rn, signed_imm);
                        return;
                    }
                } else {
                    let saved_rc = self.rcache;
                    let saved_wc = self.wcache;
                    let hit = if dbl {
                        if self.can_hit_wcache(8, rn, access_off) {
                            self.emit_load_guest_reg_pair_x2(rd, pc);
                            self.try_emit_cached_write(8, pc, rn, access_off, 2, None)
                        } else {
                            false
                        }
                    } else if self.can_hit_wcache(2, rn, access_off) {
                        let src_w = self.reg_or_load_store_src(
                            2,
                            rd,
                            pc,
                            true,
                            self.plan.wcache_ptr_reg.is_some(),
                            true,
                        );
                        self.try_emit_cached_write(2, pc, rn, access_off, src_w, None)
                    } else {
                        false
                    };
                    if hit {
                        let post_wc_stamped = self.wcache_gen_stamped;
                        if imm != 0 {
                            if let Some(h) = self.plan.reg_map[rn as usize] {
                                let h = h as u32;
                                if add_offset {
                                    self.hot().add_w_imm(h, h, imm);
                                } else {
                                    self.hot().sub_w_imm(h, h, imm);
                                }
                            } else {
                                let base = self.reg_or_load(14, rn, pc);
                                if add_offset {
                                    self.hot().add_w_imm(14, base, imm);
                                } else {
                                    self.hot().sub_w_imm(14, base, imm);
                                }
                                self.emit_store_guest_reg(14, rn);
                            }
                        }
                        self.rcache = saved_rc;
                        self.wcache = saved_wc;
                        self.wcache_gen_stamped = post_wc_stamped;
                        self.shift_caches_on_rn_delta(rn, signed_imm);
                        return;
                    }
                }
            }
        }

        let mut seed_rcache: Option<(u8, i32)> = None;
        let mut postinc_rcache_shift: Option<(u8, i32)> = None;
        let mut seed_wcache: Option<(u8, i32)> = None;
        let mut postinc_wcache_shift: Option<(u8, i32)> = None;
        let mut deferred_postinc: Option<(u8, u32, bool)> = None;
        let addr_w = if immediate {
            let imm = ((raw >> 4) & 0xF0) | (raw & 0xF);
            let signed_imm = if add_offset { imm as i32 } else { -(imm as i32) };
            let aliases_rn = rd == rn || (dbl && rd + 1 == rn);
            if pre_index && !writeback {
                if load
                    && !dbl
                    && rn != 15
                    && rd != 15
                    && !aliases_rn
                    && self.in_cond_depth == 0
                    && self.plan.wcache_fp_reg.is_some()
                    && self.wcache_seed_pcs.contains(&pc)
                {
                    seed_wcache = Some((rn, signed_imm));
                } else if load
                    && rn != 15
                    && rd != 15
                    && !aliases_rn
                    && (!dbl || (rd < 14 && (rd & 1) == 0))
                    && self.in_cond_depth == 0
                    && self.rcache_seed_pcs.contains(&pc)
                {
                    seed_rcache = Some((rn, signed_imm));
                } else if !load
                    && rn != 15
                    && rd != 15
                    && (!dbl || (rd < 14 && (rd & 1) == 0))
                    && self.in_cond_depth == 0
                    && self.plan.wcache_fp_reg.is_some()
                    && self.wcache_seed_pcs.contains(&pc)
                {
                    seed_wcache = Some((rn, signed_imm));
                }
            } else if writeback
                && (pre_index || (raw & (1 << 21)) == 0)
                && rn != 15
                && rd != 15
                && (!dbl || (rd < 14 && (rd & 1) == 0))
                && self.in_cond_depth == 0
            {
                let post_off = if pre_index { 0 } else { -signed_imm };
                if load && !aliases_rn && self.rcache_seed_pcs.contains(&pc) {
                    seed_rcache = Some((rn, 0));
                    postinc_rcache_shift = Some((rn, post_off));
                } else if !load
                    && (!pre_index || !aliases_rn)
                    && self.plan.wcache_fp_reg.is_some()
                    && self.wcache_seed_pcs.contains(&pc)
                {
                    seed_wcache = Some((rn, 0));
                    postinc_wcache_shift = Some((rn, post_off));
                }
            }
            if pre_index && !writeback {
                // BD1: Compute non-writeback address into w13 (matching emit_single_memory) so w14 stays
                // free for dual-slot recent_gpr on uncached LDRH/LDRSB/LDRSH/STRH.
                if imm == 0 {
                    self.reg_or_load(13, rn, pc)
                } else {
                    let base = self.reg_or_load(9, rn, pc);
                    if add_offset {
                        self.hot().add_w_imm(13, base, imm);
                    } else {
                        self.hot().sub_w_imm(13, base, imm);
                    }
                    13
                }
            } else if !pre_index
                && writeback
                && rn != 15
                && self.plan.reg_map[rn as usize].is_some()
                && (!load || (rd != 15 && !aliases_rn))
            {
                // BF2a: Direct post-inc increment of promoted `rn` after `done_lbl`.
                deferred_postinc = Some((rn, imm, add_offset));
                self.plan.reg_map[rn as usize].unwrap() as u32
            } else {
                let base = self.reg_or_load(9, rn, pc);
                if imm == 0 {
                    self.hot().mov_w(14, base);
                } else if add_offset {
                    self.hot().add_w_imm(14, base, imm);
                } else {
                    self.hot().sub_w_imm(14, base, imm);
                }
                if pre_index {
                    14
                } else if base == 9 {
                    self.hot().mov_w(13, 9);
                    13
                } else {
                    base
                }
            }
        } else {
            let off_w = self.reg_or_load(10, (raw & 0xF) as u8, pc);
            let base = self.reg_or_load(9, rn, pc);
            if pre_index && !writeback {
                if add_offset {
                    self.hot().add_w(13, base, off_w);
                } else {
                    self.hot().sub_w(13, base, off_w);
                }
                13
            } else {
                if add_offset {
                    self.hot().add_w(14, base, off_w);
                } else {
                    self.hot().sub_w(14, base, off_w);
                }
                if pre_index {
                    14
                } else if base == 9 {
                    self.hot().mov_w(13, 9);
                    13
                } else {
                    base
                }
            }
        };

        if dbl && load {
            if self.plan.reg_map[rd as usize].is_some()
                || self.plan.reg_map[(rd + 1) as usize].is_some()
            {
                let d0 = self.dst_reg(0, rd);
                let d1 = self.dst_reg(if addr_w == 14 || writeback { 9 } else { 14 }, rd + 1);
                self.emit_fast_read64_pair(pc, addr_w, d0, d1, seed_rcache);
                self.commit_dst(d0, rd);
                self.commit_dst(d1, rd + 1);
            } else {
                self.emit_fast_read64(pc, addr_w, seed_rcache);
                self.emit_store_guest_reg_pair_x0(rd);
            }
        } else if dbl {
            self.emit_load_guest_reg_pair_x2(rd, pc);
            self.emit_fast_write64(pc, addr_w, seed_wcache);
        } else if load {
            let dst_w = if (!writeback || deferred_postinc.is_some()) && addr_w != 14 {
                self.pick_load_dst_scratch(rd)
            } else {
                self.dst_reg(0, rd)
            };
            let (sz, signed) = match op {
                1 => (2u32, false),
                2 => (1u32, true),
                _ => (2u32, true),
            };
            if let Some(wc_seed) = seed_wcache {
                self.emit_fast_read_seed_wcache(sz, pc, addr_w, dst_w, None, wc_seed, signed);
            } else {
                self.emit_fast_read(sz, pc, addr_w, dst_w, None, seed_rcache, signed);
            }
            self.commit_dst(dst_w, rd);
        } else {
            let will_seed = seed_wcache.is_some()
                && self.in_cond_depth == 0
                && self.plan.wcache_fp_reg.is_some();
            let wtlb_slot = if self.in_cond_depth == 0 && !writeback && !will_seed {
                self.wtlb_insns.get(&pc).copied()
            } else {
                None
            };
            if let Some(slot) = wtlb_slot {
                let need_addr_move = matches!(addr_w, 0 | 1 | 2 | 9 | 10 | 11 | 12)
                    || (addr_w == 14 && (rd >= 15 || self.plan.reg_map[rd as usize].is_none()));
                let eff_addr_w = if need_addr_move {
                    self.hot().mov_w(13, addr_w);
                    13
                } else {
                    addr_w
                };
                let src_w = self.reg_or_load_store_src(14, rd, pc, false, false, true);
                self.emit_wtlb_write(2, pc, eff_addr_w, src_w, slot);
            } else {
                let src_w = self.reg_or_load_store_src(
                    2,
                    rd,
                    pc,
                    addr_w != 14 && will_seed,
                    false,
                    addr_w != 14,
                );
                self.emit_fast_write(2, pc, addr_w, src_w, None, seed_wcache);
            }
        }

        if let Some((prn, pimm, padd)) = deferred_postinc {
            self.invalidate_rcache_reg(prn);
            if pimm != 0 {
                let h = self.plan.reg_map[prn as usize].unwrap() as u32;
                if padd {
                    self.hot().add_w_imm(h, h, pimm);
                } else {
                    self.hot().sub_w_imm(h, h, pimm);
                }
            }
            if let Some(rc) = postinc_rcache_shift {
                self.rcache = Some(rc);
            }
            if let Some(wc) = postinc_wcache_shift {
                self.wcache = Some(wc);
                self.wcache_gen_stamped = self.in_cond_depth == 0;
            }
        } else if writeback {
            let post_wc_stamped = self.wcache_gen_stamped;
            self.emit_store_guest_reg(14, rn);
            if let Some(rc) = postinc_rcache_shift {
                self.rcache = Some(rc);
            }
            if let Some(wc) = postinc_wcache_shift {
                self.wcache = Some(wc);
                self.wcache_gen_stamped = post_wc_stamped;
            }
        }
    }

    pub fn emit_block_transfer(&mut self, raw: u32, pc: u32) {
        self.emit_block_transfer_with_sp_adj(raw, pc, 0, 0);
    }

    /// AI3: Emit LDM/STM, optionally folded with a preceding `ADD sp, sp, #pre_add_sp`
    /// (for `ADD sp + POP`) or a following `SUB sp, sp, #post_sub_sp` (for `PUSH + SUB sp`),
    /// preserving exact fault-time `sp` rollback on slow paths.
    pub fn emit_block_transfer_with_sp_adj(
        &mut self,
        raw: u32,
        pc: u32,
        pre_add_sp: u32,
        post_sub_sp: u32,
    ) {
        let had_w8 = self.w8_has_fpscr_bad;
        let pre_index = (raw & (1 << 24)) != 0;
        let add_offset = (raw & (1 << 23)) != 0;
        let writeback = (raw & (1 << 21)) != 0;
        let load = (raw & (1 << 20)) != 0;
        let rn = ((raw >> 16) & 0xF) as u8;
        let reg_mask = raw & 0xFFFF;
        let mut registers = [0u8; 16];
        let mut count = 0usize;
        for r in 0..16u8 {
            if (reg_mask & (1 << r)) != 0 {
                registers[count] = r;
                count += 1;
            }
        }
        let byte_count = (count * 4) as u32;
        if count == 0 {
            self.clear_mem_caches();
        }

        let compute_addr_w = |this: &mut Self, omit_wb: bool| -> u32 {
            if pre_add_sp > 0 {
                debug_assert!(
                    load && add_offset && !pre_index && writeback && rn == 13
                        && (reg_mask & (1 << 13)) == 0
                        && pre_add_sp + byte_count <= 0xFFF
                );
                let base = this.reg_or_load(9, 13, pc);
                this.hot().add_w_imm(13, base, pre_add_sp);
                this.hot().add_w_imm(14, base, pre_add_sp + byte_count);
                13
            } else if post_sub_sp > 0 {
                debug_assert!(
                    !load && !add_offset && pre_index && writeback && rn == 13
                        && (reg_mask & (1 << 13)) == 0
                        && byte_count + post_sub_sp <= 0xFFF
                );
                let base = this.reg_or_load(9, 13, pc);
                this.hot().sub_w_imm(13, base, byte_count);
                this.hot().sub_w_imm(14, base, byte_count + post_sub_sp);
                13
            } else if add_offset && !pre_index {
                let base = this.reg_or_load(13, rn, pc);
                if writeback && !omit_wb {
                    this.hot().add_w_imm(14, base, byte_count);
                }
                // CB5a: Keep promoted base register directly as `addr_w`, skipping `mov w13, h`
                // on `LDMIA`/`STMIA` (all promoted regs are disjoint from read/write probe temps).
                if base != 13 && this.plan.reg_map[rn as usize] != Some(base as u8) {
                    this.hot().mov_w(13, base);
                    13
                } else {
                    base
                }
            } else {
                let base = this.reg_or_load(9, rn, pc);
                if add_offset {
                    this.hot().add_w_imm(13, base, 4);
                    if writeback {
                        this.hot().add_w_imm(14, base, byte_count);
                    }
                    13
                } else if pre_index && writeback {
                    this.hot().sub_w_imm(14, base, byte_count);
                    14
                } else {
                    let adj = if pre_index { byte_count } else { byte_count.saturating_sub(4) };
                    this.hot().sub_w_imm(13, base, adj);
                    if writeback {
                        this.hot().sub_w_imm(14, base, byte_count);
                    }
                    13
                }
            }
        };

        if count >= 1 {
            let slow_lbl = self.new_label();
            let done_lbl = self.new_label();
            // AW2: Check whether this block transfer uses any 8-reg (ldp_q/stp_q) or 4-reg (ldp_x/stp_x) runs
            // so direct off_bias never breaks 16-byte or 8-byte pair alignment.
            let mut has_q_run = false;
            let mut has_x_run = false;
            {
                let mut k = 0usize;
                while k < count {
                    let r0 = registers[k];
                    if k + 7 < count
                        && (k & 3) == 0
                        && (r0 & 3) == 0
                        && r0 + 7 < 15
                        && (0..8).all(|j| {
                            registers[k + j] == r0 + j as u8
                                && self.plan.reg_map[(r0 + j as u8) as usize].is_none()
                        })
                    {
                        has_q_run = true;
                        k += 8;
                    } else if k + 3 < count
                        && (k & 1) == 0
                        && (r0 & 1) == 0
                        && r0 + 3 < 15
                        && (0..4).all(|j| {
                            registers[k + j] == r0 + j as u8
                                && self.plan.reg_map[(r0 + j as u8) as usize].is_none()
                        })
                    {
                        has_x_run = true;
                        k += 4;
                    } else {
                        k += 2.min(count - k);
                    }
                }
            }
            if load {
                debug_assert!(self.plan.needs_mem_reads);
                let has_pc = (reg_mask & (1 << 15)) != 0;
                let ret_epi = if has_pc { Some(self.return_epilogue_label(0)) } else { None };
                if let Some(re) = ret_epi {
                    if self.is_nf_epilogue(re) && self.in_cond_depth == 0 {
                        self.nzcv_in_hw_only = false;
                        self.hw_nzcv_valid = false;
                        self.hw_nz_valid = false;
                    }
                }
                let start_off = if pre_add_sp > 0 {
                    pre_add_sp as i32
                } else if add_offset && !pre_index {
                    0i32
                } else if add_offset {
                    4i32
                } else if pre_index {
                    -(byte_count as i32)
                } else {
                    -(byte_count as i32) + 4
                };
                let ldm_rc_eligible = self.in_cond_depth == 0
                    && rn != 15
                    && (reg_mask & (1 << rn)) == 0;
                let mut reuse_rcache = false;
                let mut reuse_wcache = false;
                let mut cache_base_off = start_off;
                let (eff_rn, alias_off) = if !writeback && pre_add_sp == 0 {
                    self.cache_alias_base.get(&pc).copied().unwrap_or((rn, 0))
                } else {
                    (rn, 0)
                };
                if ldm_rc_eligible {
                    if let Some((rc_rn, c_off)) = self.rcache {
                        if rc_rn == eff_rn {
                            let adj_c_off = c_off - alias_off;
                            let d_min = start_off - adj_c_off;
                            let d_max = (start_off + byte_count as i32) - adj_c_off;
                            let pos_ok = d_min >= 0 && d_max <= 4096 && d_min <= 512;
                            let neg_ok = d_min < 0 && (-d_min) <= 512 && byte_count <= 4096;
                            if pos_ok || neg_ok {
                                reuse_rcache = true;
                                cache_base_off = adj_c_off;
                            }
                        }
                    }
                    if !reuse_rcache && self.plan.wcache_ptr_reg.is_some() {
                        if let Some((wc_rn, c_off)) = self.wcache {
                            if wc_rn == eff_rn {
                                let adj_c_off = c_off - alias_off;
                                let d_min = start_off - adj_c_off;
                                let d_max = (start_off + byte_count as i32) - adj_c_off;
                                let pos_ok = d_min >= 0 && d_max <= 4096 && d_min <= 512;
                                let neg_ok = d_min < 0 && (-d_min) <= 512 && byte_count <= 4096;
                                if pos_ok || neg_ok {
                                    reuse_wcache = true;
                                    cache_base_off = adj_c_off;
                                }
                            }
                        }
                    }
                }
                let cache_hit_path = reuse_rcache || reuse_wcache;
                let sink_wb_inplace = self.plan.reg_map[rn as usize].is_some()
                    && (reg_mask & (1 << rn)) == 0
                    && (cache_hit_path || (pre_add_sp == 0 && add_offset && !pre_index));
                let addr_w = if cache_hit_path {
                    if writeback && !sink_wb_inplace {
                        let rn_delta = if pre_add_sp > 0 { pre_add_sp + byte_count } else { byte_count };
                        let base = self.reg_or_load(14, rn, pc);
                        if add_offset {
                            self.hot().add_w_imm(14, base, rn_delta);
                        } else {
                            self.hot().sub_w_imm(14, base, rn_delta);
                        }
                    }
                    13
                } else {
                    compute_addr_w(self, sink_wb_inplace)
                };
                let post_rcache_off = if !writeback {
                    start_off
                } else if add_offset {
                    start_off - (byte_count as i32)
                } else {
                    start_off + (byte_count as i32)
                };
                let seed_wcache = !cache_hit_path
                    && ldm_rc_eligible
                    && !has_pc
                    && !writeback
                    && pre_add_sp == 0
                    && (-4095..=4095).contains(&start_off)
                    && self.plan.wcache_fp_reg.is_some()
                    && self.wcache_seed_pcs.contains(&pc);
                let seed_rcache = !cache_hit_path
                    && !seed_wcache
                    && ldm_rc_eligible
                    && !has_pc
                    && pre_add_sp == 0
                    && (-4095..=4095).contains(&post_rcache_off)
                    && self.rcache_seed_pcs.contains(&pc);
                let (base_ptr, off_bias): (u32, i32) = if cache_hit_path {
                    self.emit_materialize_nzcv();
                    self.hw_nzcv_valid = false;
                    self.hw_nz_valid = false;
                    let (off_reg, ptr_reg) = if reuse_rcache {
                        (16u32, 15u32)
                    } else {
                        (17u32, self.plan.wcache_ptr_reg.unwrap() as u32)
                    };
                    let d_min_i = start_off - cache_base_off;
                    if d_min_i >= 0 {
                        let d_min = d_min_i as u32;
                        let d_max = ((start_off + byte_count as i32) - cache_base_off) as u32;
                        self.hot().cmp_w_imm(off_reg, 4096 - d_max);
                        self.emit_cold_b(CC_HI, slow_lbl);
                        if d_min == 0 {
                            (ptr_reg, 0)
                        } else if (d_min & 3) == 0
                            && d_min + byte_count <= 256
                            && (!has_x_run || (d_min & 7) == 0)
                            && (!has_q_run || (d_min & 15) == 0)
                        {
                            (ptr_reg, d_min as i32)
                        } else {
                            self.hot().add_x_imm(12, ptr_reg, d_min);
                            (12u32, 0)
                        }
                    } else {
                        let lo = (-d_min_i) as u32;
                        self.hot().sub_w_imm(9, off_reg, lo);
                        self.hot().cmp_w_imm(9, 4096 - byte_count);
                        self.emit_cold_b(CC_HI, slow_lbl);
                        self.hot().sub_x_imm(12, ptr_reg, lo);
                        (12u32, 0)
                    }
                } else if seed_wcache {
                    let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
                    self.emit_write_page_resolve_into(addr_w, byte_count, slow_lbl, fp_c, 17);
                    if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                        self.hot().add_x_uxtw(ptr_c as u32, 12, 17, 0);
                        (ptr_c as u32, 0)
                    } else {
                        self.hot().add_x_uxtw(12, 12, 17, 0);
                        (12u32, 0)
                    }
                } else if seed_rcache {
                    self.emit_fast_read_check(addr_w, byte_count, slow_lbl, 16);
                    self.hot().add_x_uxtw(15, 11, addr_w, 0);
                    (15u32, 0)
                } else {
                    self.emit_fast_read_check(addr_w, byte_count, slow_lbl, 12);
                    self.hot().add_x_uxtw(12, 11, addr_w, 0);
                    (12u32, 0)
                };
                let bd3_track = !has_pc && self.in_cond_depth == 0;
                let can_ldm_w14 = bd3_track && (!writeback || sink_wb_inplace);
                let mut ldm_w14: Option<u8> = None;
                let mut ldm_w0: Option<u8> = None;
                let ldm_w14_from_wb: Option<u8> = if bd3_track
                    && writeback
                    && !sink_wb_inplace
                    && rn < 15
                    && self.plan.reg_map[rn as usize].is_none()
                {
                    Some(rn)
                } else {
                    None
                };
                let mut i = 0usize;
                while i < count {
                    let r0 = registers[i];
                    let off = off_bias + (i * 4) as i32;
                    if i + 7 < count
                        && (off & 15) == 0
                        && (r0 & 3) == 0
                        && r0 + 7 < 15
                        && (0..8).all(|k| {
                            registers[i + k] == r0 + k as u8
                                && self.plan.reg_map[(r0 + k as u8) as usize].is_none()
                        })
                    {
                        self.hot().ldp_q(0, 1, base_ptr, off);
                        self.hot().stp_q(0, 1, 21, (OFF_STATE_R + (r0 as u32) * 4) as i32);
                        i += 8;
                        continue;
                    }
                    if i + 3 < count
                        && (off & 7) == 0
                        && (r0 & 1) == 0
                        && r0 + 3 < 15
                        && registers[i + 1] == r0 + 1
                        && registers[i + 2] == r0 + 2
                        && registers[i + 3] == r0 + 3
                        && self.plan.reg_map[r0 as usize].is_none()
                        && self.plan.reg_map[(r0 + 1) as usize].is_none()
                        && self.plan.reg_map[(r0 + 2) as usize].is_none()
                        && self.plan.reg_map[(r0 + 3) as usize].is_none()
                    {
                        self.hot().ldp_x(9, 10, base_ptr, off);
                        self.hot().stp_x(9, 10, 21, (OFF_STATE_R + (r0 as u32) * 4) as i32);
                        i += 4;
                        continue;
                    }
                    if i + 1 < count {
                        let r1 = registers[i + 1];
                        let p0 = self.plan.reg_map[r0 as usize];
                        let p1 = if r1 == 15 { None } else { self.plan.reg_map[r1 as usize] };
                        let mut d0 = p0.map_or(9u32, |h| h as u32);
                        let mut d1 = if r1 == 15 {
                            0u32
                        } else {
                            p1.map_or(10u32, |h| h as u32)
                        };
                        if bd3_track && i + 2 == count {
                            // BD3: Load the final unpromoted LDM pair directly into (w14, w0) so
                            // following ALU/store instructions skip [x21, #4*r] reloads.
                            let r0_ok = p0.is_none() && (!writeback || r0 != rn);
                            let r1_ok = p1.is_none() && (!writeback || r1 != rn);
                            if r0_ok && r1_ok {
                                if can_ldm_w14 {
                                    d0 = 14;
                                    d1 = 0;
                                    ldm_w14 = Some(r0);
                                    ldm_w0 = Some(r1);
                                } else {
                                    d1 = 0;
                                    ldm_w0 = Some(r1);
                                }
                            } else if r0_ok {
                                if can_ldm_w14 {
                                    d0 = 14;
                                    ldm_w14 = Some(r0);
                                } else {
                                    d0 = 0;
                                    ldm_w0 = Some(r0);
                                }
                            } else if r1_ok {
                                if can_ldm_w14 {
                                    d1 = 14;
                                    ldm_w14 = Some(r1);
                                } else {
                                    d1 = 0;
                                    ldm_w0 = Some(r1);
                                }
                            }
                        }
                        self.hot().ldp_w(d0, d1, base_ptr, off);
                        if p0.is_none() && r1 < 15 && p1.is_none() && r1 == r0 + 1 {
                            self.hot().stp_w(d0, d1, 21, (OFF_STATE_R + (r0 as u32) * 4) as i32);
                        } else {
                            if p0.is_none() {
                                self.hot().str_w(d0, 21, OFF_STATE_R + (r0 as u32) * 4);
                            }
                            if r1 < 15 && p1.is_none() {
                                self.hot().str_w(d1, 21, OFF_STATE_R + (r1 as u32) * 4);
                            }
                        }
                        i += 2;
                    } else if r0 == 15 {
                        self.hot().ldr_w(0, base_ptr, off as u32);
                        i += 1;
                    } else if let Some(h) = self.plan.reg_map[r0 as usize] {
                        self.hot().ldr_w(h as u32, base_ptr, off as u32);
                        i += 1;
                    } else {
                        let d0 = if can_ldm_w14 && (!writeback || r0 != rn) {
                            ldm_w14 = Some(r0);
                            14u32
                        } else if bd3_track && (!writeback || r0 != rn) {
                            ldm_w0 = Some(r0);
                            0u32
                        } else {
                            9u32
                        };
                        self.hot().ldr_w(d0, base_ptr, off as u32);
                        self.hot().str_w(d0, 21, OFF_STATE_R + (r0 as u32) * 4);
                        i += 1;
                    }
                }
                for &r in &registers[..count] {
                    if r < 15 {
                        self.invalidate_rcache_reg(r);
                    }
                }
                let pre_wb_rc = self.rcache;
                let pre_wb_wc = self.wcache;
                let pre_wb_wc_stamped = self.wcache_gen_stamped;
                if writeback {
                    if sink_wb_inplace {
                        let rn_delta = if pre_add_sp > 0 { pre_add_sp + byte_count } else { byte_count };
                        let h = self.plan.reg_map[rn as usize].unwrap() as u32;
                        if add_offset {
                            self.hot().add_w_imm(h, h, rn_delta);
                        } else {
                            self.hot().sub_w_imm(h, h, rn_delta);
                        }
                    } else {
                        self.emit_store_guest_reg(14, rn);
                    }
                }
                if has_pc {
                    self.clear_mem_caches();
                } else if self.in_cond_depth == 0 {
                    self.rcache = pre_wb_rc;
                    self.wcache = pre_wb_wc;
                    self.wcache_gen_stamped = pre_wb_wc_stamped;
                    if writeback {
                        let rn_shift = if pre_add_sp > 0 {
                            (pre_add_sp + byte_count) as i32
                        } else if add_offset {
                            byte_count as i32
                        } else {
                            -(byte_count as i32)
                        };
                        self.shift_caches_on_rn_delta(rn, rn_shift);
                    }
                    if seed_wcache {
                        self.wcache = Some((rn, start_off));
                        self.wcache_gen_stamped = false;
                    }
                    if seed_rcache {
                        self.rcache = Some((rn, post_rcache_off));
                    }
                } else {
                    self.clear_mem_caches();
                }
                if let Some(re) = ret_epi {
                    self.hot().lsl_x_imm(0, 0, 32);
                    if self.force_branch_returns {
                        self.hot().orr_x_imm(0, 0, 1);
                    }
                    if !(self.fast_abi && self.omit_cpp_wrapper) {
                        self.hot().mov_x(1, XZR);
                    }
                    self.hot().b_lbl(re);
                } else {
                    self.hot().bind(done_lbl);
                    self.clear_recent();
                    if let Some(r) = ldm_w14.or(ldm_w14_from_wb) {
                        self.recent_gpr[r as usize] = 14;
                    }
                    if let Some(r) = ldm_w0 {
                        self.recent_gpr[r as usize] = 0;
                    }
                }

                let _ = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Ldm);
                let fault_epi = self.fault_epilogue_label();
                let gpr_f = self.flush_promoted_gpr_items(self.written_promoted_gprs);
                let gpr_r = self.reload_promoted_gpr_items(0x7FFF);
                self.scratch.cold.bind(slow_lbl);
                Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_f, false);
                if cache_hit_path {
                    self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                    if pre_add_sp > 0 {
                        self.scratch.cold.add_w_imm(13, 9, pre_add_sp);
                        self.scratch.cold.add_w_imm(14, 9, pre_add_sp + byte_count);
                    } else if add_offset && !pre_index {
                        self.scratch.cold.mov_w(13, 9);
                        if writeback {
                            self.scratch.cold.add_w_imm(14, 9, byte_count);
                        }
                    } else if add_offset {
                        self.scratch.cold.add_w_imm(13, 9, 4);
                        if writeback {
                            self.scratch.cold.add_w_imm(14, 9, byte_count);
                        }
                    } else {
                        let adj = if pre_index { byte_count } else { byte_count.saturating_sub(4) };
                        if adj != 0 {
                            self.scratch.cold.sub_w_imm(13, 9, adj);
                        } else {
                            self.scratch.cold.mov_w(13, 9);
                        }
                        if writeback {
                            self.scratch.cold.sub_w_imm(14, 9, byte_count);
                        }
                    }
                }
                if pre_add_sp > 0 {
                    // Commit ADD sp, sp, #pre_add_sp before LDM (updating promoted r13 too so
                    // append_shard_mem_call's csgpr flush and fault_epi see updated sp).
                    if let Some(h) = self.plan.reg_map[13] {
                        self.scratch.cold.mov_w(h as u32, 13);
                    }
                    self.scratch.cold.str_w(13, 21, OFF_STATE_R + 13 * 4);
                }
                self.scratch.cold.mov_w(1, addr_w);
                self.scratch.cold.load_u32(2, reg_mask);
                self.append_shard_mem_call(ShardHelper::Ldm, pc, true);
                Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_r, true);
                self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
                if seed_wcache {
                    self.scratch.cold.movz_w(17, 0x2000, 0);
                }
                if writeback {
                    if sink_wb_inplace && !cache_hit_path {
                        let h = self.plan.reg_map[rn as usize].unwrap() as u32;
                        self.scratch.cold.add_w_imm(h, h, byte_count);
                    } else if let Some(h) = self.plan.reg_map[rn as usize] {
                        self.scratch.cold.mov_w(h as u32, 14);
                    } else {
                        self.scratch.cold.str_w(14, 21, OFF_STATE_R + (rn as u32) * 4);
                    }
                }
                if let Some(re) = ret_epi {
                    self.scratch.cold.mov_w(9, 0);
                    self.scratch.cold.lsl_x_imm(0, 9, 32);
                    if self.force_branch_returns {
                        self.scratch.cold.orr_x_imm(0, 0, 1);
                    }
                    if !(self.fast_abi && self.omit_cpp_wrapper) {
                        self.scratch.cold.mov_x(1, XZR);
                    }
                    self.scratch.cold.b_lbl(re);
                } else {
                    if had_w8 {
                        self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
                    }
                    if let Some(r) = ldm_w14 {
                        self.scratch.cold.ldr_w(14, 21, OFF_STATE_R + (r as u32) * 4);
                    }
                    if let Some(r) = ldm_w0 {
                        self.scratch.cold.ldr_w(0, 21, OFF_STATE_R + (r as u32) * 4);
                    }
                    self.scratch.cold.b_lbl(done_lbl);
                }
            } else {
                debug_assert!(self.plan.needs_mem_writes);
                let _ = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Stm);
                let start_off = if add_offset && !pre_index {
                    0i32
                } else if add_offset {
                    4i32
                } else if pre_index {
                    -(byte_count as i32)
                } else {
                    -(byte_count as i32) + 4
                };
                let stm_wc_eligible = self.in_cond_depth == 0
                    && self.plan.wcache_fp_reg.is_some()
                    && rn != 15
                    && (reg_mask & (1 << 15)) == 0
                    && (!writeback || (reg_mask & (1 << rn)) == 0);
                let mut reuse_wcache = false;
                let mut wcache_base_off = start_off;
                let (eff_rn, alias_off) = if !writeback && post_sub_sp == 0 {
                    self.cache_alias_base.get(&pc).copied().unwrap_or((rn, 0))
                } else {
                    (rn, 0)
                };
                if stm_wc_eligible && post_sub_sp == 0 {
                    if let Some((wc_rn, c_off)) = self.wcache {
                        if wc_rn == eff_rn {
                            let adj_c_off = c_off - alias_off;
                            let d_min = start_off - adj_c_off;
                            let d_max = (start_off + byte_count as i32) - adj_c_off;
                            let pos_ok = d_min >= 0 && d_max <= 4096 && d_min <= 512;
                            let neg_ok = d_min < 0 && (-d_min) <= 512 && byte_count <= 4096;
                            if pos_ok || neg_ok {
                                reuse_wcache = true;
                                wcache_base_off = adj_c_off;
                            }
                        }
                    }
                }
                let sink_wb_inplace = self.plan.reg_map[rn as usize].is_some()
                    && (reg_mask & (1 << rn)) == 0
                    && (reuse_wcache || (post_sub_sp == 0 && add_offset && !pre_index));
                let raw_post_wcache_off = if post_sub_sp > 0 {
                    post_sub_sp as i32
                } else if !writeback {
                    start_off
                } else if add_offset {
                    start_off - (byte_count as i32)
                } else {
                    start_off + (byte_count as i32)
                };
                let seed_wcache = !reuse_wcache
                    && stm_wc_eligible
                    && post_sub_sp <= 4095
                    && (-4095..=4095).contains(&raw_post_wcache_off)
                    && self.wcache_seed_pcs.contains(&pc);
                let seed_rcache_from_stm = !reuse_wcache
                    && !seed_wcache
                    && self.in_cond_depth == 0
                    && self.plan.needs_mem_reads
                    && rn != 15
                    && (reg_mask & (1 << 15)) == 0
                    && (!writeback || (reg_mask & (1 << rn)) == 0)
                    && post_sub_sp <= 4095
                    && (-4095..=4095).contains(&raw_post_wcache_off)
                    && self.rcache_seed_pcs.contains(&pc);
                // CX-1: Anchor `wcache`/`rcache` at `sp_final` (`offset 0`) for fused `PUSH + SUB sp`
                // frames (`post_sub_sp <= 512`), eliminating negative-offset 3-insn checks and large-frame misses.
                let anchor_post_sub_sp = !reuse_wcache
                    && post_sub_sp > 0
                    && post_sub_sp <= 512
                    && (seed_wcache || seed_rcache_from_stm);
                let post_wcache_off = if anchor_post_sub_sp { 0 } else { raw_post_wcache_off };
                let addr_w = if reuse_wcache {
                    if writeback && !sink_wb_inplace {
                        let base = self.reg_or_load(14, rn, pc);
                        if add_offset {
                            self.hot().add_w_imm(14, base, byte_count);
                        } else {
                            self.hot().sub_w_imm(14, base, byte_count);
                        }
                    }
                    13
                } else if anchor_post_sub_sp {
                    let base = self.reg_or_load(9, 13, pc);
                    self.hot().sub_w_imm(14, base, byte_count + post_sub_sp);
                    14
                } else {
                    compute_addr_w(self, sink_wb_inplace)
                };
                let (fp_reg, base_ptr, off_bias): (u32, u32, i32) = if reuse_wcache {
                    self.emit_materialize_nzcv();
                    self.hw_nzcv_valid = false;
                    self.hw_nz_valid = false;
                    let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
                    let d_min_i = start_off - wcache_base_off;
                    let (bp, ob) = if d_min_i >= 0 {
                        let d_min = d_min_i as u32;
                        let d_max = ((start_off + byte_count as i32) - wcache_base_off) as u32;
                        self.hot().cmp_w_imm(17, 4096 - d_max);
                        self.emit_cold_b(CC_HI, slow_lbl);
                        if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                            if d_min == 0 {
                                (ptr_c as u32, 0)
                            } else if (d_min & 3) == 0
                                && d_min + byte_count <= 256
                                && (!has_x_run || (d_min & 7) == 0)
                                && (!has_q_run || (d_min & 15) == 0)
                            {
                                (ptr_c as u32, d_min as i32)
                            } else {
                                self.hot().add_x_imm(12, ptr_c as u32, d_min);
                                (12u32, 0)
                            }
                        } else {
                            self.hot().ldr_x(12, fp_c, 8);
                            if d_min == 0 {
                                self.hot().add_x_uxtw(12, 12, 17, 0);
                            } else {
                                self.hot().add_w_imm(9, 17, d_min);
                                self.hot().add_x_uxtw(12, 12, 9, 0);
                            }
                            (12u32, 0)
                        }
                    } else {
                        let lo = (-d_min_i) as u32;
                        self.hot().sub_w_imm(9, 17, lo);
                        self.hot().cmp_w_imm(9, 4096 - byte_count);
                        self.emit_cold_b(CC_HI, slow_lbl);
                        if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                            self.hot().sub_x_imm(12, ptr_c as u32, lo);
                            (12u32, 0)
                        } else {
                            self.hot().ldr_x(12, fp_c, 8);
                            self.hot().add_x_uxtw(12, 12, 9, 0);
                            (12u32, 0)
                        }
                    };
                    if !self.wcache_gen_stamped && !self.x3_gen_valid {
                        self.hot().ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
                        self.x3_gen_valid = true;
                    }
                    (fp_c, bp, ob)
                } else if seed_wcache {
                    let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
                    let span = if anchor_post_sub_sp { byte_count + post_sub_sp } else { byte_count };
                    let (fp_r, ptr_r) = self.emit_write_page_resolve_into(addr_w, span, slow_lbl, fp_c, 17);
                    let bp = if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                        self.hot().add_x_uxtw(ptr_c as u32, ptr_r, 17, 0);
                        ptr_c as u32
                    } else {
                        self.hot().add_x_uxtw(12, ptr_r, 17, 0);
                        12u32
                    };
                    if anchor_post_sub_sp {
                        if (post_sub_sp & 3) == 0
                            && post_sub_sp + byte_count <= 256
                            && (!has_x_run || (post_sub_sp & 7) == 0)
                            && (!has_q_run || (post_sub_sp & 15) == 0)
                        {
                            (fp_r, bp, post_sub_sp as i32)
                        } else {
                            self.hot().add_x_imm(12, bp, post_sub_sp);
                            (fp_r, 12u32, 0)
                        }
                    } else {
                        (fp_r, bp, 0)
                    }
                } else if seed_rcache_from_stm {
                    let span = if anchor_post_sub_sp { byte_count + post_sub_sp } else { byte_count };
                    let (fp_r, ptr_r) = self.emit_write_page_resolve_into(addr_w, span, slow_lbl, 0, 16);
                    self.hot().add_x_uxtw(15, ptr_r, 16, 0);
                    if anchor_post_sub_sp {
                        if (post_sub_sp & 3) == 0
                            && post_sub_sp + byte_count <= 256
                            && (!has_x_run || (post_sub_sp & 7) == 0)
                            && (!has_q_run || (post_sub_sp & 15) == 0)
                        {
                            (fp_r, 15u32, post_sub_sp as i32)
                        } else {
                            self.hot().add_x_imm(12, 15, post_sub_sp);
                            (fp_r, 12u32, 0)
                        }
                    } else {
                        (fp_r, 15u32, 0)
                    }
                } else {
                    let (fp_r, ptr_r) = self.emit_write_page_resolve(addr_w, byte_count, slow_lbl, 0);
                    self.hot().add_x_uxtw(12, ptr_r, 10, 0);
                    (fp_r, 12u32, 0)
                };
                let mut i = 0usize;
                while i < count {
                    let r0 = registers[i];
                    let off = off_bias + (i * 4) as i32;
                    if i + 7 < count
                        && (off & 15) == 0
                        && (r0 & 3) == 0
                        && r0 + 7 < 15
                        && (0..8).all(|k| {
                            registers[i + k] == r0 + k as u8
                                && self.plan.reg_map[(r0 + k as u8) as usize].is_none()
                        })
                    {
                        self.hot().ldp_q(0, 1, 21, (OFF_STATE_R + (r0 as u32) * 4) as i32);
                        self.hot().stp_q(0, 1, base_ptr, off);
                        i += 8;
                        continue;
                    }
                    if i + 3 < count
                        && (off & 7) == 0
                        && (r0 & 1) == 0
                        && r0 + 3 < 15
                        && registers[i + 1] == r0 + 1
                        && registers[i + 2] == r0 + 2
                        && registers[i + 3] == r0 + 3
                        && self.plan.reg_map[r0 as usize].is_none()
                        && self.plan.reg_map[(r0 + 1) as usize].is_none()
                        && self.plan.reg_map[(r0 + 2) as usize].is_none()
                        && self.plan.reg_map[(r0 + 3) as usize].is_none()
                    {
                        self.hot().ldp_x(9, 10, 21, (OFF_STATE_R + (r0 as u32) * 4) as i32);
                        self.hot().stp_x(9, 10, base_ptr, off);
                        i += 4;
                        continue;
                    }
                    if i + 1 < count {
                        let r1 = registers[i + 1];
                        if self.plan.reg_map[r0 as usize].is_none()
                            && r1 != 15
                            && self.plan.reg_map[r1 as usize].is_none()
                            && r1 == r0 + 1
                        {
                            self.hot().ldp_w(9, 10, 21, (OFF_STATE_R + (r0 as u32) * 4) as i32);
                            self.hot().stp_w(9, 10, base_ptr, off);
                        } else {
                            let s0 = if let Some(h) = self.plan.reg_map[r0 as usize] {
                                h as u32
                            } else {
                                self.hot().ldr_w(9, 21, OFF_STATE_R + (r0 as u32) * 4);
                                9
                            };
                            let s1 = if r1 == 15 {
                                self.hot().load_u32(10, pc.wrapping_add(8));
                                10
                            } else if let Some(h) = self.plan.reg_map[r1 as usize] {
                                h as u32
                            } else {
                                self.hot().ldr_w(10, 21, OFF_STATE_R + (r1 as u32) * 4);
                                10
                            };
                            self.hot().stp_w(s0, s1, base_ptr, off);
                        }
                        i += 2;
                    } else if r0 == 15 {
                        self.hot().load_u32(9, pc.wrapping_add(8));
                        self.hot().str_w(9, base_ptr, off as u32);
                        i += 1;
                    } else if let Some(h) = self.plan.reg_map[r0 as usize] {
                        self.hot().str_w(h as u32, base_ptr, off as u32);
                        i += 1;
                    } else {
                        self.hot().ldr_w(9, 21, OFF_STATE_R + (r0 as u32) * 4);
                        self.hot().str_w(9, base_ptr, off as u32);
                        i += 1;
                    }
                }
                if reuse_wcache {
                    self.emit_wcache_hit_write_gen_update(fp_reg, count as u32, done_lbl, true);
                } else {
                    self.emit_write_gen_update(fp_reg, count as u32, done_lbl, true);
                }
                self.clear_recent();
                let pre_wb_rc = self.rcache;
                let pre_wb_wc = self.wcache;
                let pre_wb_wc_stamped = self.wcache_gen_stamped;
                if writeback {
                    if sink_wb_inplace {
                        let h = self.plan.reg_map[rn as usize].unwrap() as u32;
                        if add_offset {
                            self.hot().add_w_imm(h, h, byte_count);
                        } else {
                            self.hot().sub_w_imm(h, h, byte_count);
                        }
                    } else {
                        self.emit_store_guest_reg(14, rn);
                    }
                }
                if self.in_cond_depth == 0 {
                    self.rcache = pre_wb_rc;
                    self.wcache = pre_wb_wc;
                    self.wcache_gen_stamped = pre_wb_wc_stamped;
                    if writeback {
                        let rn_shift = if post_sub_sp > 0 {
                            -((byte_count + post_sub_sp) as i32)
                        } else if add_offset {
                            byte_count as i32
                        } else {
                            -(byte_count as i32)
                        };
                        self.shift_caches_on_rn_delta(rn, rn_shift);
                    }
                    if seed_wcache {
                        self.wcache = Some((rn, post_wcache_off));
                        self.wcache_gen_stamped = true;
                    } else if seed_rcache_from_stm {
                        self.rcache = Some((rn, post_wcache_off));
                    }
                } else {
                    self.clear_mem_caches();
                }

                let fault_epi = self.fault_epilogue_label();
                let gpr_f = self.flush_promoted_gpr_items(self.written_promoted_gprs);
                self.scratch.cold.bind(slow_lbl);
                Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_f, false);
                if reuse_wcache {
                    self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rn as u32) * 4);
                    if add_offset && pre_index {
                        self.scratch.cold.add_w_imm(1, 1, 4);
                    } else if !add_offset {
                        let adj = if pre_index { byte_count } else { byte_count.saturating_sub(4) };
                        if adj != 0 {
                            self.scratch.cold.sub_w_imm(1, 1, adj);
                        }
                    }
                } else if anchor_post_sub_sp {
                    self.scratch.cold.add_w_imm(1, 14, post_sub_sp);
                } else {
                    self.scratch.cold.mov_w(1, addr_w);
                }
                self.scratch.cold.load_u32(2, reg_mask);
                self.append_shard_mem_call(ShardHelper::Stm, pc, true);
                self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
                if seed_wcache || reuse_wcache {
                    self.scratch.cold.movz_w(17, 0x2000, 0);
                }
                if had_w8 {
                    self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
                }
                self.scratch.cold.b_lbl(done_lbl);
            }
            return;
        }
        let addr_w = compute_addr_w(self, false);

        // Empty reg_mask fallback (count == 0)
        self.w8_has_fpscr_bad = false;
        let restore_x3 = self.hoist_x3_gen && self.x3_gen_valid;
        if !restore_x3 {
            self.x3_gen_valid = false;
        }
        let spill0_off = self.spill0_off;
        if writeback {
            self.hot().str_w(14, SP, spill0_off);
        }
        if self.is_abi_v4() {
            // Use x0 to load Context* so addr_w (possibly w9) is preserved untouched.
            self.hot().ldr_x(0, 21, OFF_V4_RUNSTATE_CTX);
            self.hot().str_w(4, 0, OFF_CTX_BLOCKS_REM);
            self.hot().ldr_x(0, 0, OFF_CTX_MEMORY);
        } else {
            self.hot().str_w(4, 20, OFF_CTX_BLOCKS_REM);
            self.hot().ldr_x(0, 20, OFF_CTX_MEMORY);
        }
        self.hot().mov_w(1, addr_w);
        self.hot().load_u32(2, reg_mask);
        let gpr_f = self.flush_promoted_gpr_items(self.written_promoted_gprs);
        Self::emit_paired_gpr_ops(&mut self.scratch.body, &gpr_f, false);
        self.clear_recent();
        if load {
            self.hot().mov_x(3, 21);
            self.emit_sample_helper_enter(5);
            self.emit_csvfp_flush_call_to(false);
            let sym = self.intern_sym("sm3dl_asm_ldm");
            self.hot().bl_sym(sym);
            self.emit_csvfp_reload_call_to(false);
            self.emit_sample_helper_leave();
            if self.is_abi_v4() {
                self.hot().ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                self.hot().ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
            } else {
                self.hot().ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
            }
            let gpr_r = self.reload_promoted_gpr_items(0x7FFF);
            Self::emit_paired_gpr_ops(&mut self.scratch.body, &gpr_r, true);
            self.clear_recent();
            let ok_lbl = self.new_label();
            self.hot().tbnz_lbl(0, 32, ok_lbl);
            self.emit_memory_fault(pc, 0);
            self.hot().bind(ok_lbl);
            if restore_x3 {
                self.hot().ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
            }
            if writeback {
                self.hot().ldr_w(14, SP, spill0_off);
                self.emit_store_guest_reg(14, rn);
            }
            if (reg_mask & (1 << 15)) != 0 {
                self.hot().mov_w(9, 0);
                self.emit_return_flow_reg(0, 9);
            }
        } else {
            self.hot().load_u32(3, pc.wrapping_add(8));
            self.hot().mov_x(4, 21);
            self.emit_sample_helper_enter(6);
            self.emit_csvfp_flush_call_to(false);
            let sym = self.intern_sym("sm3dl_asm_stm");
            self.hot().bl_sym(sym);
            self.emit_cs_reload_call_to(false);
            self.emit_sample_helper_leave();
            if self.is_abi_v4() {
                self.hot().ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                self.hot().ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
            } else {
                self.hot().ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
            }
            let ok_lbl = self.new_label();
            self.hot().tbnz_lbl(0, 32, ok_lbl);
            self.emit_memory_fault(pc, 0);
            self.hot().bind(ok_lbl);
            if restore_x3 {
                self.hot().ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
            }
            if writeback {
                self.hot().ldr_w(14, SP, spill0_off);
                self.emit_store_guest_reg(14, rn);
            }
        }
    }
}
