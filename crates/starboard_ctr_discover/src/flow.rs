//! Address-aware ARM32 CFG flow fixed-point, literal-pool & switch-table recovery,
//! embedded ASCII/UTF-16/relative-pointer-table classification, and pointer root scanning.
//!
//! Uses dense `Vec<bool>` bit-tables indexed by `(pc - base) >> 2` instead of boxed
//! hash sets, achieving ~50-100x speedup over Python while matching `a32_cpp_aot.py`
//! 100% identically.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use starboard_arm32::{decode_arm_word, DecodedArm, DpSimpleOp, InsnKind};

pub struct CodeImage<'a> {
    pub bytes: &'a [u8],
    pub base: u32,
    pub exec_size: u32,
    pub words: Vec<u32>,
    pub decoded: Vec<DecodedArm>,
    pub num_slots: usize,
    /// Optional non-executable `.rodata`/`.data` slot range `[lo..hi)` between
    /// `.text` and an extended patch code range. `pc_to_slot` returns `None` inside
    /// this gap while `word_at_pc` continues to read its data words.
    pub data_gap: Option<(usize, usize)>,
}

impl<'a> CodeImage<'a> {
    pub fn new(bytes: &'a [u8], base: u32, exec_size: u32) -> Self {
        Self::new_with_gap(bytes, base, exec_size, None)
    }

    pub fn new_with_gap(
        bytes: &'a [u8],
        base: u32,
        exec_size: u32,
        gap_va: Option<(u32, u32)>,
    ) -> Self {
        let aligned_bytes = bytes.len() & !3;
        let word_count = aligned_bytes >> 2;
        let mut words = Vec::with_capacity(word_count);
        for chunk in bytes[..aligned_bytes].chunks_exact(4) {
            words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let num_slots = ((exec_size as usize) + 3) >> 2;
        let dec_count = num_slots.min(word_count);
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8);
        let decoded = if workers <= 1 || dec_count < 16_384 {
            let mut decoded = Vec::with_capacity(dec_count);
            for &w in &words[..dec_count] {
                decoded.push(decode_arm_word(w));
            }
            decoded
        } else {
            let chunk_len = (dec_count + workers - 1) / workers;
            let parts: Vec<Vec<DecodedArm>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for slice in words[..dec_count].chunks(chunk_len) {
                    handles.push(scope.spawn(move || {
                        let mut out = Vec::with_capacity(slice.len());
                        for &w in slice {
                            out.push(decode_arm_word(w));
                        }
                        out
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut decoded = Vec::with_capacity(dec_count);
            for part in parts {
                decoded.extend(part);
            }
            decoded
        };
        let data_gap = gap_va.and_then(|(lo_va, hi_va)| {
            if hi_va <= lo_va || lo_va < base {
                return None;
            }
            let lo = ((lo_va.wrapping_sub(base)) >> 2) as usize;
            let hi = (((hi_va.wrapping_sub(base)) >> 2) as usize).min(dec_count);
            (lo < hi).then_some((lo, hi))
        });
        Self {
            bytes,
            base,
            exec_size,
            words,
            decoded,
            num_slots: dec_count,
            data_gap,
        }
    }

    #[inline]
    pub fn pc_to_slot(&self, pc: u32) -> Option<usize> {
        if pc < self.base || (pc & 3) != 0 {
            return None;
        }
        let idx = ((pc - self.base) >> 2) as usize;
        if idx < self.num_slots {
            if let Some((lo, hi)) = self.data_gap {
                if idx >= lo && idx < hi {
                    return None;
                }
            }
            Some(idx)
        } else {
            None
        }
    }

    #[inline]
    pub fn slot_to_pc(&self, slot: usize) -> u32 {
        self.base + ((slot as u32) << 2)
    }

    #[inline]
    pub fn word_at_pc(&self, pc: u32) -> Option<u32> {
        if pc < self.base || (pc & 3) != 0 {
            return None;
        }
        let idx = ((pc - self.base) >> 2) as usize;
        self.words.get(idx).copied()
    }

    #[inline]
    pub fn get(&self, pc: u32) -> Option<DecodedArm> {
        let slot = self.pc_to_slot(pc)?;
        Some(self.decoded[slot])
    }
}

pub struct FlowOutput {
    pub reachable: Vec<bool>,
    pub unknown_stops: Vec<bool>,
    pub control_targets: Vec<bool>,
    pub block_starts: Vec<bool>,
    pub explicit_lr_returns: HashMap<u32, u32>,
    pub literal_data: Vec<bool>,
    pub literal_sources: BTreeMap<u32, Vec<u32>>,
    pub pointer_roots: BTreeSet<u32>,
    pub fixed_point_iterations: usize,
}

fn static_register_before(
    img: &CodeImage,
    domain: Option<&[bool]>,
    literal_data: Option<&[bool]>,
    pc: u32,
    mut reg: u8,
    allow_pc_ldr: bool,
) -> Option<u32> {
    let mut adjustment: i64 = 0;
    let mut reg_bit: u16 = 1u16 << reg;
    for step in 1..=16u32 {
        let cand_pc = pc.wrapping_sub(step * 4);
        let Some(slot) = img.pc_to_slot(cand_pc) else {
            break;
        };
        if let Some(dom) = domain {
            if !dom[slot] {
                break;
            }
        }
        if let Some(lits) = literal_data {
            if lits[slot] {
                break;
            }
        }
        let item = img.decoded[slot];
        let Some(wmask) = item
            .linear_register_writes_mask()
            .or_else(|| multiply_writes_mask(item.raw))
        else {
            break;
        };
        if (wmask & 0x8000) != 0 {
            break;
        }
        if (wmask & reg_bit) == 0 {
            continue;
        }
        if allow_pc_ldr
            && item.is_always()
            && matches!(item.kind, InsnKind::Memory)
            && (item.raw & 0x0F7F_0000) == 0x051F_0000
            && item.rd == reg
        {
            let lit_pc = ((cand_pc.wrapping_add(8)) & !3).wrapping_add(item.imm as u32);
            if let Some(val) = img.word_at_pc(lit_pc) {
                return Some(((val as i64).wrapping_add(adjustment)) as u32);
            }
            break;
        }
        if !item.is_always() || !matches!(item.kind, InsnKind::DataProcessing) {
            break;
        }
        match item.dp_op {
            DpSimpleOp::Mov => {
                if item.has_imm {
                    return Some(((item.imm as u32 as i64).wrapping_add(adjustment)) as u32);
                }
                if (item.raw & 0xFF0) != 0 {
                    break;
                }
                if item.rm == 15 {
                    return Some(((cand_pc as i64 + 8).wrapping_add(adjustment)) as u32);
                }
                reg = item.rm;
                reg_bit = 1u16 << reg;
            }
            DpSimpleOp::Add | DpSimpleOp::Sub if item.has_imm => {
                let imm = item.imm as u32 as i64;
                if matches!(item.dp_op, DpSimpleOp::Add) {
                    adjustment = adjustment.wrapping_add(imm);
                } else {
                    adjustment = adjustment.wrapping_sub(imm);
                }
                if item.rn == 15 {
                    return Some(((cand_pc as i64 + 8).wrapping_add(adjustment)) as u32);
                }
                reg = item.rn;
                reg_bit = 1u16 << reg;
            }
            _ => break,
        }
    }
    None
}

/// The return address a call at `pc` set up in `lr`. There is none when an instruction
/// uses `lr` as an operand or an address between its last write and `pc`: then `lr` holds
/// data (e.g. keeping a string pointer in `lr` via `add lr, pc, #468; mov r0, lr` and
/// looping back with `bne`; taken as a call, the string became a block and its function
/// was left out). A store of `lr` does not count (e.g. pushing the return address it set:
/// `add lr, pc, #12; push {r4, r5, r6, r11, r12, lr}; b ...`).
fn static_return_address_before(
    img: &CodeImage,
    domain: Option<&[bool]>,
    literal_data: &[bool],
    pc: u32,
) -> Option<u32> {
    for step in 1..=16u32 {
        let cand_pc = pc.wrapping_sub(step * 4);
        let Some(slot) = img.pc_to_slot(cand_pc) else {
            break;
        };
        if domain.map_or(false, |d| !d[slot]) || literal_data[slot] {
            break;
        }
        let item = img.decoded[slot];
        let Some(wmask) = item
            .linear_register_writes_mask()
            .or_else(|| multiply_writes_mask(item.raw))
        else {
            break;
        };
        if (wmask & (1 << 14)) != 0 {
            break;
        }
        if uses_register_as_operand(item.raw, 14) {
            return None;
        }
    }
    static_register_before(img, domain, Some(literal_data), pc, 14, true)
}

/// Whether an ARM instruction uses core register `r` as an operand or as an address (true
/// for encodings not decoded here). The value of a store is not counted, nor fields that
/// hold immediates or registers that are only written.
fn uses_register_as_operand(raw: u32, r: u32) -> bool {
    let field = |shift: u32| (raw >> shift) & 15 == r;
    if raw >= 0xF000_0000 {
        return true;
    }
    match (raw >> 25) & 7 {
        0b000 if raw & 0x90 == 0x90 => {
            if raw & 0x60 == 0 {
                // Multiplies and SWP: Rm, Rs, the accumulator or RdLo, and RdHi or Rn.
                field(0) || field(8) || field(12) || field(16)
            } else {
                // Halfword, signed and doubleword transfers: the base and a register offset.
                field(16) || (raw & (1 << 22) == 0 && field(0))
            }
        }
        // Data processing and miscellaneous with register operands: Rn, Rm and a shift register.
        0b000 => field(16) || field(0) || (raw & 0x10 != 0 && field(8)),
        // MOVW and MOVT hold an immediate where Rn would be.
        0b001 => (raw & 0x0FB0_0000) != 0x0300_0000 && field(16),
        0b010 => field(16),
        0b011 if raw & 0x10 != 0 => field(0) || field(8) || field(12) || field(16),
        0b011 => field(16) || field(0),
        // LDM/STM, LDC/STC and VLDR/VSTR/VLDM/VSTM: the base.
        0b100 | 0b110 => field(16),
        // B/BL, SVC, coprocessor data processing and register transfers.
        _ => false,
    }
}

/// The registers an ARM multiply writes: `MUL`/`MLA`/`MLS` write Rd, the long multiplies
/// and `UMAAL` write RdHi and RdLo (some sort routines set the return address with
/// `add lr, pc, #32` and run a `mul` before a `mov pc, r10` call).
fn multiply_writes_mask(raw: u32) -> Option<u16> {
    if raw >= 0xF000_0000 || (raw & 0x0E00_00F0) != 0x0000_0090 {
        return None;
    }
    let hi = 1u16 << ((raw >> 16) & 15);
    let lo = 1u16 << ((raw >> 12) & 15);
    match (raw >> 21) & 0xF {
        0b0000 | 0b0001 | 0b0011 => Some(hi),
        0b0010 | 0b0100..=0b0111 => Some(hi | lo),
        _ => None,
    }
}

/// A function that starts with `LDR Rt, [LR], #4` reads the word after its call site
/// and returns past it (the RVCT floating-point compare helpers that SM3DL and other
/// RVCT-compiled 3DS titles call with a condition mask after the `BL`).
pub(crate) fn inline_argument_callee(img: &CodeImage, target: u32) -> bool {
    img.pc_to_slot(target).map_or(false, |s| {
        let raw = img.words[s];
        let rt = (raw >> 12) & 15;
        (raw & 0xFFFF_0FFF) == 0xE49E_0004 && rt != 14 && rt != 15
    })
}

struct WalkResult {
    reachable: Vec<bool>,
    unknown_stops: Vec<bool>,
    control_targets: Vec<bool>,
    block_starts: Vec<bool>,
    explicit_lr_returns: HashMap<u32, u32>,
}

struct WalkScratch {
    reachable: Vec<bool>,
    unknown_stops: Vec<bool>,
    control_targets: Vec<bool>,
    block_starts: Vec<bool>,
    queued: Vec<bool>,
    stack: Vec<usize>,
    lr_check_slots: Vec<usize>,
    explicit_lr_returns: HashMap<u32, u32>,
}

impl WalkScratch {
    fn new(n: usize) -> Self {
        Self {
            reachable: vec![false; n],
            unknown_stops: vec![false; n],
            control_targets: vec![false; n],
            block_starts: vec![false; n],
            queued: vec![false; n],
            stack: Vec::with_capacity(4096),
            lr_check_slots: Vec::with_capacity(256),
            explicit_lr_returns: HashMap::new(),
        }
    }

    fn reset(&mut self) {
        self.reachable.fill(false);
        self.unknown_stops.fill(false);
        self.control_targets.fill(false);
        self.block_starts.fill(false);
        self.queued.fill(false);
        self.stack.clear();
        self.lr_check_slots.clear();
        self.explicit_lr_returns.clear();
    }

    fn into_result(self) -> WalkResult {
        WalkResult {
            reachable: self.reachable,
            unknown_stops: self.unknown_stops,
            control_targets: self.control_targets,
            block_starts: self.block_starts,
            explicit_lr_returns: self.explicit_lr_returns,
        }
    }
}

const WALK_LINEAR: u8 = 0;
const WALK_UNKNOWN: u8 = 1;
const WALK_BRANCH_UNCOND: u8 = 2;
const WALK_BRANCH_COND: u8 = 3;
const WALK_CALL: u8 = 4;
const WALK_SLOW: u8 = 5;

fn walk_cfg_into(
    img: &CodeImage,
    emb: &EmbeddedPrecomp,
    stable_entries: &[u32],
    dyn_entries: &[u32],
    literal_data: &[bool],
    ws: &mut WalkScratch,
    reset_first: bool,
) -> bool {
    let n = img.num_slots;
    if reset_first {
        ws.reset();
    }
    let mut grew_reach = false;
    let reachable = &mut ws.reachable;
    let unknown_stops = &mut ws.unknown_stops;
    let control_targets = &mut ws.control_targets;
    let block_starts = &mut ws.block_starts;
    let queued = &mut ws.queued;
    let stack = &mut ws.stack;
    let lr_check_slots = &mut ws.lr_check_slots;
    let explicit_lr_returns = &mut ws.explicit_lr_returns;
    let walk_op = &emb.walk_op;
    let has_lr_prev16 = &emb.has_lr_write_prev16;
    let words = &img.words;

    for &e in stable_entries.iter().chain(dyn_entries.iter()) {
        if let Some(s) = img.pc_to_slot(e) {
            if !control_targets[s] {
                control_targets[s] = true;
                block_starts[s] = true;
                if !queued[s] && !reachable[s] && !unknown_stops[s] {
                    queued[s] = true;
                    stack.push(s);
                }
            }
        }
    }

    #[inline(always)]
    fn try_enqueue_slot(
        ts: usize,
        mark_ctrl: bool,
        literal_data: &[bool],
        reachable: &[bool],
        control_targets: &mut [bool],
        block_starts: &mut [bool],
        queued: &mut [bool],
        stack: &mut Vec<usize>,
    ) {
        if mark_ctrl {
            control_targets[ts] = true;
        }
        if !literal_data[ts] {
            block_starts[ts] = true;
            if !queued[ts] && !reachable[ts] {
                queued[ts] = true;
                stack.push(ts);
            }
        }
    }

    let try_enqueue_pc = |target: u32,
                          mark_ctrl: bool,
                          img: &CodeImage,
                          literal_data: &[bool],
                          reachable: &[bool],
                          control_targets: &mut [bool],
                          block_starts: &mut [bool],
                          queued: &mut [bool],
                          stack: &mut Vec<usize>| {
        if let Some(ts) = img.pc_to_slot(target) {
            try_enqueue_slot(
                ts,
                mark_ctrl,
                literal_data,
                reachable,
                control_targets,
                block_starts,
                queued,
                stack,
            );
        }
    };

    while let Some(mut slot) = stack.pop() {
        while slot < n {
            if reachable[slot] || literal_data[slot] {
                break;
            }
            let op = walk_op[slot];
            if op == WALK_LINEAR {
                reachable[slot] = true;
                grew_reach = true;
                slot += 1;
                continue;
            }
            if op == WALK_UNKNOWN {
                unknown_stops[slot] = true;
                break;
            }
            reachable[slot] = true;
            grew_reach = true;
            if op == WALK_BRANCH_UNCOND || op == WALK_BRANCH_COND {
                let raw = words[slot];
                let imm24 = (raw & 0x00FF_FFFF) as i32;
                let sext = (imm24 << 8) >> 8;
                let target_slot = (slot as isize).wrapping_add(2).wrapping_add(sext as isize);
                if target_slot >= 0 && (target_slot as usize) < n {
                    try_enqueue_slot(
                        target_slot as usize,
                        true,
                        literal_data,
                        reachable,
                        control_targets,
                        block_starts,
                        queued,
                        stack,
                    );
                }
                if op == WALK_BRANCH_COND {
                    let next = slot + 1;
                    if next < n && !literal_data[next] {
                        block_starts[next] = true;
                        slot = next;
                        continue;
                    }
                }
                break;
            }
            if op == WALK_CALL {
                let raw = words[slot];
                let imm24 = (raw & 0x00FF_FFFF) as i32;
                let sext = (imm24 << 8) >> 8;
                let target_slot = (slot as isize).wrapping_add(2).wrapping_add(sext as isize);
                if target_slot >= 0 && (target_slot as usize) < n {
                    try_enqueue_slot(
                        target_slot as usize,
                        true,
                        literal_data,
                        reachable,
                        control_targets,
                        block_starts,
                        queued,
                        stack,
                    );
                }
                let next = slot + 1;
                if next < n && !literal_data[next] {
                    block_starts[next] = true;
                    slot = next;
                    continue;
                }
                break;
            }

            // WALK_SLOW: rare instructions (rd == 15, IndirectBranch, Svc, stops_linear,
            // Branch with nearby lr write, or Call to inline_argument_callee / BLX <imm>).
            let pc = img.slot_to_pc(slot);
            let item = img.decoded[slot];
            let fallthrough = pc.wrapping_add(4);
            let next_slot = slot + 1;

            match item.kind {
                InsnKind::DataProcessing => {
                    if item.rd == 15 || (item.raw >= 0xF000_0000 && item.stops_linear) {
                        if has_lr_prev16[slot] {
                            lr_check_slots.push(slot);
                            if let Some(ret) =
                                static_return_address_before(img, None, literal_data, pc)
                            {
                                if let Some(rs) = img.pc_to_slot(ret) {
                                    if !literal_data[rs] {
                                        explicit_lr_returns.insert(pc, ret);
                                        try_enqueue_slot(
                                            rs,
                                            false,
                                            literal_data,
                                            reachable,
                                            control_targets,
                                            block_starts,
                                            queued,
                                            stack,
                                        );
                                    }
                                }
                            }
                        }
                        if !item.is_always() && next_slot < n && !literal_data[next_slot] {
                            block_starts[next_slot] = true;
                            slot = next_slot;
                            continue;
                        }
                        break;
                    }
                    slot = next_slot;
                }
                InsnKind::Memory => {
                    if (item.load && item.rd == 15)
                        || (item.raw >= 0xF000_0000 && item.stops_linear)
                    {
                        if has_lr_prev16[slot] {
                            lr_check_slots.push(slot);
                            if let Some(ret) =
                                static_return_address_before(img, None, literal_data, pc)
                            {
                                if let Some(rs) = img.pc_to_slot(ret) {
                                    if !literal_data[rs] {
                                        explicit_lr_returns.insert(pc, ret);
                                        try_enqueue_slot(
                                            rs,
                                            false,
                                            literal_data,
                                            reachable,
                                            control_targets,
                                            block_starts,
                                            queued,
                                            stack,
                                        );
                                    }
                                }
                            }
                        }
                        if !item.is_always() && next_slot < n && !literal_data[next_slot] {
                            block_starts[next_slot] = true;
                            slot = next_slot;
                            continue;
                        }
                        break;
                    }
                    slot = next_slot;
                }
                InsnKind::VfpSimd => {
                    slot = next_slot;
                }
                InsnKind::Branch => {
                    let target = item.branch_target(pc);
                    if has_lr_prev16[slot] {
                        lr_check_slots.push(slot);
                        if let Some(ret) = static_return_address_before(img, None, literal_data, pc)
                        {
                            if Some(ret) != target {
                                if let Some(rs) = img.pc_to_slot(ret) {
                                    if !literal_data[rs] {
                                        explicit_lr_returns.insert(pc, ret);
                                        try_enqueue_slot(
                                            rs,
                                            false,
                                            literal_data,
                                            reachable,
                                            control_targets,
                                            block_starts,
                                            queued,
                                            stack,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    if let Some(t) = target {
                        if (t & 3) == 0 {
                            try_enqueue_pc(
                                t,
                                true,
                                img,
                                literal_data,
                                reachable,
                                control_targets,
                                block_starts,
                                queued,
                                stack,
                            );
                        }
                    }
                    if !item.is_always() && next_slot < n && !literal_data[next_slot] {
                        block_starts[next_slot] = true;
                        slot = next_slot;
                        continue;
                    }
                    break;
                }
                InsnKind::Call => {
                    if let Some(t) = item.branch_target(pc) {
                        if (t & 3) == 0 {
                            try_enqueue_pc(
                                t,
                                true,
                                img,
                                literal_data,
                                reachable,
                                control_targets,
                                block_starts,
                                queued,
                                stack,
                            );
                        }
                        // The callee takes the word after the call as its argument and
                        // returns past it: the call resumes at pc + 8.
                        if item.is_always() && inline_argument_callee(img, t) {
                            let ret = pc.wrapping_add(8);
                            explicit_lr_returns.insert(pc, ret);
                            try_enqueue_pc(
                                ret,
                                false,
                                img,
                                literal_data,
                                reachable,
                                control_targets,
                                block_starts,
                                queued,
                                stack,
                            );
                            break;
                        }
                    }
                    if next_slot < n && !literal_data[next_slot] {
                        block_starts[next_slot] = true;
                        slot = next_slot;
                        continue;
                    }
                    break;
                }
                InsnKind::IndirectBranch => {
                    let is_reg_call = item.is_register_call();
                    if !is_reg_call && has_lr_prev16[slot] {
                        lr_check_slots.push(slot);
                        if let Some(ret) = static_return_address_before(img, None, literal_data, pc)
                        {
                            if let Some(rs) = img.pc_to_slot(ret) {
                                if !literal_data[rs] {
                                    explicit_lr_returns.insert(pc, ret);
                                    try_enqueue_slot(
                                        rs,
                                        false,
                                        literal_data,
                                        reachable,
                                        control_targets,
                                        block_starts,
                                        queued,
                                        stack,
                                    );
                                }
                            }
                        }
                    }
                    if (is_reg_call || !item.is_always())
                        && next_slot < n
                        && !literal_data[next_slot]
                    {
                        block_starts[next_slot] = true;
                        slot = next_slot;
                        continue;
                    }
                    break;
                }
                InsnKind::Svc => {
                    if next_slot < n && !literal_data[next_slot] {
                        block_starts[next_slot] = true;
                        slot = next_slot;
                        continue;
                    }
                    break;
                }
                _ => {
                    if item.stops_linear {
                        if has_lr_prev16[slot] {
                            lr_check_slots.push(slot);
                            if let Some(ret) =
                                static_return_address_before(img, None, literal_data, pc)
                            {
                                if let Some(rs) = img.pc_to_slot(ret) {
                                    if !literal_data[rs] {
                                        explicit_lr_returns.insert(pc, ret);
                                        try_enqueue_slot(
                                            rs,
                                            false,
                                            literal_data,
                                            reachable,
                                            control_targets,
                                            block_starts,
                                            queued,
                                            stack,
                                        );
                                    }
                                }
                            }
                        }
                        if !item.is_always() && next_slot < n && !literal_data[next_slot] {
                            block_starts[next_slot] = true;
                            slot = next_slot;
                            continue;
                        }
                        break;
                    }
                    let _ = fallthrough;
                    slot = next_slot;
                }
            }
        }
    }
    grew_reach
}

#[inline]
fn ascii_byte_ok(b: u8) -> bool {
    b == 0 || b == 9 || b == 10 || b == 13 || (0x20..0x7F).contains(&b)
}

#[inline]
fn utf16_unit_ok(u: u16) -> bool {
    if u == 0 {
        return true;
    }
    let in_range = (0x20..=0x024F).contains(&u)
        || (0x3000..=0x30FF).contains(&u)
        || (0x3400..=0x9FFF).contains(&u)
        || (0xFF00..=0xFFEF).contains(&u);
    if !in_range {
        return false;
    }
    // Reject non-printable control chars inside 0x20..0x024F (0x7F..0x9F, 0xAD soft hyphen).
    if (0x7F..=0x9F).contains(&u) || u == 0xAD {
        return false;
    }
    true
}

pub struct EmbeddedPrecomp {
    ascii_nz: Vec<bool>,
    utf16_nz: Vec<bool>,
    ascii_runs: Vec<(usize, usize)>,
    utf16_runs: Vec<(usize, usize)>,
    relptr_runs: Vec<(usize, usize)>,
    walk_op: Vec<u8>,
    has_lr_write_prev16: Vec<bool>,
    /// Precomputed `(src_slot, tgt_slot)` for PC-relative `LDR`, `VLDR`, and `ADR`/`ADRL` string literals.
    pc_rel_lits: Vec<(u32, u32)>,
    /// Precomputed `(site_slot, table_start_slot, count)` for verified `cmp; ldrlo/ls pc, [pc, Rm, lsl #2]`.
    dense_switches: Vec<(u32, u32, u16)>,
    pub(crate) const_pc_candidates: Vec<usize>,
    pub(crate) add_pc_candidates: Vec<usize>,
    pub(crate) base_rel_candidates: Vec<usize>,
    /// Optional non-executable `.rodata`/`.data` slot gap `[gap_lo..gap_hi)` sitting
    /// between `.text` and an extended patch code range `[ext_start..ext_end)`.
    data_gap: Option<(usize, usize)>,
}

impl EmbeddedPrecomp {
    #[inline]
    pub fn in_data_gap(&self, slot: usize) -> bool {
        self.data_gap
            .map_or(false, |(lo, hi)| slot >= lo && slot < hi)
    }

    /// Mask unpatched `.rodata`/`.data` gap `[text_end .. ext_start)` and any runs of
    /// `>= 8` consecutive zero words (`0x0000_0000`, i.e. BSS padding) inside
    /// `[ext_start .. ext_end)` as non-executable (`WALK_UNKNOWN`) so extended code
    /// patch discovery never walks into vanilla data or zero-filled BSS gaps.
    pub fn mask_extended_non_code(&mut self, img: &CodeImage, text_end: u32, ext_start: u32, ext_end: u32) {
        let walk_len = self.walk_op.len();
        let raw_slot = |va: u32| -> usize {
            if va < img.base {
                0
            } else {
                (((va.wrapping_sub(img.base)) >> 2) as usize).min(walk_len)
            }
        };
        let gap_lo = raw_slot(text_end);
        let gap_hi = raw_slot(ext_start);
        if gap_lo < gap_hi {
            self.data_gap = Some((gap_lo, gap_hi));
        }
        for s in gap_lo..gap_hi {
            self.walk_op[s] = WALK_UNKNOWN;
        }
        let ext_lo = gap_hi;
        let ext_hi = raw_slot(ext_end);
        let mut i = ext_lo;
        while i < ext_hi {
            if img.words[i] != 0 {
                i += 1;
                continue;
            }
            let lo = i;
            while i < ext_hi && img.words[i] == 0 {
                i += 1;
            }
            if i - lo >= 8 {
                for s in lo..i {
                    self.walk_op[s] = WALK_UNKNOWN;
                }
            }
        }
    }

    pub fn is_masked_non_code(&self, slot: usize) -> bool {
        self.walk_op.get(slot).copied() == Some(WALK_UNKNOWN)
    }
}

fn collect_maximal_runs(flags: &[bool], min_len: usize) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let n = flags.len();
    let mut i = 0;
    while i < n {
        if !flags[i] {
            i += 1;
            continue;
        }
        let lo = i;
        while i < n && flags[i] {
            i += 1;
        }
        if i - lo >= min_len {
            runs.push((lo, i));
        }
    }
    runs
}

impl EmbeddedPrecomp {
    pub fn build(img: &CodeImage) -> Self {
        Self::build_with_extended(img, None)
    }

    /// Build precomputed flow tables, optionally aware of an extended code patch
    /// `(text_end, ext_start, ext_end)` so the `.rodata`/`.data` gap `[text_end..ext_start)`
    /// is never treated as executable instructions or valid code targets.
    pub fn build_with_extended(img: &CodeImage, extended: Option<(u32, u32, u32)>) -> Self {
        let n = img.num_slots;
        let img_start = img.base;
        let img_end = img_start.wrapping_add(img.bytes.len() as u32);
        let data_gap: Option<(usize, usize)> = extended.and_then(|(text_end, ext_start, _)| {
            if ext_start <= text_end || text_end < img_start {
                return None;
            }
            let lo = ((text_end.wrapping_sub(img_start)) >> 2) as usize;
            let hi = (((ext_start.wrapping_sub(img_start)) >> 2) as usize).min(n);
            (lo < hi).then_some((lo, hi))
        });
        let in_gap = |slot: usize| -> bool {
            data_gap.map_or(false, |(lo, hi)| slot >= lo && slot < hi)
        };

        let build_range = |lo: usize, hi: usize| {
            let len = hi - lo;
            let mut ascii_qual = vec![false; len];
            let mut ascii_nz = vec![false; len];
            let mut utf16_qual = vec![false; len];
            let mut utf16_nz = vec![false; len];
            let mut relptr_qual = vec![false; len];
            let mut is_lr_writer = vec![false; len];
            let mut pc_rel_lits: Vec<(u32, u32)> = Vec::new();
            let mut dense_switches: Vec<(u32, u32, u16)> = Vec::new();
            let mut const_pc_candidates = Vec::new();
            let mut add_pc_candidates = Vec::new();
            let mut base_rel_candidates = Vec::new();

            for slot in lo..hi {
                if in_gap(slot) {
                    continue;
                }
                let idx = slot - lo;
                let raw = img.words[slot];
                let item = img.decoded[slot];

                if item.is_always()
                    && ((matches!(item.kind, InsnKind::Memory)
                        && (raw & 0x0F7F_0000) == 0x051F_0000
                        && item.rd == 14)
                        || (matches!(item.kind, InsnKind::DataProcessing)
                            && item.rd == 14
                            && matches!(
                                item.dp_op,
                                DpSimpleOp::Mov | DpSimpleOp::Add | DpSimpleOp::Sub
                            )))
                {
                    is_lr_writer[idx] = true;
                }

                if (raw & 0x000F_0000) == 0x000F_0000 {
                    let pc = img.slot_to_pc(slot);
                    if matches!(item.kind, InsnKind::Memory)
                        && item.load
                        && item.rn == 15
                        && item.has_imm
                    {
                        let target = ((pc.wrapping_add(8)) & !3).wrapping_add(item.imm as u32);
                        if (target & 3) == 0
                            && target >= img_start
                            && target.wrapping_add(4) <= img_end
                        {
                            if let Some(ts) = img.pc_to_slot(target) {
                                pc_rel_lits.push((slot as u32, ts as u32));
                            }
                        }
                    } else if item.is_vldr_pc {
                        let disp = (raw & 0xFF) * 4;
                        let target = if (raw & (1 << 23)) != 0 {
                            pc.wrapping_add(8).wrapping_add(disp)
                        } else {
                            pc.wrapping_add(8).wrapping_sub(disp)
                        };
                        let width = if item.vldr_is_dbl { 8u32 } else { 4u32 };
                        if (target & 3) == 0
                            && target >= img_start
                            && target.wrapping_add(width) <= img_end
                        {
                            if let Some(ts) = img.pc_to_slot(target) {
                                pc_rel_lits.push((slot as u32, ts as u32));
                                if width == 8 && ts + 1 < n {
                                    pc_rel_lits.push((slot as u32, (ts + 1) as u32));
                                }
                            }
                        }
                    } else if (raw >> 28) != 0xF
                        && ((raw & 0x0FFF_0000) == 0x028F_0000
                            || (raw & 0x0FFF_0000) == 0x024F_0000)
                    {
                        let rd = (raw >> 12) & 0xF;
                        if rd != 14 && rd != 15 {
                            let imm = (raw & 0xFF).rotate_right(((raw >> 8) & 0xF) * 2);
                            let target = if (raw & (1 << 23)) != 0 {
                                pc.wrapping_add(8).wrapping_add(imm)
                            } else {
                                pc.wrapping_add(8).wrapping_sub(imm)
                            };
                            let mut candidates = [Some(target), None];
                            if slot + 1 < n {
                                let next = img.words[slot + 1];
                                let add2 = (next & 0x0FFF_0000) == (0x0280_0000 | (rd << 16));
                                let sub2 = (next & 0x0FFF_0000) == (0x0240_0000 | (rd << 16));
                                if (next >> 28) != 0xF
                                    && (add2 || sub2)
                                    && ((next >> 12) & 0xF) == rd
                                {
                                    let imm2 = (next & 0xFF).rotate_right(((next >> 8) & 0xF) * 2);
                                    candidates[1] = Some(if add2 {
                                        target.wrapping_add(imm2)
                                    } else {
                                        target.wrapping_sub(imm2)
                                    });
                                }
                            }
                            for cand in candidates.into_iter().flatten() {
                                if let Some(words) = ascii_cstr_literal_words(img, cand) {
                                    if let Some(cs) = img.pc_to_slot(cand) {
                                        for w in 0..words {
                                            if cs + w < n {
                                                pc_rel_lits.push((slot as u32, (cs + w) as u32));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else if (raw & 0x0FFF_FFF0) == 0x079F_F100 {
                        let cond = item.cond;
                        let idx_reg = (raw & 0xF) as u8;
                        if (cond == 0x3 || cond == 0x9) && idx_reg != 15 {
                            let mut bound: Option<u32> = None;
                            for dist in 1..=64u32 {
                                let cpc = pc.wrapping_sub(dist * 4);
                                let Some(cs) = img.pc_to_slot(cpc) else { break };
                                let cand = img.decoded[cs];
                                if matches!(cand.kind, InsnKind::Call) {
                                    break;
                                }
                                if cand.setflags {
                                    if matches!(cand.kind, InsnKind::DataProcessing)
                                        && matches!(cand.dp_op, DpSimpleOp::Cmp)
                                        && cand.rn == idx_reg
                                        && cand.has_imm
                                        && cand.is_always()
                                    {
                                        bound = Some(cand.imm as u32);
                                    }
                                    break;
                                }
                                if (matches!(
                                    cand.kind,
                                    InsnKind::Branch | InsnKind::IndirectBranch
                                ) && cand.is_always())
                                    || cand.writes_pc()
                                {
                                    break;
                                }
                            }
                            if let Some(b) = bound {
                                let count = if cond == 0x3 { b } else { b.wrapping_add(1) };
                                if count > 0 && count <= 256 {
                                    let table_start = pc.wrapping_add(8);
                                    let mut ok = true;
                                    for tidx in 0..count {
                                        let wpc = table_start.wrapping_add(tidx * 4);
                                        if wpc < img_start || wpc.wrapping_add(4) > img_end {
                                            ok = false;
                                            break;
                                        }
                                        let Some(t) = img.word_at_pc(wpc) else {
                                            ok = false;
                                            break;
                                        };
                                        if (t & 3) != 0
                                            || t < img_start
                                            || t >= img_end
                                            || img.pc_to_slot(t).map_or(true, in_gap)
                                        {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    if ok {
                                        if let Some(ts) = img.pc_to_slot(table_start) {
                                            dense_switches.push((
                                                slot as u32,
                                                ts as u32,
                                                count as u16,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if (item.rd == 15
                    && matches!(item.kind, InsnKind::DataProcessing)
                    && matches!(item.dp_op, DpSimpleOp::Mov)
                    && !item.has_imm
                    && (raw & 0xFF0) == 0)
                    || (raw & 0x0FFF_FFF0) == 0x012F_FF10
                {
                    const_pc_candidates.push(slot);
                }
                if add_pc_lsl_info(raw).is_some() {
                    add_pc_candidates.push(slot);
                }
                if item.rd == 15
                    && matches!(item.kind, InsnKind::DataProcessing)
                    && matches!(item.dp_op, DpSimpleOp::Add)
                    && !item.has_imm
                    && item.is_always()
                    && (raw & 0xFF0) == 0
                {
                    base_rel_candidates.push(slot);
                }

                if raw == 0 {
                    ascii_qual[idx] = true;
                    utf16_qual[idx] = true;
                    continue;
                }
                let b = raw.to_le_bytes();
                if ascii_byte_ok(b[0])
                    && ascii_byte_ok(b[1])
                    && ascii_byte_ok(b[2])
                    && ascii_byte_ok(b[3])
                {
                    ascii_qual[idx] = true;
                    ascii_nz[idx] = true;
                }
                let u0 = (raw & 0xFFFF) as u16;
                let u1 = (raw >> 16) as u16;
                if utf16_unit_ok(u0) && utf16_unit_ok(u1) {
                    utf16_qual[idx] = true;
                    utf16_nz[idx] = true;
                }
                let pc = img.slot_to_pc(slot);
                let target = pc.wrapping_add(raw);
                if (target & 3) == 0 && target >= img_start && target < img_end {
                    if let Some(ts) = img.pc_to_slot(target) {
                        if !in_gap(ts) {
                            let td = img.decoded[ts];
                            if (td.raw >> 28) == 0xE && !matches!(td.kind, InsnKind::Unknown) {
                                relptr_qual[idx] = true;
                            }
                        }
                    }
                }
            }
            (
                ascii_qual,
                ascii_nz,
                utf16_qual,
                utf16_nz,
                relptr_qual,
                is_lr_writer,
                pc_rel_lits,
                dense_switches,
                const_pc_candidates,
                add_pc_candidates,
                base_rel_candidates,
            )
        };

        let workers = std::thread::available_parallelism()
            .map(|w| w.get())
            .unwrap_or(1)
            .min(8);
        let (
            ascii_qual,
            ascii_nz,
            utf16_qual,
            utf16_nz,
            relptr_qual,
            is_lr_writer,
            pc_rel_lits,
            dense_switches,
            const_pc_candidates,
            add_pc_candidates,
            base_rel_candidates,
        ) = if workers <= 1 || n < 16_384 {
            build_range(0, n)
        } else {
            let chunk = (n + workers - 1) / workers;
            let parts = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                let mut lo = 0;
                while lo < n {
                    let hi = (lo + chunk).min(n);
                    handles.push(scope.spawn(move || build_range(lo, hi)));
                    lo = hi;
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            });
            let mut ascii_qual = Vec::with_capacity(n);
            let mut ascii_nz = Vec::with_capacity(n);
            let mut utf16_qual = Vec::with_capacity(n);
            let mut utf16_nz = Vec::with_capacity(n);
            let mut relptr_qual = Vec::with_capacity(n);
            let mut is_lr_writer = Vec::with_capacity(n);
            let mut pc_rel_lits = Vec::new();
            let mut dense_switches = Vec::new();
            let mut const_pc_candidates = Vec::new();
            let mut add_pc_candidates = Vec::new();
            let mut base_rel_candidates = Vec::new();
            for (aq, an, uq, un, rq, lr, pr, ds, cp, ap, br) in parts {
                ascii_qual.extend(aq);
                ascii_nz.extend(an);
                utf16_qual.extend(uq);
                utf16_nz.extend(un);
                relptr_qual.extend(rq);
                is_lr_writer.extend(lr);
                pc_rel_lits.extend(pr);
                dense_switches.extend(ds);
                const_pc_candidates.extend(cp);
                add_pc_candidates.extend(ap);
                base_rel_candidates.extend(br);
            }
            (
                ascii_qual,
                ascii_nz,
                utf16_qual,
                utf16_nz,
                relptr_qual,
                is_lr_writer,
                pc_rel_lits,
                dense_switches,
                const_pc_candidates,
                add_pc_candidates,
                base_rel_candidates,
            )
        };

        // Sliding 16-instruction window: true iff any of [slot-16..slot-1] can seed
        // `static_return_address_before`.
        let mut has_lr_write_prev16 = vec![false; n];
        let mut ttl = 0u8;
        for slot in 0..n {
            has_lr_write_prev16[slot] = ttl > 0;
            if is_lr_writer[slot] {
                ttl = 16;
            } else if ttl > 0 {
                ttl -= 1;
            }
        }

        // Compact 1-byte-per-slot walk_cfg classification (fits inside L2 cache).
        let build_walk_slice = |lo: usize, hi: usize, has_lr: &[bool]| -> Vec<u8> {
            let mut out = Vec::with_capacity(hi - lo);
            for slot in lo..hi {
                if in_gap(slot) {
                    out.push(WALK_UNKNOWN);
                    continue;
                }
                let item = img.decoded[slot];
                let op = match item.kind {
                    InsnKind::Unknown => WALK_UNKNOWN,
                    InsnKind::VfpSimd => WALK_LINEAR,
                    InsnKind::DataProcessing => {
                        if item.rd == 15 || (item.raw >= 0xF000_0000 && item.stops_linear) {
                            WALK_SLOW
                        } else {
                            WALK_LINEAR
                        }
                    }
                    InsnKind::Memory => {
                        if (item.load && item.rd == 15)
                            || (item.raw >= 0xF000_0000 && item.stops_linear)
                        {
                            WALK_SLOW
                        } else {
                            WALK_LINEAR
                        }
                    }
                    InsnKind::Branch => {
                        if item.cond == 15 || has_lr[slot] {
                            WALK_SLOW
                        } else if item.is_always() {
                            WALK_BRANCH_UNCOND
                        } else {
                            WALK_BRANCH_COND
                        }
                    }
                    InsnKind::Call => {
                        if item.cond == 15 {
                            WALK_SLOW
                        } else {
                            let pc = img.slot_to_pc(slot);
                            if item.is_always()
                                && item
                                    .branch_target(pc)
                                    .map_or(false, |t| inline_argument_callee(img, t))
                            {
                                WALK_SLOW
                            } else {
                                WALK_CALL
                            }
                        }
                    }
                    InsnKind::IndirectBranch | InsnKind::Svc => WALK_SLOW,
                    _ => {
                        if item.stops_linear {
                            WALK_SLOW
                        } else {
                            WALK_LINEAR
                        }
                    }
                };
                out.push(op);
            }
            out
        };

        let (ascii_runs, utf16_runs, relptr_runs, walk_op) = if workers <= 1 || n < 16_384 {
            (
                collect_maximal_runs(&ascii_qual, 2),
                collect_maximal_runs(&utf16_qual, 2),
                collect_maximal_runs(&relptr_qual, 8),
                build_walk_slice(0, n, &has_lr_write_prev16),
            )
        } else {
            let (a_runs, u_runs, r_runs, walk_parts) = std::thread::scope(|scope| {
                let ha = scope.spawn(|| collect_maximal_runs(&ascii_qual, 2));
                let hu = scope.spawn(|| collect_maximal_runs(&utf16_qual, 2));
                let hr = scope.spawn(|| collect_maximal_runs(&relptr_qual, 8));
                let chunk = (n + workers - 1) / workers;
                let has_lr_ref = &has_lr_write_prev16;
                let mut wh = Vec::with_capacity(workers);
                let mut lo = 0;
                while lo < n {
                    let hi = (lo + chunk).min(n);
                    wh.push(scope.spawn(move || build_walk_slice(lo, hi, has_lr_ref)));
                    lo = hi;
                }
                let parts: Vec<Vec<u8>> = wh.into_iter().map(|h| h.join().unwrap()).collect();
                (
                    ha.join().unwrap(),
                    hu.join().unwrap(),
                    hr.join().unwrap(),
                    parts,
                )
            });
            let mut walk_op = Vec::with_capacity(n);
            for p in walk_parts {
                walk_op.extend(p);
            }
            (a_runs, u_runs, r_runs, walk_op)
        };

        let mut out = Self {
            ascii_nz,
            utf16_nz,
            ascii_runs,
            utf16_runs,
            relptr_runs,
            walk_op,
            has_lr_write_prev16,
            pc_rel_lits,
            dense_switches,
            const_pc_candidates,
            add_pc_candidates,
            base_rel_candidates,
            data_gap,
        };
        if let Some((text_end, ext_start, ext_end)) = extended {
            out.mask_extended_non_code(img, text_end, ext_start, ext_end);
        }
        out
    }
}

pub fn base_relative_switch_tables(
    img: &CodeImage,
    reachable: &[bool],
    slot_domain: &[bool],
) -> BTreeMap<u32, (u32, Vec<u32>)> {
    let all_slots: Vec<usize> = (0..img.num_slots).collect();
    base_relative_switch_tables_indexed(img, reachable, Some(slot_domain), &all_slots)
}

pub fn base_relative_switch_tables_indexed(
    img: &CodeImage,
    reachable: &[bool],
    slot_domain: Option<&[bool]>,
    candidates: &[usize],
) -> BTreeMap<u32, (u32, Vec<u32>)> {
    let mut result = BTreeMap::new();
    for &slot in candidates {
        if !reachable[slot] {
            continue;
        }
        let branch = img.decoded[slot];
        if !(branch.rd == 15
            && matches!(branch.kind, InsnKind::DataProcessing)
            && matches!(branch.dp_op, DpSimpleOp::Add)
            && !branch.has_imm
            && branch.is_always()
            && (branch.raw & 0xFF0) == 0)
        {
            continue;
        }
        let pc = img.slot_to_pc(slot);
        let stop_mask: u16 = (1u16 << branch.rn) | (1u16 << branch.rm) | 0x8000;
        let mut found_load: Option<(u32, DecodedArm)> = None;
        for step in 1..=8u32 {
            let lpc = pc.wrapping_sub(step * 4);
            let Some(ls) = img.pc_to_slot(lpc) else { break };
            if !reachable[ls] {
                break;
            }
            let cand = img.decoded[ls];
            let raw = cand.raw;
            if (raw & 0x0FF0_0000) == 0x0790_0000
                && (raw & 0x10) == 0
                && ((raw >> 5) & 3) == 0
                && cand.is_always()
            {
                found_load = Some((lpc, cand));
                break;
            }
            let Some(wm) = cand.linear_register_writes_mask() else {
                break;
            };
            if (wm & stop_mask) != 0 {
                break;
            }
        }
        let Some((load_pc, load)) = found_load else {
            continue;
        };
        let base_reg = ((load.raw >> 16) & 15) as u8;
        let val_reg = ((load.raw >> 12) & 15) as u8;
        if base_reg == val_reg {
            continue;
        }
        if !((branch.rn == base_reg && branch.rm == val_reg)
            || (branch.rn == val_reg && branch.rm == base_reg))
        {
            continue;
        }
        let Some(tbl_base) =
            static_register_before(img, Some(reachable), None, load_pc, base_reg, false)
        else {
            continue;
        };
        let mut words = Vec::new();
        for i in 0..256u32 {
            let wpc = tbl_base.wrapping_add(i * 4);
            let Some(ws) = img.pc_to_slot(wpc) else { break };
            if slot_domain.map_or(false, |d| !d[ws]) || reachable[ws] {
                break;
            }
            let off = img.words[ws];
            if off == 0 {
                words.push(wpc);
                continue;
            }
            let target = tbl_base.wrapping_add(off);
            let Some(ts) = img.pc_to_slot(target) else {
                break;
            };
            if slot_domain.map_or(false, |d| !d[ts]) || target == wpc {
                break;
            }
            let dec = img.decoded[ts];
            if (dec.raw >> 28) != 0xE || matches!(dec.kind, InsnKind::Unknown | InsnKind::Svc) {
                break;
            }
            words.push(wpc);
        }
        while let Some(&last) = words.last() {
            if img.word_at_pc(last) == Some(0) {
                words.pop();
            } else {
                break;
            }
        }
        let nz_count = words
            .iter()
            .filter(|&&w| img.word_at_pc(w) != Some(0))
            .count();
        if nz_count >= 2 && words.len() < 256 {
            result.insert(pc, (tbl_base, words));
        }
    }
    result
}

/// Matches `ADD{cond} pc, pc, Rm, LSL #shift` (`cond != 0xF`, `Rm != 15`,
/// `shift` in `2..=4`), returning `(Rm, shift)`.
#[inline]
fn add_pc_lsl_info(raw: u32) -> Option<(u8, u32)> {
    if (raw >> 28) == 0xF || (raw & 0x0FFF_F070) != 0x008F_F000 {
        return None;
    }
    let rm = (raw & 0xF) as u8;
    let shift = (raw >> 7) & 0x1F;
    if rm == 15 || !(2..=4).contains(&shift) {
        return None;
    }
    Some((rm, shift))
}

/// If `cand` multiplies `idx_reg` in place by a small constant factor via
/// `add{al|branch_cond} r, r, r, lsl #s` (`s` in `0..=3`) or
/// `mov{al|branch_cond} r, r, lsl #s` (`s` in `1..=3`) with `S = 0`, returns
/// `Some(factor)`.
fn index_scale_factor(cand: DecodedArm, idx_reg: u8, branch_cond: u32) -> Option<u32> {
    if cand.setflags || (u32::from(cand.cond) != 0xE && u32::from(cand.cond) != branch_cond) {
        return None;
    }
    let raw = cand.raw;
    // Register-shifted immediate (`I=0`, bit 4 == 0, shift_type == LSL (00), S=0).
    if (raw & 0x0E10_0070) != 0x0000_0000 {
        return None;
    }
    let op = (raw >> 21) & 0xF;
    let rn = ((raw >> 16) & 0xF) as u8;
    let rd = ((raw >> 12) & 0xF) as u8;
    let rm = (raw & 0xF) as u8;
    let shift = (raw >> 7) & 0x1F;
    if rd != idx_reg || rm != idx_reg || shift > 3 {
        return None;
    }
    if op == 0x4 && rn == idx_reg {
        Some(1 + (1u32 << shift))
    } else if op == 0xD && rn == 0 && shift >= 1 {
        Some(1u32 << shift)
    } else {
        None
    }
}

/// Unconditional `ADD pc, pc, Rm, LSL #2` followed by `NOP` and a contiguous run of
/// unconditional `B` trampolines (e.g. ARMCC soft-float helper jump tables like `__fpl_fcheck_NaN2`).
fn uncond_b_trampoline_add_pc_table(img: &CodeImage, pc: u32) -> Option<Vec<u32>> {
    let nop_w = img.word_at_pc(pc.wrapping_add(4))?;
    if nop_w != 0xE1A0_0000 && nop_w != 0xE320_F000 {
        return None;
    }
    let base = pc.wrapping_add(8);
    let mut cases = Vec::new();
    let mut last_target: Option<u32> = None;
    for k in 0..256u32 {
        let cpc = base.wrapping_add(k * 4);
        let Some(cs) = img.pc_to_slot(cpc) else { break };
        let cw = img.words[cs];
        if (cw & 0xFF00_0000) != 0xEA00_0000 {
            break;
        }
        cases.push(cpc);
        last_target = img.decoded[cs].branch_target(cpc);
    }
    if cases.len() < 2 {
        return None;
    }
    // If the final `B` in the table targets the immediately following word (`base + cases.len()*4`),
    // include that word as the final fallthrough arm (ARMCC omits a redundant `B +0` at the end).
    let next_pc = base.wrapping_add((cases.len() as u32) * 4);
    if last_target == Some(next_pc) {
        if let Some(ns) = img.pc_to_slot(next_pc) {
            let nd = img.decoded[ns];
            if (nd.raw >> 28) == 0xE && !matches!(nd.kind, InsnKind::Unknown | InsnKind::Svc) {
                cases.push(next_pc);
            }
        }
    }
    Some(cases)
}

/// Computed-PC `ADD{cond} pc, pc, Rm, LSL #shift` jump tables:
/// - Unconditional `ADD pc, pc, Rm, LSL #2; NOP` + contiguous `B` trampolines.
/// - Bounded `CMP Rm, #N; [scale Rm]; ADD{LO|LS} pc, pc, Rm, LSL #shift`.
/// - GCC `libgcc`-style unrolled computed-PC jump:
///   `RSBS Rm, Rn, #N; [ADD{NE} Rm, Rm, Rm, LSL #s]; ADD{NE} pc, pc, Rm, LSL #shift; NOP`
///   (e.g. `__aeabi_uidiv`, `__aeabi_idiv`, `__aeabi_uremod`).
pub fn add_pc_branch_tables(img: &CodeImage, reachable: &[bool]) -> BTreeMap<u32, Vec<u32>> {
    let all_slots: Vec<usize> = (0..img.num_slots).collect();
    add_pc_branch_tables_indexed(img, reachable, &all_slots)
}

pub fn add_pc_branch_tables_indexed(
    img: &CodeImage,
    reachable: &[bool],
    candidates: &[usize],
) -> BTreeMap<u32, Vec<u32>> {
    let mut result = BTreeMap::new();
    for &slot in candidates {
        if !reachable[slot] {
            continue;
        }
        let raw = img.decoded[slot].raw;
        let Some((_, shift)) = add_pc_lsl_info(raw) else {
            continue;
        };
        let pc = img.slot_to_pc(slot);
        let cond = raw >> 28;
        if cond != 0xE {
            if let Some(cases) = bounded_add_pc_table(img, pc, raw)
                .or_else(|| rsbs_strided_add_pc_table(img, pc, raw))
            {
                result.insert(pc, cases);
            }
            continue;
        }
        if shift == 2 {
            if let Some(cases) = uncond_b_trampoline_add_pc_table(img, pc) {
                result.insert(pc, cases);
                continue;
            }
        }
        if let Some(cases) = rsbs_strided_add_pc_table(img, pc, raw) {
            result.insert(pc, cases);
        }
    }
    result
}

/// Bounded `cmp Rm, #N; [scale Rm]; addlo/addls pc, pc, Rm, lsl #shift`: the word after the
/// `add` is the default arm, and the N (lo) or N + 1 (ls) strided slots from `pc + 8` are
/// the arms (each a `B` or inline arm such as `pop {..., pc}`).
fn bounded_add_pc_table(img: &CodeImage, pc: u32, raw: u32) -> Option<Vec<u32>> {
    let cond = raw >> 28;
    if cond != 0x3 && cond != 0x9 {
        return None;
    }
    let (idx_reg, shift) = add_pc_lsl_info(raw)?;
    let mut scale: u32 = 1;
    let mut bound = None;
    for dist in 1..=64u32 {
        let cs = img.pc_to_slot(pc.wrapping_sub(dist * 4))?;
        let cand = img.decoded[cs];
        if matches!(cand.kind, InsnKind::Call) {
            break;
        }
        if let Some(factor) = index_scale_factor(cand, idx_reg, cond) {
            scale = scale.checked_mul(factor)?;
            if scale > 16 {
                return None;
            }
            continue;
        }
        if cand.setflags {
            if matches!(cand.kind, InsnKind::DataProcessing)
                && matches!(cand.dp_op, DpSimpleOp::Cmp)
                && cand.rn == idx_reg
                && cand.has_imm
                && cand.is_always()
            {
                bound = Some(cand.imm as u32);
            }
            break;
        }
        if (matches!(cand.kind, InsnKind::Branch | InsnKind::IndirectBranch) && cand.is_always())
            || cand.writes_pc()
            || cand.rd == idx_reg
        {
            break;
        }
    }
    let b = bound?;
    let count = if cond == 0x3 { b } else { b.wrapping_add(1) };
    if !(2..=256).contains(&count) {
        return None;
    }
    let unit_words = 1u32 << (shift - 2);
    let step_words = scale.checked_mul(unit_words)?;
    if step_words == 0 || step_words > 16 {
        return None;
    }
    let step_bytes = step_words.checked_mul(4)?;
    let base = pc.wrapping_add(8);
    let mut cases = Vec::with_capacity(count as usize);
    for k in 0..count {
        let cpc = base.checked_add(k.checked_mul(step_bytes)?)?;
        let d = img.decoded[img.pc_to_slot(cpc)?];
        if (d.raw >> 28) != 0xE || matches!(d.kind, InsnKind::Unknown | InsnKind::Svc) {
            return None;
        }
        cases.push(cpc);
    }
    Some(cases)
}

/// GCC `libgcc`-style computed-PC unrolled jump (e.g. `__aeabi_uidiv`, `__aeabi_idiv`,
/// `__aeabi_uremod`):
/// `rsbs Rm, Rn, #N; [addne Rm, Rm, Rm, lsl #1]; [mov Rx, #0]; addne pc, pc, Rm, lsl #shift; nop`
/// (or unconditional `rsb/rsbs ...; add pc, pc, Rm, lsl #shift; nop`).
fn rsbs_strided_add_pc_table(img: &CodeImage, pc: u32, raw: u32) -> Option<Vec<u32>> {
    let cond = raw >> 28;
    if cond != 0x1 && cond != 0xE {
        return None;
    }
    let (idx_reg, shift) = add_pc_lsl_info(raw)?;
    let nop_w = img.word_at_pc(pc.wrapping_add(4))?;
    if nop_w != 0xE1A0_0000 && nop_w != 0xE320_F000 {
        return None;
    }

    let mut scale: u32 = 1;
    let mut bound: Option<u32> = None;
    for dist in 1..=16u32 {
        let cs = img.pc_to_slot(pc.wrapping_sub(dist * 4))?;
        let cand = img.decoded[cs];
        if matches!(cand.kind, InsnKind::Call)
            || (matches!(cand.kind, InsnKind::Branch | InsnKind::IndirectBranch)
                && cand.is_always())
            || cand.writes_pc()
        {
            break;
        }
        if let Some(factor) = index_scale_factor(cand, idx_reg, cond) {
            scale = scale.checked_mul(factor)?;
            if scale > 16 {
                return None;
            }
            continue;
        }
        // Match unconditional `RSB{S} idx_reg, Rn, #imm` (`cond=AL`, `I=1`, `op=3`).
        let craw = cand.raw;
        if (craw & 0xFFE0_0000) == 0xE260_0000 && ((craw >> 12) & 0xF) as u8 == idx_reg {
            let s_bit = (craw & (1 << 20)) != 0;
            if cond == 0x1 && !s_bit {
                break;
            }
            let rot = ((craw >> 8) & 0xF) * 2;
            let imm = (craw & 0xFF).rotate_right(rot);
            bound = Some(imm);
            break;
        }
        if cand.setflags && cond == 0x1 {
            break;
        }
        let writes_idx = match cand.linear_register_writes_mask() {
            Some(mask) => (mask & (1u16 << idx_reg)) != 0,
            None => true,
        };
        if writes_idx {
            break;
        }
    }

    let max_k = bound?;
    if !(1..=63).contains(&max_k) {
        return None;
    }
    let unit_words = 1u32 << (shift - 2);
    let step_words = scale.checked_mul(unit_words)?;
    if step_words == 0 || step_words > 16 {
        return None;
    }
    let step_bytes = step_words.checked_mul(4)?;
    let count = max_k.checked_add(1)?;
    let base = pc.wrapping_add(8);
    let mut cases = Vec::with_capacity(count as usize);
    for k in 0..count {
        let cpc = base.checked_add(k.checked_mul(step_bytes)?)?;
        for w in 0..step_words {
            let wpc = cpc.checked_add(w * 4)?;
            let d = img.decoded[img.pc_to_slot(wpc)?];
            if (d.raw >> 28) == 0xF || matches!(d.kind, InsnKind::Unknown | InsnKind::Svc) {
                return None;
            }
        }
        cases.push(cpc);
    }
    Some(cases)
}

pub fn constant_pc_targets(
    img: &CodeImage,
    reachable: &[bool],
    valid_domain: &[bool],
) -> BTreeMap<u32, u32> {
    let all_slots: Vec<usize> = (0..img.num_slots).collect();
    constant_pc_targets_indexed(img, reachable, Some(valid_domain), &all_slots)
}

pub fn constant_pc_targets_indexed(
    img: &CodeImage,
    reachable: &[bool],
    valid_domain: Option<&[bool]>,
    candidates: &[usize],
) -> BTreeMap<u32, u32> {
    let mut out = BTreeMap::new();
    for &slot in candidates {
        if !reachable[slot] {
            continue;
        }
        let item = img.decoded[slot];
        let reg = if item.rd == 15 {
            if matches!(item.kind, InsnKind::DataProcessing)
                && matches!(item.dp_op, DpSimpleOp::Mov)
                && !item.has_imm
                && (item.raw & 0xFF0) == 0
            {
                item.rm
            } else {
                continue;
            }
        } else if (item.raw & 0x0FFF_FFF0) == 0x012F_FF10 {
            (item.raw & 15) as u8
        } else {
            continue;
        };
        let pc = img.slot_to_pc(slot);
        if let Some(target) = static_register_before(img, Some(reachable), None, pc, reg, false) {
            if let Some(ts) = img.pc_to_slot(target) {
                if valid_domain.map_or(true, |d| d[ts])
                    && !matches!(img.decoded[ts].kind, InsnKind::Unknown | InsnKind::Svc)
                {
                    out.insert(pc, target);
                }
            }
        }
    }
    out
}

fn ascii_cstr_literal_words(img: &CodeImage, target: u32) -> Option<usize> {
    let slot = img.pc_to_slot(target)?;
    let start = slot * 4;
    let max_end = (start + 512).min(img.num_slots * 4);
    let slice = &img.bytes[start..max_end];
    let mut printable = 0usize;
    let mut nul_idx = None;
    for (i, &b) in slice.iter().enumerate() {
        if b == 0 {
            nul_idx = Some(i);
            break;
        }
        if (0x20..=0x7E).contains(&b) || b == b'\t' || b == b'\n' || b == b'\r' {
            printable += 1;
        } else {
            return None;
        }
    }
    let nul = nul_idx?;
    if printable == 0 {
        return None;
    }
    let aligned_end = (nul + 4) & !3;
    if aligned_end > slice.len() {
        return None;
    }
    // Trailing padding bytes up to the 4-byte word boundary must be NUL.
    if slice[nul..aligned_end].iter().any(|&b| b != 0) {
        return None;
    }
    Some(aligned_end / 4)
}

#[inline(always)]
fn mark_lit_kind(img: &CodeImage, kinds: &mut [u8], ws: usize, src_slot: usize) {
    if (img.words[src_slot] & 0x0FFF_FFF0) == 0x079F_F100 {
        if kinds[ws] == 0 {
            kinds[ws] = 1;
        }
    } else {
        kinds[ws] = 2;
    }
}

fn literal_targets_fast(
    img: &CodeImage,
    emb: &EmbeddedPrecomp,
    reachable: &[bool],
    targets: &mut [bool],
    mut lit_src_kind: Option<&mut [u8]>,
    dyn_mask: &mut [bool],
    dyn_list: &mut Vec<u32>,
) {
    targets.fill(false);
    if let Some(ref mut kinds) = lit_src_kind {
        kinds.fill(0);
    }

    #[inline(always)]
    fn add_dyn(img: &CodeImage, t: u32, dyn_mask: &mut [bool], dyn_list: &mut Vec<u32>) {
        if let Some(ts) = img.pc_to_slot(t) {
            if !dyn_mask[ts] {
                dyn_mask[ts] = true;
                dyn_list.push(t);
            }
        }
    }

    // Precomputed PC-relative `LDR`, `VLDR`, and `ADR`/`ADRL` string literal slots.
    if let Some(ref mut kinds) = lit_src_kind {
        for &(src_s, tgt_s) in &emb.pc_rel_lits {
            if reachable[src_s as usize] {
                let ws = tgt_s as usize;
                targets[ws] = true;
                mark_lit_kind(img, kinds, ws, src_s as usize);
            }
        }
        for &(site_s, tbl_s, count) in &emb.dense_switches {
            if reachable[site_s as usize] {
                let base_s = tbl_s as usize;
                let cnt = count as usize;
                for off in 0..cnt {
                    let ws = base_s + off;
                    targets[ws] = true;
                    mark_lit_kind(img, kinds, ws, site_s as usize);
                    add_dyn(img, img.words[ws], dyn_mask, dyn_list);
                }
            }
        }
    } else {
        for &(src_s, tgt_s) in &emb.pc_rel_lits {
            if reachable[src_s as usize] {
                targets[tgt_s as usize] = true;
            }
        }
        for &(site_s, tbl_s, count) in &emb.dense_switches {
            if reachable[site_s as usize] {
                let base_s = tbl_s as usize;
                let cnt = count as usize;
                for off in 0..cnt {
                    let ws = base_s + off;
                    targets[ws] = true;
                    add_dyn(img, img.words[ws], dyn_mask, dyn_list);
                }
            }
        }
    }

    // Constant PC targets, `ADD pc, pc, Rm, lsl #2` branch tables, & base-relative switch tables.
    for (_, target) in constant_pc_targets_indexed(img, reachable, None, &emb.const_pc_candidates) {
        add_dyn(img, target, dyn_mask, dyn_list);
    }
    for (_, cases) in add_pc_branch_tables_indexed(img, reachable, &emb.add_pc_candidates) {
        for c in cases {
            add_dyn(img, c, dyn_mask, dyn_list);
        }
    }
    for (site, (tbl_base, words)) in
        base_relative_switch_tables_indexed(img, reachable, None, &emb.base_rel_candidates)
    {
        let site_s = img.pc_to_slot(site);
        for w in words {
            if let Some(ws) = img.pc_to_slot(w) {
                targets[ws] = true;
                if let (Some(ref mut kinds), Some(ss)) = (lit_src_kind.as_deref_mut(), site_s) {
                    mark_lit_kind(img, kinds, ws, ss);
                }
                let raw_off = img.words[ws];
                if raw_off != 0 {
                    add_dyn(img, tbl_base.wrapping_add(raw_off), dyn_mask, dyn_list);
                }
            }
        }
    }

    // Embedded ASCII runs (unreachable sub-runs inside precomputed maximal ASCII runs).
    for &(run_lo, run_hi) in &emb.ascii_runs {
        let mut s = run_lo;
        while s < run_hi {
            if reachable[s] {
                s += 1;
                continue;
            }
            let lo = s;
            while s < run_hi && !reachable[s] {
                s += 1;
            }
            // Genuine 4-byte-aligned C string literals in literal pools end
            // with NUL padding through the last byte of the final word. Trim
            // trailing non-NUL-terminated words (e.g. ARM32 `b<cc> +0` like
            // 0x2A000000 = "\x00\x00\x00*") so adjacent code is not poisoned.
            let mut hi = s;
            while hi > lo && img.bytes[hi * 4 - 1] != 0 {
                hi -= 1;
            }
            let has_nz = (lo..hi).any(|idx| emb.ascii_nz[idx]);
            if has_nz && hi - lo >= 2 {
                let data = &img.bytes[lo * 4..hi * 4];
                let zeros = data.iter().filter(|&&b| b == 0).count();
                if zeros > 0 && (data.len() - zeros) >= 4 {
                    let mut term_idx = (hi - lo) * 2;
                    let mut all_le_7f = true;
                    for (ui, chunk) in data.chunks_exact(2).enumerate() {
                        let u = u16::from_le_bytes([chunk[0], chunk[1]]);
                        if u == 0 {
                            term_idx = ui;
                            break;
                        }
                        if u > 0x7F {
                            all_le_7f = false;
                        }
                    }
                    let looks_utf16 = term_idx >= 2 && all_le_7f;
                    if !looks_utf16 {
                        for k in lo..hi {
                            targets[k] = true;
                            if let Some(ref mut kinds) = lit_src_kind {
                                mark_lit_kind(img, kinds, k, k);
                            }
                        }
                    }
                }
            }
        }
    }

    // Embedded UTF-16 runs (zero-allocation scan over precomputed maximal UTF-16 runs).
    for &(run_lo, run_hi) in &emb.utf16_runs {
        let mut s = run_lo;
        while s < run_hi {
            if reachable[s] {
                s += 1;
                continue;
            }
            let lo = s;
            let mut has_nz = false;
            while s < run_hi && !reachable[s] {
                has_nz |= emb.utf16_nz[s];
                s += 1;
            }
            let hi = s;
            if has_nz && hi - lo >= 2 {
                let data = &img.bytes[lo * 4..hi * 4];
                let unit_count = data.len() / 2;
                let mut trimmed = unit_count;
                let mut has_zero = false;
                while trimmed > 0 {
                    let o = (trimmed - 1) * 2;
                    if u16::from_le_bytes([data[o], data[o + 1]]) == 0 {
                        has_zero = true;
                        trimmed -= 1;
                    } else {
                        break;
                    }
                }
                if has_zero && trimmed >= 2 {
                    let mut all_nz = true;
                    for idx in 0..trimmed {
                        let o = idx * 2;
                        if u16::from_le_bytes([data[o], data[o + 1]]) == 0 {
                            all_nz = false;
                            break;
                        }
                    }
                    if all_nz {
                        let first_zero = data.iter().position(|&b| b == 0).unwrap_or(data.len());
                        let prefix = &data[..first_zero];
                        let looks_ascii =
                            prefix.len() >= 4 && prefix.iter().all(|&b| (0x20..0x7F).contains(&b));
                        if !looks_ascii {
                            for k in lo..hi {
                                targets[k] = true;
                                if let Some(ref mut kinds) = lit_src_kind {
                                    mark_lit_kind(img, kinds, k, k);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Embedded relative pointer tables (>= 8 consecutive qualifying unreachable words).
    for &(run_lo, run_hi) in &emb.relptr_runs {
        let mut s = run_lo;
        while s < run_hi {
            if reachable[s] {
                s += 1;
                continue;
            }
            let lo = s;
            while s < run_hi && !reachable[s] {
                s += 1;
            }
            if s - lo >= 8 {
                for k in lo..s {
                    targets[k] = true;
                    if let Some(ref mut kinds) = lit_src_kind {
                        mark_lit_kind(img, kinds, k, k);
                    }
                    let wpc = img.slot_to_pc(k);
                    add_dyn(img, wpc.wrapping_add(img.words[k]), dyn_mask, dyn_list);
                }
            }
        }
    }
}

/// Build the full `word_pc -> sorted unique source_pcs` map once for a converged flow.
pub fn build_literal_sources(
    img: &CodeImage,
    emb: &EmbeddedPrecomp,
    reachable: &[bool],
    literal_data: &[bool],
) -> BTreeMap<u32, Vec<u32>> {
    let mut sources: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let add_src = |ws: usize, src_pc: u32, sources: &mut BTreeMap<u32, Vec<u32>>| {
        if literal_data[ws] {
            sources.entry(img.slot_to_pc(ws)).or_default().push(src_pc);
        }
    };

    for &(src_s, tgt_s) in &emb.pc_rel_lits {
        if reachable[src_s as usize] {
            add_src(tgt_s as usize, img.slot_to_pc(src_s as usize), &mut sources);
        }
    }
    for &(site_s, tbl_s, count) in &emb.dense_switches {
        if reachable[site_s as usize] {
            let site_pc = img.slot_to_pc(site_s as usize);
            let base_s = tbl_s as usize;
            for off in 0..(count as usize) {
                add_src(base_s + off, site_pc, &mut sources);
            }
        }
    }
    for (site, (_, words)) in
        base_relative_switch_tables_indexed(img, reachable, None, &emb.base_rel_candidates)
    {
        for w in words {
            if let Some(ws) = img.pc_to_slot(w) {
                add_src(ws, site, &mut sources);
            }
        }
    }
    for &(run_lo, run_hi) in &emb.ascii_runs {
        let mut s = run_lo;
        while s < run_hi {
            if reachable[s] {
                s += 1;
                continue;
            }
            let lo = s;
            while s < run_hi && !reachable[s] {
                s += 1;
            }
            let mut hi = s;
            while hi > lo && img.bytes[hi * 4 - 1] != 0 {
                hi -= 1;
            }
            let has_nz = (lo..hi).any(|idx| emb.ascii_nz[idx]);
            if has_nz && hi - lo >= 2 {
                let data = &img.bytes[lo * 4..hi * 4];
                let zeros = data.iter().filter(|&&b| b == 0).count();
                if zeros > 0 && (data.len() - zeros) >= 4 {
                    let mut term_idx = (hi - lo) * 2;
                    let mut all_le_7f = true;
                    for (ui, chunk) in data.chunks_exact(2).enumerate() {
                        let u = u16::from_le_bytes([chunk[0], chunk[1]]);
                        if u == 0 {
                            term_idx = ui;
                            break;
                        }
                        if u > 0x7F {
                            all_le_7f = false;
                        }
                    }
                    let looks_utf16 = term_idx >= 2 && all_le_7f;
                    if !looks_utf16 {
                        for k in lo..hi {
                            add_src(k, img.slot_to_pc(k), &mut sources);
                        }
                    }
                }
            }
        }
    }
    for &(run_lo, run_hi) in &emb.utf16_runs {
        let mut s = run_lo;
        while s < run_hi {
            if reachable[s] {
                s += 1;
                continue;
            }
            let lo = s;
            let mut has_nz = false;
            while s < run_hi && !reachable[s] {
                has_nz |= emb.utf16_nz[s];
                s += 1;
            }
            let hi = s;
            if has_nz && hi - lo >= 2 {
                let data = &img.bytes[lo * 4..hi * 4];
                let unit_count = data.len() / 2;
                let mut trimmed = unit_count;
                let mut has_zero = false;
                while trimmed > 0 {
                    let o = (trimmed - 1) * 2;
                    if u16::from_le_bytes([data[o], data[o + 1]]) == 0 {
                        has_zero = true;
                        trimmed -= 1;
                    } else {
                        break;
                    }
                }
                if has_zero && trimmed >= 2 {
                    let mut all_nz = true;
                    for idx in 0..trimmed {
                        let o = idx * 2;
                        if u16::from_le_bytes([data[o], data[o + 1]]) == 0 {
                            all_nz = false;
                            break;
                        }
                    }
                    if all_nz {
                        let first_zero = data.iter().position(|&b| b == 0).unwrap_or(data.len());
                        let prefix = &data[..first_zero];
                        let looks_ascii =
                            prefix.len() >= 4 && prefix.iter().all(|&b| (0x20..0x7F).contains(&b));
                        if !looks_ascii {
                            for k in lo..hi {
                                add_src(k, img.slot_to_pc(k), &mut sources);
                            }
                        }
                    }
                }
            }
        }
    }
    for &(run_lo, run_hi) in &emb.relptr_runs {
        let mut s = run_lo;
        while s < run_hi {
            if reachable[s] {
                s += 1;
                continue;
            }
            let lo = s;
            while s < run_hi && !reachable[s] {
                s += 1;
            }
            if s - lo >= 8 {
                for k in lo..s {
                    add_src(k, img.slot_to_pc(k), &mut sources);
                }
            }
        }
    }
    for v in sources.values_mut() {
        v.sort_unstable();
        v.dedup();
    }
    sources
}

fn fixed_point_flow(
    img: &CodeImage,
    emb: &EmbeddedPrecomp,
    stable_entries: &[u32],
    need_src_kinds: bool,
) -> (WalkResult, Vec<bool>, Option<Vec<u8>>, usize) {
    let n = img.num_slots;
    let mut literal_data = vec![false; n];
    let mut dyn_mask = vec![false; n];
    let mut dyn_list: Vec<u32> = Vec::with_capacity(256);
    let mut last_reach: Option<Vec<bool>> = None;
    let mut last_dyn_len: Option<usize> = None;
    let mut prev_iter_dyn_stable = false;
    // Exact cycle history for rare period >= 3 oscillations once `dyn_list` stabilizes (`iter >= 5`).
    let mut cycle_start_iter: usize = 0;
    let mut cycle_hist: Vec<Vec<bool>> = Vec::new();
    let mut targets = vec![false; n];
    let mut new_lits = vec![false; n];
    let mut lit_src_kind: Option<Vec<u8>> = if need_src_kinds {
        Some(vec![0u8; n])
    } else {
        None
    };
    let mut ws = WalkScratch::new(n);
    let mut continue_from_dyn: Option<usize> = None;

    let finish_with_lits = |chosen: Vec<bool>,
                            already_walked: bool,
                            ws: &mut WalkScratch,
                            targets: &mut [bool],
                            lit_src_kind: &mut Option<Vec<u8>>,
                            dyn_mask: &mut [bool],
                            dyn_list: &mut Vec<u32>| {
        if !already_walked {
            walk_cfg_into(img, emb, stable_entries, dyn_list, &chosen, ws, true);
            if lit_src_kind.is_some() {
                literal_targets_fast(
                    img,
                    emb,
                    &ws.reachable,
                    targets,
                    lit_src_kind.as_deref_mut(),
                    dyn_mask,
                    dyn_list,
                );
            }
        }
        chosen
    };

    for iter in 1..=32usize {
        let grew_reach = if let Some(prev_len) = continue_from_dyn {
            walk_cfg_into(
                img,
                emb,
                &[],
                &dyn_list[prev_len..],
                &literal_data,
                &mut ws,
                false,
            )
        } else {
            walk_cfg_into(img, emb, stable_entries, &dyn_list, &literal_data, &mut ws, true)
        };
        let prev_dyn_len = dyn_list.len();
        literal_targets_fast(
            img,
            emb,
            &ws.reachable,
            &mut targets,
            lit_src_kind.as_deref_mut(),
            &mut dyn_mask,
            &mut dyn_list,
        );
        let new_dyn_len = dyn_list.len();

        // Compute `new_lits` in a single pass. In the common case (`targets[i] == false` and
        // `literal_data[i] == false`, >95% of slots), we skip reading `control_targets`,
        // `dyn_mask`, `reachable`, and `unknown_stops`.
        let mut matches_cur_in = true;
        let mut matches_prev_in = iter >= 2;
        let mut any_lit_removed = false;
        let mut any_lit_hit_walked = false;
        for i in 0..n {
            let old = literal_data[i];
            let v = targets[i] && !ws.control_targets[i] && !dyn_mask[i];
            if v != old {
                matches_cur_in = false;
                if old {
                    any_lit_removed = true;
                } else if ws.reachable[i] || ws.unknown_stops[i] {
                    any_lit_hit_walked = true;
                }
            }
            if new_lits[i] != v {
                matches_prev_in = false;
                new_lits[i] = v;
            }
        }

        let dyn_stable = new_dyn_len == prev_dyn_len;
        let reach_same = if continue_from_dyn.is_some() {
            !grew_reach
        } else {
            last_reach.as_deref() == Some(ws.reachable.as_slice())
        };
        let same_as_last = last_dyn_len == Some(new_dyn_len) && matches_cur_in && reach_same;
        if same_as_last {
            return (ws.into_result(), new_lits, lit_src_kind, iter);
        }
        if dyn_stable && matches_cur_in {
            return (ws.into_result(), new_lits, lit_src_kind, iter + 1);
        }

        // Check whether the next iteration can continue incrementally from the existing walk
        // instead of resetting and re-walking all reached code from scratch.
        let can_continue_walk = !any_lit_removed
            && !any_lit_hit_walked
            && ws.lr_check_slots.iter().all(|&s| {
                let lo = s.saturating_sub(16);
                (lo..s).all(|k| new_lits[k] == literal_data[k])
            });

        // If the walk can continue incrementally and zero new dynamic entries were added, the
        // next iteration's walk would touch zero new slots, leaving `reachable`, `targets`,
        // `dyn_list`, and `new_lits` identical and immediately terminating via `same_as_last` at
        // `iter + 1`.
        if iter < 32 && can_continue_walk && dyn_stable {
            return (ws.into_result(), new_lits, lit_src_kind, iter + 1);
        }

        // Exact period-2 oscillation detection: `L_{iter-2} -> L_{iter-1} -> L_{iter-2}` with
        // `dyn_list` unchanged across both steps. Because `walk_cfg_into` and `literal_targets_fast`
        // are deterministic functions of `(literal_data, dyn_list)`, iterations `iter..=32` would
        // simply alternate between `literal_data` (`B`) and `new_lits` (`A`), so we can select the
        // exact `iter == 32` winner immediately without spinning the remaining iterations.
        if iter < 32 && prev_iter_dyn_stable && dyn_stable && matches_prev_in {
            let marks = |l: &[bool]| l.iter().filter(|&&b| b).count();
            let marks_a = marks(&new_lits);
            let marks_b = marks(&literal_data);
            let pick_a = if (32 - iter) % 2 == 0 {
                marks_a < marks_b
            } else {
                marks_a <= marks_b
            };
            let lits = if pick_a {
                finish_with_lits(
                    new_lits,
                    false,
                    &mut ws,
                    &mut targets,
                    &mut lit_src_kind,
                    &mut dyn_mask,
                    &mut dyn_list,
                )
            } else {
                finish_with_lits(
                    literal_data,
                    true,
                    &mut ws,
                    &mut targets,
                    &mut lit_src_kind,
                    &mut dyn_mask,
                    &mut dyn_list,
                )
            };
            return (ws.into_result(), lits, lit_src_kind, 32);
        }

        // Exact general period-p cycle detection once `dyn_list` stabilizes (`iter >= 5`).
        if iter < 32 && iter >= 5 {
            if !dyn_stable {
                cycle_hist.clear();
            } else {
                if cycle_hist.is_empty() {
                    cycle_start_iter = iter;
                }
                cycle_hist.push(literal_data.clone());
                if let Some(pos) = cycle_hist.iter().position(|h| h.as_slice() == new_lits.as_slice())
                {
                    let s = cycle_start_iter + pos;
                    let cycle = &cycle_hist[pos..];
                    let p = cycle.len();
                    let idx_x = (32 - s) % p;
                    let idx_y = (33 - s) % p;
                    let marks = |l: &[bool]| l.iter().filter(|&&b| b).count();
                    let win_idx = if marks(&cycle[idx_y]) < marks(&cycle[idx_x]) {
                        idx_y
                    } else {
                        idx_x
                    };
                    let already_walked = win_idx == p - 1;
                    let chosen = if already_walked {
                        literal_data
                    } else {
                        cycle[win_idx].clone()
                    };
                    let lits = finish_with_lits(
                        chosen,
                        already_walked,
                        &mut ws,
                        &mut targets,
                        &mut lit_src_kind,
                        &mut dyn_mask,
                        &mut dyn_list,
                    );
                    return (ws.into_result(), lits, lit_src_kind, 32);
                }
            }
        }

        if iter == 32 {
            // No fixed point: literal marks hide the code that refers to them, which drops the
            // marks (a load that reads its own function's code does this). Keep the walk with
            // fewer marks, so code stays code; a load from an unmarked word is an ordinary load.
            let marks = |l: &[bool]| l.iter().filter(|&&b| b).count();
            let lits = if marks(&new_lits) < marks(&literal_data) {
                finish_with_lits(
                    new_lits,
                    false,
                    &mut ws,
                    &mut targets,
                    &mut lit_src_kind,
                    &mut dyn_mask,
                    &mut dyn_list,
                )
            } else {
                literal_data
            };
            return (ws.into_result(), lits, lit_src_kind, iter);
        }
        if can_continue_walk {
            continue_from_dyn = Some(prev_dyn_len);
        } else {
            continue_from_dyn = None;
            if let Some(ref mut lr) = last_reach {
                lr.copy_from_slice(&ws.reachable);
            } else {
                last_reach = Some(ws.reachable.clone());
            }
        }
        prev_iter_dyn_stable = dyn_stable;
        last_dyn_len = Some(new_dyn_len);
        std::mem::swap(&mut literal_data, &mut new_lits);
    }
    unreachable!("the 32nd iteration returns");
}

/// RVCT's `this`-adjusting thunk, `add`/`sub r0, r0, #imm; mov r0, r0`, has no return: it
/// falls through into the method it adjusts for. A vtable that holds the method's own
/// address therefore points at code the walk already reached from the thunk, and the
/// method still needs an entry of its own.
fn follows_this_adjust_thunk(img: &CodeImage, ts: usize) -> bool {
    ts >= 2
        && img.words[ts - 1] == 0xE1A0_0000
        && matches!(img.words[ts - 2] & 0xFFFF_F000, 0xE280_0000 | 0xE240_0000)
}

/// RVCT/ARMCC emits tail-fallthrough wrappers that restore `lr` (`LDMIA sp!, {..., lr}`
/// or `LDR lr, [sp], #imm`, optionally followed by an alignment `NOP` / `MOV r0, r0`) and
/// fall straight into a separate function (such as a C++ constructor). When that target's
/// address is also referenced as a callback pointer (for example via `__aeabi_vec_ctor`),
/// it still needs its own function entry even though the wrapper already reached it.
fn follows_epilogue_fallthrough(img: &CodeImage, ts: usize) -> bool {
    let is_pop_lr_no_pc =
        |w: u32| (w & 0xFFFF_C000) == 0xE8BD_4000 || (w & 0xFFFF_F000) == 0xE49D_E000;
    (ts >= 1 && is_pop_lr_no_pc(img.words[ts - 1]))
        || (ts >= 2
            && matches!(img.words[ts - 1], 0xE1A0_0000 | 0xE320_F000)
            && is_pop_lr_no_pc(img.words[ts - 2]))
}

fn pointer_entry_roots(
    img: &CodeImage,
    emb: &EmbeddedPrecomp,
    flow: &WalkResult,
    literal_data: &[bool],
    lit_src_kind: Option<&[u8]>,
    in_text_only: Option<bool>,
) -> BTreeSet<u32> {
    let mut roots = BTreeSet::new();
    let code_limit = img.num_slots.min(img.words.len());
    let total_words = img.words.len();
    let mut ranges: [(usize, usize); 2] = [(0, 0), (0, 0)];
    let range_count: usize;
    match in_text_only {
        Some(true) => {
            if let Some((gap_lo, gap_hi)) = emb.data_gap {
                ranges[0] = (0, gap_lo.min(code_limit));
                ranges[1] = (gap_hi.min(code_limit), code_limit);
                range_count = 2;
            } else {
                ranges[0] = (0, code_limit);
                range_count = 1;
            }
        }
        Some(false) => {
            if let Some((gap_lo, gap_hi)) = emb.data_gap {
                ranges[0] = (gap_lo.min(code_limit), gap_hi.min(code_limit));
                ranges[1] = (code_limit, total_words);
                range_count = 2;
            } else {
                ranges[0] = (code_limit, total_words);
                range_count = 1;
            }
        }
        None => {
            ranges[0] = (0, total_words);
            range_count = 1;
        }
    }
    for &(start_idx, end_idx) in &ranges[..range_count] {
        for idx in start_idx..end_idx {
            let target = img.words[idx];
            let is_exec_slot = idx < img.num_slots && !emb.in_data_gap(idx);
            if is_exec_slot {
                if flow.reachable[idx] || flow.unknown_stops[idx] {
                    continue;
                }
                // Skip `.text` switch-table words (`ldr<cc> pc, [pc, Rm, lsl #2]`), which point
                // to local switch case labels rather than standalone indirect-call functions.
                if let Some(kinds) = lit_src_kind {
                    if literal_data[idx] && kinds[idx] == 1 {
                        continue;
                    }
                }
            }
            let Some(ts) = img.pc_to_slot(target) else {
                continue;
            };
            if emb.is_masked_non_code(ts) || literal_data[ts] {
                continue;
            }
            if flow.reachable[ts] {
                // In Phase 2 (`.text` literal pools), preserve genuine function-boundary targets
                // that were already reached by a tail branch (`B target`) AND also stored as a
                // callback pointer from a `.text` literal (e.g. `ldr r1, [pc, #..]; str r1, [r4]`),
                // while skipping mid-block collisions from IPC command headers / scalar constants.
                let is_clean_boundary = in_text_only == Some(true)
                    && flow.control_targets[ts]
                    && (ts == 0
                        || !flow.reachable[ts - 1]
                        || img.decoded[ts - 1].ends_block()
                        || matches!(img.words[ts - 1], 0xE1A0_0000 | 0xE320_F000));
                if !is_clean_boundary
                    && !follows_this_adjust_thunk(img, ts)
                    && !follows_epilogue_fallthrough(img, ts)
                {
                    continue;
                }
            }
            let item = img.decoded[ts];
            if (item.raw >> 28) == 0xE && !matches!(item.kind, InsnKind::Unknown) {
                roots.insert(target);
            }
        }
    }
    roots
}

/// Full address-aware flow (two-phase pointer-root discovery: `.rodata`/`.data` tables
/// first so vtable-reached functions and switch tables are already walked before scanning
/// `.text` literal pools, preventing switch-table arms and IPC headers / scalar constants
/// from splitting mid-block code into spurious `address_taken_*` functions).
pub fn address_aware_flow(img: &CodeImage, initial_entries: &[u32]) -> FlowOutput {
    let emb = EmbeddedPrecomp::build(img);
    address_aware_flow_with_precomp(img, &emb, initial_entries)
}

pub fn address_aware_flow_with_precomp(
    img: &CodeImage,
    emb: &EmbeddedPrecomp,
    initial_entries: &[u32],
) -> FlowOutput {
    address_aware_flow_with_precomp_opts(img, emb, initial_entries, true)
}

pub fn address_aware_flow_with_precomp_opts(
    img: &CodeImage,
    emb: &EmbeddedPrecomp,
    initial_entries: &[u32],
    need_sources: bool,
) -> FlowOutput {
    let mut stable: Vec<u32> = initial_entries.to_vec();
    stable.sort_unstable();
    stable.dedup();

    let (mut flow, mut literal_data, _, mut iters) = fixed_point_flow(img, emb, &stable, false);
    let lit_src_kind;

    // Phase 1: `.rodata` / `.data` function-pointer tables (vtables, static callbacks).
    let mut ptr_roots = pointer_entry_roots(img, emb, &flow, &literal_data, None, Some(false));
    let mut all_entries = stable;
    if !ptr_roots.is_empty() {
        all_entries.extend(ptr_roots.iter().copied());
        all_entries.sort_unstable();
        all_entries.dedup();
        let res = fixed_point_flow(img, emb, &all_entries, true);
        flow = res.0;
        literal_data = res.1;
        lit_src_kind = res.2;
        iters = res.3;
    } else {
        let n = img.num_slots;
        let mut targets = vec![false; n];
        let mut kinds = vec![0u8; n];
        let mut dyn_mask = vec![false; n];
        let mut dyn_list = Vec::new();
        literal_targets_fast(
            img,
            emb,
            &flow.reachable,
            &mut targets,
            Some(&mut kinds),
            &mut dyn_mask,
            &mut dyn_list,
        );
        lit_src_kind = Some(kinds);
    }

    // Phase 2: `.text` literal-pool function pointers (excluding switch-table words and
    // mid-block scalar collisions already walked in Phase 1).
    let text_ptr_roots = pointer_entry_roots(
        img,
        emb,
        &flow,
        &literal_data,
        lit_src_kind.as_deref(),
        Some(true),
    );
    if !text_ptr_roots.is_empty() {
        let need_rewalk = text_ptr_roots.iter().any(|&t| {
            img.pc_to_slot(t)
                .map_or(false, |s| !flow.reachable[s] || !flow.block_starts[s])
        });
        ptr_roots.extend(text_ptr_roots.iter().copied());
        if need_rewalk {
            all_entries.extend(text_ptr_roots.iter().copied());
            all_entries.sort_unstable();
            all_entries.dedup();
            let res = fixed_point_flow(img, emb, &all_entries, false);
            flow = res.0;
            literal_data = res.1;
            iters = res.3;
        }
    }

    let literal_sources = if need_sources {
        build_literal_sources(img, emb, &flow.reachable, &literal_data)
    } else {
        BTreeMap::new()
    };

    FlowOutput {
        reachable: flow.reachable,
        unknown_stops: flow.unknown_stops,
        control_targets: flow.control_targets,
        block_starts: flow.block_starts,
        explicit_lr_returns: flow.explicit_lr_returns,
        literal_data,
        literal_sources,
        pointer_roots: ptr_roots,
        fixed_point_iterations: iters,
    }
}
