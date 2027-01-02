//! Coalesced block-copy, word-copy, same-base load/store run, and Batch AE
//! generalized RW/RMW + pure-ALU coalescing emitters.

use starboard_a64_elf::builder::LabelId;

use crate::abi::*;
use crate::emit_ops::*;
use crate::emitter::alu::is_prefetch;
use crate::emitter::FnEmitter;
use crate::helpers::ShardHelper;
use crate::ir::{IrBlock, IrInsn};

#[derive(Clone, Copy)]
enum InitItem {
    Ldr { pc: u32, sz: u32, rt: u8, off: i32, signed: bool },
    Str { pc: u32, sz: u32, rt: u8, off: i32 },
    Ldr64 { pc: u32, rt: u8, off: i32 },
    Str64 { pc: u32, rt: u8, off: i32 },
    Vldr { pc: u32, vt: u8, off: i32 },
    Vstr { pc: u32, vt: u8, off: i32 },
    Vldr64 { pc: u32, dbl: u8, off: i32 },
    Vstr64 { pc: u32, dbl: u8, off: i32 },
    Lit { rd: u8, val: u32, addr: u32 },
    Movwt { is_movt: bool, rd: u8, imm16: u32 },
    DpImm { opcode: u32, rd: u8, rn: u8, imm: u32 },
    DpReg { opcode: u32, rd: u8, rn: u8, rm: u8, stype: u32, amount: u32 },
    // BP3: Wider pure non-flag-writing ops inside coalesced store/init runs (`guest_in_pica`!).
    Bfx { signed: bool, rd: u8, rm: u8, lsb: u32, width: u32 },
    Bfi { rd: u8, rm: u8, lsb: u32, width: u32 },
    Mul { rd: u8, rm: u8, rs: u8, ra: Option<u8> },
    VmovS { to_arm: bool, rt: u8, sn: u8 },
    VmovF32 { vd: u8, vm: u8 },
    Vlit { vt: u8, val: u32, addr: u32 },
}

impl InitItem {
    #[inline]
    fn is_mem(&self) -> bool {
        matches!(
            self,
            Self::Ldr { .. }
                | Self::Str { .. }
                | Self::Ldr64 { .. }
                | Self::Str64 { .. }
                | Self::Vldr { .. }
                | Self::Vstr { .. }
                | Self::Vldr64 { .. }
                | Self::Vstr64 { .. }
        )
    }
}

/// CR-1 + CU-2: Identify pure-ALU / unpaired-`LDR` writes to unpromoted GPRs on the `.hot` path
/// of `try_emit_coalesced_init_stores` whose `str w9/wzr, [x21, #OFF_STATE_R + rd*4]` store is
/// dead because every subsequent read before an unconditional overwrite in `items` (or dead exit
/// via `dead_gpr_after`) is served directly from `hot_state` (`w9` / `WZR`).
fn compute_init_hot_skip_stores(
    items: &[InitItem],
    reg_map: &[Option<u8>; 15],
    init_rel_base: i32,
    dead_gpr_after: u16,
) -> Vec<bool> {
    let n = items.len();
    let mut skip = vec![false; n];
    let mut is_paired_ldr = vec![false; n];
    let mut str_pair_partner: Vec<Option<usize>> = vec![None; n];
    {
        let mut i = 0usize;
        while i < n {
            match items[i] {
                InitItem::Ldr { sz: 4, rt, off, .. } => {
                    let rel = off - init_rel_base;
                    if (rel & 3) == 0 && i + 1 < n {
                        if let InitItem::Ldr { sz: 4, rt: rt1, off: off1, .. } = items[i + 1] {
                            let rel1 = off1 - init_rel_base;
                            if rt1 != rt && (rel1 == rel + 4 || (rel >= 4 && rel1 == rel - 4)) {
                                is_paired_ldr[i] = true;
                                is_paired_ldr[i + 1] = true;
                                i += 2;
                                continue;
                            }
                        }
                    }
                }
                InitItem::Str { sz: 4, off: off0, .. } => {
                    let rel0 = off0 - init_rel_base;
                    if (rel0 & 3) == 0 && i + 1 < n {
                        if let InitItem::Str { sz: 4, off: off1, .. } = items[i + 1] {
                            let rel1 = off1 - init_rel_base;
                            if rel1 == rel0 + 4 || (rel0 >= 4 && rel1 == rel0 - 4) {
                                str_pair_partner[i] = Some(i + 1);
                                str_pair_partner[i + 1] = Some(i);
                                i += 2;
                                continue;
                            }
                        }
                    }
                }
                InitItem::Vldr { vt, off, .. } => {
                    let rel = off - init_rel_base;
                    if (rel & 3) == 0 && i + 1 < n {
                        if let InitItem::Vldr { vt: vt1, off: off1, .. } = items[i + 1] {
                            let rel1 = off1 - init_rel_base;
                            if vt1 != vt && (rel1 == rel + 4 || (rel >= 4 && rel1 == rel - 4)) {
                                i += 2;
                                continue;
                            }
                        }
                    }
                }
                InitItem::Vstr { off, .. } => {
                    let rel = off - init_rel_base;
                    if (rel & 3) == 0 && i + 1 < n {
                        if let InitItem::Vstr { off: off1, .. } = items[i + 1] {
                            let rel1 = off1 - init_rel_base;
                            if rel1 == rel + 4 || (rel >= 4 && rel1 == rel - 4) {
                                i += 2;
                                continue;
                            }
                        }
                    }
                }
                _ => {}
            }
            i += 1;
        }
    }

    let item_reads_gpr = |it: InitItem, r: u8| -> bool {
        match it {
            InitItem::Movwt { is_movt: true, rd, .. } => rd == r,
            InitItem::DpImm { opcode, rn, .. } => !matches!(opcode, 0xD | 0xF) && rn == r,
            InitItem::DpReg { opcode, rn, rm, .. } => {
                rm == r || (!matches!(opcode, 0xD | 0xF) && rn == r)
            }
            InitItem::Bfx { rm, .. } => rm == r,
            InitItem::Bfi { rd, rm, .. } => rd == r || (rm != 15 && rm == r),
            InitItem::Mul { rm, rs, ra, .. } => rm == r || rs == r || ra == Some(r),
            InitItem::VmovS { to_arm: false, rt, .. } => rt == r,
            InitItem::Str { rt, .. } => rt == r,
            InitItem::Str64 { rt, .. } => rt == r || rt + 1 == r,
            _ => false,
        }
    };
    let item_writes_gpr = |it: InitItem| -> Option<(u8, bool, bool)> {
        match it {
            InitItem::Lit { rd, val, .. } => Some((rd, true, val == 0)),
            InitItem::Movwt { is_movt, rd, imm16 } => Some((rd, true, !is_movt && imm16 == 0)),
            InitItem::DpImm { opcode, rd, imm, .. } => {
                let is_zero = (opcode == 0xD && imm == 0) || (opcode == 0xF && imm == 0xFFFF_FFFF);
                Some((rd, true, is_zero))
            }
            InitItem::Bfx { rd, .. } | InitItem::Bfi { rd, .. } | InitItem::Mul { rd, .. } => {
                Some((rd, true, false))
            }
            InitItem::DpReg { opcode, rd, stype, amount, .. } => {
                // Plain `MOV rd, rm` (`amount == 0 && stype == 0`) may commit `h_rm` or `w11`
                // without populating `hot_w9`/`hot_zero_mask`.
                let in_hot = !(opcode == 0xD && amount == 0 && stype == 0);
                Some((rd, in_hot, false))
            }
            InitItem::VmovS { to_arm: true, rt, .. } => Some((rt, true, false)),
            InitItem::Ldr { rt, .. } => Some((rt, true, false)),
            _ => None,
        }
    };
    let item_may_evict_hot = |it: InitItem, rd: u8| -> bool {
        match it {
            InitItem::Vldr { .. }
            | InitItem::Vstr { .. }
            | InitItem::VmovF32 { .. }
            | InitItem::Vlit { .. }
            | InitItem::VmovS { to_arm: false, .. } => false,
            InitItem::Str { rt, .. } => rt != rd && reg_map[rt as usize].is_none(),
            InitItem::Str64 { rt, .. } => {
                (rt != rd && reg_map[rt as usize].is_none()) || rt + 1 == rd
            }
            InitItem::Vldr64 { .. } | InitItem::Vstr64 { .. } => true,
            InitItem::Ldr { rt, .. } => rt != rd && reg_map[rt as usize].is_none(),
            InitItem::Ldr64 { .. } => true,
            InitItem::Lit { rd: w, .. }
            | InitItem::Movwt { rd: w, .. }
            | InitItem::DpImm { rd: w, .. }
            | InitItem::DpReg { rd: w, .. }
            | InitItem::Bfx { rd: w, .. }
            | InitItem::Bfi { rd: w, .. } => w != rd && reg_map[w as usize].is_none(),
            InitItem::Mul { rd: w, ra, .. } => {
                (w != rd && reg_map[w as usize].is_none())
                    || ra.is_some_and(|r| r != rd && reg_map[r as usize].is_none())
            }
            InitItem::VmovS { to_arm: true, rt, .. } => rt != rd && reg_map[rt as usize].is_none(),
        }
    };

    for k in 0..n {
        if is_paired_ldr[k] {
            continue;
        }
        let Some((rd, mut in_hot, is_zero_tag)) = item_writes_gpr(items[k]) else {
            continue;
        };
        if rd >= 15 || reg_map[rd as usize].is_some() {
            continue;
        }
        let mut j = k + 1;
        let mut dead = false;
        let mut mem_read = false;
        while j < n {
            if let Some(p) = str_pair_partner[j] {
                if p == j + 1 {
                    if let (
                        InitItem::Str { rt: rt0, off: off0, .. },
                        InitItem::Str { rt: rt1, off: off1, .. },
                    ) = (items[j], items[j + 1])
                    {
                        let (r_lo, r_hi) = if off1 > off0 { (rt0, rt1) } else { (rt1, rt0) };
                        if r_lo == rd && !in_hot {
                            mem_read = true;
                            break;
                        }
                        if !is_zero_tag && r_lo != rd && reg_map[r_lo as usize].is_none() {
                            in_hot = false;
                        }
                        if r_hi == rd && !in_hot {
                            mem_read = true;
                            break;
                        }
                        j += 2;
                        continue;
                    }
                }
            }
            let it = items[j];
            if let InitItem::Str64 { rt, .. } = it {
                if rt == rd && !in_hot {
                    mem_read = true;
                    break;
                }
                if !is_zero_tag && rt != rd && reg_map[rt as usize].is_none() {
                    in_hot = false;
                }
                if rt + 1 == rd && !in_hot {
                    mem_read = true;
                    break;
                }
                j += 1;
                continue;
            }
            if item_reads_gpr(it, rd) && !in_hot {
                mem_read = true;
                break;
            }
            let overwrites_rd = match it {
                InitItem::Ldr64 { rt, .. } => rt == rd || rt + 1 == rd,
                _ => item_writes_gpr(it).is_some_and(|(w, _, _)| w == rd),
            };
            if overwrites_rd {
                dead = true;
                break;
            }
            if !is_zero_tag && item_may_evict_hot(it, rd) {
                in_hot = false;
            }
            j += 1;
        }
        if !dead && !mem_read && (dead_gpr_after & (1u16 << rd)) != 0 {
            dead = true;
        }
        skip[k] = dead;
    }
    skip
}

/// CU-2: Plan per-item `hot_vfp` (`s0` / `hot_vfp_zero`) caching and dead `[x23]` store elision
/// for unpromoted single-precision VFP lanes inside `try_emit_coalesced_init_stores`.
/// Returns `(vfp_skip_stores, vfp_use_s0)`.
fn compute_init_hot_vfp_plan(
    items: &[InitItem],
    vfp_map: &[Option<u8>; 32],
    init_rel_base: i32,
    dead_vfp_after: u32,
) -> (Vec<bool>, Vec<bool>) {
    let n = items.len();
    let mut skip = vec![false; n];
    let mut use_s0 = vec![false; n];
    let mut is_paired_vldr = vec![false; n];
    let mut vstr_pair_partner: Vec<Option<usize>> = vec![None; n];
    {
        let mut i = 0usize;
        while i < n {
            match items[i] {
                InitItem::Ldr { sz: 4, rt, off, .. } => {
                    let rel = off - init_rel_base;
                    if (rel & 3) == 0 && i + 1 < n {
                        if let InitItem::Ldr { sz: 4, rt: rt1, off: off1, .. } = items[i + 1] {
                            let rel1 = off1 - init_rel_base;
                            if rt1 != rt && (rel1 == rel + 4 || (rel >= 4 && rel1 == rel - 4)) {
                                i += 2;
                                continue;
                            }
                        }
                    }
                }
                InitItem::Str { sz: 4, off: off0, .. } => {
                    let rel0 = off0 - init_rel_base;
                    if (rel0 & 3) == 0 && i + 1 < n {
                        if let InitItem::Str { sz: 4, off: off1, .. } = items[i + 1] {
                            let rel1 = off1 - init_rel_base;
                            if rel1 == rel0 + 4 || (rel0 >= 4 && rel1 == rel0 - 4) {
                                i += 2;
                                continue;
                            }
                        }
                    }
                }
                InitItem::Vldr { vt, off, .. } => {
                    let rel = off - init_rel_base;
                    if (rel & 3) == 0 && i + 1 < n {
                        if let InitItem::Vldr { vt: vt1, off: off1, .. } = items[i + 1] {
                            let rel1 = off1 - init_rel_base;
                            if vt1 != vt && (rel1 == rel + 4 || (rel >= 4 && rel1 == rel - 4)) {
                                is_paired_vldr[i] = true;
                                is_paired_vldr[i + 1] = true;
                                i += 2;
                                continue;
                            }
                        }
                    }
                }
                InitItem::Vstr { off, .. } => {
                    let rel = off - init_rel_base;
                    if (rel & 3) == 0 && i + 1 < n {
                        if let InitItem::Vstr { off: off1, .. } = items[i + 1] {
                            let rel1 = off1 - init_rel_base;
                            if rel1 == rel + 4 || (rel >= 4 && rel1 == rel - 4) {
                                vstr_pair_partner[i] = Some(i + 1);
                                vstr_pair_partner[i + 1] = Some(i);
                                i += 2;
                                continue;
                            }
                        }
                    }
                }
                _ => {}
            }
            i += 1;
        }
    }

    let item_overwrites_vfp = |it: InitItem, vt: u8| -> bool {
        match it {
            InitItem::Vldr { vt: w, .. }
            | InitItem::Vlit { vt: w, .. }
            | InitItem::VmovS { to_arm: false, sn: w, .. } => w == vt,
            InitItem::VmovF32 { vd, vm } => vd != vm && vd == vt,
            InitItem::Vldr64 { dbl, .. } => dbl * 2 == vt || dbl * 2 + 1 == vt,
            _ => false,
        }
    };
    let item_reads_vfp_single = |it: InitItem, vt: u8| -> bool {
        match it {
            InitItem::Vstr { vt: r, .. } | InitItem::VmovS { to_arm: true, sn: r, .. } => r == vt,
            InitItem::VmovF32 { vd, vm } => vd != vm && vm == vt,
            _ => false,
        }
    };

    // Pass 1: Decide whether `Vlit { val != 0 }` or `VmovS { to_arm: false }` should populate `s0`
    // (only worthwhile when a subsequent VFP consumer reads the lane before `s0` is clobbered).
    for k in 0..n {
        let vt = match items[k] {
            InitItem::Vlit { vt, val, .. } if val != 0 => vt,
            InitItem::VmovS { to_arm: false, sn, .. } => sn,
            _ => continue,
        };
        if vt >= 32 || vfp_map[vt as usize].is_some() {
            continue;
        }
        let mut j = k + 1;
        while j < n {
            if let Some(p) = vstr_pair_partner[j] {
                if p == j + 1 {
                    if let (InitItem::Vstr { vt: vt0, .. }, InitItem::Vstr { vt: vt1, .. }) =
                        (items[j], items[j + 1])
                    {
                        if vt0 == vt || vt1 == vt {
                            use_s0[k] = true;
                            break;
                        }
                        if vfp_map[vt0 as usize].is_none() || vfp_map[vt1 as usize].is_none() {
                            break;
                        }
                        j += 2;
                        continue;
                    }
                }
            }
            let it = items[j];
            if item_reads_vfp_single(it, vt) {
                use_s0[k] = true;
                break;
            }
            if item_overwrites_vfp(it, vt) {
                break;
            }
            let clobbers_s0 = match it {
                InitItem::Vldr { vt: w, .. } | InitItem::Vstr { vt: w, .. } => {
                    vfp_map[w as usize].is_none()
                }
                InitItem::VmovF32 { vd, vm } => {
                    vd != vm && vfp_map[vd as usize].is_none() && vfp_map[vm as usize].is_none()
                }
                InitItem::Vlit { vt: w, val, .. } => val != 0 && vfp_map[w as usize].is_none(),
                InitItem::VmovS { to_arm: false, sn: w, .. } => vfp_map[w as usize].is_none(),
                _ => false,
            };
            if clobbers_s0 {
                break;
            }
            j += 1;
        }
    }

    // Pass 2: Mark unpromoted VFP writes whose `[x23, #OFF_GUEST_VFP + vt*4]` store is dead
    // because all subsequent reads in `items` hit `hot_vfp` / `hot_vfp_zero` and `vt` is either
    // overwritten later in `items` or dead in `dead_vfp_after`.
    for k in 0..n {
        if is_paired_vldr[k] {
            continue;
        }
        let Some((vt, is_zero_tag, mut in_hot)) = (match items[k] {
            InitItem::Vlit { vt, val: 0, .. } => Some((vt, true, true)),
            InitItem::Vlit { vt, .. } => Some((vt, false, use_s0[k])),
            InitItem::VmovS { to_arm: false, sn, .. } => Some((sn, false, use_s0[k])),
            InitItem::VmovF32 { vd, vm } if vd != vm => {
                Some((vd, false, vfp_map[vm as usize].is_none()))
            }
            InitItem::Vldr { vt, .. } => Some((vt, false, true)),
            _ => None,
        }) else {
            continue;
        };
        if vt >= 32 || vfp_map[vt as usize].is_some() {
            continue;
        }
        let mut j = k + 1;
        let mut dead = false;
        let mut mem_read = false;
        while j < n {
            if let Some(p) = vstr_pair_partner[j] {
                if p == j + 1 {
                    if let (InitItem::Vstr { vt: vt0, .. }, InitItem::Vstr { vt: vt1, .. }) =
                        (items[j], items[j + 1])
                    {
                        if (vt0 == vt || vt1 == vt) && !in_hot {
                            mem_read = true;
                            break;
                        }
                        if !is_zero_tag
                            && ((vt0 != vt && vfp_map[vt0 as usize].is_none())
                                || (vt1 != vt && vfp_map[vt1 as usize].is_none()))
                        {
                            in_hot = false;
                        }
                        j += 2;
                        continue;
                    }
                }
            }
            let it = items[j];
            if let InitItem::Vstr64 { dbl, .. } = it {
                if dbl * 2 == vt || dbl * 2 + 1 == vt {
                    mem_read = true;
                    break;
                }
                j += 1;
                continue;
            }
            if item_reads_vfp_single(it, vt) && !in_hot {
                mem_read = true;
                break;
            }
            if item_overwrites_vfp(it, vt) {
                dead = true;
                break;
            }
            let evicts = if is_zero_tag {
                false
            } else {
                match it {
                    InitItem::Vldr { vt: w, .. } => vfp_map[w as usize].is_none(),
                    InitItem::Vstr { vt: w, .. } => w != vt && vfp_map[w as usize].is_none(),
                    InitItem::VmovF32 { vd, vm } => {
                        vd != vm
                            && vd != vt
                            && vfp_map[vd as usize].is_none()
                            && vfp_map[vm as usize].is_none()
                    }
                    InitItem::Vlit { vt: w, val, .. } => val != 0 && w != vt && use_s0[j],
                    InitItem::VmovS { to_arm: false, sn: w, .. } => w != vt && use_s0[j],
                    _ => false,
                }
            };
            if evicts {
                in_hot = false;
            }
            j += 1;
        }
        if !dead && !mem_read && (dead_vfp_after & (1u32 << vt)) != 0 {
            dead = true;
        }
        skip[k] = dead;
    }
    (skip, use_s0)
}

#[allow(clippy::too_many_arguments)]
fn emit_pure_alu_item<E: EmitA64 + ?Sized>(
    out: &mut E,
    it: InitItem,
    reg_map: &[Option<u8>; 15],
    vfp_map: &[Option<u8>; 32],
    hot_w9: &mut Option<u8>,
    hot_zero_mask: &mut u16,
    hot_vfp: &mut [Option<u8>; 2],
    hot_vfp_zero_mask: &mut u32,
    skip_state_store: bool,
    vfp_skip_store: bool,
    vfp_use_s0: bool,
    guest_reg: u32,
) {
    let get_src = |out: &mut E, scratch: u32, r: u8, hot_w9: Option<u8>, hot_zero_mask: u16| -> u32 {
        if let Some(h) = reg_map[r as usize] {
            return h as u32;
        }
        if hot_w9 == Some(r) {
            return 9;
        }
        if (hot_zero_mask & (1u16 << r)) != 0 {
            return WZR;
        }
        out.ldr_w(scratch, 21, OFF_STATE_R + (r as u32) * 4);
        scratch
    };
    let commit = |out: &mut E, val_w: u32, rd: u8, hot_w9: &mut Option<u8>, hot_zero_mask: &mut u16| {
        if reg_map[rd as usize].is_some() {
            if *hot_w9 == Some(rd) { *hot_w9 = None; }
            *hot_zero_mask &= !(1u16 << rd);
            return;
        }
        if !skip_state_store {
            out.str_w(val_w, 21, OFF_STATE_R + (rd as u32) * 4);
        }
        if val_w == 9 {
            *hot_w9 = Some(rd);
            *hot_zero_mask &= !(1u16 << rd);
        } else if val_w == WZR {
            *hot_zero_mask |= 1u16 << rd;
            if *hot_w9 == Some(rd) { *hot_w9 = None; }
        } else {
            if *hot_w9 == Some(rd) { *hot_w9 = None; }
            *hot_zero_mask &= !(1u16 << rd);
        }
    };

    match it {
        InitItem::Lit { rd, val, .. } => {
            let d = reg_map[rd as usize].map_or(9u32, |h| h as u32);
            if val == 0 {
                if reg_map[rd as usize].is_some() {
                    out.mov_w(d, WZR);
                    commit(out, d, rd, hot_w9, hot_zero_mask);
                } else {
                    commit(out, WZR, rd, hot_w9, hot_zero_mask);
                }
            } else {
                out.load_u32(d, val);
                commit(out, d, rd, hot_w9, hot_zero_mask);
            }
        }
        InitItem::Movwt { is_movt, rd, imm16 } => {
            let d = reg_map[rd as usize].map_or(9u32, |h| h as u32);
            if is_movt {
                if reg_map[rd as usize].is_none() && *hot_w9 != Some(rd) {
                    if (*hot_zero_mask & (1u16 << rd)) != 0 {
                        out.mov_w(9, WZR);
                    } else {
                        out.ldr_w(9, 21, OFF_STATE_R + (rd as u32) * 4);
                    }
                }
                out.movk_w(d, imm16, 16);
                commit(out, d, rd, hot_w9, hot_zero_mask);
            } else if imm16 == 0 {
                if reg_map[rd as usize].is_some() {
                    out.mov_w(d, WZR);
                    commit(out, d, rd, hot_w9, hot_zero_mask);
                } else {
                    commit(out, WZR, rd, hot_w9, hot_zero_mask);
                }
            } else {
                out.movz_w(d, imm16, 0);
                commit(out, d, rd, hot_w9, hot_zero_mask);
            }
        }
        InitItem::DpImm { opcode, rd, rn, imm } => {
            let d = reg_map[rd as usize].map_or(9u32, |h| h as u32);
            if opcode == 0xD {
                if imm == 0 {
                    if reg_map[rd as usize].is_some() {
                        out.mov_w(d, WZR);
                        commit(out, d, rd, hot_w9, hot_zero_mask);
                    } else {
                        commit(out, WZR, rd, hot_w9, hot_zero_mask);
                    }
                    return;
                }
                out.load_u32(d, imm);
            } else if opcode == 0xF {
                let inv = !imm;
                if inv == 0 && reg_map[rd as usize].is_none() {
                    commit(out, WZR, rd, hot_w9, hot_zero_mask);
                    return;
                }
                out.load_u32(d, inv);
            } else if opcode == 0x3 && imm == 0 {
                let sr = get_src(out, 10, rn, *hot_w9, *hot_zero_mask);
                if sr == WZR && reg_map[rd as usize].is_none() {
                    commit(out, WZR, rd, hot_w9, hot_zero_mask);
                    return;
                }
                out.neg_w(d, sr);
            } else if matches!(opcode, 0x2 | 0x4)
                && (is_a64_addsub_imm(imm) || is_a64_addsub_imm(0u32.wrapping_sub(imm)))
            {
                let (eff_add, eff_imm) = if is_a64_addsub_imm(imm) {
                    (opcode == 0x4, imm)
                } else {
                    (opcode != 0x4, 0u32.wrapping_sub(imm))
                };
                let sr = get_src(out, 10, rn, *hot_w9, *hot_zero_mask);
                if sr == WZR {
                    let res = if eff_add { eff_imm } else { 0u32.wrapping_sub(eff_imm) };
                    if res == 0 && reg_map[rd as usize].is_none() {
                        commit(out, WZR, rd, hot_w9, hot_zero_mask);
                        return;
                    }
                    if res == 0 {
                        out.mov_w(d, WZR);
                    } else {
                        out.load_u32(d, res);
                    }
                } else if eff_imm != 0 {
                    if eff_add {
                        out.add_w_imm(d, sr, eff_imm);
                    } else {
                        out.sub_w_imm(d, sr, eff_imm);
                    }
                } else if d != sr {
                    out.mov_w(d, sr);
                }
            } else if matches!(opcode, 0x0 | 0x1 | 0xC) && is_a64_bitmask_imm32(imm) {
                let sr = get_src(out, 10, rn, *hot_w9, *hot_zero_mask);
                match opcode {
                    0x0 => out.and_w_imm(d, sr, imm),
                    0x1 => out.eor_w_imm(d, sr, imm),
                    _ => out.orr_w_imm(d, sr, imm),
                }
            } else if opcode == 0xE && is_a64_bitmask_imm32(!imm) {
                let sr = get_src(out, 10, rn, *hot_w9, *hot_zero_mask);
                out.and_w_imm(d, sr, !imm);
            } else {
                let sr = get_src(out, 10, rn, *hot_w9, *hot_zero_mask);
                out.load_u32(11, imm);
                match opcode {
                    0x0 => out.and_w(d, sr, 11),
                    0x1 => out.eor_w(d, sr, 11),
                    0x2 => out.sub_w(d, sr, 11),
                    0x3 => out.sub_w(d, 11, sr),
                    0x4 => out.add_w(d, sr, 11),
                    0xC => out.orr_w(d, sr, 11),
                    _ => out.bic_w(d, sr, 11),
                }
            }
            commit(out, d, rd, hot_w9, hot_zero_mask);
        }
        InitItem::DpReg { opcode, rd, rn, rm, stype, amount } => {
            let d = reg_map[rd as usize].map_or(9u32, |h| h as u32);
            let rm_s = get_src(out, 11, rm, *hot_w9, *hot_zero_mask);
            let (op2, has_shift, eff_amt) = if amount == 0 && stype == 1 {
                (WZR, false, 0u32)
            } else if amount == 0 && stype == 2 {
                (rm_s, true, 31u32)
            } else if amount == 0 {
                (rm_s, false, 0u32)
            } else {
                (rm_s, true, amount)
            };
            let sh = shift_from_u32(stype);
            if opcode == 0xD {
                if !has_shift {
                    if reg_map[rd as usize].is_some() {
                        if d != op2 {
                            out.mov_w(d, op2);
                        }
                        commit(out, d, rd, hot_w9, hot_zero_mask);
                    } else {
                        commit(out, op2, rd, hot_w9, hot_zero_mask);
                    }
                } else {
                    match stype {
                        0 => out.lsl_w_imm(d, op2, eff_amt),
                        1 => out.lsr_w_imm(d, op2, eff_amt),
                        2 => out.asr_w_imm(d, op2, eff_amt),
                        _ => out.ror_w_imm(d, op2, eff_amt),
                    }
                    commit(out, d, rd, hot_w9, hot_zero_mask);
                }
                return;
            }
            if opcode == 0xF {
                if has_shift {
                    out.mvn_w_sh(d, op2, sh, eff_amt);
                } else {
                    out.mvn_w(d, op2);
                }
                commit(out, d, rd, hot_w9, hot_zero_mask);
                return;
            }
            let rn_s = get_src(out, 10, rn, *hot_w9, *hot_zero_mask);
            if opcode == 0x3 {
                let op2_v = if has_shift {
                    match stype {
                        0 => out.lsl_w_imm(11, op2, eff_amt),
                        1 => out.lsr_w_imm(11, op2, eff_amt),
                        2 => out.asr_w_imm(11, op2, eff_amt),
                        _ => out.ror_w_imm(11, op2, eff_amt),
                    }
                    11
                } else {
                    op2
                };
                out.sub_w(d, op2_v, rn_s);
            } else if has_shift && stype == 3 && matches!(opcode, 0x2 | 0x4) {
                out.ror_w_imm(11, op2, eff_amt);
                if opcode == 0x4 {
                    out.add_w(d, rn_s, 11);
                } else {
                    out.sub_w(d, rn_s, 11);
                }
            } else if has_shift {
                match opcode {
                    0x0 => out.and_w_sh(d, rn_s, op2, sh, eff_amt),
                    0x1 => out.eor_w_sh(d, rn_s, op2, sh, eff_amt),
                    0x2 => out.sub_w_sh(d, rn_s, op2, sh, eff_amt),
                    0x4 => out.add_w_sh(d, rn_s, op2, sh, eff_amt),
                    0xC => out.orr_w_sh(d, rn_s, op2, sh, eff_amt),
                    _ => out.bic_w_sh(d, rn_s, op2, sh, eff_amt),
                }
            } else {
                match opcode {
                    0x0 => out.and_w(d, rn_s, op2),
                    0x1 => out.eor_w(d, rn_s, op2),
                    0x2 => out.sub_w(d, rn_s, op2),
                    0x4 => out.add_w(d, rn_s, op2),
                    0xC => out.orr_w(d, rn_s, op2),
                    _ => out.bic_w(d, rn_s, op2),
                }
            }
            commit(out, d, rd, hot_w9, hot_zero_mask);
        }
        InitItem::Bfx { signed, rd, rm, lsb, width } => {
            let d = reg_map[rd as usize].map_or(9u32, |h| h as u32);
            let rm_s = get_src(out, 10, rm, *hot_w9, *hot_zero_mask);
            if signed {
                out.sbfx_w(d, rm_s, lsb, width);
            } else {
                out.ubfx_w(d, rm_s, lsb, width);
            }
            commit(out, d, rd, hot_w9, hot_zero_mask);
        }
        InitItem::Bfi { rd, rm, lsb, width } => {
            let d = reg_map[rd as usize].map_or(9u32, |h| h as u32);
            let mut rm_s = if rm == 15 { WZR } else { get_src(out, 11, rm, *hot_w9, *hot_zero_mask) };
            if reg_map[rd as usize].is_none() && *hot_w9 != Some(rd) {
                if rm_s == 9 {
                    out.mov_w(11, 9);
                    rm_s = 11;
                }
                if (*hot_zero_mask & (1u16 << rd)) != 0 {
                    out.mov_w(9, WZR);
                } else {
                    out.ldr_w(9, 21, OFF_STATE_R + (rd as u32) * 4);
                }
            }
            out.bfi_w(d, rm_s, lsb, width);
            commit(out, d, rd, hot_w9, hot_zero_mask);
        }
        InitItem::Mul { rd, rm, rs, ra } => {
            let d = reg_map[rd as usize].map_or(9u32, |h| h as u32);
            if let Some(ra_r) = ra {
                let (rm_s, rs_s, ra_s, clob_w9) = if *hot_w9 == Some(rm) {
                    (9u32, get_src(out, 10, rs, *hot_w9, *hot_zero_mask), get_src(out, 11, ra_r, *hot_w9, *hot_zero_mask), false)
                } else if *hot_w9 == Some(rs) {
                    (get_src(out, 10, rm, *hot_w9, *hot_zero_mask), 9u32, get_src(out, 11, ra_r, *hot_w9, *hot_zero_mask), false)
                } else {
                    let was_ra_w9 = *hot_w9 == Some(ra_r);
                    let ra_v = get_src(out, 9, ra_r, *hot_w9, *hot_zero_mask);
                    (
                        get_src(out, 10, rm, *hot_w9, *hot_zero_mask),
                        get_src(out, 11, rs, *hot_w9, *hot_zero_mask),
                        ra_v,
                        ra_v == 9 && !was_ra_w9,
                    )
                };
                if clob_w9 && d != 9 {
                    *hot_w9 = None;
                }
                out.madd_w(d, rm_s, rs_s, ra_s);
            } else {
                let rm_s = get_src(out, 10, rm, *hot_w9, *hot_zero_mask);
                let rs_s = get_src(out, 11, rs, *hot_w9, *hot_zero_mask);
                out.mul_w(d, rm_s, rs_s);
            }
            commit(out, d, rd, hot_w9, hot_zero_mask);
        }
        InitItem::VmovS { to_arm, rt, sn } => {
            if to_arm {
                let d = reg_map[rt as usize].map_or(9u32, |h| h as u32);
                if let Some(hs) = vfp_map[sn as usize] {
                    out.fmov_w_s(d, hs as u32);
                    commit(out, d, rt, hot_w9, hot_zero_mask);
                } else if (*hot_vfp_zero_mask & (1u32 << sn)) != 0 {
                    if reg_map[rt as usize].is_some() {
                        out.mov_w(d, WZR);
                        commit(out, d, rt, hot_w9, hot_zero_mask);
                    } else {
                        commit(out, WZR, rt, hot_w9, hot_zero_mask);
                    }
                } else if hot_vfp[0] == Some(sn) {
                    out.fmov_w_s(d, 0);
                    commit(out, d, rt, hot_w9, hot_zero_mask);
                } else if hot_vfp[1] == Some(sn) {
                    out.fmov_w_s(d, 1);
                    commit(out, d, rt, hot_w9, hot_zero_mask);
                } else {
                    out.ldr_w(d, guest_reg, OFF_GUEST_VFP + (sn as u32) * 4);
                    commit(out, d, rt, hot_w9, hot_zero_mask);
                }
            } else {
                let s = get_src(out, 10, rt, *hot_w9, *hot_zero_mask);
                if let Some(hs) = vfp_map[sn as usize] {
                    out.fmov_s_w(hs as u32, s);
                } else if s == WZR {
                    if hot_vfp[0] == Some(sn) {
                        hot_vfp[0] = None;
                    }
                    if hot_vfp[1] == Some(sn) {
                        hot_vfp[1] = None;
                    }
                    if !vfp_skip_store {
                        out.str_w(WZR, guest_reg, OFF_GUEST_VFP + (sn as u32) * 4);
                    }
                    *hot_vfp_zero_mask |= 1u32 << sn;
                } else {
                    *hot_vfp_zero_mask &= !(1u32 << sn);
                    if hot_vfp[1] == Some(sn) {
                        hot_vfp[1] = None;
                    }
                    if !vfp_skip_store {
                        out.str_w(s, guest_reg, OFF_GUEST_VFP + (sn as u32) * 4);
                    }
                    if vfp_use_s0 {
                        out.fmov_s_w(0, s);
                        hot_vfp[0] = Some(sn);
                    } else if hot_vfp[0] == Some(sn) {
                        hot_vfp[0] = None;
                    }
                }
            }
        }
        InitItem::VmovF32 { vd, vm } => {
            if vd == vm {
                return;
            }
            match (vfp_map[vd as usize], vfp_map[vm as usize]) {
                (Some(hd), Some(hm)) => {
                    if hd != hm {
                        out.fmov_s(hd as u32, hm as u32);
                    }
                }
                (Some(hd), None) => {
                    if (*hot_vfp_zero_mask & (1u32 << vm)) != 0 {
                        out.fmov_s_w(hd as u32, WZR);
                    } else if hot_vfp[0] == Some(vm) {
                        out.fmov_s(hd as u32, 0);
                    } else if hot_vfp[1] == Some(vm) {
                        out.fmov_s(hd as u32, 1);
                    } else {
                        out.ldr_s(hd as u32, guest_reg, OFF_GUEST_VFP + (vm as u32) * 4);
                    }
                }
                (None, Some(hm)) => {
                    *hot_vfp_zero_mask &= !(1u32 << vd);
                    if hot_vfp[0] == Some(vd) {
                        hot_vfp[0] = None;
                    }
                    if hot_vfp[1] == Some(vd) {
                        hot_vfp[1] = None;
                    }
                    if !vfp_skip_store {
                        out.str_s(hm as u32, guest_reg, OFF_GUEST_VFP + (vd as u32) * 4);
                    }
                }
                (None, None) => {
                    if (*hot_vfp_zero_mask & (1u32 << vm)) != 0 {
                        if hot_vfp[0] == Some(vd) {
                            hot_vfp[0] = None;
                        }
                        if hot_vfp[1] == Some(vd) {
                            hot_vfp[1] = None;
                        }
                        if !vfp_skip_store {
                            out.str_w(WZR, guest_reg, OFF_GUEST_VFP + (vd as u32) * 4);
                        }
                        *hot_vfp_zero_mask |= 1u32 << vd;
                    } else {
                        if hot_vfp[0] == Some(vm) {
                            // Value is already in s0.
                        } else if hot_vfp[1] == Some(vm) {
                            out.fmov_s(0, 1);
                        } else {
                            out.ldr_s(0, guest_reg, OFF_GUEST_VFP + (vm as u32) * 4);
                        }
                        *hot_vfp_zero_mask &= !(1u32 << vd);
                        if hot_vfp[1] == Some(vd) {
                            hot_vfp[1] = None;
                        }
                        if !vfp_skip_store {
                            out.str_s(0, guest_reg, OFF_GUEST_VFP + (vd as u32) * 4);
                        }
                        hot_vfp[0] = Some(vd);
                    }
                }
            }
        }
        InitItem::Vlit { vt, val, .. } => {
            if let Some(hv) = vfp_map[vt as usize] {
                if val == 0 {
                    out.fmov_s_w(hv as u32, WZR);
                } else if let Some(imm8) = encode_a64_fmov_s_imm(val) {
                    out.fmov_s_imm(hv as u32, imm8);
                } else {
                    out.load_u32(10, val);
                    out.fmov_s_w(hv as u32, 10);
                }
            } else if val == 0 {
                if hot_vfp[0] == Some(vt) {
                    hot_vfp[0] = None;
                }
                if hot_vfp[1] == Some(vt) {
                    hot_vfp[1] = None;
                }
                if !vfp_skip_store {
                    out.str_w(WZR, guest_reg, OFF_GUEST_VFP + (vt as u32) * 4);
                }
                *hot_vfp_zero_mask |= 1u32 << vt;
            } else {
                *hot_vfp_zero_mask &= !(1u32 << vt);
                if hot_vfp[1] == Some(vt) {
                    hot_vfp[1] = None;
                }
                if vfp_use_s0 {
                    if let Some(imm8) = encode_a64_fmov_s_imm(val) {
                        out.fmov_s_imm(0, imm8);
                        if !vfp_skip_store {
                            out.str_s(0, guest_reg, OFF_GUEST_VFP + (vt as u32) * 4);
                        }
                        hot_vfp[0] = Some(vt);
                    } else {
                        out.load_u32(10, val);
                        if !vfp_skip_store {
                            out.str_w(10, guest_reg, OFF_GUEST_VFP + (vt as u32) * 4);
                        }
                        out.fmov_s_w(0, 10);
                        hot_vfp[0] = Some(vt);
                    }
                } else {
                    out.load_u32(10, val);
                    if !vfp_skip_store {
                        out.str_w(10, guest_reg, OFF_GUEST_VFP + (vt as u32) * 4);
                    }
                    if hot_vfp[0] == Some(vt) {
                        hot_vfp[0] = None;
                    }
                }
            }
        }
        _ => unreachable!(),
    }
}

struct SplitCopyGroup {
    consumed: usize,
    rn: u8,
    rd: u8,
    all_mask: u32,
    ldms: Vec<(u32, u32, u32, bool)>, // (raw, pc, mask, wb)
    stms: Vec<(u32, u32, u32, bool)>, // (raw, pc, mask, wb)
    side_op: Option<(u32, u32)>,      // optional pure unconditional ADD/SUB/ADDS/SUBS #imm
    bytes: u32,
    src_adv: u32,
    dst_adv: u32,
}

struct SplitBlockCopyMatch {
    consumed: usize,
    rn: u8,
    rd: u8,
    groups: Vec<SplitCopyGroup>,
    span: u32,
    src_advance: u32,
    dst_advance: u32,
}

#[inline]
fn decode_split_side_addsub_imm(raw: u32) -> Option<(bool, bool, u8, u8, u32)> {
    if (raw >> 28) != 0xE || ((raw >> 25) & 7) != 1 {
        return None;
    }
    let op = (raw >> 21) & 0xF;
    if op != 0x2 && op != 0x4 {
        return None;
    }
    let is_add = op == 0x4;
    let sets_flags = (raw & (1 << 20)) != 0;
    let s_rn = ((raw >> 16) & 0xF) as u8;
    let s_rd = ((raw >> 12) & 0xF) as u8;
    if s_rn >= 15 || s_rd >= 15 {
        return None;
    }
    let imm = (raw & 0xFF).rotate_right(((raw >> 8) & 0xF) * 2);
    if !is_a64_addsub_imm(imm) {
        return None;
    }
    Some((is_add, sets_flags, s_rd, s_rn, imm))
}

/// BE3: Match a split multi-`LDMIA` (+ optional `PLD` / pure `ADD/SUB/ADDS/SUBS #imm`)
/// + matching multi-`STMIA` copy group (e.g. `memcpy` aligned 32 B loop and unrolled copies).
fn match_one_split_group(insns: &[IrInsn], start: usize, limit: usize) -> Option<SplitCopyGroup> {
    if start + 3 >= limit {
        return None;
    }
    let raw0 = insns[start].raw;
    if (raw0 & 0xFFD0_0000) != 0xE890_0000 || (raw0 & (1 << 21)) == 0 {
        return None;
    }
    let rn = ((raw0 >> 16) & 0xF) as u8;
    let mask0 = raw0 & 0xFFFF;
    if rn >= 15 || mask0 == 0 || (mask0 & ((1 << 15) | (1 << rn))) != 0 {
        return None;
    }
    let mut all_mask = mask0;
    let mut ldms = vec![(raw0, insns[start].pc, mask0, true)];
    let mut bytes = mask0.count_ones() * 4;
    let mut src_adv = bytes;
    let mut idx = start + 1;
    let mut last_ld_wb = true;

    while idx < limit && ldms.len() < 4 && last_ld_wb {
        let mut peek = idx;
        while peek < limit && is_prefetch(insns[peek].raw) {
            peek += 1;
        }
        if peek >= limit {
            break;
        }
        let r = insns[peek].raw;
        if (r & 0xFFD0_0000) != 0xE890_0000 {
            break;
        }
        let r_rn = ((r >> 16) & 0xF) as u8;
        let m = r & 0xFFFF;
        let wb = (r & (1 << 21)) != 0;
        if r_rn != rn || m == 0 || (m & ((1 << 15) | (1 << rn))) != 0 || (all_mask & m) != 0 {
            break;
        }
        let m_bytes = m.count_ones() * 4;
        if bytes + m_bytes > 256 {
            break;
        }
        all_mask |= m;
        bytes += m_bytes;
        if wb {
            src_adv += m_bytes;
        }
        ldms.push((r, insns[peek].pc, m, wb));
        last_ld_wb = wb;
        idx = peek + 1;
    }
    if ldms.len() < 2 {
        return None;
    }

    // Optional gap: prefetch NOPs + at most one pure ADD/SUB/ADDS/SUBS #imm not touching rn or all_mask.
    let mut side_op: Option<(u32, u32)> = None;
    let mut side_regs: Option<(u8, u8)> = None;
    while idx < limit {
        let r = insns[idx].raw;
        if is_prefetch(r) {
            idx += 1;
            continue;
        }
        if side_op.is_none() {
            if let Some((_, _, s_rd, s_rn, _)) = decode_split_side_addsub_imm(r) {
                if s_rd != rn
                    && s_rn != rn
                    && (all_mask & ((1u32 << s_rd) | (1u32 << s_rn))) == 0
                {
                    side_op = Some((r, insns[idx].pc));
                    side_regs = Some((s_rd, s_rn));
                    idx += 1;
                    continue;
                }
            }
        }
        break;
    }

    // Match the exact corresponding sequence of `STMIA`s.
    let mut stms = Vec::with_capacity(ldms.len());
    let mut rd_opt: Option<u8> = None;
    let mut dst_adv = 0u32;
    for (k, &(_, _, exp_mask, _)) in ldms.iter().enumerate() {
        while idx < limit && is_prefetch(insns[idx].raw) {
            idx += 1;
        }
        if idx >= limit {
            return None;
        }
        let r = insns[idx].raw;
        if (r & 0xFFD0_0000) != 0xE880_0000 || (r & 0xFFFF) != exp_mask {
            return None;
        }
        let cur_rd = ((r >> 16) & 0xF) as u8;
        let wb = (r & (1 << 21)) != 0;
        if k + 1 < ldms.len() && !wb {
            return None;
        }
        if let Some(prev_rd) = rd_opt {
            if cur_rd != prev_rd {
                return None;
            }
        } else {
            if cur_rd >= 15 || cur_rd == rn || (all_mask & (1 << cur_rd)) != 0 {
                return None;
            }
            if let Some((s_rd, s_rn)) = side_regs {
                if cur_rd == s_rd || cur_rd == s_rn {
                    return None;
                }
            }
            rd_opt = Some(cur_rd);
        }
        if wb {
            dst_adv += exp_mask.count_ones() * 4;
        }
        stms.push((r, insns[idx].pc, exp_mask, wb));
        idx += 1;
    }

    Some(SplitCopyGroup {
        consumed: idx - start,
        rn,
        rd: rd_opt?,
        all_mask,
        ldms,
        stms,
        side_op,
        bytes,
        src_adv,
        dst_adv,
    })
}

fn match_split_block_copy(insns: &[IrInsn], start: usize, limit: usize) -> Option<SplitBlockCopyMatch> {
    let g0 = match_one_split_group(insns, start, limit)?;
    let rn = g0.rn;
    let rd = g0.rd;
    let all_mask = g0.all_mask;
    let can_chain = g0.side_op.is_none() && g0.src_adv == g0.bytes && g0.dst_adv == g0.bytes;
    let mut span = g0.bytes;
    let mut src_advance = g0.src_adv;
    let mut dst_advance = g0.dst_adv;
    let mut idx = start + g0.consumed;
    let mut groups = vec![g0];

    if can_chain {
        while idx < limit && groups.len() < 8 {
            let Some(gk) = match_one_split_group(insns, idx, limit) else { break };
            if gk.rn != rn
                || gk.rd != rd
                || gk.side_op.is_some()
                || gk.all_mask != all_mask
                || span + gk.bytes > 256
            {
                break;
            }
            let cont = gk.src_adv == gk.bytes && gk.dst_adv == gk.bytes;
            span += gk.bytes;
            src_advance += gk.src_adv;
            dst_advance += gk.dst_adv;
            idx += gk.consumed;
            groups.push(gk);
            if !cont {
                break;
            }
        }
    }

    Some(SplitBlockCopyMatch {
        consumed: idx - start,
        rn,
        rd,
        groups,
        span,
        src_advance,
        dst_advance,
    })
}

/// BC1 + BE3: Match a coalescable `LDMIA+STMIA`, split multi-`LDMIA+STMIA`, or `VLDMIA+VSTMIA`
/// block-copy run starting at `start`.
/// Returns `Some((consumed, rn, rd, span, src_advance, dst_advance))` on match.
pub(crate) fn match_block_copy_meta(
    insns: &[IrInsn],
    start: usize,
    limit: usize,
) -> Option<(usize, u8, u8, u32, u32, u32)> {
    if let Some(res) = match_single_pair_block_copy_meta(insns, start, limit) {
        return Some(res);
    }
    match_split_block_copy(insns, start, limit)
        .map(|m| (m.consumed, m.rn, m.rd, m.span, m.src_advance, m.dst_advance))
}

fn match_single_pair_block_copy_meta(
    insns: &[IrInsn],
    start: usize,
    limit: usize,
) -> Option<(usize, u8, u8, u32, u32, u32)> {
    if start + 1 >= limit {
        return None;
    }
    let raw0 = insns[start].raw;
    let raw1 = insns[start + 1].raw;
    let rn: u8;
    let rd: u8;
    let words: usize;

    if (raw0 & 0xFFD0_0000) == 0xE890_0000 && (raw1 & 0xFFD0_0000) == 0xE880_0000 {
        let reg_mask = raw0 & 0xFFFF;
        if (raw1 & 0xFFFF) != reg_mask || reg_mask == 0 || (reg_mask & (1 << 15)) != 0 {
            return None;
        }
        rn = ((raw0 >> 16) & 0xF) as u8;
        rd = ((raw1 >> 16) & 0xF) as u8;
        if rn == rd || rn == 15 || rd == 15 {
            return None;
        }
        if (reg_mask & (1 << rn)) != 0 || (reg_mask & (1 << rd)) != 0 {
            return None;
        }
        let cnt = (reg_mask & 0x7FFF).count_ones() as usize;
        if cnt < 2 {
            return None;
        }
        words = cnt;
    } else if (raw0 & 0xFF90_0E00) == 0xEC90_0A00 && (raw1 & 0xFF90_0E00) == 0xEC80_0A00 {
        let is_64 = (raw0 & (1 << 8)) != 0;
        if is_64 != ((raw1 & (1 << 8)) != 0) {
            return None;
        }
        if is_64 && ((raw0 & (1 << 22)) != 0 || (raw0 & 1) != 0) {
            return None;
        }
        rn = ((raw0 >> 16) & 0xF) as u8;
        rd = ((raw1 >> 16) & 0xF) as u8;
        if rn == rd || rn == 15 || rd == 15 {
            return None;
        }
        if (raw1 & 0xFFC0_FFFF) != (raw0 & 0xFFC0_FFFF) {
            return None;
        }
        words = if is_64 { (raw0 & 0xFE) as usize } else { (raw0 & 0xFF) as usize };
        let first_lane = if is_64 {
            (((raw0 >> 12) & 0xF) * 2) as usize
        } else {
            ((((raw0 >> 12) & 0xF) * 2) + ((raw0 >> 22) & 1)) as usize
        };
        if words < 2 || first_lane + words > 32 {
            return None;
        }
    } else {
        return None;
    }

    let chunk_bytes = (words * 4) as u32;
    if chunk_bytes > 256 {
        return None;
    }
    let ld_wb0 = (raw0 & (1 << 21)) != 0;
    let st_wb0 = (raw1 & (1 << 21)) != 0;
    let mut n_pairs = 1usize;
    let mut src_wb_cnt = u32::from(ld_wb0);
    let mut dst_wb_cnt = u32::from(st_wb0);
    if ld_wb0 && st_wb0 {
        let ld_base = raw0 & !(1 << 21);
        let st_base = raw1 & !(1 << 21);
        let mut idx = start + 2;
        while idx + 1 < limit
            && n_pairs < 8
            && ((n_pairs + 1) as u32) * chunk_bytes <= 256
        {
            let rk0 = insns[idx].raw;
            let rk1 = insns[idx + 1].raw;
            if (rk0 & !(1 << 21)) != ld_base || (rk1 & !(1 << 21)) != st_base {
                break;
            }
            let lwb = (rk0 & (1 << 21)) != 0;
            let swb = (rk1 & (1 << 21)) != 0;
            n_pairs += 1;
            src_wb_cnt += u32::from(lwb);
            dst_wb_cnt += u32::from(swb);
            idx += 2;
            if !(lwb && swb) {
                break;
            }
        }
    }
    Some((
        n_pairs * 2,
        rn,
        rd,
        (n_pairs as u32) * chunk_bytes,
        src_wb_cnt * chunk_bytes,
        dst_wb_cnt * chunk_bytes,
    ))
}

/// BG2b: Pipelined single-block copy self-loop (`STMIA rd!, ...; [SUBS/ADDS]; STMIA rd!, ...;
/// LDMIA<cc> rn!, ...; B<cc> self`), e.g. Nintendo CTR SDK aligned 32 B `memcpy` (`0x0028F0B8`).
#[derive(Clone)]
pub(crate) struct PipelinedCopyLoop {
    pub rd: u8,
    pub rn: u8,
    pub lcond: u32,
    pub r_first: u8,
    pub span: u32, // 16 or 32 bytes
    pub stms: Vec<(u32, u32, u32)>, // (raw, pc, mask)
    pub ldms: Vec<(u32, u32, u32)>, // (raw, pc, mask)
    pub side_op: (u32, u32),        // (raw, pc) pure flag-setting ADD/SUB #imm
    pub side_after_stm_idx: usize,  // 1..=stms.len()
}

/// BG2b: Match a software-pipelined single-block self-loop where unconditional `STMIA rd!`
/// writes 16 or 32 contiguous guest GPR bytes, a single pure flag-setting `ADDS/SUBS #imm`
/// updates the loop counter, conditional `LDMIA<cc> rn!` reloads the exact same contiguous
/// guest GPR range, and terminal `B<cc> bpc` loops back under the same predicate `<cc>`.
pub(crate) fn match_pipelined_copy_loop(insns: &[IrInsn], bpc: u32) -> Option<PipelinedCopyLoop> {
    let n = insns.len();
    if n < 4 {
        return None;
    }
    let last = insns[n - 1];
    let lcond = (last.raw >> 28) & 0xF;
    if lcond >= 0xE
        || (last.raw & 0x0F00_0000) != 0x0A00_0000
        || branch_target(last.pc, last.raw) != bpc
    {
        return None;
    }
    let n_body = n - 1;
    let mut idx = 0usize;
    while idx < n_body && is_prefetch(insns[idx].raw) {
        idx += 1;
    }
    if idx >= n_body {
        return None;
    }
    // Phase 1: 1..=4 unconditional writeback `STMIA rd!, {m}` + optional PLD + at most one pure ADDS/SUBS #imm.
    let mut rd_opt: Option<u8> = None;
    let mut stm_mask = 0u32;
    let mut stm_regs: Vec<u8> = Vec::with_capacity(8);
    let mut stms: Vec<(u32, u32, u32)> = Vec::with_capacity(4);
    let mut side_op: Option<(u32, u32)> = None;
    let mut side_regs: Option<(u8, u8)> = None;
    let mut side_after_stm_idx = 0usize;

    while idx < n_body {
        let r = insns[idx].raw;
        if is_prefetch(r) {
            idx += 1;
            continue;
        }
        if (r & 0xFFD0_0000) == 0xE880_0000 && (r & (1 << 21)) != 0 && stms.len() < 4 {
            let cur_rd = ((r >> 16) & 0xF) as u8;
            let mask = r & 0xFFFF;
            if cur_rd >= 15 || mask == 0 || (mask & ((1 << 15) | (1 << cur_rd))) != 0 || (stm_mask & mask) != 0 {
                return None;
            }
            if let Some(prev_rd) = rd_opt {
                if cur_rd != prev_rd {
                    return None;
                }
            } else {
                rd_opt = Some(cur_rd);
            }
            if let Some((s_rd, s_rn)) = side_regs {
                if (mask & ((1 << s_rd) | (1 << s_rn))) != 0 {
                    return None;
                }
            }
            stm_mask |= mask;
            for reg in 0..15u8 {
                if (mask & (1 << reg)) != 0 {
                    stm_regs.push(reg);
                }
            }
            stms.push((r, insns[idx].pc, mask));
            idx += 1;
            continue;
        }
        if side_op.is_none() && !stms.is_empty() {
            if let Some((_, sets_flags, s_rd, s_rn, _)) = decode_split_side_addsub_imm(r) {
                let cur_rd = rd_opt?;
                if sets_flags
                    && s_rd != cur_rd
                    && s_rn != cur_rd
                    && (stm_mask & ((1u32 << s_rd) | (1u32 << s_rn))) == 0
                {
                    side_op = Some((r, insns[idx].pc));
                    side_regs = Some((s_rd, s_rn));
                    side_after_stm_idx = stms.len();
                    idx += 1;
                    continue;
                }
            }
        }
        break;
    }

    let rd = rd_opt?;
    let (s_raw, s_pc) = side_op?;
    let (s_rd, s_rn) = side_regs?;
    let span = (stm_regs.len() as u32) * 4;
    if stms.is_empty() || !matches!(span, 16 | 32) {
        return None;
    }
    // Require strictly contiguous guest GPRs `r_first .. r_first + words` so entry/exit
    // pack/unpack to `(q0[, q1])` is a 2-instruction `ldur/stur q` directly on `[x21]`.
    let r_first = stm_regs[0];
    if (r_first as usize) + stm_regs.len() > 15 {
        return None;
    }
    for (k, &reg) in stm_regs.iter().enumerate() {
        if reg != r_first + (k as u8) {
            return None;
        }
    }

    // Phase 2: 1..=4 conditional writeback `LDMIA<cc> rn!, {l}` with `<cc> == lcond` and exact same reg order.
    let mut rn_opt: Option<u8> = None;
    let mut ldm_mask = 0u32;
    let mut ldm_regs: Vec<u8> = Vec::with_capacity(8);
    let mut ldms: Vec<(u32, u32, u32)> = Vec::with_capacity(4);
    while idx < n_body {
        let r = insns[idx].raw;
        if is_prefetch(r) {
            idx += 1;
            continue;
        }
        if (r >> 28) == lcond && (r & 0x0FD0_0000) == 0x0890_0000 && (r & (1 << 21)) != 0 && ldms.len() < 4 {
            let cur_rn = ((r >> 16) & 0xF) as u8;
            let mask = r & 0xFFFF;
            if cur_rn >= 15
                || cur_rn == rd
                || cur_rn == s_rd
                || cur_rn == s_rn
                || mask == 0
                || (mask & ((1 << 15) | (1 << cur_rn))) != 0
                || (ldm_mask & mask) != 0
            {
                return None;
            }
            if let Some(prev_rn) = rn_opt {
                if cur_rn != prev_rn {
                    return None;
                }
            } else {
                rn_opt = Some(cur_rn);
            }
            ldm_mask |= mask;
            for reg in 0..15u8 {
                if (mask & (1 << reg)) != 0 {
                    ldm_regs.push(reg);
                }
            }
            ldms.push((r, insns[idx].pc, mask));
            idx += 1;
            continue;
        }
        return None;
    }
    let rn = rn_opt?;
    if ldms.is_empty() || ldm_regs != stm_regs {
        return None;
    }

    Some(PipelinedCopyLoop {
        rd,
        rn,
        lcond,
        r_first,
        span,
        stms,
        ldms,
        side_op: (s_raw, s_pc),
        side_after_stm_idx,
    })
}

impl<'a, 'b> FnEmitter<'a, 'b> {
    /// BG2b: Emit a software-pipelined 16B/32B streaming copy self-loop keeping the live
    /// payload register-resident in `(q0[, q1])` across back-edges and streaming both
    /// `wcache (fp_c, ptr_c, w17)` and `rcache (x15, w16)` with `.cold` 4 KiB page reseeds.
    pub(crate) fn emit_pipelined_copy_body(
        &mut self,
        block: &IrBlock,
        pcl: &PipelinedCopyLoop,
        blk_lbl: LabelId,
        blim_lbl: LabelId,
        live_out_flags: u8,
    ) {
        let greg = self.guest_base_reg();
        let rd = pcl.rd;
        let rn = pcl.rn;
        let span = pcl.span;
        let total_words = span / 4;
        let r_first = pcl.r_first;
        let base_off = (OFF_STATE_R + (r_first as u32) * 4) as i32;
        let (s_raw, _s_pc) = pcl.side_op;
        let (is_add, _sets_flags, s_rd, s_rn, imm) = decode_split_side_addsub_imm(s_raw).unwrap();
        let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
        let ptr_c = self.plan.wcache_ptr_reg.unwrap() as u32;
        let reg_map = self.plan.reg_map;
        let promoted_payload: Vec<(u8, u8)> = (r_first..r_first + (total_words as u8))
            .filter_map(|r| reg_map[r as usize].map(|h| (r, h)))
            .collect();

        self.clear_mem_caches();
        self.clear_recent();
        let had_w8 = self.w8_has_fpscr_bad;
        self.emit_materialize_nzcv();
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;
        if !self.x3_gen_valid {
            self.hot().ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
            self.x3_gen_valid = true;
        }

        // Entry once per loop invocation / cold resume: pack guest payload regs into (q0[, q1]).
        Self::emit_paired_gpr_ops(&mut self.scratch.body, &promoted_payload, false);
        self.hot().ldur_q(0, 21, base_off);
        if span == 32 {
            self.hot().ldur_q(1, 21, base_off + 16);
        }

        let loop_inner_body = self.new_label();
        let reseed_dst_lbl = self.new_label();
        let dst_ok_lbl = self.new_label();
        let exit_flush_lbl = self.new_label();
        let exit_done_lbl = self.new_label();
        let reseed_src_lbl = self.new_label();
        let src_ok_lbl = self.new_label();
        let blim_flush_lbl = self.new_label();
        let slow_stm_lbl = self.new_label();
        let slow_ldm_lbl = self.new_label();
        let slow_ldms_entry_lbl = self.new_label();
        let slow_exit_lbl = self.new_label();
        let fail_lbl = self.new_label();

        self.hot().bind(loop_inner_body);

        // 1. Streaming write-cache bounds check & 16B/32B post-indexed store from (q0[, q1]).
        // CC1: `range_gen` / `page->write_generation` is stamped once per 4 KiB page inside
        // `reseed_dst_lbl` (first entry + every page cross / slow fallback), eliminating 4 hot
        // insns and 2 memory stores per 16B/32B chunk, and post-index folds `add ptr_c, #span`.
        self.hot().cmp_w_imm(17, 4096 - span);
        self.emit_cold_b(CC_HI, reseed_dst_lbl);
        self.hot().bind(dst_ok_lbl);
        if span == 32 {
            self.hot().stp_q_post(0, 1, ptr_c, 32);
        } else {
            self.hot().str_q_post(0, ptr_c, 16);
        }
        if let Some(h) = reg_map[rd as usize] {
            self.hot().add_w_imm(h as u32, h as u32, span);
        } else {
            self.hot().ldr_w(9, 21, OFF_STATE_R + (rd as u32) * 4);
            self.hot().add_w_imm(9, 9, span);
            self.hot().str_w(9, 21, OFF_STATE_R + (rd as u32) * 4);
        }
        self.hot().add_w_imm(17, 17, span);

        // 2. Flag-setting loop counter update (`SUBS/ADDS s_rd, s_rn, #imm`) + fused exit branch!
        let s_rn_w = if let Some(h) = reg_map[s_rn as usize] {
            h as u32
        } else {
            self.hot().ldr_w(9, 21, OFF_STATE_R + (s_rn as u32) * 4);
            9u32
        };
        let s_rd_w = reg_map[s_rd as usize].map_or(9u32, |h| h as u32);
        if is_add {
            self.hot().adds_w_imm(s_rd_w, s_rn_w, imm);
        } else {
            self.hot().subs_w_imm(s_rd_w, s_rn_w, imm);
        }
        if reg_map[s_rd as usize].is_none() {
            self.hot().str_w(s_rd_w, 21, OFF_STATE_R + (s_rd as u32) * 4);
        }
        self.hot().b_cond_lbl(invert_cond(pcl.lcond), exit_flush_lbl);

        // 3. Streaming read-cache bounds check & 16B/32B post-indexed load into (q0[, q1]).
        self.hot().cmp_w_imm(16, 4096 - span);
        self.emit_cold_b(CC_HI, reseed_src_lbl);
        self.hot().bind(src_ok_lbl);
        if span == 32 {
            self.hot().ldp_q_post(0, 1, 15, 32);
        } else {
            self.hot().ldr_q_post(0, 15, 16);
        }
        if let Some(h) = reg_map[rn as usize] {
            self.hot().add_w_imm(h as u32, h as u32, span);
        } else {
            self.hot().ldr_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
            self.hot().add_w_imm(9, 9, span);
            self.hot().str_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
        }
        self.hot().add_w_imm(16, 16, span);

        // 4. Exact per-iteration block-limit check + unconditional back-edge.
        self.emit_cold_cbz(0, 4, blim_flush_lbl);
        self.hot().sub_w_imm(4, 4, 1);
        self.hot().b_lbl(loop_inner_body);

        // 5. Loop exit (runs ONCE): materialize flags if live + unpack (q0[, q1]) to guest regs.
        self.hot().bind(exit_flush_lbl);
        if self.uses_flags && (self.ctx.cfg.block_entry_hooks || live_out_flags != 0) {
            self.hot().mrs_nzcv(24);
            self.touched_w24 = true;
        }
        self.hot().stur_q(0, 21, base_off);
        if span == 32 {
            self.hot().stur_q(1, 21, base_off + 16);
        }
        Self::emit_paired_gpr_ops(&mut self.scratch.body, &promoted_payload, true);
        self.hot().bind(exit_done_lbl);

        if self.uses_flags {
            self.flags_dirty_in_block = true;
        }
        if !self.hoist_x3_gen {
            self.x3_gen_valid = false;
        }
        self.clear_recent();
        self.clear_mem_caches();
        if self.in_cond_depth == 0 {
            // CQ-3: Export live streaming `rcache (rn, 0)` and stamped `wcache (rd, 0)` into the
            // post-loop tail block (slow paths poison `w16 = w17 = 0x2000`; `4096` misses cleanly).
            if self.plan.needs_mem_reads {
                self.rcache = Some((rn, 0));
            }
            if self.plan.wcache_fp_reg.is_some() {
                self.wcache = Some((rd, 0));
                self.wcache_gen_stamped = true;
            }
        }

        let fallthrough_pc = block.insns.last().unwrap().pc.wrapping_add(4);
        self.emit_goto_or_branch(fallthrough_pc);

        // --- Cold paths ---
        // (a) Fast `.cold` write-page reseed + per-page `write_generation` stamp
        // (preserves q0, q1, x15, w16, w4).
        self.scratch.cold.bind(reseed_dst_lbl);
        let dst_w = if let Some(h) = reg_map[rd as usize] {
            h as u32
        } else {
            self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (rd as u32) * 4);
            9u32
        };
        self.scratch.cold.lsr_w_imm(11, dst_w, 20);
        self.scratch.cold.ldr_x_reg_lsl3(fp_c, 22, 11);
        self.scratch.cold.and_w_imm(17, dst_w, 0xFFF);
        self.scratch.cold.cmp_w_imm(17, 4096 - span);
        self.scratch.cold.ccmp_x_imm(fp_c, 0, 4, CC_LS);
        self.emit_cold_b_to_cold(CC_EQ, slow_stm_lbl);
        self.scratch.cold.ubfx_x(11, dst_w, 12, 8);
        self.scratch.cold.add_x_lsl(fp_c, fp_c, 11, 5);
        self.scratch.cold.ldr_x(12, fp_c, 8);
        Self::append_cold_cbz_to(&mut self.scratch.cold, self.obj, self.small_function, 1, 12, slow_stm_lbl);
        self.scratch.cold.add_x_uxtw(ptr_c, 12, 17, 0);
        self.scratch.cold.add_x_imm(3, 3, 1);
        self.scratch.cold.stur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
        self.scratch.cold.str_x(3, fp_c, 16);
        self.scratch.cold.b_lbl(dst_ok_lbl);

        // (c) Fast `.cold` read-page reseed (preserves q0, q1, fp_c, ptr_c, w17, x3, w4)
        self.scratch.cold.bind(reseed_src_lbl);
        let src_w = if let Some(h) = reg_map[rn as usize] {
            h as u32
        } else {
            self.scratch.cold.ldr_w(13, 21, OFF_STATE_R + (rn as u32) * 4);
            13u32
        };
        if let Some(rt) = self.plan.rtab_reg {
            self.scratch.cold.lsr_w_imm(10, src_w, 12);
            self.scratch.cold.and_w_imm(16, src_w, 0xFFF);
            self.scratch.cold.ldr_x_reg_lsl3(11, rt as u32, 10);
        } else {
            self.scratch.cold.ldur_x(9, 22, OFF_MEM_REL_FLAT_READ);
            self.scratch.cold.lsr_w_imm(10, src_w, 12);
            self.scratch.cold.and_w_imm(16, src_w, 0xFFF);
            self.scratch.cold.ldr_x_reg_lsl3(11, 9, 10);
        }
        self.scratch.cold.cmp_w_imm(16, 4096 - span);
        if self.is_abi_v4() {
            self.scratch.cold.ccmp_x_imm(11, 1, 4, CC_LS);
            self.emit_cold_b_to_cold(CC_LS, slow_ldm_lbl);
            self.scratch.cold.bic_x_imm(11, 11, 1);
        } else {
            self.scratch.cold.ccmp_x_imm(11, 0, 4, CC_LS);
            self.emit_cold_b_to_cold(CC_EQ, slow_ldm_lbl);
        }
        self.scratch.cold.add_x_uxtw(15, 11, src_w, 0);
        self.scratch.cold.b_lbl(src_ok_lbl);

        // Helper closure: recompute exact bit-for-bit w24 NZCV from post-side_op state in `.cold`.
        let emit_recompute_w24_cold = |this: &mut Self, from_state_mem: bool| {
            if !this.uses_flags {
                return;
            }
            if from_state_mem {
                if s_rd == s_rn {
                    this.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (s_rd as u32) * 4);
                    if is_add {
                        this.scratch.cold.sub_w_imm(9, 9, imm);
                        this.scratch.cold.adds_w_imm(WZR, 9, imm);
                    } else {
                        this.scratch.cold.add_w_imm(9, 9, imm);
                        this.scratch.cold.subs_w_imm(WZR, 9, imm);
                    }
                } else {
                    this.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (s_rn as u32) * 4);
                    if is_add {
                        this.scratch.cold.adds_w_imm(WZR, 9, imm);
                    } else {
                        this.scratch.cold.subs_w_imm(WZR, 9, imm);
                    }
                }
            } else if s_rd == s_rn {
                let cur = if let Some(h) = reg_map[s_rd as usize] {
                    h as u32
                } else {
                    this.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (s_rd as u32) * 4);
                    9u32
                };
                if is_add {
                    this.scratch.cold.sub_w_imm(9, cur, imm);
                    this.scratch.cold.adds_w_imm(WZR, 9, imm);
                } else {
                    this.scratch.cold.add_w_imm(9, cur, imm);
                    this.scratch.cold.subs_w_imm(WZR, 9, imm);
                }
            } else {
                let cur = if let Some(h) = reg_map[s_rn as usize] {
                    h as u32
                } else {
                    this.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (s_rn as u32) * 4);
                    9u32
                };
                if is_add {
                    this.scratch.cold.adds_w_imm(WZR, cur, imm);
                } else {
                    this.scratch.cold.subs_w_imm(WZR, cur, imm);
                }
            }
            this.scratch.cold.mrs_nzcv(24);
            this.touched_w24 = true;
        };

        // (d) Block-limit exit from inner loop: flush (q0[, q1]) + reload promoted payload regs + recompute w24.
        self.scratch.cold.bind(blim_flush_lbl);
        self.scratch.cold.stur_q(0, 21, base_off);
        if span == 32 {
            self.scratch.cold.stur_q(1, 21, base_off + 16);
        }
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &promoted_payload, true);
        emit_recompute_w24_cold(self, false);
        self.scratch.cold.b_lbl(blim_lbl);

        // (e) Cold slow paths for page-straddling / unmapped STM or LDM (exact architectural order).
        let gpr_f = self.flush_promoted_gpr_items(self.written_promoted_gprs);
        let vfp_f = self.flush_promoted_vfp_items(self.written_promoted_vfp);
        let gpr_r = self.reload_promoted_gpr_items(0x7FFF);
        let vfp_r = self.flush_promoted_vfp_items(0xFFFF_FFFF);
        let _ = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Stm);
        let _ = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Ldm);
        self.epi_reached = true;
        let fault_epi = self.epi_lbl;

        self.scratch.cold.bind(slow_stm_lbl);
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_f, false);
        // Authoritative live payload from (q0[, q1]) overwrites any stale promoted payload reg in [x21].
        self.scratch.cold.stur_q(0, 21, base_off);
        if span == 32 {
            self.scratch.cold.stur_q(1, 21, base_off + 16);
        }
        Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_f, false, greg);
        for (k, &(_, st_pc, mask)) in pcl.stms.iter().enumerate() {
            self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rd as u32) * 4);
            self.scratch.cold.mov_w(14, 1);
            self.scratch.cold.load_u32(2, mask);
            self.append_shard_mem_call(ShardHelper::Stm, st_pc, false);
            self.emit_cold_cbnz_to_cold(0, 12, fail_lbl);
            self.scratch.cold.add_w_imm(14, 14, mask.count_ones() * 4);
            self.scratch.cold.str_w(14, 21, OFF_STATE_R + (rd as u32) * 4);
            if k + 1 == pcl.side_after_stm_idx {
                self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (s_rn as u32) * 4);
                if is_add {
                    self.scratch.cold.adds_w_imm(9, 9, imm);
                } else {
                    self.scratch.cold.subs_w_imm(9, 9, imm);
                }
                self.scratch.cold.str_w(9, 21, OFF_STATE_R + (s_rd as u32) * 4);
                self.scratch.cold.mrs_nzcv(24);
                self.touched_w24 = true;
            }
        }
        self.scratch.cold.msr_nzcv(24);
        self.scratch.cold.b_cond_lbl(invert_cond(pcl.lcond), slow_exit_lbl);

        self.scratch.cold.bind(slow_ldms_entry_lbl);
        for &(_, ld_pc, mask) in &pcl.ldms {
            self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rn as u32) * 4);
            self.scratch.cold.mov_w(14, 1);
            self.scratch.cold.load_u32(2, mask);
            self.append_shard_mem_call(ShardHelper::Ldm, ld_pc, false);
            self.emit_cold_cbnz_to_cold(0, 12, fail_lbl);
            self.scratch.cold.add_w_imm(14, 14, mask.count_ones() * 4);
            self.scratch.cold.str_w(14, 21, OFF_STATE_R + (rn as u32) * 4);
        }
        self.scratch.cold.movz_w(16, 0x2000, 0);
        self.scratch.cold.movz_w(17, 0x2000, 0);
        if self.hoist_x3_gen {
            self.scratch.cold.ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
        }
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_r, true);
        Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_r, true, greg);
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        self.scratch.cold.b_lbl(blk_lbl);

        self.scratch.cold.bind(slow_ldm_lbl);
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_f, false);
        self.scratch.cold.stur_q(0, 21, base_off);
        if span == 32 {
            self.scratch.cold.stur_q(1, 21, base_off + 16);
        }
        Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_f, false, greg);
        emit_recompute_w24_cold(self, true);
        self.scratch.cold.b_lbl(slow_ldms_entry_lbl);

        self.scratch.cold.bind(slow_exit_lbl);
        self.scratch.cold.movz_w(16, 0x2000, 0);
        self.scratch.cold.movz_w(17, 0x2000, 0);
        if self.hoist_x3_gen {
            self.scratch.cold.ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
        }
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_r, true);
        Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_r, true, greg);
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        self.scratch.cold.b_lbl(exit_done_lbl);

        self.scratch.cold.bind(fail_lbl);
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_r, true);
        Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_r, true, greg);
        self.scratch.cold.b_lbl(fault_epi);
    }

    /// BT1b: Returns true if `insns[from..limit]` has an unconditional memory read using base `rn`
    /// before any write to `rn` (and before any read using existing `cur_rc_rn`).
    fn block_prefers_rcache_base(
        insns: &[IrInsn],
        from: usize,
        limit: usize,
        rn: u8,
        cur_rc_rn: Option<u8>,
    ) -> bool {
        for ins in &insns[from..limit] {
            let raw = ins.raw;
            if (raw >> 28) != 0xE {
                break;
            }
            let top = (raw >> 26) & 3;
            let read_base: Option<u8> = if top == 1 && (raw & (1 << 20)) != 0 {
                // LDR / LDRB (imm or reg)
                Some(((raw >> 16) & 0xF) as u8)
            } else if top == 0
                && (raw & 0x0E00_0090) == 0x0000_0090
                && (raw & 0x60) != 0
                && (raw & 0x0180_00F0) != 0x0180_0090
                && ((raw & (1 << 20)) != 0 || ((raw >> 5) & 3) == 2)
            {
                // LDRH / LDRSB / LDRSH / LDRD
                Some(((raw >> 16) & 0xF) as u8)
            } else if top == 2 && (raw & (1 << 25)) == 0 && (raw & (1 << 20)) != 0 {
                // LDM
                Some(((raw >> 16) & 0xF) as u8)
            } else if top == 3 && (raw & 0x0E10_0E00) == 0x0C10_0A00 {
                // VLDR / VLDM
                Some(((raw >> 16) & 0xF) as u8)
            } else {
                None
            };
            if let Some(b) = read_base {
                if b == rn {
                    return true;
                }
                if cur_rc_rn == Some(b) {
                    return false;
                }
            }
            let (_, gw, _, _, may_throw) = crate::program_info::insn_gpr_vfp_rw(raw);
            if may_throw || (gw & (1u16 << rn)) != 0 {
                break;
            }
        }
        false
    }

    /// BU3: Returns true if `insns[from..limit]` has an unconditional memory read or write using
    /// base `rn` before any write to `rn` (since `wcache` accelerates both stores and `wcache_read` loads).
    fn block_prefers_wcache_base(insns: &[IrInsn], from: usize, limit: usize, rn: u8) -> bool {
        for ins in &insns[from..limit] {
            let raw = ins.raw;
            if (raw >> 28) != 0xE {
                break;
            }
            let top = (raw >> 26) & 3;
            let mem_base: Option<u8> = if top == 1 {
                // LDR / STR / LDRB / STRB (imm or reg)
                Some(((raw >> 16) & 0xF) as u8)
            } else if top == 0
                && (raw & 0x0E00_0090) == 0x0000_0090
                && (raw & 0x60) != 0
                && (raw & 0x0180_00F0) != 0x0180_0090
            {
                // LDRH / STRH / LDRSB / LDRSH / LDRD / STRD
                Some(((raw >> 16) & 0xF) as u8)
            } else if top == 2 && (raw & (1 << 25)) == 0 {
                // LDM / STM
                Some(((raw >> 16) & 0xF) as u8)
            } else if top == 3 && (raw & 0x0E00_0E00) == 0x0C00_0A00 {
                // VLDR / VSTR / VLDM / VSTM
                Some(((raw >> 16) & 0xF) as u8)
            } else {
                None
            };
            if mem_base == Some(rn) {
                return true;
            }
            let (_, gw, _, _, may_throw) = crate::program_info::insn_gpr_vfp_rw(raw);
            if may_throw || (gw & (1u16 << rn)) != 0 {
                break;
            }
        }
        false
    }

    /// BS1a: Compute the 47-bit GPR+VFP live mask immediately after `insns[..after_idx]`
    /// inside the current block (only when `in_cond_depth == 0` and intra-function liveness is built).
    pub(crate) fn block_copy_live_after(&self, insns: &[IrInsn], after_idx: usize) -> u64 {
        use crate::liveness::{insn_reg_rw_kills, ALL_GPR_VFP_REGS};
        if self.in_cond_depth != 0 || self.ctx.cfg.block_entry_hooks || !self.fast_abi {
            return ALL_GPR_VFP_REGS;
        }
        let Some(&blk_out) = self.fn_reg_live_out.get(&self.cur_block_pc) else {
            return ALL_GPR_VFP_REGS;
        };
        let mut live = blk_out;
        for ins in insns[after_idx..].iter().rev() {
            let (rr, rk) = insn_reg_rw_kills(ins.raw);
            live = (live & !rk) | rr;
        }
        live
    }

    /// BS1a: Populate only the live guest GPRs from `base_ptr[base_off + wi*4]`, pairing adjacent
    /// live words into `ldp`/`stp` and skipping every dead register writeback.
    fn emit_populate_live_gprs(
        &mut self,
        base_ptr: u32,
        base_off: u32,
        regs: &[u8],
        live_mask: u64,
    ) {
        let reg_map = self.plan.reg_map;
        let mut live: [(usize, u8); 16] = [(0, 0); 16];
        let mut n_live = 0usize;
        for (wi, &r) in regs.iter().enumerate() {
            if (live_mask & (1u64 << r)) != 0 {
                live[n_live] = (wi, r);
                n_live += 1;
            }
        }
        let mut i = 0usize;
        while i < n_live {
            let (wi0, r0) = live[i];
            if i + 1 < n_live && live[i + 1].0 == wi0 + 1 {
                let r1 = live[i + 1].1;
                let src_o = (base_off + (wi0 as u32) * 4) as i32;
                let d0 = reg_map[r0 as usize].map_or(10u32, |h| h as u32);
                let d1 = reg_map[r1 as usize].map_or(11u32, |h| h as u32);
                self.hot().ldp_w(d0, d1, base_ptr, src_o);
                if reg_map[r0 as usize].is_none()
                    && reg_map[r1 as usize].is_none()
                    && r1 == r0 + 1
                {
                    self.hot().stp_w(10, 11, 21, (OFF_STATE_R + (r0 as u32) * 4) as i32);
                } else {
                    if reg_map[r0 as usize].is_none() {
                        self.hot().str_w(10, 21, OFF_STATE_R + (r0 as u32) * 4);
                    }
                    if reg_map[r1 as usize].is_none() {
                        self.hot().str_w(11, 21, OFF_STATE_R + (r1 as u32) * 4);
                    }
                }
                i += 2;
            } else {
                let src_o = base_off + (wi0 as u32) * 4;
                let d0 = reg_map[r0 as usize].map_or(10u32, |h| h as u32);
                self.hot().ldr_w(d0, base_ptr, src_o);
                if reg_map[r0 as usize].is_none() {
                    self.hot().str_w(10, 21, OFF_STATE_R + (r0 as u32) * 4);
                }
                i += 1;
            }
        }
    }

    /// BS1a: Populate only the live guest VFP lanes from `base_ptr[base_off + wi*4]`.
    fn emit_populate_live_vfp(
        &mut self,
        base_ptr: u32,
        base_off: u32,
        first_lane: usize,
        words: usize,
        live_mask: u64,
    ) {
        let greg = self.guest_base_reg();
        let vfp_map = self.plan.vfp_map;
        let mut live: [(usize, usize); 32] = [(0, 0); 32];
        let mut n_live = 0usize;
        for wi in 0..words {
            let lane = first_lane + wi;
            if (live_mask & (1u64 << (16 + lane))) != 0 {
                live[n_live] = (wi, lane);
                n_live += 1;
            }
        }
        let mut i = 0usize;
        while i < n_live {
            let (wi0, l0) = live[i];
            if i + 1 < n_live && live[i + 1].0 == wi0 + 1 {
                let l1 = live[i + 1].1;
                let src_o = (base_off + (wi0 as u32) * 4) as i32;
                let d0 = vfp_map[l0].map_or(0u32, |s| s as u32);
                let d1 = vfp_map[l1].map_or(1u32, |s| s as u32);
                self.hot().ldp_s(d0, d1, base_ptr, src_o);
                if vfp_map[l0].is_none() && vfp_map[l1].is_none() && l1 == l0 + 1 {
                    self.hot().stp_s(0, 1, greg, (OFF_GUEST_VFP + (l0 as u32) * 4) as i32);
                } else {
                    if vfp_map[l0].is_none() {
                        self.hot().str_s(0, greg, OFF_GUEST_VFP + (l0 as u32) * 4);
                    }
                    if vfp_map[l1].is_none() {
                        self.hot().str_s(1, greg, OFF_GUEST_VFP + (l1 as u32) * 4);
                    }
                }
                i += 2;
            } else {
                let src_o = base_off + (wi0 as u32) * 4;
                let d0 = vfp_map[l0].map_or(0u32, |s| s as u32);
                self.hot().ldr_s(d0, base_ptr, src_o);
                if vfp_map[l0].is_none() {
                    self.hot().str_s(0, greg, OFF_GUEST_VFP + (l0 as u32) * 4);
                }
                i += 1;
            }
        }
    }

    /// BS1b: Emit a tight multi-iteration batch loop (`ldp q0,q1; stp q0,q1; subs; b.ne`) ahead
    /// of the final single-iteration body for power-of-2 (`16`/`32`/`64` B) streaming copy
    /// self-loops (`LDMIA src!, {regs}; [SUBS cnt, cnt, #span;] STMIA dst!, {regs}; [SUBS;] BHS self`).
    /// Safe even when some payload regs are live after the loop because the trailing single-iter
    /// body executes the final iteration and populates every live payload reg!
    /// Preserves exact `blocks_rem` (`w4`), `write_generation` (`x3`), page bounds, and `NZCV`.
    #[allow(clippy::too_many_arguments)]
    fn try_emit_stream_copy_batch_loop(
        &mut self,
        insns: &[IrInsn],
        start: usize,
        consumed: usize,
        side_op: Option<(u32, u32)>,
        rn: u8,
        rd: u8,
        span: u32,
        src_advance: u32,
        dst_advance: u32,
        fp_reg: u32,
        src_ptr: u32,
        dst_ptr: u32,
        src_w: u32,
        dst_w: u32,
        payload_gpr_mask: u32,
    ) {
        if start != 0
            || src_advance != span
            || dst_advance != span
            || !matches!(span, 16 | 32 | 64)
            || self.in_cond_depth != 0
        {
            return;
        }
        // Locate the `SUBS r_cnt, r_cnt, #span` and terminal `BHS self` instructions.
        let (subs_raw, br_idx) = if let Some((s_raw, _)) = side_op {
            if start + consumed + 1 != insns.len() {
                return;
            }
            (s_raw, start + consumed)
        } else {
            if start + consumed + 2 != insns.len() {
                return;
            }
            (insns[start + consumed].raw, start + consumed + 1)
        };
        // Terminal must be `BHS self` (`cond == 2`, `0x2A...`).
        let br_ins = insns[br_idx];
        if (br_ins.raw & 0xFF00_0000) != 0x2A00_0000
            || crate::emitter::branch_target(br_ins.pc, br_ins.raw) != self.cur_block_pc
        {
            return;
        }
        // Counter op must be unconditional `SUBS r_cnt, r_cnt, #span` (`r_cnt < 15`, distinct
        // from `rn`/`rd` and all payload GPRs).
        if (subs_raw & 0xFFF0_0000) != 0xE250_0000 {
            return;
        }
        let s_rn = ((subs_raw >> 16) & 0xF) as u8;
        let s_rd = ((subs_raw >> 12) & 0xF) as u8;
        let rot = ((subs_raw >> 8) & 0xF) * 2;
        let imm = (subs_raw & 0xFF).rotate_right(rot);
        if s_rn != s_rd
            || s_rn >= 15
            || s_rn == rn
            || s_rn == rd
            || (payload_gpr_mask & (1u32 << s_rn)) != 0
            || imm != span
        {
            return;
        }
        let r_cnt = s_rn;
        let sh = span.trailing_zeros();
        let reg_map = self.plan.reg_map;
        let cnt_w = if let Some(h) = reg_map[r_cnt as usize] {
            h as u32
        } else {
            self.hot().ldr_w(11, 21, OFF_STATE_R + (r_cnt as u32) * 4);
            11u32
        };

        let batch_loop = self.new_label();
        let single_iter = self.new_label();
        let _ = fp_reg;

        // `extra = min((4096 - span - w16) >> sh, (4096 - span - w17) >> sh, cnt >> sh, w4)`
        // Leaves >= 1 full chunk in both pages for the trailing single-iter body + exact `SUBS; BHS`.
        self.hot().movz_w(9, 4096 - span, 0);
        self.hot().sub_w(10, 9, 16);
        self.hot().sub_w(9, 9, 17);
        self.hot().cmp_w(10, 9);
        self.hot().csel_w(9, 10, 9, CC_LO);
        self.hot().lsr_w_imm(9, 9, sh);
        self.hot().lsr_w_imm(10, cnt_w, sh);
        self.hot().cmp_w(9, 10);
        self.hot().csel_w(9, 9, 10, CC_LO);
        self.hot().cmp_w(9, 4);
        self.hot().csel_w(9, 9, 4, CC_LO);
        self.hot().cbz_lbl(0, 9, single_iter);

        self.hot().mov_w(10, 9);
        self.hot().bind(batch_loop);
        match span {
            16 => {
                self.hot().ldr_q_post(0, src_ptr, 16);
                self.hot().str_q_post(0, dst_ptr, 16);
            }
            32 => {
                self.hot().ldp_q_post(0, 1, src_ptr, 32);
                self.hot().stp_q_post(0, 1, dst_ptr, 32);
            }
            64 => {
                self.hot().ldp_q_post(0, 1, src_ptr, 32);
                self.hot().ldp_q_post(2, 3, src_ptr, 32);
                self.hot().stp_q_post(0, 1, dst_ptr, 32);
                self.hot().stp_q_post(2, 3, dst_ptr, 32);
            }
            _ => unreachable!(),
        }
        self.hot().subs_w_imm(10, 10, 1);
        self.hot().b_cond_lbl(CC_NE, batch_loop);

        self.hot().lsl_w_imm(10, 9, sh);
        self.hot().add_w(16, 16, 10);
        self.hot().add_w(17, 17, 10);
        if let Some(h) = reg_map[rn as usize] {
            self.hot().add_w(h as u32, h as u32, 10);
        } else {
            self.hot().add_w(src_w, src_w, 10);
            self.hot().str_w(src_w, 21, OFF_STATE_R + (rn as u32) * 4);
        }
        if let Some(h) = reg_map[rd as usize] {
            self.hot().add_w(h as u32, h as u32, 10);
        } else {
            self.hot().add_w(dst_w, dst_w, 10);
            self.hot().str_w(dst_w, 21, OFF_STATE_R + (rd as u32) * 4);
        }
        if let Some(h) = reg_map[r_cnt as usize] {
            self.hot().sub_w(h as u32, h as u32, 10);
        } else {
            self.hot().sub_w(11, 11, 10);
            self.hot().str_w(11, 21, OFF_STATE_R + (r_cnt as u32) * 4);
        }
        self.hot().sub_w(4, 4, 9);
        self.hot().add_x_lsl(3, 3, 9, sh - 2);
        self.hot().bind(single_iter);
    }

    pub fn try_emit_coalesced_block_copy(
        &mut self,
        insns: &[IrInsn],
        start: usize,
        limit: usize,
    ) -> usize {
        self.try_emit_coalesced_block_copy_inner(insns, start, limit, false)
    }

    /// BG2a: Same as `try_emit_coalesced_block_copy`, callable from inside `try_emit_cond_run`
    /// on unconditionalized same-predicate `LDMIA<cc>+STMIA<cc>` runs (streaming disabled).
    pub fn try_emit_coalesced_block_copy_in_cond(
        &mut self,
        insns: &[IrInsn],
        start: usize,
        limit: usize,
    ) -> usize {
        self.try_emit_coalesced_block_copy_inner(insns, start, limit, true)
    }

    fn try_emit_coalesced_block_copy_inner(
        &mut self,
        insns: &[IrInsn],
        start: usize,
        limit: usize,
        allow_in_cond: bool,
    ) -> usize {
        if start + 1 >= limit || (!allow_in_cond && self.in_cond_depth != 0) {
            return 0;
        }
        let greg = self.guest_base_reg();
        let raw0 = insns[start].raw;
        let raw1 = insns[start + 1].raw;
        let is_vfp: bool;
        let rn: u8;
        let rd: u8;
        let first_lane: usize;
        let words: usize;
        let mut reg_mask = 0u32;
        let mut regs = [0u8; 16];

        if (raw0 & 0xFFD0_0000) == 0xE890_0000 && (raw1 & 0xFFD0_0000) == 0xE880_0000 {
            is_vfp = false;
            reg_mask = raw0 & 0xFFFF;
            if (raw1 & 0xFFFF) != reg_mask || reg_mask == 0 || (reg_mask & (1 << 15)) != 0 {
                return self.try_emit_coalesced_split_block_copy(insns, start, limit, allow_in_cond);
            }
            rn = ((raw0 >> 16) & 0xF) as u8;
            rd = ((raw1 >> 16) & 0xF) as u8;
            if rn == rd || rn == 15 || rd == 15 {
                return self.try_emit_coalesced_split_block_copy(insns, start, limit, allow_in_cond);
            }
            if (reg_mask & (1 << rn)) != 0 || (reg_mask & (1 << rd)) != 0 {
                return self.try_emit_coalesced_split_block_copy(insns, start, limit, allow_in_cond);
            }
            let mut cnt = 0usize;
            for r in 0..15u8 {
                if (reg_mask & (1 << r)) != 0 {
                    regs[cnt] = r;
                    cnt += 1;
                }
            }
            if cnt < 2 {
                return self.try_emit_coalesced_split_block_copy(insns, start, limit, allow_in_cond);
            }
            words = cnt;
            first_lane = regs[0] as usize;
        } else if (raw0 & 0xFF90_0E00) == 0xEC90_0A00 && (raw1 & 0xFF90_0E00) == 0xEC80_0A00 {
            is_vfp = true;
            let is_64 = (raw0 & (1 << 8)) != 0;
            if is_64 != ((raw1 & (1 << 8)) != 0) {
                return 0;
            }
            if is_64 && ((raw0 & (1 << 22)) != 0 || (raw0 & 1) != 0) {
                return 0;
            }
            rn = ((raw0 >> 16) & 0xF) as u8;
            rd = ((raw1 >> 16) & 0xF) as u8;
            if rn == rd || rn == 15 || rd == 15 {
                return 0;
            }
            if (raw1 & 0xFFC0_FFFF) != (raw0 & 0xFFC0_FFFF) {
                return 0;
            }
            words = if is_64 { (raw0 & 0xFE) as usize } else { (raw0 & 0xFF) as usize };
            first_lane = if is_64 {
                (((raw0 >> 12) & 0xF) * 2) as usize
            } else {
                ((((raw0 >> 12) & 0xF) * 2) + ((raw0 >> 22) & 1)) as usize
            };
            if words < 2 || first_lane + words > 32 {
                return 0;
            }
        } else {
            return self.try_emit_coalesced_split_block_copy(insns, start, limit, allow_in_cond);
        }

        let chunk_bytes = (words * 4) as u32;
        if chunk_bytes > 256 {
            return 0;
        }
        let ld_wb0 = (raw0 & (1 << 21)) != 0;
        let st_wb0 = (raw1 & (1 << 21)) != 0;
        let mut pairs = vec![(raw0, insns[start].pc, ld_wb0, raw1, insns[start + 1].pc, st_wb0)];
        if ld_wb0 && st_wb0 {
            let ld_base = raw0 & !(1 << 21);
            let st_base = raw1 & !(1 << 21);
            let mut idx = start + 2;
            while idx + 1 < limit
                && pairs.len() < 8
                && ((pairs.len() + 1) as u32) * chunk_bytes <= 256
            {
                let rk0 = insns[idx].raw;
                let rk1 = insns[idx + 1].raw;
                if (rk0 & !(1 << 21)) != ld_base || (rk1 & !(1 << 21)) != st_base {
                    break;
                }
                let lwb = (rk0 & (1 << 21)) != 0;
                let swb = (rk1 & (1 << 21)) != 0;
                pairs.push((rk0, insns[idx].pc, lwb, rk1, insns[idx + 1].pc, swb));
                idx += 2;
                if !(lwb && swb) {
                    break;
                }
            }
        }

        let n_pairs = pairs.len();
        let span = (n_pairs as u32) * chunk_bytes;
        let total_words = (n_pairs * words) as u32;
        let src_advance: u32 = pairs.iter().filter(|p| p.2).count() as u32 * chunk_bytes;
        let dst_advance: u32 = pairs.iter().filter(|p| p.5).count() as u32 * chunk_bytes;
        debug_assert!(self.plan.needs_mem_reads && self.plan.needs_mem_writes);

        let reg_map = self.plan.reg_map;
        let vfp_map = self.plan.vfp_map;
        let can_stream_tail = if is_vfp {
            (words & 1) == 0 && (first_lane..first_lane + words).all(|s| vfp_map[s].is_none())
        } else {
            (words & 1) == 0
                && (first_lane & 1) == 0
                && (regs[words - 1] as usize) - first_lane + 1 == words
                && regs[..words].iter().all(|&r| reg_map[r as usize].is_none())
        };

        // BC1: Streaming induction-variable rcache (x15/w16) + wcache (fp_c/ptr_c/w17) for
        // verified single-block copy self-loops (0 page-table loads per 64B chunk after iter 0!).
        let stream_copy = self.in_cond_depth == 0
            && self.stream_copy_blocks.get(&self.cur_block_pc) == Some(&start)
            && self.plan.wcache_fp_reg.is_some()
            && self.plan.wcache_ptr_reg.is_some();

        let pc0 = insns[start].pc;
        let st_pc0 = insns[start + 1].pc;
        let (src_eff_rn, src_alias_off) = if !stream_copy && self.in_cond_depth == 0 && src_advance == 0 {
            self.cache_alias_base.get(&pc0).copied().unwrap_or((rn, 0))
        } else {
            (rn, 0)
        };
        let (dst_eff_rd, dst_alias_off) = if !stream_copy && self.in_cond_depth == 0 && dst_advance == 0 {
            self.cache_alias_base.get(&st_pc0).copied().unwrap_or((rd, 0))
        } else {
            (rd, 0)
        };

        // CO-2a: Reuse live `rcache`/`wcache` (including `cache_alias_base` affine aliases like
        // `ADD r3, r4, #off; ADD r10, sp, #off; LDMIA r3; STMIA r10`) on non-streaming block copies.
        let mut reuse_src_rc = false;
        let mut reuse_src_wc = false;
        let mut src_d_min = 0i32;
        let mut reuse_dst_wc = false;
        let mut dst_d_min = 0i32;
        if !stream_copy && self.in_cond_depth == 0 {
            if let Some((rc_rn, c_off)) = self.rcache {
                if rc_rn == src_eff_rn {
                    let d_min = src_alias_off - c_off;
                    let d_max = d_min + (span as i32);
                    if (d_min >= 0 && d_max <= 4096 && d_min <= 512)
                        || (d_min < 0 && (-d_min) <= 512 && span <= 4096)
                    {
                        reuse_src_rc = true;
                        src_d_min = d_min;
                    }
                }
            }
            if !reuse_src_rc && self.plan.wcache_ptr_reg.is_some() {
                if let Some((wc_rn, c_off)) = self.wcache {
                    if wc_rn == src_eff_rn {
                        let d_min = src_alias_off - c_off;
                        let d_max = d_min + (span as i32);
                        if (d_min >= 0 && d_max <= 4096 && d_min <= 512)
                            || (d_min < 0 && (-d_min) <= 512 && span <= 4096)
                        {
                            reuse_src_wc = true;
                            src_d_min = d_min;
                        }
                    }
                }
            }
            if self.plan.wcache_fp_reg.is_some() && self.plan.wcache_ptr_reg.is_some() {
                if let Some((wc_rn, c_off)) = self.wcache {
                    if wc_rn == dst_eff_rd {
                        let d_min = dst_alias_off - c_off;
                        let d_max = d_min + (span as i32);
                        if (d_min >= 0 && d_max <= 4096 && d_min <= 512)
                            || (d_min < 0 && (-d_min) <= 512 && span <= 4096)
                        {
                            reuse_dst_wc = true;
                            dst_d_min = d_min;
                        }
                    }
                }
            }
        }
        let had_rc = self.rcache.is_some();
        let had_wc = self.wcache.is_some();
        if stream_copy || self.in_cond_depth != 0 {
            self.clear_mem_caches();
        }
        let had_w8 = self.w8_has_fpscr_bad;
        let slow_lbl = self.new_label();
        let done_lbl = self.new_label();
        let fail_lbl = self.new_label();

        // BM2: For any single-pair copy (`n_pairs == 1 && !stream_copy`), preload all chunks into
        // free scratch vector regs (`q0..q4` always free + unpromoted `q5..q7`) + `x10`/`w11`
        // before storing to `dst_ptr`. This is 100% overlap/self-copy exact with zero overlap
        // guard (`sub; add; cmp; b.ls`) and zero `vfp_slow` / `stm_slow` fallbacks!
        let mut q_free = [0u32; 8];
        let mut n_q_free = 0usize;
        for q in 0..8u32 {
            if q < 5 || !vfp_map.iter().any(|&m| m == Some(q as u8)) {
                q_free[n_q_free] = q;
                n_q_free += 1;
            }
        }
        let n_q_needed = (span / 16) as usize;
        let single_pair_buffered = n_pairs == 1 && !stream_copy && n_q_needed <= n_q_free;
        let need_overlap_guard = !single_pair_buffered
            && (!can_stream_tail || n_pairs >= 2 || !matches!(chunk_bytes, 8 | 16 | 32));
        let need_src_w = stream_copy || need_overlap_guard || (!reuse_src_rc && !reuse_src_wc) || src_advance != 0;
        let need_dst_w = stream_copy || need_overlap_guard || !reuse_dst_wc || dst_advance != 0;
        let src_w = if need_src_w { self.reg_or_load(13, rn, pc0) } else { 13 };
        let dst_w = if need_dst_w { self.reg_or_load(14, rd, pc0) } else { 14 };

        if need_overlap_guard {
            self.emit_materialize_nzcv();
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            self.hot().sub_w(9, dst_w, src_w);
            self.hot().add_w_imm(9, 9, span - 1);
            self.hot().cmp_w_imm(9, 2 * span - 2);
            self.emit_cold_b(CC_LS, slow_lbl);
        }

        let src_eff_written = !is_vfp && (reg_mask & (1 << src_eff_rn)) != 0;
        let dst_eff_written = !is_vfp && (reg_mask & (1 << dst_eff_rd)) != 0;
        let cur_rc_rn = self.rcache.map(|(r, _)| r);
        let seed_src_rc = !stream_copy
            && !reuse_src_rc
            && !reuse_src_wc
            && src_advance == 0
            && !src_eff_written
            && self.in_cond_depth == 0
            && self.plan.needs_mem_reads
            && self.plan.wcache_ptr_reg != Some(15)
            && (-4095..=4095).contains(&src_alias_off)
            && Self::block_prefers_rcache_base(insns, start + n_pairs * 2, insns.len(), src_eff_rn, cur_rc_rn);
        let seed_dst_wc = !stream_copy
            && !reuse_dst_wc
            && !reuse_src_wc
            && !had_wc
            && dst_advance == 0
            && !dst_eff_written
            && self.in_cond_depth == 0
            && self.plan.wcache_fp_reg.is_some()
            && !self.wcache_seed_pcs.is_empty()
            && (-4095..=4095).contains(&dst_alias_off)
            && Self::block_prefers_wcache_base(insns, start + n_pairs * 2, insns.len(), dst_eff_rd);
        let (fp_reg, src_ptr, dst_ptr) = if stream_copy {
            self.emit_materialize_nzcv();
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
            let ptr_c = self.plan.wcache_ptr_reg.unwrap() as u32;
            let reseed_src_lbl = self.new_label();
            let src_ok_lbl = self.new_label();
            let reseed_dst_lbl = self.new_label();
            let dst_ok_lbl = self.new_label();

            // Hot read-cache bounds check (2 insns, 0 loads on same-page hits)
            self.hot().cmp_w_imm(16, 4096 - span);
            self.emit_cold_b(CC_HI, reseed_src_lbl);
            self.hot().bind(src_ok_lbl);

            // Hot write-cache bounds check (2 insns, 0 loads on same-page hits)
            self.hot().cmp_w_imm(17, 4096 - span);
            self.emit_cold_b(CC_HI, reseed_dst_lbl);
            self.hot().bind(dst_ok_lbl);

            if !self.x3_gen_valid {
                self.hot().ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
                self.x3_gen_valid = true;
            }

            // Cold fast-reseed for read page (preserves src_w, dst_w, fp_c, ptr_c, w17, x3)
            self.scratch.cold.bind(reseed_src_lbl);
            if let Some(rt) = self.plan.rtab_reg {
                self.scratch.cold.lsr_w_imm(10, src_w, 12);
                self.scratch.cold.and_w_imm(16, src_w, 0xFFF);
                self.scratch.cold.ldr_x_reg_lsl3(11, rt as u32, 10);
            } else {
                self.scratch.cold.ldur_x(9, 22, OFF_MEM_REL_FLAT_READ);
                self.scratch.cold.lsr_w_imm(10, src_w, 12);
                self.scratch.cold.and_w_imm(16, src_w, 0xFFF);
                self.scratch.cold.ldr_x_reg_lsl3(11, 9, 10);
            }
            self.scratch.cold.cmp_w_imm(16, 4096 - span);
            if self.is_abi_v4() {
                self.scratch.cold.ccmp_x_imm(11, 1, 4, CC_LS);
                self.emit_cold_b_to_cold(CC_LS, slow_lbl);
                self.scratch.cold.bic_x_imm(11, 11, 1);
            } else {
                self.scratch.cold.ccmp_x_imm(11, 0, 4, CC_LS);
                self.emit_cold_b_to_cold(CC_EQ, slow_lbl);
            }
            self.scratch.cold.add_x_uxtw(15, 11, src_w, 0);
            self.scratch.cold.b_lbl(src_ok_lbl);

            // Cold fast-reseed for write page (preserves src_w, dst_w, x15, w16, x3)
            self.scratch.cold.bind(reseed_dst_lbl);
            self.scratch.cold.lsr_w_imm(11, dst_w, 20);
            self.scratch.cold.ldr_x_reg_lsl3(fp_c, 22, 11);
            self.scratch.cold.and_w_imm(17, dst_w, 0xFFF);
            self.scratch.cold.cmp_w_imm(17, 4096 - span);
            self.scratch.cold.ccmp_x_imm(fp_c, 0, 4, CC_LS);
            self.emit_cold_b_to_cold(CC_EQ, slow_lbl);
            self.scratch.cold.ubfx_x(11, dst_w, 12, 8);
            self.scratch.cold.add_x_lsl(fp_c, fp_c, 11, 5);
            self.scratch.cold.ldr_x(12, fp_c, 8);
            Self::append_cold_cbz_to(&mut self.scratch.cold, self.obj, self.small_function, 1, 12, slow_lbl);
            self.scratch.cold.add_x_uxtw(ptr_c, 12, 17, 0);
            self.scratch.cold.b_lbl(dst_ok_lbl);

            (fp_c, 15u32, ptr_c)
        } else {
            let sp = if reuse_src_rc || reuse_src_wc {
                self.emit_materialize_nzcv();
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
                let off_r = if reuse_src_rc { 16u32 } else { 17u32 };
                let base_p = if reuse_src_rc {
                    15u32
                } else {
                    self.plan.wcache_ptr_reg.unwrap() as u32
                };
                if src_d_min >= 0 {
                    let d_max = (src_d_min as u32) + span;
                    self.hot().cmp_w_imm(off_r, 4096 - d_max);
                    self.emit_cold_b(CC_HI, slow_lbl);
                    if src_d_min == 0 {
                        base_p
                    } else {
                        self.hot().add_x_imm(9, base_p, src_d_min as u32);
                        9u32
                    }
                } else {
                    let lo = (-src_d_min) as u32;
                    self.hot().sub_w_imm(10, off_r, lo);
                    self.hot().cmp_w_imm(10, 4096 - span);
                    self.emit_cold_b(CC_HI, slow_lbl);
                    self.hot().sub_x_imm(9, base_p, lo);
                    9u32
                }
            } else if seed_src_rc {
                self.emit_fast_read_check(src_w, span, slow_lbl, 16);
                self.hot().add_x_uxtw(15, 11, src_w, 0);
                15u32
            } else {
                self.emit_fast_read_check(src_w, span, slow_lbl, 12);
                self.hot().add_x_uxtw(9, 11, src_w, 0);
                9u32
            };
            let (fp_r, dp) = if reuse_dst_wc {
                self.emit_materialize_nzcv();
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
                let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
                let ptr_c = self.plan.wcache_ptr_reg.unwrap() as u32;
                if dst_d_min >= 0 {
                    let d_max = (dst_d_min as u32) + span;
                    self.hot().cmp_w_imm(17, 4096 - d_max);
                    self.emit_cold_b(CC_HI, slow_lbl);
                    let dp = if dst_d_min == 0 {
                        ptr_c
                    } else {
                        self.hot().add_x_imm(12, ptr_c, dst_d_min as u32);
                        12u32
                    };
                    (fp_c, dp)
                } else {
                    let lo = (-dst_d_min) as u32;
                    self.hot().sub_w_imm(10, 17, lo);
                    self.hot().cmp_w_imm(10, 4096 - span);
                    self.emit_cold_b(CC_HI, slow_lbl);
                    self.hot().sub_x_imm(12, ptr_c, lo);
                    (fp_c, 12u32)
                }
            } else if seed_dst_wc {
                let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
                let (fp_r, ptr_r) = self.emit_write_page_resolve_into(dst_w, span, slow_lbl, fp_c, 17);
                if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                    let ptr_c = ptr_c as u32;
                    self.hot().add_x_uxtw(ptr_c, ptr_r, 17, 0);
                    (fp_r, ptr_c)
                } else {
                    self.hot().add_x_uxtw(12, ptr_r, 17, 0);
                    (fp_r, 12u32)
                }
            } else {
                let (fp_r, ptr_r) = self.emit_write_page_resolve(dst_w, span, slow_lbl, 0);
                self.hot().add_x_uxtw(12, ptr_r, 10, 0);
                (fp_r, 12u32)
            };
            (fp_r, sp, dp)
        };

        let tail_src_off = span - chunk_bytes;
        // BN2 + BS1a: Skip writing back any transferred GPR/VFP lane that is dead after the copy
        // according to exact intra-function + interprocedural liveness (including self-loops like `memcpy`).
        let live_after = self.block_copy_live_after(insns, start + n_pairs * 2);
        let skip_all_state_wb = if is_vfp {
            (first_lane..first_lane + words)
                .all(|l| (live_after & (1u64 << (16 + l))) == 0)
        } else {
            regs[..words]
                .iter()
                .all(|&r| (live_after & (1u64 << r)) == 0)
        };
        if stream_copy {
            self.try_emit_stream_copy_batch_loop(
                insns,
                start,
                n_pairs * 2,
                None,
                rn,
                rd,
                span,
                src_advance,
                dst_advance,
                fp_reg,
                src_ptr,
                dst_ptr,
                src_w,
                dst_w,
                if is_vfp { 0 } else { reg_mask },
            );
        }
        if single_pair_buffered {
            // BM2: Load ALL `span` bytes from `src_ptr` first, then store ALL to `dst_ptr`
            // (and guest state), so arbitrary overlap / `dst == src` is 100% exact on the hot path.
            let mut off = 0u32;
            let mut qi = 0usize;
            while qi + 1 < n_q_needed {
                self.hot().ldp_q(q_free[qi], q_free[qi + 1], src_ptr, off as i32);
                off += 32;
                qi += 2;
            }
            if qi < n_q_needed {
                self.hot().ldr_q(q_free[qi], src_ptr, off);
                off += 16;
            }
            let has_x8 = off + 8 <= span;
            let x8_off = off;
            if has_x8 {
                self.hot().ldr_x(10, src_ptr, off);
                off += 8;
            }
            let has_w4 = off + 4 <= span;
            let w4_off = off;
            if has_w4 {
                self.hot().ldr_w(11, src_ptr, off);
            }

            // Store ALL to `dst_ptr`.
            let mut soff = 0u32;
            let mut sqi = 0usize;
            while sqi + 1 < n_q_needed {
                self.hot().stp_q(q_free[sqi], q_free[sqi + 1], dst_ptr, soff as i32);
                soff += 32;
                sqi += 2;
            }
            if sqi < n_q_needed {
                self.hot().str_q(q_free[sqi], dst_ptr, soff);
            }
            if has_x8 {
                self.hot().str_x(10, dst_ptr, x8_off);
            }
            if has_w4 {
                self.hot().str_w(11, dst_ptr, w4_off);
            }

            // Update guest architectural registers / state from buffered regs (or `dst_ptr`,
            // which now holds the exact pre-store bytes of `src_ptr[0..span]`).
            if skip_all_state_wb {
                // Dead on return: skip all architectural state writeback!
            } else if can_stream_tail {
                let sbo = if is_vfp {
                    OFF_GUEST_VFP + (first_lane as u32) * 4
                } else {
                    OFF_STATE_R + (first_lane as u32) * 4
                };
                let state_base = if is_vfp { 23u32 } else { 21u32 };
                let use_direct_stur_q = chunk_bytes == 16 && (sbo & 15) != 0 && sbo <= 255;
                let (state_ptr, state_imm_base) = if use_direct_stur_q || (sbo & 15) == 0 {
                    (state_base, sbo)
                } else {
                    self.hot().add_x_imm(11, state_base, sbo);
                    (11u32, 0u32)
                };
                let mut toff = 0u32;
                let mut tqi = 0usize;
                while tqi + 1 < n_q_needed {
                    self.hot().stp_q(q_free[tqi], q_free[tqi + 1], state_ptr, (state_imm_base + toff) as i32);
                    toff += 32;
                    tqi += 2;
                }
                if tqi < n_q_needed {
                    if use_direct_stur_q {
                        self.hot().stur_q(q_free[tqi], state_ptr, (state_imm_base + toff) as i32);
                    } else {
                        self.hot().str_q(q_free[tqi], state_ptr, state_imm_base + toff);
                    }
                }
                if has_x8 {
                    self.hot().str_x(10, state_ptr, state_imm_base + x8_off);
                }
            } else if is_vfp {
                self.emit_populate_live_vfp(dst_ptr, 0, first_lane, words, live_after);
            } else {
                self.emit_populate_live_gprs(dst_ptr, 0, &regs[..words], live_after);
            }
        } else if can_stream_tail && !skip_all_state_wb {
            // BC1: Use single-insn unaligned `stur q, [base, #sbo]` when storing one 16B tail chunk
            // at an unaligned offset `<= 255` (e.g. `r3..r6` at `[x21, #12]` or VFP at `[x23, #76+..]`),
            // avoiding `add x11, base, #sbo`!
            let sbo = if is_vfp {
                OFF_GUEST_VFP + (first_lane as u32) * 4
            } else {
                OFF_STATE_R + (first_lane as u32) * 4
            };
            let state_base = if is_vfp { 23u32 } else { 21u32 };
            let use_direct_stur_q = chunk_bytes == 16 && (sbo & 15) != 0 && sbo <= 255;
            let (state_ptr, state_imm_base) = if use_direct_stur_q || (sbo & 15) == 0 {
                (state_base, sbo)
            } else {
                self.hot().add_x_imm(11, state_base, sbo);
                (11u32, 0u32)
            };
            let mut off = 0u32;
            while off + 32 <= tail_src_off {
                self.hot().ldp_q(0, 1, src_ptr, off as i32);
                self.hot().stp_q(0, 1, dst_ptr, off as i32);
                off += 32;
            }
            let mut c_off = 0u32;
            if off + 16 == tail_src_off
                && chunk_bytes >= 16
                && (off & 15) == 0
                && off <= 1008
            {
                // AX5: Fuse final 16B pre-tail + first 16B chunk into single 32B ldp/stp q0,q1 + str/stur q1.
                self.hot().ldp_q(0, 1, src_ptr, off as i32);
                self.hot().stp_q(0, 1, dst_ptr, off as i32);
                if use_direct_stur_q {
                    self.hot().stur_q(1, state_ptr, state_imm_base as i32);
                } else {
                    self.hot().str_q(1, state_ptr, state_imm_base);
                }
                off += 16;
                c_off = 16;
            }
            while off + 16 <= tail_src_off {
                self.hot().ldr_q(0, src_ptr, off);
                self.hot().str_q(0, dst_ptr, off);
                off += 16;
            }
            while off + 8 <= tail_src_off {
                self.hot().ldr_x(10, src_ptr, off);
                self.hot().str_x(10, dst_ptr, off);
                off += 8;
            }
            while c_off + 32 <= chunk_bytes {
                let src_o = tail_src_off + c_off;
                if (src_o & 15) == 0 {
                    self.hot().ldp_q(0, 1, src_ptr, src_o as i32);
                    self.hot().stp_q(0, 1, dst_ptr, src_o as i32);
                    self.hot().stp_q(0, 1, state_ptr, (state_imm_base + c_off) as i32);
                } else {
                    self.hot().ldur_q(0, src_ptr, src_o as i32);
                    self.hot().ldur_q(1, src_ptr, (src_o + 16) as i32);
                    self.hot().stur_q(0, dst_ptr, src_o as i32);
                    self.hot().stur_q(1, dst_ptr, (src_o + 16) as i32);
                    self.hot().stp_q(0, 1, state_ptr, (state_imm_base + c_off) as i32);
                }
                c_off += 32;
            }
            while c_off + 16 <= chunk_bytes {
                let src_o = tail_src_off + c_off;
                if (src_o & 15) == 0 {
                    self.hot().ldr_q(0, src_ptr, src_o);
                    self.hot().str_q(0, dst_ptr, src_o);
                } else {
                    self.hot().ldur_q(0, src_ptr, src_o as i32);
                    self.hot().stur_q(0, dst_ptr, src_o as i32);
                }
                if use_direct_stur_q {
                    self.hot().stur_q(0, state_ptr, (state_imm_base + c_off) as i32);
                } else {
                    self.hot().str_q(0, state_ptr, state_imm_base + c_off);
                }
                c_off += 16;
            }
            while c_off + 8 <= chunk_bytes {
                let src_o = tail_src_off + c_off;
                self.hot().ldr_x(10, src_ptr, src_o);
                self.hot().str_x(10, dst_ptr, src_o);
                self.hot().str_x(10, state_ptr, state_imm_base + c_off);
                c_off += 8;
            }
        } else {
            let mut off = 0u32;
            while off + 32 <= span {
                self.hot().ldp_q(0, 1, src_ptr, off as i32);
                self.hot().stp_q(0, 1, dst_ptr, off as i32);
                off += 32;
            }
            while off + 16 <= span {
                self.hot().ldr_q(0, src_ptr, off);
                self.hot().str_q(0, dst_ptr, off);
                off += 16;
            }
            while off + 8 <= span {
                self.hot().ldr_x(10, src_ptr, off);
                self.hot().str_x(10, dst_ptr, off);
                off += 8;
            }
            if off + 4 <= span {
                self.hot().ldr_w(10, src_ptr, off);
                self.hot().str_w(10, dst_ptr, off);
            }
            if skip_all_state_wb {
                // Dead on return: skip all architectural state writeback!
            } else if is_vfp {
                self.emit_populate_live_vfp(src_ptr, tail_src_off, first_lane, words, live_after);
            } else {
                self.emit_populate_live_gprs(src_ptr, tail_src_off, &regs[..words], live_after);
            }
        }

        if src_advance != 0 {
            if let Some(h) = reg_map[rn as usize] {
                self.hot().add_w_imm(h as u32, h as u32, src_advance);
            } else {
                self.hot().add_w_imm(10, src_w, src_advance);
                self.hot().str_w(10, 21, OFF_STATE_R + (rn as u32) * 4);
            }
            if stream_copy {
                self.hot().add_x_imm(15, 15, src_advance);
                self.hot().add_w_imm(16, 16, src_advance);
            }
        }
        if dst_advance != 0 {
            if let Some(h) = reg_map[rd as usize] {
                self.hot().add_w_imm(h as u32, h as u32, dst_advance);
            } else {
                self.hot().add_w_imm(10, dst_w, dst_advance);
                self.hot().str_w(10, 21, OFF_STATE_R + (rd as u32) * 4);
            }
            if stream_copy {
                self.hot().add_x_imm(dst_ptr, dst_ptr, dst_advance);
                self.hot().add_w_imm(17, 17, dst_advance);
            }
        }

        if reuse_dst_wc {
            self.emit_wcache_hit_write_gen_update(fp_reg, total_words, done_lbl, true);
        } else {
            self.emit_write_gen_update(fp_reg, total_words, done_lbl, true);
            if seed_dst_wc {
                self.wcache = Some((dst_eff_rd, dst_alias_off));
                self.wcache_gen_stamped = true;
            }
        }
        if seed_src_rc {
            self.rcache = Some((src_eff_rn, src_alias_off));
        }
        if !stream_copy && self.in_cond_depth == 0 {
            if !is_vfp {
                for &r in &regs[..words] {
                    self.invalidate_rcache_reg(r);
                }
            }
            if src_advance != 0 {
                self.shift_caches_on_rn_delta(rn, src_advance as i32);
            }
            if dst_advance != 0 {
                self.shift_caches_on_rn_delta(rd, dst_advance as i32);
            }
        }

        // Cold slow path
        let gpr_f = self.flush_promoted_gpr_items(self.written_promoted_gprs);
        let vfp_f = self.flush_promoted_vfp_items(self.written_promoted_vfp);
        let gpr_r = self.reload_promoted_gpr_items(0x7FFF);
        let vfp_r = self.flush_promoted_vfp_items(0xFFFF_FFFF);
        let fault_epi = self.fault_epilogue_label();

        self.scratch.cold.bind(slow_lbl);
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_f, false);
        Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_f, false, greg);
        if is_vfp {
            let vfp_h = match self.ctx.cfg.vfp_mode {
                0 => ShardHelper::Vfp0,
                1 => ShardHelper::Vfp1,
                _ => ShardHelper::Vfp2,
            };
            let sh_lbl = self.scratch.helpers.get_or_alloc(self.obj, vfp_h);
            for &(ld_raw, ld_pc, _, st_raw, st_pc, _) in &pairs {
                for (raw_k, pc_k) in [(ld_raw, ld_pc), (st_raw, st_pc)] {
                    self.scratch.cold.load_u32(0, raw_k);
                    self.scratch.cold.load_u32(1, pc_k);
                    self.scratch.cold.bl_lbl(sh_lbl);
                    if self.is_abi_v4() {
                        self.scratch.cold.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
                        self.scratch.cold.ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
                    } else {
                        self.scratch.cold.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
                    }
                    self.scratch.cold.tst_w_imm(0, 0xFF);
                    self.emit_cold_b_to_cold(CC_NE, fail_lbl);
                }
            }
            self.scratch.cold.movz_w(16, 0x2000, 0);
            if (stream_copy || had_wc || seed_dst_wc) && self.plan.wcache_fp_reg.is_some() {
                self.scratch.cold.movz_w(17, 0x2000, 0);
            }
            if self.hoist_x3_gen {
                self.scratch.cold.ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
            }
        } else {
            let _ = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Ldm);
            let _ = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Stm);
            for &(_, ld_pc, lwb, _, st_pc, swb) in &pairs {
                self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rn as u32) * 4);
                if lwb {
                    self.scratch.cold.mov_w(14, 1);
                }
                self.scratch.cold.load_u32(2, reg_mask);
                self.append_shard_mem_call(ShardHelper::Ldm, ld_pc, false);
                self.emit_cold_cbnz_to_cold(0, 12, fail_lbl);
                if lwb {
                    self.scratch.cold.add_w_imm(14, 14, chunk_bytes);
                    self.scratch.cold.str_w(14, 21, OFF_STATE_R + (rn as u32) * 4);
                }
                self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rd as u32) * 4);
                if swb {
                    self.scratch.cold.mov_w(14, 1);
                }
                self.scratch.cold.load_u32(2, reg_mask);
                self.append_shard_mem_call(ShardHelper::Stm, st_pc, false);
                self.emit_cold_cbnz_to_cold(0, 12, fail_lbl);
                if swb {
                    self.scratch.cold.add_w_imm(14, 14, chunk_bytes);
                    self.scratch.cold.str_w(14, 21, OFF_STATE_R + (rd as u32) * 4);
                }
            }
            if (stream_copy || had_rc || seed_src_rc) && self.plan.needs_mem_reads {
                self.scratch.cold.movz_w(16, 0x2000, 0);
            }
            if (stream_copy || had_wc || seed_dst_wc) && self.plan.wcache_fp_reg.is_some() {
                self.scratch.cold.movz_w(17, 0x2000, 0);
            }
        }
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_r, true);
        Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_r, true, greg);
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        self.scratch.cold.b_lbl(done_lbl);
        self.scratch.cold.bind(fail_lbl);
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_r, true);
        Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_r, true, greg);
        self.scratch.cold.b_lbl(fault_epi);
        n_pairs * 2
    }

    /// BE3: Coalesced (and streaming-self-loop) emitter for split multi-`LDMIA` + optional
    /// `PLD` / pure `ADD/SUB/ADDS/SUBS #imm` + matching multi-`STMIA` copies (e.g. SM3DL
    /// `memcpy` aligned 32 B loop `0x00292458` and unrolled copies `0x002542bc`/`0x00254358`/`0x00254778`).
    fn try_emit_coalesced_split_block_copy(
        &mut self,
        insns: &[IrInsn],
        start: usize,
        limit: usize,
        allow_in_cond: bool,
    ) -> usize {
        if !allow_in_cond && self.in_cond_depth != 0 {
            return 0;
        }
        let greg = self.guest_base_reg();
        let Some(m) = match_split_block_copy(insns, start, limit) else {
            return 0;
        };
        let rn = m.rn;
        let rd = m.rd;
        let span = m.span;
        let total_words = span / 4;
        let src_advance = m.src_advance;
        let dst_advance = m.dst_advance;
        let side_op = m.groups[0].side_op;
        let last_group = m.groups.last().unwrap();
        let last_bytes = last_group.bytes;
        let tail_src_off = span - last_bytes;
        let mut last_regs: Vec<u8> = Vec::with_capacity((last_bytes / 4) as usize);
        for &(_, _, mask, _) in &last_group.ldms {
            for r in 0..15u8 {
                if (mask & (1 << r)) != 0 {
                    last_regs.push(r);
                }
            }
        }
        debug_assert!(self.plan.needs_mem_reads && self.plan.needs_mem_writes);
        let reg_map = self.plan.reg_map;
        let stream_copy = self.in_cond_depth == 0
            && self.stream_copy_blocks.get(&self.cur_block_pc) == Some(&start)
            && self.plan.wcache_fp_reg.is_some()
            && self.plan.wcache_ptr_reg.is_some();

        self.clear_mem_caches();
        let had_w8 = self.w8_has_fpscr_bad;
        let slow_lbl = self.new_label();
        let done_lbl = self.new_label();
        let fail_lbl = self.new_label();
        let stm_fail_lbl = if side_op.is_some() { self.new_label() } else { fail_lbl };
        let pc0 = insns[start].pc;

        let src_w = self.reg_or_load(13, rn, pc0);
        let dst_w = self.reg_or_load(14, rd, pc0);

        // Single split group <= 32 B loads all bytes into q0/q1 (and populates guest regs) BEFORE
        // writing any byte to dst_ptr, so overlapping src/dst is 100% exact without an overlap check.
        let in_place_safe = m.groups.len() == 1 && matches!(span, 16 | 24 | 32);
        if !in_place_safe {
            self.emit_materialize_nzcv();
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            self.hot().sub_w(9, dst_w, src_w);
            self.hot().add_w_imm(9, 9, span - 1);
            self.hot().cmp_w_imm(9, 2 * span - 2);
            self.emit_cold_b(CC_LS, slow_lbl);
        }

        let seed_src_rc = !stream_copy
            && src_advance == 0
            && side_op.is_none()
            && self.in_cond_depth == 0
            && self.plan.needs_mem_reads
            && self.plan.wcache_ptr_reg != Some(15)
            && Self::block_prefers_rcache_base(insns, start + m.consumed, insns.len(), rn, None);
        let (fp_reg, src_ptr, dst_ptr) = if stream_copy {
            self.emit_materialize_nzcv();
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
            let ptr_c = self.plan.wcache_ptr_reg.unwrap() as u32;
            let reseed_src_lbl = self.new_label();
            let src_ok_lbl = self.new_label();
            let reseed_dst_lbl = self.new_label();
            let dst_ok_lbl = self.new_label();

            self.hot().cmp_w_imm(16, 4096 - span);
            self.emit_cold_b(CC_HI, reseed_src_lbl);
            self.hot().bind(src_ok_lbl);

            self.hot().cmp_w_imm(17, 4096 - span);
            self.emit_cold_b(CC_HI, reseed_dst_lbl);
            self.hot().bind(dst_ok_lbl);

            if !self.x3_gen_valid {
                self.hot().ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
                self.x3_gen_valid = true;
            }

            self.scratch.cold.bind(reseed_src_lbl);
            if let Some(rt) = self.plan.rtab_reg {
                self.scratch.cold.lsr_w_imm(10, src_w, 12);
                self.scratch.cold.and_w_imm(16, src_w, 0xFFF);
                self.scratch.cold.ldr_x_reg_lsl3(11, rt as u32, 10);
            } else {
                self.scratch.cold.ldur_x(9, 22, OFF_MEM_REL_FLAT_READ);
                self.scratch.cold.lsr_w_imm(10, src_w, 12);
                self.scratch.cold.and_w_imm(16, src_w, 0xFFF);
                self.scratch.cold.ldr_x_reg_lsl3(11, 9, 10);
            }
            self.scratch.cold.cmp_w_imm(16, 4096 - span);
            if self.is_abi_v4() {
                self.scratch.cold.ccmp_x_imm(11, 1, 4, CC_LS);
                self.emit_cold_b_to_cold(CC_LS, slow_lbl);
                self.scratch.cold.bic_x_imm(11, 11, 1);
            } else {
                self.scratch.cold.ccmp_x_imm(11, 0, 4, CC_LS);
                self.emit_cold_b_to_cold(CC_EQ, slow_lbl);
            }
            self.scratch.cold.add_x_uxtw(15, 11, src_w, 0);
            self.scratch.cold.b_lbl(src_ok_lbl);

            self.scratch.cold.bind(reseed_dst_lbl);
            self.scratch.cold.lsr_w_imm(11, dst_w, 20);
            self.scratch.cold.ldr_x_reg_lsl3(fp_c, 22, 11);
            self.scratch.cold.and_w_imm(17, dst_w, 0xFFF);
            self.scratch.cold.cmp_w_imm(17, 4096 - span);
            self.scratch.cold.ccmp_x_imm(fp_c, 0, 4, CC_LS);
            self.emit_cold_b_to_cold(CC_EQ, slow_lbl);
            self.scratch.cold.ubfx_x(11, dst_w, 12, 8);
            self.scratch.cold.add_x_lsl(fp_c, fp_c, 11, 5);
            self.scratch.cold.ldr_x(12, fp_c, 8);
            Self::append_cold_cbz_to(&mut self.scratch.cold, self.obj, self.small_function, 1, 12, slow_lbl);
            self.scratch.cold.add_x_uxtw(ptr_c, 12, 17, 0);
            self.scratch.cold.b_lbl(dst_ok_lbl);

            (fp_c, 15u32, ptr_c)
        } else if seed_src_rc {
            self.emit_fast_read_check(src_w, span, slow_lbl, 16);
            self.hot().add_x_uxtw(15, 11, src_w, 0);
            let (fp_r, ptr_r) = self.emit_write_page_resolve(dst_w, span, slow_lbl, 0);
            self.hot().add_x_uxtw(12, ptr_r, 10, 0);
            (fp_r, 15u32, 12u32)
        } else {
            self.emit_fast_read_check(src_w, span, slow_lbl, 12);
            self.hot().add_x_uxtw(9, 11, src_w, 0);
            let (fp_r, ptr_r) = self.emit_write_page_resolve(dst_w, span, slow_lbl, 0);
            self.hot().add_x_uxtw(12, ptr_r, 10, 0);
            (fp_r, 9u32, 12u32)
        };

        let mut live_after_split = self.block_copy_live_after(insns, start + m.consumed);
        if let Some((s_raw, _)) = side_op {
            live_after_split |= crate::liveness::insn_reg_rw_kills(s_raw).0;
        }
        let split_payload_mask = m.groups.iter().fold(0u32, |acc, g| acc | g.all_mask);
        if stream_copy {
            self.try_emit_stream_copy_batch_loop(
                insns,
                start,
                m.consumed,
                side_op,
                rn,
                rd,
                span,
                src_advance,
                dst_advance,
                fp_reg,
                src_ptr,
                dst_ptr,
                src_w,
                dst_w,
                split_payload_mask,
            );
        }

        let emit_populate_last_regs = |this: &mut Self, base_ptr: u32, base_off: u32| {
            this.emit_populate_live_gprs(base_ptr, base_off, &last_regs, live_after_split);
        };

        if in_place_safe {
            match span {
                32 => {
                    self.hot().ldp_q(0, 1, src_ptr, 0);
                    emit_populate_last_regs(self, src_ptr, 0);
                    self.hot().stp_q(0, 1, dst_ptr, 0);
                }
                24 => {
                    self.hot().ldr_q(0, src_ptr, 0);
                    self.hot().ldr_d(1, src_ptr, 16);
                    emit_populate_last_regs(self, src_ptr, 0);
                    self.hot().str_q(0, dst_ptr, 0);
                    self.hot().str_d(1, dst_ptr, 16);
                }
                16 => {
                    self.hot().ldr_q(0, src_ptr, 0);
                    emit_populate_last_regs(self, src_ptr, 0);
                    self.hot().str_q(0, dst_ptr, 0);
                }
                _ => unreachable!(),
            }
        } else {
            let mut off = 0u32;
            while off + 32 <= span {
                self.hot().ldp_q(0, 1, src_ptr, off as i32);
                self.hot().stp_q(0, 1, dst_ptr, off as i32);
                off += 32;
            }
            while off + 16 <= span {
                self.hot().ldr_q(0, src_ptr, off);
                self.hot().str_q(0, dst_ptr, off);
                off += 16;
            }
            while off + 8 <= span {
                self.hot().ldr_x(10, src_ptr, off);
                self.hot().str_x(10, dst_ptr, off);
                off += 8;
            }
            if off + 4 <= span {
                self.hot().ldr_w(10, src_ptr, off);
                self.hot().str_w(10, dst_ptr, off);
            }
            emit_populate_last_regs(self, src_ptr, tail_src_off);
        }

        if src_advance != 0 {
            if let Some(h) = reg_map[rn as usize] {
                self.hot().add_w_imm(h as u32, h as u32, src_advance);
            } else {
                self.hot().add_w_imm(10, src_w, src_advance);
                self.hot().str_w(10, 21, OFF_STATE_R + (rn as u32) * 4);
            }
            if stream_copy {
                self.hot().add_x_imm(15, 15, src_advance);
                self.hot().add_w_imm(16, 16, src_advance);
            }
        }
        if dst_advance != 0 {
            if let Some(h) = reg_map[rd as usize] {
                self.hot().add_w_imm(h as u32, h as u32, dst_advance);
            } else {
                self.hot().add_w_imm(10, dst_w, dst_advance);
                self.hot().str_w(10, 21, OFF_STATE_R + (rd as u32) * 4);
            }
            if stream_copy {
                self.hot().add_x_imm(dst_ptr, dst_ptr, dst_advance);
                self.hot().add_w_imm(17, 17, dst_advance);
            }
        }

        self.emit_write_gen_update(fp_reg, total_words, done_lbl, true);
        self.clear_recent();
        if seed_src_rc {
            self.rcache = Some((rn, 0));
        }

        if let Some((s_raw, s_pc)) = side_op {
            self.emit_non_control(s_raw, s_pc);
            if self.uses_flags && (s_raw & (1 << 20)) != 0 {
                self.flags_dirty_in_block = true;
            }
        }

        // Cold slow path (exact architectural order on page crossing / overlap / fault)
        let gpr_f = self.flush_promoted_gpr_items(self.written_promoted_gprs);
        let vfp_f = self.flush_promoted_vfp_items(self.written_promoted_vfp);
        let gpr_r = self.reload_promoted_gpr_items(0x7FFF);
        let vfp_r = self.flush_promoted_vfp_items(0xFFFF_FFFF);
        let fault_epi = if side_op.map_or(false, |(r, _)| self.uses_flags && (r & (1 << 20)) != 0) {
            self.epi_reached = true;
            self.epi_lbl
        } else {
            self.fault_epilogue_label()
        };

        self.scratch.cold.bind(slow_lbl);
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_f, false);
        Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_f, false, greg);
        let _ = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Ldm);
        let _ = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Stm);
        for grp in &m.groups {
            for &(_, ld_pc, mask, lwb) in &grp.ldms {
                self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rn as u32) * 4);
                if lwb {
                    self.scratch.cold.mov_w(14, 1);
                }
                self.scratch.cold.load_u32(2, mask);
                self.append_shard_mem_call(ShardHelper::Ldm, ld_pc, false);
                self.emit_cold_cbnz_to_cold(0, 12, fail_lbl);
                if lwb {
                    self.scratch.cold.add_w_imm(14, 14, mask.count_ones() * 4);
                    self.scratch.cold.str_w(14, 21, OFF_STATE_R + (rn as u32) * 4);
                }
            }
            for &(_, st_pc, mask, swb) in &grp.stms {
                self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rd as u32) * 4);
                if swb {
                    self.scratch.cold.mov_w(14, 1);
                }
                self.scratch.cold.load_u32(2, mask);
                self.append_shard_mem_call(ShardHelper::Stm, st_pc, false);
                self.emit_cold_cbnz_to_cold(0, 12, stm_fail_lbl);
                if swb {
                    self.scratch.cold.add_w_imm(14, 14, mask.count_ones() * 4);
                    self.scratch.cold.str_w(14, 21, OFF_STATE_R + (rd as u32) * 4);
                }
            }
        }
        if stream_copy {
            self.scratch.cold.movz_w(16, 0x2000, 0);
            self.scratch.cold.movz_w(17, 0x2000, 0);
        } else if seed_src_rc {
            self.scratch.cold.movz_w(16, 0x2000, 0);
        }
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_r, true);
        Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_r, true, greg);
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        self.scratch.cold.b_lbl(done_lbl);

        if let Some((s_raw, _)) = side_op {
            let (is_add, sets_flags, s_rd, s_rn, imm) = decode_split_side_addsub_imm(s_raw).unwrap();
            self.scratch.cold.bind(stm_fail_lbl);
            self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (s_rn as u32) * 4);
            match (is_add, sets_flags) {
                (true, true) => self.scratch.cold.adds_w_imm(9, 9, imm),
                (true, false) => self.scratch.cold.add_w_imm(9, 9, imm),
                (false, true) => self.scratch.cold.subs_w_imm(9, 9, imm),
                (false, false) => self.scratch.cold.sub_w_imm(9, 9, imm),
            }
            self.scratch.cold.str_w(9, 21, OFF_STATE_R + (s_rd as u32) * 4);
            if sets_flags && self.uses_flags {
                self.scratch.cold.mrs_nzcv(24);
                self.touched_w24 = true;
            }
        }
        self.scratch.cold.bind(fail_lbl);
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_r, true);
        Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_r, true, greg);
        self.scratch.cold.b_lbl(fault_epi);
        m.consumed
    }

    pub fn try_emit_coalesced_copy_run(
        &mut self,
        insns: &[IrInsn],
        start: usize,
        limit: usize,
    ) -> usize {
        if start + 3 >= limit || self.in_cond_depth != 0 {
            return 0;
        }
        let greg = self.guest_base_reg();
        let raw0 = insns[start].raw;
        let raw1 = insns[start + 1].raw;
        let is_vfp: bool;
        let is_vfp64: bool;
        let is_post: bool;
        let rn: u8;
        let rd: u8;
        let rt0: u8;
        let s_off0: u32;
        let d_off0: u32;

        if (raw0 & 0xFFF0_0000) == 0xE590_0000 && (raw1 & 0xFFF0_0000) == 0xE580_0000 {
            is_vfp = false;
            is_vfp64 = false;
            is_post = false;
            rn = ((raw0 >> 16) & 0xF) as u8;
            rd = ((raw1 >> 16) & 0xF) as u8;
            rt0 = ((raw0 >> 12) & 0xF) as u8;
            if rt0 != ((raw1 >> 12) & 0xF) as u8
                || rn == rd
                || rn == 15
                || rd == 15
                || rt0 == 15
                || rt0 == rn
                || rt0 == rd
            {
                return 0;
            }
            s_off0 = raw0 & 0xFFF;
            d_off0 = raw1 & 0xFFF;
        } else if (raw0 & 0xFFF0_0FFF) == 0xE490_0004 && (raw1 & 0xFFF0_0FFF) == 0xE480_0004 {
            is_vfp = false;
            is_vfp64 = false;
            is_post = true;
            rn = ((raw0 >> 16) & 0xF) as u8;
            rd = ((raw1 >> 16) & 0xF) as u8;
            rt0 = ((raw0 >> 12) & 0xF) as u8;
            if rt0 != ((raw1 >> 12) & 0xF) as u8
                || rn == rd
                || rn == 15
                || rd == 15
                || rt0 == 15
                || rt0 == rn
                || rt0 == rd
            {
                return 0;
            }
            s_off0 = 0;
            d_off0 = 0;
        } else if (raw0 & 0xFFB0_0F00) == 0xED90_0A00 && (raw1 & 0xFFB0_0F00) == 0xED80_0A00 {
            is_vfp = true;
            is_vfp64 = false;
            is_post = false;
            rn = ((raw0 >> 16) & 0xF) as u8;
            rd = ((raw1 >> 16) & 0xF) as u8;
            rt0 = ((((raw0 >> 12) & 0xF) * 2) + ((raw0 >> 22) & 1)) as u8;
            let rt1 = ((((raw1 >> 12) & 0xF) * 2) + ((raw1 >> 22) & 1)) as u8;
            if rt0 != rt1 || rn == rd || rn == 15 || rd == 15 {
                return 0;
            }
            s_off0 = (raw0 & 0xFF) * 4;
            d_off0 = (raw1 & 0xFF) * 4;
        } else if (raw0 & 0xFFF0_0F00) == 0xED90_0B00 && (raw1 & 0xFFF0_0F00) == 0xED80_0B00 {
            is_vfp = false;
            is_vfp64 = true;
            is_post = false;
            rn = ((raw0 >> 16) & 0xF) as u8;
            rd = ((raw1 >> 16) & 0xF) as u8;
            rt0 = ((raw0 >> 12) & 0xF) as u8;
            let rt1 = ((raw1 >> 12) & 0xF) as u8;
            if rt0 != rt1 || rn == rd || rn == 15 || rd == 15 {
                return 0;
            }
            s_off0 = (raw0 & 0xFF) * 4;
            d_off0 = (raw1 & 0xFF) * 4;
        } else {
            return 0;
        }

        let mut pairs = vec![(insns[start].pc, insns[start + 1].pc, rt0, s_off0, d_off0)];
        let mut idx = start + 2;
        while idx + 1 < limit && pairs.len() < 16 {
            let rk0 = insns[idx].raw;
            let rk1 = insns[idx + 1].raw;
            let k = pairs.len() as u32;
            let (rtk, sk, dk) = if is_post {
                if (rk0 & 0xFFF0_0FFF) != 0xE490_0004 || (rk1 & 0xFFF0_0FFF) != 0xE480_0004 {
                    break;
                }
                if ((rk0 >> 16) & 0xF) as u8 != rn || ((rk1 >> 16) & 0xF) as u8 != rd {
                    break;
                }
                let rtk = ((rk0 >> 12) & 0xF) as u8;
                if rtk != ((rk1 >> 12) & 0xF) as u8 || rtk == 15 || rtk == rn || rtk == rd {
                    break;
                }
                (rtk, k * 4, k * 4)
            } else if is_vfp64 {
                if (rk0 & 0xFFF0_0F00) != 0xED90_0B00 || (rk1 & 0xFFF0_0F00) != 0xED80_0B00 {
                    break;
                }
                if ((rk0 >> 16) & 0xF) as u8 != rn || ((rk1 >> 16) & 0xF) as u8 != rd {
                    break;
                }
                let rtk = ((rk0 >> 12) & 0xF) as u8;
                if rtk != ((rk1 >> 12) & 0xF) as u8 {
                    break;
                }
                let sk = (rk0 & 0xFF) * 4;
                let dk = (rk1 & 0xFF) * 4;
                if sk != s_off0 + k * 8 || dk != d_off0 + k * 8 {
                    break;
                }
                (rtk, sk, dk)
            } else if is_vfp {
                if (rk0 & 0xFFB0_0F00) != 0xED90_0A00 || (rk1 & 0xFFB0_0F00) != 0xED80_0A00 {
                    break;
                }
                if ((rk0 >> 16) & 0xF) as u8 != rn || ((rk1 >> 16) & 0xF) as u8 != rd {
                    break;
                }
                let rtk = ((((rk0 >> 12) & 0xF) * 2) + ((rk0 >> 22) & 1)) as u8;
                if rtk != ((((rk1 >> 12) & 0xF) * 2) + ((rk1 >> 22) & 1)) as u8 {
                    break;
                }
                let sk = (rk0 & 0xFF) * 4;
                let dk = (rk1 & 0xFF) * 4;
                if sk != s_off0 + k * 4 || dk != d_off0 + k * 4 {
                    break;
                }
                (rtk, sk, dk)
            } else {
                if (rk0 & 0xFFF0_0000) != 0xE590_0000 || (rk1 & 0xFFF0_0000) != 0xE580_0000 {
                    break;
                }
                if ((rk0 >> 16) & 0xF) as u8 != rn || ((rk1 >> 16) & 0xF) as u8 != rd {
                    break;
                }
                let rtk = ((rk0 >> 12) & 0xF) as u8;
                if rtk != ((rk1 >> 12) & 0xF) as u8 || rtk == 15 || rtk == rn || rtk == rd {
                    break;
                }
                let sk = rk0 & 0xFFF;
                let dk = rk1 & 0xFFF;
                if sk != s_off0 + k * 4 || dk != d_off0 + k * 4 {
                    break;
                }
                (rtk, sk, dk)
            };
            pairs.push((insns[idx].pc, insns[idx + 1].pc, rtk, sk, dk));
            idx += 2;
        }

        let count = pairs.len();
        if count < 2 {
            return 0;
        }
        let elem_sz = if is_vfp64 { 8u32 } else { 4u32 };
        let span = (count as u32) * elem_sz;
        debug_assert!(self.plan.needs_mem_reads && self.plan.needs_mem_writes);
        let (rd_sh, wr_sh) = if is_vfp64 {
            (ShardHelper::Rd64, ShardHelper::Wr64)
        } else {
            (self.try_rd_helper(4), ShardHelper::TryWr32)
        };
        let _ = self.scratch.helpers.get_or_alloc(self.obj, rd_sh);
        let _ = self.scratch.helpers.get_or_alloc(self.obj, wr_sh);
        let had_w8 = self.w8_has_fpscr_bad;

        // BN3 + CO-2b: Reuse live `rcache`/`wcache` (including `cache_alias_base` aliases) on
        // non-post-inc word copy runs instead of clearing caches and re-walking both page tables.
        let mut reuse_src_rc = false;
        let mut reuse_src_wc = false;
        let mut src_c_off = 0i32;
        let mut reuse_dst_wc = false;
        let mut dst_c_off = 0i32;
        if self.in_cond_depth == 0 && !is_post {
            let (src_eff_rn, src_alias_off) = self
                .cache_alias_base
                .get(&insns[start].pc)
                .copied()
                .unwrap_or((rn, 0));
            let (dst_eff_rd, dst_alias_off) = self
                .cache_alias_base
                .get(&insns[start + 1].pc)
                .copied()
                .unwrap_or((rd, 0));
            if let Some((rc_rn, c_off)) = self.rcache {
                if rc_rn == src_eff_rn {
                    let adj_c_off = c_off - src_alias_off;
                    let d_min = (s_off0 as i32) - adj_c_off;
                    let d_max = d_min + (span as i32);
                    if (d_min >= 0 && d_max <= 4096 && d_min <= 512)
                        || (d_min < 0 && (-d_min) <= 512 && span <= 4096)
                    {
                        reuse_src_rc = true;
                        src_c_off = adj_c_off;
                    }
                }
            }
            if !reuse_src_rc && self.plan.wcache_ptr_reg.is_some() {
                if let Some((wc_rn, c_off)) = self.wcache {
                    if wc_rn == src_eff_rn {
                        let adj_c_off = c_off - src_alias_off;
                        let d_min = (s_off0 as i32) - adj_c_off;
                        let d_max = d_min + (span as i32);
                        if (d_min >= 0 && d_max <= 4096 && d_min <= 512)
                            || (d_min < 0 && (-d_min) <= 512 && span <= 4096)
                        {
                            reuse_src_wc = true;
                            src_c_off = adj_c_off;
                        }
                    }
                }
            }
            if self.plan.wcache_fp_reg.is_some() && self.plan.wcache_ptr_reg.is_some() {
                if let Some((wc_rn, c_off)) = self.wcache {
                    if wc_rn == dst_eff_rd {
                        let adj_c_off = c_off - dst_alias_off;
                        let d_min = (d_off0 as i32) - adj_c_off;
                        let d_max = d_min + (span as i32);
                        if (d_min >= 0 && d_max <= 4096 && d_min <= 512)
                            || (d_min < 0 && (-d_min) <= 512 && span <= 4096)
                        {
                            reuse_dst_wc = true;
                            dst_c_off = adj_c_off;
                        }
                    }
                }
            }
        }
        let had_rc = self.rcache.is_some();
        let had_wc = self.wcache.is_some();
        if is_post {
            self.clear_mem_caches();
        }

        let slow_lbl = self.new_label();
        let done_lbl = self.new_label();
        let pc0 = insns[start].pc;

        let reg_map = self.plan.reg_map;
        let vfp_map = self.plan.vfp_map;
        // BT1a: Buffer all loads into free scratch regs (`q0..q4` + unpromoted `q5..q7` + `x10` + `w11`)
        // before storing to `dst_ptr` so backward overlap (`dst < src`) is 100% exact, cutting the
        // overlap check from 4 insns (`sub; add; cmp; b.ls`) to 3 (`sub; cmp #span; b.lo`) and
        // eliminating it completely for `rn == rd && d_off0 <= s_off0`.
        let mut q_free = [0u32; 8];
        let mut n_q_free = 0usize;
        for q in 0..8u32 {
            if q < 5 || !vfp_map.iter().any(|&m| m == Some(q as u8)) {
                q_free[n_q_free] = q;
                n_q_free += 1;
            }
        }
        let n_q_needed = (span / 16) as usize;
        let buffered = !is_post && n_q_needed <= n_q_free;

        let provably_disjoint =
            rn == rd && (d_off0.abs_diff(s_off0) >= span || (buffered && d_off0 <= s_off0));
        let need_src_w = !provably_disjoint || (!reuse_src_rc && !reuse_src_wc) || is_post;
        let need_dst_w = !provably_disjoint || !reuse_dst_wc || is_post;
        let src_w = if need_src_w {
            if s_off0 == 0 {
                self.reg_or_load(13, rn, pc0)
            } else {
                let b = self.reg_or_load(9, rn, pc0);
                self.hot().add_w_imm(13, b, s_off0);
                13
            }
        } else {
            13
        };
        let dst_w = if need_dst_w {
            if d_off0 == 0 {
                self.reg_or_load(14, rd, pc0)
            } else {
                let b = self.reg_or_load(10, rd, pc0);
                self.hot().add_w_imm(14, b, d_off0);
                14
            }
        } else {
            14
        };

        // Determine architectural transfer regs (and whether `rn` is overwritten) BEFORE `src_ptr`
        // resolution so BT1b can seed `(x15, w16)` (`rcache`) cleanly with zero extra moves.
        let mut last_idx: Vec<(u8, usize)> = Vec::new();
        for (k, &(_, _, rtk, _, _)) in pairs.iter().enumerate() {
            if let Some(entry) = last_idx.iter_mut().find(|e| e.0 == rtk) {
                entry.1 = k;
            } else {
                last_idx.push((rtk, k));
            }
        }
        let rn_written = is_post || (!is_vfp && !is_vfp64 && last_idx.iter().any(|&(r, _)| r == rn));
        let rd_written = is_post || (!is_vfp && !is_vfp64 && last_idx.iter().any(|&(r, _)| r == rd));
        let seed_dst_wc = !is_post
            && !reuse_dst_wc
            && !reuse_src_wc
            && !had_wc
            && self.in_cond_depth == 0
            && self.plan.wcache_fp_reg.is_some()
            && !self.wcache_seed_pcs.is_empty()
            && !rd_written
            && d_off0 <= 4095
            && Self::block_prefers_wcache_base(insns, start + count * 2, insns.len(), rd);
        let cur_rc_rn = self.rcache.map(|(r, _)| r);
        let seed_src_rc = !is_post
            && !reuse_src_rc
            && !reuse_src_wc
            && self.in_cond_depth == 0
            && self.plan.needs_mem_reads
            && self.plan.wcache_ptr_reg != Some(15)
            && !rn_written
            && Self::block_prefers_rcache_base(insns, start + count * 2, insns.len(), rn, cur_rc_rn);

        self.emit_materialize_nzcv();
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;
        if !provably_disjoint {
            self.hot().sub_w(9, dst_w, src_w);
            if buffered {
                self.hot().cmp_w_imm(9, span);
                self.emit_cold_b(CC_LO, slow_lbl);
            } else {
                self.hot().add_w_imm(9, 9, span - 1);
                self.hot().cmp_w_imm(9, 2 * span - 2);
                self.emit_cold_b(CC_LS, slow_lbl);
            }
        }

        let src_ptr = if reuse_src_rc || reuse_src_wc {
            let off_r = if reuse_src_rc { 16u32 } else { 17u32 };
            let base_p = if reuse_src_rc {
                15u32
            } else {
                self.plan.wcache_ptr_reg.unwrap() as u32
            };
            let d_min = (s_off0 as i32) - src_c_off;
            if d_min >= 0 {
                let d_max = (d_min as u32) + span;
                self.hot().cmp_w_imm(off_r, 4096 - d_max);
                self.emit_cold_b(CC_HI, slow_lbl);
                if d_min == 0 {
                    base_p
                } else {
                    self.hot().add_x_imm(9, base_p, d_min as u32);
                    9
                }
            } else {
                let lo = (-d_min) as u32;
                self.hot().sub_w_imm(10, off_r, lo);
                self.hot().cmp_w_imm(10, 4096 - span);
                self.emit_cold_b(CC_HI, slow_lbl);
                self.hot().sub_x_imm(9, base_p, lo);
                9
            }
        } else if seed_src_rc {
            self.emit_fast_read_check(src_w, span, slow_lbl, 16);
            self.hot().add_x_uxtw(15, 11, src_w, 0);
            15
        } else {
            self.emit_fast_read_check(src_w, span, slow_lbl, 12);
            self.hot().add_x_uxtw(9, 11, src_w, 0);
            9
        };

        let (fp_reg, dst_ptr) = if reuse_dst_wc {
            let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
            let ptr_c = self.plan.wcache_ptr_reg.unwrap() as u32;
            let d_min = (d_off0 as i32) - dst_c_off;
            if d_min >= 0 {
                let d_max = (d_min as u32) + span;
                self.hot().cmp_w_imm(17, 4096 - d_max);
                self.emit_cold_b(CC_HI, slow_lbl);
                let dp = if d_min == 0 {
                    ptr_c
                } else {
                    self.hot().add_x_imm(12, ptr_c, d_min as u32);
                    12
                };
                (fp_c, dp)
            } else {
                let lo = (-d_min) as u32;
                self.hot().sub_w_imm(10, 17, lo);
                self.hot().cmp_w_imm(10, 4096 - span);
                self.emit_cold_b(CC_HI, slow_lbl);
                self.hot().sub_x_imm(12, ptr_c, lo);
                (fp_c, 12)
            }
        } else if seed_dst_wc {
            let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
            let (fp_r, ptr_r) = self.emit_write_page_resolve_into(dst_w, span, slow_lbl, fp_c, 17);
            if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                let ptr_c = ptr_c as u32;
                self.hot().add_x_uxtw(ptr_c, ptr_r, 17, 0);
                (fp_r, ptr_c)
            } else {
                self.hot().add_x_uxtw(12, ptr_r, 17, 0);
                (fp_r, 12)
            }
        } else {
            let (fp_r, ptr_r) = self.emit_write_page_resolve(dst_w, span, slow_lbl, 0);
            self.hot().add_x_uxtw(12, ptr_r, 10, 0);
            (fp_r, 12)
        };

        // Commit only the last written word/doubleword for each distinct transferred reg (in order
        // of first appearance), pruning registers dead via intra-function/interprocedural liveness
        // (BT1c) or immediate `BX lr` / `MOV pc, lr` return (BN2).
        let followed_by_lr_ret = self.in_cond_depth == 0
            && self.fast_abi
            && !self.ctx.cfg.block_entry_hooks
            && start + count * 2 + 1 == insns.len()
            && matches!(insns[start + count * 2].raw, 0xE12F_FF1E | 0xE1A0_F00E);
        if !is_post && !is_vfp && !is_vfp64 {
            for &(rtk, _) in &last_idx {
                self.invalidate_rcache_reg(rtk);
            }
        }
        let live_after = self.block_copy_live_after(insns, start + count * 2);
        last_idx.retain(|&(rtk, _)| {
            if is_vfp64 {
                (live_after & (3u64 << (16 + rtk * 2))) != 0
            } else if is_vfp {
                (live_after & (1u64 << (16 + rtk))) != 0
            } else {
                (live_after & (1u64 << rtk)) != 0
            }
        });
        if followed_by_lr_ret {
            last_idx.retain(|&(rtk, _)| {
                if is_vfp64 {
                    (self.return_live_vfp & (3u32 << (rtk * 2))) != 0
                } else if is_vfp {
                    (self.return_live_vfp & (1u32 << rtk)) != 0
                } else {
                    rtk == 14 || (self.return_live_gprs & (1u16 << rtk)) != 0
                }
            });
        }

        // BN3: When an odd-word GPR copy has only a single live reg at the trailing 4B word,
        // load directly into its target reg (or `w10`/`w11`) and store to `[x21]` without reloading!
        let fuse_tail_w4 = !is_vfp
            && !is_vfp64
            && (span & 7) == 4
            && last_idx.len() == 1
            && last_idx[0].1 == count - 1;

        if buffered {
            let mut off = 0u32;
            let mut qi = 0usize;
            while qi + 1 < n_q_needed {
                self.hot().ldp_q(q_free[qi], q_free[qi + 1], src_ptr, off as i32);
                off += 32;
                qi += 2;
            }
            if qi < n_q_needed {
                self.hot().ldr_q(q_free[qi], src_ptr, off);
                off += 16;
            }
            let has_x8 = off + 8 <= span;
            let x8_off = off;
            if has_x8 {
                self.hot().ldr_x(10, src_ptr, off);
                off += 8;
            }
            let has_w4 = off + 4 <= span;
            let w4_off = off;
            let w4_reg = if has_w4 {
                if fuse_tail_w4 {
                    let rtk = last_idx[0].0;
                    let d0 = reg_map[rtk as usize].map_or(11u32, |h| h as u32);
                    self.hot().ldr_w(d0, src_ptr, off);
                    d0
                } else {
                    self.hot().ldr_w(11, src_ptr, off);
                    11
                }
            } else {
                11
            };

            let mut soff = 0u32;
            let mut sqi = 0usize;
            while sqi + 1 < n_q_needed {
                self.hot().stp_q(q_free[sqi], q_free[sqi + 1], dst_ptr, soff as i32);
                soff += 32;
                sqi += 2;
            }
            if sqi < n_q_needed {
                self.hot().str_q(q_free[sqi], dst_ptr, soff);
            }
            if has_x8 {
                self.hot().str_x(10, dst_ptr, x8_off);
            }
            if has_w4 {
                self.hot().str_w(w4_reg, dst_ptr, w4_off);
                if fuse_tail_w4 {
                    let rtk = last_idx[0].0;
                    if reg_map[rtk as usize].is_none() {
                        self.hot().str_w(11, 21, OFF_STATE_R + (rtk as u32) * 4);
                    }
                }
            }
        } else {
            let mut off = 0u32;
            while off + 32 <= span {
                self.hot().ldp_q(0, 1, src_ptr, off as i32);
                self.hot().stp_q(0, 1, dst_ptr, off as i32);
                off += 32;
            }
            while off + 16 <= span {
                self.hot().ldr_q(0, src_ptr, off);
                self.hot().str_q(0, dst_ptr, off);
                off += 16;
            }
            while off + 8 <= span {
                self.hot().ldr_x(10, src_ptr, off);
                self.hot().str_x(10, dst_ptr, off);
                off += 8;
            }
            if off + 4 <= span {
                if fuse_tail_w4 {
                    let rtk = last_idx[0].0;
                    let d0 = reg_map[rtk as usize].map_or(10u32, |h| h as u32);
                    self.hot().ldr_w(d0, src_ptr, off);
                    self.hot().str_w(d0, dst_ptr, off);
                    if reg_map[rtk as usize].is_none() {
                        self.hot().str_w(10, 21, OFF_STATE_R + (rtk as u32) * 4);
                    }
                } else {
                    self.hot().ldr_w(10, src_ptr, off);
                    self.hot().str_w(10, dst_ptr, off);
                }
            }
        }

        if !fuse_tail_w4 {
            // In buffered mode, `dst_ptr` holds the exact pre-store bytes of `src_ptr[0..span]`
            // even under backward overlap (`dst < src`).
            let wb_ptr = if buffered { dst_ptr } else { src_ptr };
            for (rtk, last_k) in last_idx {
                let src_o = (last_k as u32) * elem_sz;
                if is_vfp64 {
                    self.hot().ldr_x(10, wb_ptr, src_o);
                    self.hot().stur_x(10, greg, (OFF_GUEST_VFP + (rtk as u32) * 8) as i32);
                } else if is_vfp {
                    let d0 = vfp_map[rtk as usize].map_or(0u32, |s| s as u32);
                    self.hot().ldr_s(d0, wb_ptr, src_o);
                    if vfp_map[rtk as usize].is_none() {
                        self.hot().str_s(0, greg, OFF_GUEST_VFP + (rtk as u32) * 4);
                    }
                } else {
                    let d0 = reg_map[rtk as usize].map_or(10u32, |h| h as u32);
                    self.hot().ldr_w(d0, wb_ptr, src_o);
                    if reg_map[rtk as usize].is_none() {
                        self.hot().str_w(10, 21, OFF_STATE_R + (rtk as u32) * 4);
                    }
                }
            }
        }

        if is_post {
            if let Some(h) = reg_map[rn as usize] {
                self.hot().add_w_imm(h as u32, h as u32, span);
            } else {
                self.hot().add_w_imm(10, src_w, span);
                self.hot().str_w(10, 21, OFF_STATE_R + (rn as u32) * 4);
            }
            if let Some(h) = reg_map[rd as usize] {
                self.hot().add_w_imm(h as u32, h as u32, span);
            } else {
                self.hot().add_w_imm(10, dst_w, span);
                self.hot().str_w(10, 21, OFF_STATE_R + (rd as u32) * 4);
            }
        }

        if reuse_dst_wc {
            self.emit_wcache_hit_write_gen_update(fp_reg, count as u32, done_lbl, true);
        } else {
            self.emit_write_gen_update(fp_reg, count as u32, done_lbl, true);
            if seed_dst_wc {
                self.wcache = Some((rd, d_off0 as i32));
                self.wcache_gen_stamped = true;
            }
        }
        if seed_src_rc {
            self.rcache = Some((rn, s_off0 as i32));
        }

        // Cold fallback
        let fault_epi = self.fault_epilogue_label();
        self.scratch.cold.bind(slow_lbl);
        for &(ld_pc, st_pc, rtk, sk, dk) in &pairs {
            if let Some(h) = reg_map[rn as usize] {
                self.scratch.cold.mov_w(1, h as u32);
            } else {
                self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rn as u32) * 4);
            }
            if !is_post && sk != 0 {
                self.scratch.cold.add_w_imm(1, 1, sk);
            }
            self.append_shard_mem_call(rd_sh, ld_pc, true);
            self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
            if is_vfp64 {
                self.scratch.cold.stur_x(0, greg, (OFF_GUEST_VFP + (rtk as u32) * 8) as i32);
            } else if is_vfp {
                if let Some(s) = vfp_map[rtk as usize] {
                    self.scratch.cold.fmov_s_w(s as u32, 0);
                } else {
                    self.scratch.cold.str_w(0, greg, OFF_GUEST_VFP + (rtk as u32) * 4);
                }
            } else if let Some(h) = reg_map[rtk as usize] {
                self.scratch.cold.mov_w(h as u32, 0);
            } else {
                self.scratch.cold.str_w(0, 21, OFF_STATE_R + (rtk as u32) * 4);
            }
            if is_post {
                if let Some(h) = reg_map[rn as usize] {
                    self.scratch.cold.add_w_imm(h as u32, h as u32, 4);
                } else {
                    self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                    self.scratch.cold.add_w_imm(9, 9, 4);
                    self.scratch.cold.str_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                }
            }
            if is_vfp64 {
                self.scratch.cold.mov_x(2, 0);
            } else {
                self.scratch.cold.mov_w(2, 0);
            }
            if let Some(h) = reg_map[rd as usize] {
                self.scratch.cold.mov_w(1, h as u32);
            } else {
                self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rd as u32) * 4);
            }
            if !is_post && dk != 0 {
                self.scratch.cold.add_w_imm(1, 1, dk);
            }
            self.append_shard_mem_call(wr_sh, st_pc, true);
            self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
            if is_post {
                if let Some(h) = reg_map[rd as usize] {
                    self.scratch.cold.add_w_imm(h as u32, h as u32, 4);
                } else {
                    self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (rd as u32) * 4);
                    self.scratch.cold.add_w_imm(9, 9, 4);
                    self.scratch.cold.str_w(9, 21, OFF_STATE_R + (rd as u32) * 4);
                }
            }
        }
        if (had_rc || seed_src_rc) && self.plan.needs_mem_reads {
            self.scratch.cold.movz_w(16, 0x2000, 0);
        }
        if (had_wc || seed_dst_wc) && self.plan.wcache_fp_reg.is_some() {
            self.scratch.cold.movz_w(17, 0x2000, 0);
        }
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        self.scratch.cold.b_lbl(done_lbl);
        count * 2
    }

    pub fn try_emit_coalesced_mem_run(
        &mut self,
        insns: &[IrInsn],
        start: usize,
        limit: usize,
    ) -> usize {
        let greg = self.guest_base_reg();
        if start + 1 >= limit {
            return 0;
        }
        let raw0 = insns[start].raw;
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Kind { Vldr, Vstr, Vldr64, Vstr64, Ldr, Str, PostStr, PostLdr }
        let kind = if (raw0 & 0xFF30_0F00) == 0xED10_0A00 {
            Kind::Vldr
        } else if (raw0 & 0xFF30_0F00) == 0xED00_0A00 {
            Kind::Vstr
        } else if (raw0 & 0xFF70_0F00) == 0xED10_0B00 {
            Kind::Vldr64
        } else if (raw0 & 0xFF70_0F00) == 0xED00_0B00 {
            Kind::Vstr64
        } else if (raw0 & 0xFF70_0000) == 0xE510_0000 {
            Kind::Ldr
        } else if (raw0 & 0xFF70_0000) == 0xE500_0000 {
            Kind::Str
        } else if (raw0 & 0xFFF0_0FFF) == 0xE480_0004 {
            Kind::PostStr
        } else if (raw0 & 0xFFF0_0FFF) == 0xE490_0004 {
            Kind::PostLdr
        } else {
            return 0;
        };

        let rn = ((raw0 >> 16) & 0xF) as u8;
        if rn == 15 {
            return 0;
        }
        let is_vfp = matches!(kind, Kind::Vldr | Kind::Vstr);
        let is_vfp64 = matches!(kind, Kind::Vldr64 | Kind::Vstr64);
        let is_post_inc = matches!(kind, Kind::PostStr | Kind::PostLdr);
        let is_load = matches!(kind, Kind::Vldr | Kind::Vldr64 | Kind::Ldr | Kind::PostLdr);
        let elem_sz = if is_vfp64 { 8i32 } else { 4i32 };

        let mut run: Vec<(u32, i32, u8)> = Vec::new();
        let mut min_off: i32;
        let mut max_off: i32;
        let mut rn_overwritten: bool;

        if is_post_inc {
            let pat = raw0 & 0xFFF0_0FFF;
            let mut idx = start;
            while idx < limit && run.len() < 16 {
                let rk = insns[idx].raw;
                if (rk & 0xFFF0_0FFF) != pat || ((rk >> 16) & 0xF) as u8 != rn {
                    break;
                }
                let reg_k = ((rk >> 12) & 0xF) as u8;
                if reg_k == 15 || reg_k == rn {
                    break;
                }
                run.push((insns[idx].pc, (run.len() * 4) as i32, reg_k));
                idx += 1;
            }
            if run.len() < 2 {
                return 0;
            }
            min_off = 0;
            max_off = ((run.len() - 1) * 4) as i32;
            rn_overwritten = false;
        } else {
            let mask = if is_vfp {
                0xFF30_0F00
            } else if is_vfp64 {
                0xFF70_0F00
            } else {
                0xFF70_0000
            };
            let pat = raw0 & mask;
            let decode_item = |raw: u32| -> Option<(u8, i32)> {
                if (raw & mask) != pat || ((raw >> 16) & 0xF) as u8 != rn {
                    return None;
                }
                let (reg, imm) = if is_vfp {
                    let r = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as u8;
                    (r, ((raw & 0xFF) * 4) as i32)
                } else if is_vfp64 {
                    let r = ((raw >> 12) & 0xF) as u8;
                    (r, ((raw & 0xFF) * 4) as i32)
                } else {
                    let r = ((raw >> 12) & 0xF) as u8;
                    if r == 15 {
                        return None;
                    }
                    (r, (raw & 0xFFF) as i32)
                };
                let off = if (raw & (1 << 23)) != 0 { imm } else { -imm };
                Some((reg, off))
            };
            let Some((first_reg, first_off)) = decode_item(raw0) else { return 0 };
            run.push((insns[start].pc, first_off, first_reg));
            min_off = first_off;
            max_off = first_off;
            rn_overwritten = kind == Kind::Ldr && first_reg == rn;
            let mut idx = start + 1;
            while idx < limit && run.len() < 16 && !rn_overwritten {
                let Some((reg_k, off_k)) = decode_item(insns[idx].raw) else { break };
                if ((off_k - first_off) & 3) != 0 {
                    break;
                }
                let new_min = min_off.min(off_k);
                let new_max = max_off.max(off_k);
                if (new_max + elem_sz) - new_min > 256 {
                    break;
                }
                run.push((insns[idx].pc, off_k, reg_k));
                min_off = new_min;
                max_off = new_max;
                if kind == Kind::Ldr && reg_k == rn {
                    rn_overwritten = true;
                }
                idx += 1;
            }
            if run.len() < 2 {
                return 0;
            }
        }

        let count = run.len();
        debug_assert!(self.needs_memory_reg);
        let had_w8 = self.w8_has_fpscr_bad;
        let span_i = (max_off + elem_sz) - min_off;
        let span = span_i as u32;
        let mut reuse_rcache = false;
        let mut reuse_rcache_from_wc = false;
        let mut cache_base_off = min_off;
        let mut reuse_wcache = false;
        let mut wcache_base_off = min_off;
        let cache_rn = if !is_post_inc && matches!(kind, Kind::Ldr | Kind::Str) {
            self.cache_alias_base
                .get(&run[0].0)
                .copied()
                .filter(|&(_, d)| d == 0)
                .map_or(rn, |(ar, _)| ar)
        } else {
            rn
        };
        let cache_rn_overwritten = if cache_rn == rn {
            rn_overwritten
        } else {
            kind == Kind::Ldr && run.iter().any(|&(_, _, rk)| rk == cache_rn)
        };
        if is_load && self.in_cond_depth == 0 {
            if let Some((rc_rn, c_off)) = self.rcache {
                if rc_rn == cache_rn {
                    let d_min = min_off - c_off;
                    let d_max = (max_off + elem_sz) - c_off;
                    let pos_ok = d_min >= 0 && d_max <= 4096 && d_min <= 512;
                    let neg_ok = d_min < 0 && (-d_min) <= 512 && span_i <= 4096;
                    if pos_ok || neg_ok {
                        reuse_rcache = true;
                        cache_base_off = c_off;
                    }
                }
            }
            // BM3: Fall back to live `wcache` (`w17`, `ptr_c`) on coalesced reads (e.g. stack loads
            // immediately after `PUSH` in `#7 0x00190F58`), matching `try_emit_cached_read`/`VLDM`.
            if !reuse_rcache && !is_post_inc && self.plan.wcache_ptr_reg.is_some() {
                if let Some((wc_rn, c_off)) = self.wcache {
                    if wc_rn == cache_rn {
                        let d_min = min_off - c_off;
                        let d_max = (max_off + elem_sz) - c_off;
                        let direct_zero_ok = !is_vfp64 && (max_off - c_off) <= 252 && ((min_off - c_off) & 3) == 0;
                        let pos_ok = d_min >= 0 && d_max <= 4096 && d_min <= 512 && (d_min > 0 || direct_zero_ok);
                        let neg_ok = d_min < 0 && (-d_min) <= 512 && span_i <= 4096;
                        if pos_ok || neg_ok {
                            reuse_rcache = true;
                            reuse_rcache_from_wc = true;
                            cache_base_off = c_off;
                        }
                    }
                }
            }
        } else if !is_load && self.in_cond_depth == 0 && self.plan.wcache_fp_reg.is_some() {
            if let Some((wc_rn, c_off)) = self.wcache {
                if wc_rn == cache_rn {
                    let d_min = min_off - c_off;
                    let d_max = (max_off + elem_sz) - c_off;
                    let pos_ok = d_min >= 0 && d_max <= 4096 && (d_min & 3) == 0 && d_min <= 512;
                    let neg_ok = d_min < 0 && (-d_min) <= 512 && span_i <= 4096;
                    if pos_ok || neg_ok {
                        reuse_wcache = true;
                        wcache_base_off = c_off;
                    }
                }
            }
        }
        if is_load {
            if !is_vfp && !is_vfp64 {
                for &(_, _, reg_k) in &run {
                    self.invalidate_rcache_reg(reg_k);
                }
            }
        }
        if is_post_inc {
            self.shift_caches_on_rn_delta(rn, span_i);
        }
        self.emit_materialize_nzcv();
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;

        let pc0 = run[0].0;
        let off0_run = run[0].1;
        // CR-3: Fold constant global addresses (`block_const_addrs`) into coalesced loads & stores.
        let const_min_addr = if !is_post_inc && self.in_cond_depth == 0 {
            self.block_const_addrs
                .get(&pc0)
                .map(|&c0| c0.wrapping_add((min_off - off0_run) as u32))
                .filter(|&ca| {
                    let ok_span = (ca & 0xFFF) <= 4096 - span;
                    if is_load {
                        (ca >> 12) < 4096 && ok_span
                    } else {
                        (ca >> 20) < 4096 && ok_span
                    }
                })
        } else {
            None
        };
        let skip_addr_w = !is_load && const_min_addr.is_some();
        let addr_w = if !reuse_rcache && !reuse_wcache && !skip_addr_w {
            if min_off == 0 {
                let aw = self.reg_or_load(13, rn, pc0);
                if is_post_inc && self.plan.reg_map[rn as usize].is_none() && aw != 13 {
                    self.hot().mov_w(13, aw);
                    13
                } else {
                    aw
                }
            } else {
                let base = self.reg_or_load(9, rn, pc0);
                if min_off > 0 {
                    self.hot().add_w_imm(13, base, min_off as u32);
                } else {
                    self.hot().sub_w_imm(13, base, (-min_off) as u32);
                }
                13
            }
        } else {
            13
        };

        let slow_lbl = self.new_label();
        let done_lbl = self.new_label();
        let reg_map = self.plan.reg_map;
        let vfp_map = self.plan.vfp_map;

        fn emit_coalesced_read_loads<E: EmitA64 + ?Sized>(
            out: &mut E,
            run: &[(u32, i32, u8)],
            base_ptr: u32,
            rel_base: i32,
            is_vfp: bool,
            is_vfp64: bool,
            reg_map: &[Option<u8>; 15],
            vfp_map: &[Option<u8>; 32],
            keep_w14_idx: Option<usize>,
            keep_w0_idx: Option<usize>,
            guest_reg: u32,
        ) {
            let count = run.len();
            let mut k = 0usize;
            while k < count {
                let (_, off0, reg0) = run[k];
                let rel0 = (off0 - rel_base) as i32;
                let mut paired = false;
                if is_vfp64 {
                    if k + 1 < count && (rel0 & 7) == 0 {
                        let (_, off1, reg1) = run[k + 1];
                        if (off1 - rel_base) == rel0 + 8 && reg1 != reg0 {
                            out.ldp_x(9, 10, base_ptr, rel0);
                            out.stur_x(9, guest_reg, (OFF_GUEST_VFP + (reg0 as u32) * 8) as i32);
                            out.stur_x(10, guest_reg, (OFF_GUEST_VFP + (reg1 as u32) * 8) as i32);
                            paired = true;
                        }
                    }
                    if paired {
                        k += 2;
                    } else {
                        if (rel0 & 7) == 0 {
                            out.ldr_x(9, base_ptr, rel0 as u32);
                        } else {
                            out.ldur_x(9, base_ptr, rel0);
                        }
                        out.stur_x(9, guest_reg, (OFF_GUEST_VFP + (reg0 as u32) * 8) as i32);
                        k += 1;
                    }
                    continue;
                }
                if k + 1 < count {
                    let (_, off1, reg1) = run[k + 1];
                    let rel1 = (off1 - rel_base) as i32;
                    if rel1 == rel0 + 4 || (rel1 == rel0 - 4 && reg1 != reg0) {
                        let asc = rel1 == rel0 + 4;
                        let (lo_rel, r_lo, r_hi, i_lo, i_hi) = if asc {
                            (rel0, reg0, reg1, k, k + 1)
                        } else {
                            (rel1, reg1, reg0, k + 1, k)
                        };
                        if is_vfp {
                            let d0 = vfp_map[r_lo as usize].map_or(0u32, |s| s as u32);
                            let d1 = vfp_map[r_hi as usize].map_or(1u32, |s| s as u32);
                            if d0 != d1 {
                                out.ldp_s(d0, d1, base_ptr, lo_rel);
                                if vfp_map[r_lo as usize].is_none()
                                    && vfp_map[r_hi as usize].is_none()
                                    && r_hi == r_lo + 1
                                {
                                    out.stp_s(0, 1, guest_reg, (OFF_GUEST_VFP + (r_lo as u32) * 4) as i32);
                                } else {
                                    if vfp_map[r_lo as usize].is_none() {
                                        out.str_s(0, guest_reg, OFF_GUEST_VFP + (r_lo as u32) * 4);
                                    }
                                    if vfp_map[r_hi as usize].is_none() {
                                        out.str_s(1, guest_reg, OFF_GUEST_VFP + (r_hi as u32) * 4);
                                    }
                                }
                                paired = true;
                            }
                        } else {
                            let s0 = if keep_w14_idx == Some(i_lo) {
                                14u32
                            } else if keep_w0_idx == Some(i_lo) {
                                0u32
                            } else {
                                9u32
                            };
                            let s1 = if keep_w14_idx == Some(i_hi) {
                                14u32
                            } else if keep_w0_idx == Some(i_hi) {
                                0u32
                            } else {
                                10u32
                            };
                            let d0 = reg_map[r_lo as usize].map_or(s0, |h| h as u32);
                            let d1 = reg_map[r_hi as usize].map_or(s1, |h| h as u32);
                            if d0 != d1 {
                                out.ldp_w(d0, d1, base_ptr, lo_rel);
                                if reg_map[r_lo as usize].is_none()
                                    && reg_map[r_hi as usize].is_none()
                                    && r_hi == r_lo + 1
                                {
                                    out.stp_w(s0, s1, 21, (OFF_STATE_R + (r_lo as u32) * 4) as i32);
                                } else if reg_map[r_lo as usize].is_none()
                                    && reg_map[r_hi as usize].is_none()
                                    && r_lo == r_hi + 1
                                {
                                    out.stp_w(s1, s0, 21, (OFF_STATE_R + (r_hi as u32) * 4) as i32);
                                } else {
                                    if reg_map[r_lo as usize].is_none() {
                                        out.str_w(s0, 21, OFF_STATE_R + (r_lo as u32) * 4);
                                    }
                                    if reg_map[r_hi as usize].is_none() {
                                        out.str_w(s1, 21, OFF_STATE_R + (r_hi as u32) * 4);
                                    }
                                }
                                paired = true;
                            }
                        }
                    }
                }
                if paired {
                    k += 2;
                } else {
                    if is_vfp {
                        let d0 = vfp_map[reg0 as usize].map_or(0u32, |s| s as u32);
                        out.ldr_s(d0, base_ptr, rel0 as u32);
                        if vfp_map[reg0 as usize].is_none() {
                            out.str_s(0, guest_reg, OFF_GUEST_VFP + (reg0 as u32) * 4);
                        }
                    } else {
                        let s0 = if keep_w14_idx == Some(k) {
                            14u32
                        } else if keep_w0_idx == Some(k) {
                            0u32
                        } else {
                            9u32
                        };
                        let d0 = reg_map[reg0 as usize].map_or(s0, |h| h as u32);
                        out.ldr_w(d0, base_ptr, rel0 as u32);
                        if reg_map[reg0 as usize].is_none() {
                            out.str_w(s0, 21, OFF_STATE_R + (reg0 as u32) * 4);
                        }
                    }
                    k += 1;
                }
            }
        }

        if is_load {
            debug_assert!(self.plan.needs_mem_reads);
            // BD2a: Keep up to 2 final distinct unpromoted GPRs live in (w14, w0) across `done_lbl`
            // so the consumer immediately after a coalesced load run avoids a store-to-load reload!
            let post_inc_clobbers_w14 = is_post_inc && reg_map[rn as usize].is_none();
            let mut keep_w0: Option<(usize, u8)> = None;
            let mut keep_w14: Option<(usize, u8)> = None;
            if !is_vfp && !is_vfp64 && self.in_cond_depth == 0 {
                let mut seen = 0u16;
                for idx in (0..count).rev() {
                    let r = run[idx].2;
                    if r < 15 && reg_map[r as usize].is_none() && (seen & (1u16 << r)) == 0 {
                        seen |= 1u16 << r;
                        if keep_w0.is_none() {
                            keep_w0 = Some((idx, r));
                        } else if !post_inc_clobbers_w14 && keep_w14.is_none() {
                            keep_w14 = Some((idx, r));
                            break;
                        }
                    }
                }
            }
            let keep_w14_idx = keep_w14.map(|(i, _)| i);
            let keep_w0_idx = keep_w0.map(|(i, _)| i);

            let post_rcache_off = if is_post_inc { -span_i } else { min_off };
            let seed_rcache = !reuse_rcache
                && !cache_rn_overwritten
                && (-4095..=4095).contains(&post_rcache_off)
                && self.in_cond_depth == 0
                && self.plan.wcache_ptr_reg != Some(15)
                && run.iter().any(|&(pc_k, _, _)| self.rcache_seed_pcs.contains(&pc_k));
            let mut saved_cs = self.snapshot_callee_saved_recent();
            for &(_, _, reg_k) in &run {
                if is_vfp64 {
                    let lo = (reg_k as usize) * 2;
                    for lane in [lo, lo + 1] {
                        if lane < 32 {
                            saved_cs.1[lane] = 0xFF;
                            if let Some(s) = vfp_map[lane] {
                                for slot in saved_cs.1.iter_mut() {
                                    if *slot == s {
                                        *slot = 0xFF;
                                    }
                                }
                            }
                        }
                    }
                } else if is_vfp {
                    saved_cs.1[reg_k as usize] = 0xFF;
                    if let Some(s) = vfp_map[reg_k as usize] {
                        for slot in saved_cs.1.iter_mut() {
                            if *slot == s {
                                *slot = 0xFF;
                            }
                        }
                    }
                } else if reg_k < 15 {
                    saved_cs.0[reg_k as usize] = 0xFF;
                    if let Some(h) = reg_map[reg_k as usize] {
                        for slot in saved_cs.0.iter_mut() {
                            if *slot == h {
                                *slot = 0xFF;
                            }
                        }
                    }
                }
            }
            if is_post_inc && rn < 15 {
                saved_cs.0[rn as usize] = 0xFF;
                if let Some(h) = reg_map[rn as usize] {
                    for slot in saved_cs.0.iter_mut() {
                        if *slot == h {
                            *slot = 0xFF;
                        }
                    }
                }
            }
            let mut rc_miss_info: Option<(LabelId, LabelId, bool, bool)> = None;
            let (base_ptr, load_rel_base) = if reuse_rcache {
                let off_reg = if reuse_rcache_from_wc { 17u32 } else { 16u32 };
                let ptr_reg = if reuse_rcache_from_wc {
                    self.plan.wcache_ptr_reg.unwrap() as u32
                } else {
                    15u32
                };
                let d_min_i = min_off - cache_base_off;
                let rc_miss_lbl = self.new_label();
                let direct_rcache = ((d_min_i > 0 && count <= 4) || (reuse_rcache_from_wc && d_min_i == 0))
                    && !is_vfp64
                    && !is_post_inc
                    && (max_off - cache_base_off) <= 252
                    && ((min_off - cache_base_off) & 3) == 0;
                if direct_rcache {
                    // AU2 + BM3: Direct [ptr_reg, #(off - cache_base_off)] addressing eliminates `add x12, ptr, #d_min`.
                    let d_max = ((max_off + elem_sz) - cache_base_off) as u32;
                    self.hot().cmp_w_imm(off_reg, 4096 - d_max);
                    self.emit_cold_b(CC_HI, rc_miss_lbl);
                    rc_miss_info = Some((rc_miss_lbl, done_lbl, false, true));
                    (ptr_reg, cache_base_off)
                } else {
                    let load_lbl = self.new_label();
                    let (bp, reseed_x15) = if d_min_i >= 0 {
                        let d_min = d_min_i as u32;
                        let d_max = ((max_off + elem_sz) - cache_base_off) as u32;
                        self.hot().cmp_w_imm(off_reg, 4096 - d_max);
                        self.emit_cold_b(CC_HI, rc_miss_lbl);
                        if d_min == 0 {
                            debug_assert!(!reuse_rcache_from_wc);
                            (15u32, true)
                        } else {
                            self.hot().add_x_imm(12, ptr_reg, d_min);
                            (12u32, false)
                        }
                    } else {
                        let lo = (-d_min_i) as u32;
                        self.hot().sub_w_imm(9, off_reg, lo);
                        self.hot().cmp_w_imm(9, 4096 - span);
                        self.emit_cold_b(CC_HI, rc_miss_lbl);
                        self.hot().sub_x_imm(12, ptr_reg, lo);
                        (12u32, false)
                    };
                    self.hot().bind(load_lbl);
                    rc_miss_info = Some((rc_miss_lbl, load_lbl, reseed_x15, false));
                    (bp, min_off)
                }
            } else {
                let off_reg = if seed_rcache { 16 } else { 12 };
                let bp = if seed_rcache { 15u32 } else { 12u32 };
                let const_ok = const_min_addr.is_some_and(|ca| {
                    self.emit_fast_read_check_const_addr(ca, span, slow_lbl, off_reg, seed_rcache)
                });
                if !const_ok {
                    self.emit_fast_read_check(addr_w, span, slow_lbl, off_reg);
                }
                self.hot().add_x_uxtw(bp, 11, addr_w, 0);
                (bp, min_off)
            };
            emit_coalesced_read_loads(
                &mut self.hot(),
                &run,
                base_ptr,
                load_rel_base,
                is_vfp,
                is_vfp64,
                &reg_map,
                &vfp_map,
                keep_w14_idx,
                keep_w0_idx,
                greg,
            );
            if is_post_inc {
                if let Some(h) = reg_map[rn as usize] {
                    self.hot().add_w_imm(h as u32, h as u32, span);
                } else {
                    if reuse_rcache {
                        self.hot().ldr_w(14, 21, OFF_STATE_R + (rn as u32) * 4);
                        self.hot().add_w_imm(14, 14, span);
                    } else {
                        self.hot().add_w_imm(14, addr_w, span);
                    }
                    self.hot().str_w(14, 21, OFF_STATE_R + (rn as u32) * 4);
                }
            }
            self.hot().bind(done_lbl);
            self.restore_callee_saved_recent(saved_cs);
            if let Some((_, r1)) = keep_w14 {
                self.recent_gpr[r1 as usize] = 14;
            } else if post_inc_clobbers_w14 && self.in_cond_depth == 0 {
                self.recent_gpr[rn as usize] = 14;
            }
            if let Some((_, r0)) = keep_w0 {
                self.recent_gpr[r0 as usize] = 0;
            }
            if seed_rcache {
                self.rcache = Some((cache_rn, post_rcache_off));
            } else if reuse_rcache && !reuse_rcache_from_wc && cache_rn_overwritten {
                self.rcache = None;
            }

            // AH1c + AU2: Cold single-page flat-read recovery on reuse_rcache misses
            // (avoids N x C++ Rd32/Rd64 calls and preserves/reseeds x15/w16 on cross-page runs).
            if let Some((rc_miss_lbl, rejoin_lbl, reseed_x15, direct_rcache)) = rc_miss_info {
                self.scratch.cold.bind(rc_miss_lbl);
                if let Some(h) = reg_map[rn as usize] {
                    if min_off == 0 {
                        self.scratch.cold.mov_w(13, h as u32);
                    } else if min_off > 0 {
                        self.scratch.cold.add_w_imm(13, h as u32, min_off as u32);
                    } else {
                        self.scratch.cold.sub_w_imm(13, h as u32, (-min_off) as u32);
                    }
                } else {
                    self.scratch.cold.ldr_w(13, 21, OFF_STATE_R + (rn as u32) * 4);
                    if min_off > 0 {
                        self.scratch.cold.add_w_imm(13, 13, min_off as u32);
                    } else if min_off < 0 {
                        self.scratch.cold.sub_w_imm(13, 13, (-min_off) as u32);
                    }
                }
                if let Some(rt) = self.plan.rtab_reg {
                    self.scratch.cold.lsr_w_imm(10, 13, 12);
                    self.scratch.cold.and_w_imm(12, 13, 0xFFF);
                    self.scratch.cold.ldr_x_reg_lsl3(11, rt as u32, 10);
                } else {
                    self.scratch.cold.ldur_x(9, 22, OFF_MEM_REL_FLAT_READ);
                    self.scratch.cold.lsr_w_imm(10, 13, 12);
                    self.scratch.cold.and_w_imm(12, 13, 0xFFF);
                    self.scratch.cold.ldr_x_reg_lsl3(11, 9, 10);
                }
                self.scratch.cold.cmp_w_imm(12, 4096 - span);
                if self.is_abi_v4() {
                    self.scratch.cold.ccmp_x_imm(11, 1, 4, CC_LS);
                    self.scratch.cold.b_cond_lbl(CC_LS, slow_lbl);
                    self.scratch.cold.bic_x_imm(11, 11, 1);
                } else {
                    self.scratch.cold.ccmp_x_imm(11, 0, 4, CC_LS);
                    self.scratch.cold.b_cond_lbl(CC_EQ, slow_lbl);
                }
                if reseed_x15 {
                    self.scratch.cold.mov_w(16, 12);
                    self.scratch.cold.add_x_uxtw(15, 11, 13, 0);
                } else {
                    self.scratch.cold.add_x_uxtw(12, 11, 13, 0);
                }
                if direct_rcache {
                    emit_coalesced_read_loads(
                        &mut self.scratch.cold,
                        &run,
                        12,
                        min_off,
                        is_vfp,
                        is_vfp64,
                        &reg_map,
                        &vfp_map,
                        keep_w14_idx,
                        keep_w0_idx,
                        greg,
                    );
                }
                self.scratch.cold.b_lbl(rejoin_lbl);
            }

            let rd_sh = if is_vfp64 { ShardHelper::Rd64 } else { self.try_rd_helper(4) };
            let _ = self.scratch.helpers.get_or_alloc(self.obj, rd_sh);
            let fault_epi = self.fault_epilogue_label();
            self.scratch.cold.bind(slow_lbl);
            if kind == Kind::Ldr {
                if let Some(h) = reg_map[rn as usize] {
                    self.scratch.cold.str_w(h as u32, SP, self.spill0_off);
                } else {
                    self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                    self.scratch.cold.str_w(9, SP, self.spill0_off);
                }
            }
            for &(pc_k, off_k, reg_k) in &run {
                if kind == Kind::Ldr {
                    self.scratch.cold.ldr_w(1, SP, self.spill0_off);
                } else if let Some(h) = reg_map[rn as usize] {
                    self.scratch.cold.mov_w(1, h as u32);
                } else {
                    self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rn as u32) * 4);
                }
                if !is_post_inc {
                    if off_k > 0 {
                        self.scratch.cold.add_w_imm(1, 1, off_k as u32);
                    } else if off_k < 0 {
                        self.scratch.cold.sub_w_imm(1, 1, (-off_k) as u32);
                    }
                }
                self.append_shard_mem_call(rd_sh, pc_k, true);
                self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
                if is_vfp64 {
                    self.scratch.cold.stur_x(0, greg, (OFF_GUEST_VFP + (reg_k as u32) * 8) as i32);
                } else if is_vfp {
                    if let Some(s) = vfp_map[reg_k as usize] {
                        self.scratch.cold.fmov_s_w(s as u32, 0);
                    } else {
                        self.scratch.cold.str_w(0, greg, OFF_GUEST_VFP + (reg_k as u32) * 4);
                    }
                } else if let Some(h) = reg_map[reg_k as usize] {
                    self.scratch.cold.mov_w(h as u32, 0);
                } else {
                    self.scratch.cold.str_w(0, 21, OFF_STATE_R + (reg_k as u32) * 4);
                }
                if is_post_inc {
                    if let Some(h) = reg_map[rn as usize] {
                        self.scratch.cold.add_w_imm(h as u32, h as u32, 4);
                    } else {
                        self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                        self.scratch.cold.add_w_imm(9, 9, 4);
                        self.scratch.cold.str_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                    }
                }
            }
            if had_w8 {
                self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
            }
            if let Some((_, r1)) = keep_w14 {
                self.scratch.cold.ldr_w(14, 21, OFF_STATE_R + (r1 as u32) * 4);
            } else if post_inc_clobbers_w14 && self.in_cond_depth == 0 {
                self.scratch.cold.ldr_w(14, 21, OFF_STATE_R + (rn as u32) * 4);
            }
            if let Some((_, r0)) = keep_w0 {
                self.scratch.cold.ldr_w(0, 21, OFF_STATE_R + (r0 as u32) * 4);
            }
            self.scratch.cold.b_lbl(done_lbl);
            return count;
        }

        // Coalesced store run
        debug_assert!(self.plan.needs_mem_writes);
        let pre_recent = self.recent_gpr;
        let mut live_vfp = self.recent_vfp;
        let mut saved_cs = self.snapshot_callee_saved_recent();
        if is_post_inc && rn < 15 {
            saved_cs.0[rn as usize] = 0xFF;
            if let Some(h) = reg_map[rn as usize] {
                for slot in saved_cs.0.iter_mut() {
                    if *slot == h {
                        *slot = 0xFF;
                    }
                }
            }
        }
        let wr_sh = if is_vfp64 { ShardHelper::Wr64 } else { ShardHelper::TryWr32 };
        let _ = self.scratch.helpers.get_or_alloc(self.obj, wr_sh);
        let post_wcache_off = if is_post_inc { -span_i } else { min_off };
        let seed_wcache = !reuse_wcache
            && (-4095..=4095).contains(&post_wcache_off)
            && self.in_cond_depth == 0
            && self.plan.wcache_fp_reg.is_some()
            && run.iter().any(|&(pc_k, _, _)| self.wcache_seed_pcs.contains(&pc_k));
        let mut wc_miss_info: Option<(LabelId, LabelId, u32)> = None;
        let (fp_reg, base_ptr, store_rel_base) = if reuse_wcache {
            let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
            let d_min_i = min_off - wcache_base_off;
            let (bp, srb) = if d_min_i >= 0 {
                let d_min = d_min_i as u32;
                let d_max = ((max_off + elem_sz) - wcache_base_off) as u32;
                self.hot().cmp_w_imm(17, 4096 - d_max);
                if d_min == 0 && self.cur_in_loop {
                    let wc_miss_lbl = self.new_label();
                    let store_lbl = self.new_label();
                    self.emit_cold_b(CC_HI, wc_miss_lbl);
                    let bp = if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                        ptr_c as u32
                    } else {
                        self.hot().ldr_x(12, fp_c, 8);
                        self.hot().add_x_uxtw(12, 12, 17, 0);
                        12u32
                    };
                    self.hot().bind(store_lbl);
                    wc_miss_info = Some((wc_miss_lbl, store_lbl, fp_c));
                    (bp, min_off)
                } else {
                    self.emit_cold_b(CC_HI, slow_lbl);
                    if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                        if d_min == 0 {
                            (ptr_c as u32, min_off)
                        } else if (max_off - wcache_base_off) <= 252
                            && (is_vfp64 || ((min_off - wcache_base_off) & 3) == 0)
                        {
                            // AU2: Direct [ptr_c, #(off - wcache_base_off)] addressing (0 cold cost).
                            (ptr_c as u32, wcache_base_off)
                        } else {
                            self.hot().add_x_imm(12, ptr_c as u32, d_min);
                            (12u32, min_off)
                        }
                    } else {
                        self.hot().ldr_x(12, fp_c, 8);
                        if d_min == 0 {
                            self.hot().add_x_uxtw(12, 12, 17, 0);
                        } else {
                            self.hot().add_w_imm(9, 17, d_min);
                            self.hot().add_x_uxtw(12, 12, 9, 0);
                        }
                        (12u32, min_off)
                    }
                }
            } else {
                let lo = (-d_min_i) as u32;
                self.hot().sub_w_imm(9, 17, lo);
                self.hot().cmp_w_imm(9, 4096 - span);
                self.emit_cold_b(CC_HI, slow_lbl);
                if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                    self.hot().sub_x_imm(12, ptr_c as u32, lo);
                    (12u32, min_off)
                } else {
                    self.hot().ldr_x(12, fp_c, 8);
                    self.hot().add_x_uxtw(12, 12, 9, 0);
                    (12u32, min_off)
                }
            };
            if !self.wcache_gen_stamped && !self.x3_gen_valid {
                self.hot().ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
                self.x3_gen_valid = true;
            }
            (fp_c, bp, srb)
        } else if seed_wcache {
            let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
            let (fp_r, ptr_r) = if let Some(ca) = const_min_addr {
                self.emit_write_page_resolve_const(ca, slow_lbl, fp_c, Some(17))
            } else {
                self.emit_write_page_resolve_into(addr_w, span, slow_lbl, fp_c, 17)
            };
            let bp = if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                self.hot().add_x_uxtw(ptr_c as u32, ptr_r, 17, 0);
                ptr_c as u32
            } else {
                self.hot().add_x_uxtw(12, ptr_r, 17, 0);
                12u32
            };
            (fp_r, bp, min_off)
        } else if let Some(ca) = const_min_addr {
            let (fp_r, ptr_r) = self.emit_write_page_resolve_const(ca, slow_lbl, 0, None);
            let off = ca & 0xFFF;
            if off != 0 {
                self.hot().add_x_imm(12, ptr_r, off);
            }
            (fp_r, 12u32, min_off)
        } else {
            let (fp_r, ptr_r) = self.emit_write_page_resolve(addr_w, span, slow_lbl, 0);
            self.hot().add_x_uxtw(12, ptr_r, 10, 0);
            (fp_r, 12u32, min_off)
        };
        // BD2b + CW-1: Reuse surviving live recent_gpr registers (WZR/w14/w0/w12/promoted) directly!
        let can_use_14 = addr_w != 14;
        let can_use_0 = reuse_wcache || seed_wcache;
        let can_use_12 = reuse_wcache && base_ptr != 12 && wc_miss_info.is_none();
        let promoted_host_mask: u32 = reg_map.iter().flatten().fold(0u32, |m, &h| m | (1u32 << h));
        let live_recent = |r: u8| -> Option<u32> {
            if r >= 15 || reg_map[r as usize].is_some() {
                return None;
            }
            match pre_recent[r as usize] {
                31 => Some(WZR),
                14 if can_use_14 => Some(14),
                0 if can_use_0 => Some(0),
                12 if can_use_12 => Some(12),
                h @ (19 | 25..=28) if (promoted_host_mask & (1u32 << h)) != 0 => Some(h as u32),
                _ => None,
            }
        };
        let saved_w14 = if can_use_14 && !is_post_inc && self.in_cond_depth == 0 {
            pre_recent.iter().position(|&h| h == 14)
        } else {
            None
        };
        let mut k = 0usize;
        while k < count {
            let (_, off0, reg0) = run[k];
            let rel0 = (off0 - store_rel_base) as i32;
            if is_vfp64 {
                if k + 1 < count && (rel0 & 7) == 0 && (run[k + 1].1 - store_rel_base) == rel0 + 8 {
                    let reg1 = run[k + 1].2;
                    self.hot().ldur_x(9, greg, (OFF_GUEST_VFP + (reg0 as u32) * 8) as i32);
                    let r1 = if reg1 == reg0 {
                        9
                    } else {
                        self.hot().ldur_x(10, greg, (OFF_GUEST_VFP + (reg1 as u32) * 8) as i32);
                        10
                    };
                    self.hot().stp_x(9, r1, base_ptr, rel0);
                    k += 2;
                } else {
                    self.hot().ldur_x(9, greg, (OFF_GUEST_VFP + (reg0 as u32) * 8) as i32);
                    if (rel0 & 7) == 0 {
                        self.hot().str_x(9, base_ptr, rel0 as u32);
                    } else {
                        self.hot().stur_x(9, base_ptr, rel0);
                    }
                    k += 1;
                }
                continue;
            }
            if k + 1 < count
                && ((run[k + 1].1 - store_rel_base) == rel0 + 4
                    || (run[k + 1].1 - store_rel_base) == rel0 - 4)
            {
                let rel1 = (run[k + 1].1 - store_rel_base) as i32;
                let (lo_rel, r_lo, r_hi) = if rel1 == rel0 + 4 {
                    (rel0, reg0, run[k + 1].2)
                } else {
                    (rel1, run[k + 1].2, reg0)
                };
                if is_vfp {
                    let v_lo = if vfp_map[r_lo as usize].is_none() && live_vfp[r_lo as usize] != 0xFF {
                        Some(live_vfp[r_lo as usize] as u32)
                    } else {
                        None
                    };
                    let v_hi = if vfp_map[r_hi as usize].is_none() && live_vfp[r_hi as usize] != 0xFF {
                        Some(live_vfp[r_hi as usize] as u32)
                    } else {
                        None
                    };
                    if vfp_map[r_lo as usize].is_none()
                        && vfp_map[r_hi as usize].is_none()
                        && r_hi == r_lo + 1
                        && v_lo.is_none()
                        && v_hi.is_none()
                    {
                        self.hot().ldp_s(0, 1, greg, (OFF_GUEST_VFP + (r_lo as u32) * 4) as i32);
                        self.hot().stp_s(0, 1, base_ptr, lo_rel);
                        for slot in live_vfp.iter_mut() {
                            if *slot == 0 || *slot == 1 {
                                *slot = 0xFF;
                            }
                        }
                        live_vfp[r_lo as usize] = 0;
                        live_vfp[r_hi as usize] = 1;
                    } else if vfp_map[r_lo as usize].is_none()
                        && vfp_map[r_hi as usize].is_none()
                        && r_lo == r_hi + 1
                        && v_lo.is_none()
                        && v_hi.is_none()
                    {
                        self.hot().ldp_s(1, 0, greg, (OFF_GUEST_VFP + (r_hi as u32) * 4) as i32);
                        self.hot().stp_s(0, 1, base_ptr, lo_rel);
                        for slot in live_vfp.iter_mut() {
                            if *slot == 0 || *slot == 1 {
                                *slot = 0xFF;
                            }
                        }
                        live_vfp[r_hi as usize] = 1;
                        live_vfp[r_lo as usize] = 0;
                    } else {
                        let s0 = if let Some(s) = vfp_map[r_lo as usize] {
                            s as u32
                        } else if let Some(lv) = v_lo {
                            lv
                        } else {
                            let sc0 = if v_hi == Some(0) { 1u32 } else { 0u32 };
                            self.hot().ldr_s(sc0, greg, OFF_GUEST_VFP + (r_lo as u32) * 4);
                            for slot in live_vfp.iter_mut() {
                                if *slot == sc0 as u8 {
                                    *slot = 0xFF;
                                }
                            }
                            live_vfp[r_lo as usize] = sc0 as u8;
                            sc0
                        };
                        let s1 = if r_hi == r_lo {
                            s0
                        } else if let Some(s) = vfp_map[r_hi as usize] {
                            s as u32
                        } else if let Some(lv) = v_hi {
                            lv
                        } else {
                            let sc1 = if s0 == 1 { 0u32 } else { 1u32 };
                            self.hot().ldr_s(sc1, greg, OFF_GUEST_VFP + (r_hi as u32) * 4);
                            for slot in live_vfp.iter_mut() {
                                if *slot == sc1 as u8 {
                                    *slot = 0xFF;
                                }
                            }
                            live_vfp[r_hi as usize] = sc1 as u8;
                            sc1
                        };
                        self.hot().stp_s(s0, s1, base_ptr, lo_rel);
                    }
                } else if reg_map[r_lo as usize].is_none()
                    && reg_map[r_hi as usize].is_none()
                    && r_hi == r_lo + 1
                    && live_recent(r_lo).is_none()
                    && live_recent(r_hi).is_none()
                {
                    self.hot().ldp_w(9, 10, 21, (OFF_STATE_R + (r_lo as u32) * 4) as i32);
                    self.hot().stp_w(9, 10, base_ptr, lo_rel);
                } else if reg_map[r_lo as usize].is_none()
                    && reg_map[r_hi as usize].is_none()
                    && r_lo == r_hi + 1
                    && live_recent(r_lo).is_none()
                    && live_recent(r_hi).is_none()
                {
                    self.hot().ldp_w(10, 9, 21, (OFF_STATE_R + (r_hi as u32) * 4) as i32);
                    self.hot().stp_w(9, 10, base_ptr, lo_rel);
                } else {
                    let s0 = if let Some(h) = reg_map[r_lo as usize] {
                        h as u32
                    } else if let Some(lr) = live_recent(r_lo) {
                        lr
                    } else {
                        self.hot().ldr_w(9, 21, OFF_STATE_R + (r_lo as u32) * 4);
                        9
                    };
                    let s1 = if r_hi == r_lo {
                        s0
                    } else if let Some(h) = reg_map[r_hi as usize] {
                        h as u32
                    } else if let Some(lr) = live_recent(r_hi) {
                        lr
                    } else {
                        self.hot().ldr_w(10, 21, OFF_STATE_R + (r_hi as u32) * 4);
                        10
                    };
                    self.hot().stp_w(s0, s1, base_ptr, lo_rel);
                }
                k += 2;
            } else {
                if is_vfp {
                    let s0 = if let Some(s) = vfp_map[reg0 as usize] {
                        s as u32
                    } else if live_vfp[reg0 as usize] != 0xFF {
                        live_vfp[reg0 as usize] as u32
                    } else {
                        self.hot().ldr_s(0, greg, OFF_GUEST_VFP + (reg0 as u32) * 4);
                        for slot in live_vfp.iter_mut() {
                            if *slot == 0 {
                                *slot = 0xFF;
                            }
                        }
                        live_vfp[reg0 as usize] = 0;
                        0
                    };
                    self.hot().str_s(s0, base_ptr, rel0 as u32);
                } else {
                    let s0 = if let Some(h) = reg_map[reg0 as usize] {
                        h as u32
                    } else if let Some(lr) = live_recent(reg0) {
                        lr
                    } else {
                        self.hot().ldr_w(9, 21, OFF_STATE_R + (reg0 as u32) * 4);
                        9
                    };
                    self.hot().str_w(s0, base_ptr, rel0 as u32);
                }
                k += 1;
            }
        }
        let wrap_done_lbl = if is_post_inc { self.new_label() } else { done_lbl };
        let wc_was_stamped = self.wcache_gen_stamped;
        if reuse_wcache {
            self.emit_wcache_hit_write_gen_update(fp_reg, count as u32, wrap_done_lbl, true);
        } else {
            self.emit_write_gen_update(fp_reg, count as u32, wrap_done_lbl, true);
        }
        if is_post_inc {
            if let Some(h) = reg_map[rn as usize] {
                self.hot().add_w_imm(h as u32, h as u32, span);
            } else {
                if reuse_wcache {
                    self.hot().ldr_w(14, 21, OFF_STATE_R + (rn as u32) * 4);
                    self.hot().add_w_imm(14, 14, span);
                } else {
                    self.hot().add_w_imm(14, addr_w, span);
                }
                self.hot().str_w(14, 21, OFF_STATE_R + (rn as u32) * 4);
            }
            self.hot().bind(done_lbl);
            self.restore_callee_saved_recent(saved_cs);
        } else {
            self.restore_callee_saved_recent(saved_cs);
            if let Some(r_w14) = saved_w14 {
                self.recent_gpr[r_w14] = 14;
            }
        }
        if seed_wcache {
            self.wcache = Some((cache_rn, post_wcache_off));
            self.wcache_gen_stamped = self.in_cond_depth == 0;
        }

        if let Some((wc_miss_lbl, store_lbl, fp_c)) = wc_miss_info {
            self.emit_cold_wcache_reseed_stub(
                wc_miss_lbl,
                store_lbl,
                slow_lbl,
                rn,
                min_off,
                span,
                fp_c,
                wc_was_stamped,
            );
        }

        let fault_epi = self.fault_epilogue_label();
        self.scratch.cold.bind(slow_lbl);
        for &(pc_k, off_k, reg_k) in &run {
            if let Some(h) = reg_map[rn as usize] {
                self.scratch.cold.mov_w(1, h as u32);
            } else {
                self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rn as u32) * 4);
            }
            if !is_post_inc {
                if off_k > 0 {
                    self.scratch.cold.add_w_imm(1, 1, off_k as u32);
                } else if off_k < 0 {
                    self.scratch.cold.sub_w_imm(1, 1, (-off_k) as u32);
                }
            }
            if is_vfp64 {
                self.scratch.cold.ldur_x(2, greg, (OFF_GUEST_VFP + (reg_k as u32) * 8) as i32);
            } else if is_vfp {
                if let Some(s) = vfp_map[reg_k as usize] {
                    self.scratch.cold.fmov_w_s(2, s as u32);
                } else {
                    self.scratch.cold.ldr_w(2, greg, OFF_GUEST_VFP + (reg_k as u32) * 4);
                }
            } else if let Some(h) = reg_map[reg_k as usize] {
                self.scratch.cold.mov_w(2, h as u32);
            } else {
                self.scratch.cold.ldr_w(2, 21, OFF_STATE_R + (reg_k as u32) * 4);
            }
            self.append_shard_mem_call(wr_sh, pc_k, true);
            self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
            if is_post_inc {
                if let Some(h) = reg_map[rn as usize] {
                    self.scratch.cold.add_w_imm(h as u32, h as u32, 4);
                } else {
                    self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                    self.scratch.cold.add_w_imm(9, 9, 4);
                    self.scratch.cold.str_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                }
            }
        }
        if seed_wcache || reuse_wcache {
            self.scratch.cold.movz_w(17, 0x2000, 0);
        }
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        self.scratch.cold.b_lbl(done_lbl);
        count
    }

    /// AT1a: Cold single-page FastPage lookup + `wcache` reseed (`d_min == 0`) for coalesced
    /// store / init-store runs; jumps back to `store_lbl` on single-page writable hit, or
    /// branches to `slow_lbl` on cross-page / RO / unmapped page.
    fn emit_cold_wcache_reseed_stub(
        &mut self,
        wc_miss_lbl: LabelId,
        store_lbl: LabelId,
        slow_lbl: LabelId,
        rn: u8,
        min_off: i32,
        span: u32,
        fp_c: u32,
        stamp_gen: bool,
    ) {
        self.scratch.cold.bind(wc_miss_lbl);
        if let Some(h) = self.plan.reg_map[rn as usize] {
            if min_off == 0 {
                self.scratch.cold.mov_w(13, h as u32);
            } else if min_off > 0 {
                self.scratch.cold.add_w_imm(13, h as u32, min_off as u32);
            } else {
                self.scratch.cold.sub_w_imm(13, h as u32, (-min_off) as u32);
            }
        } else {
            self.scratch.cold.ldr_w(13, 21, OFF_STATE_R + (rn as u32) * 4);
            if min_off > 0 {
                self.scratch.cold.add_w_imm(13, 13, min_off as u32);
            } else if min_off < 0 {
                self.scratch.cold.sub_w_imm(13, 13, (-min_off) as u32);
            }
        }
        self.scratch.cold.lsr_w_imm(11, 13, 20);
        self.scratch.cold.ldr_x_reg_lsl3(9, 22, 11);
        self.scratch.cold.and_w_imm(10, 13, 0xFFF);
        self.scratch.cold.cmp_w_imm(10, 4096 - span);
        self.scratch.cold.ccmp_x_imm(9, 0, 4, CC_LS);
        self.scratch.cold.b_cond_lbl(CC_EQ, slow_lbl);
        self.scratch.cold.ubfx_x(11, 13, 12, 8);
        self.scratch.cold.add_x_lsl(9, 9, 11, 5);
        self.scratch.cold.ldr_x(11, 9, 8);
        self.scratch.cold.cbz_lbl(1, 11, slow_lbl);
        self.scratch.cold.mov_x(fp_c, 9);
        self.scratch.cold.mov_w(17, 10);
        if let Some(ptr_c) = self.plan.wcache_ptr_reg {
            self.scratch.cold.add_x_uxtw(ptr_c as u32, 11, 10, 0);
        } else {
            self.scratch.cold.add_x_uxtw(12, 11, 10, 0);
        }
        if stamp_gen {
            self.scratch.cold.ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
            self.scratch.cold.add_x_imm(3, 3, 1);
            self.scratch.cold.stur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
            self.scratch.cold.str_x(3, fp_c, 16);
        }
        self.scratch.cold.b_lbl(store_lbl);
    }

    pub fn try_emit_coalesced_init_stores(
        &mut self,
        insns: &[IrInsn],
        start: usize,
        limit: usize,
    ) -> usize {
        if start + 1 >= limit || self.in_cond_depth != 0 || !self.plan.needs_mem_writes {
            return 0;
        }
        let greg = self.guest_base_reg();
        let allow_vfp = self.plan.needs_guest;
        let decode_mem = |raw: u32, pc: u32| -> Option<(InitItem, u8, i32, i32, bool)> {
            if (raw & 0xFF20_0000) == 0xE500_0000 {
                let is_load = (raw & (1 << 20)) != 0;
                let sz = if (raw & (1 << 22)) != 0 { 1u32 } else { 4u32 };
                let imm = (raw & 0xFFF) as i32;
                let rt = ((raw >> 12) & 0xF) as u8;
                let rn_s = ((raw >> 16) & 0xF) as u8;
                if rt == 15 || rn_s == 15 || (is_load && rt == rn_s) {
                    return None;
                }
                let off = if (raw & (1 << 23)) != 0 { imm } else { -imm };
                let it = if is_load {
                    InitItem::Ldr { pc, sz, rt, off, signed: false }
                } else {
                    InitItem::Str { pc, sz, rt, off }
                };
                return Some((it, rn_s, off, off + sz as i32, !is_load));
            }
            if (raw & 0xFF60_0090) == 0xE140_0090 {
                let is_load = (raw & (1 << 20)) != 0;
                let op = (raw >> 5) & 3;
                let rt = ((raw >> 12) & 0xF) as u8;
                let rn_s = ((raw >> 16) & 0xF) as u8;
                let imm = (((raw >> 4) & 0xF0) | (raw & 0xF)) as i32;
                let off = if (raw & (1 << 23)) != 0 { imm } else { -imm };
                if !is_load && (op == 2 || op == 3) {
                    // LDRD (op=2) / STRD (op=3)
                    let is_ld64 = op == 2;
                    if (rt & 1) != 0 || rt >= 14 || rn_s == 15 || (is_ld64 && (rt == rn_s || rt + 1 == rn_s)) {
                        return None;
                    }
                    let it = if is_ld64 {
                        InitItem::Ldr64 { pc, rt, off }
                    } else {
                        InitItem::Str64 { pc, rt, off }
                    };
                    return Some((it, rn_s, off, off + 8, !is_ld64));
                }
                let (sz, signed) = if !is_load {
                    if op != 1 { return None; }
                    (2u32, false)
                } else {
                    match op {
                        1 => (2u32, false),
                        2 => (1u32, true),
                        3 => (2u32, true),
                        _ => return None,
                    }
                };
                if rt == 15 || rn_s == 15 || (is_load && rt == rn_s) {
                    return None;
                }
                let it = if is_load {
                    InitItem::Ldr { pc, sz, rt, off, signed }
                } else {
                    InitItem::Str { pc, sz, rt, off }
                };
                return Some((it, rn_s, off, off + sz as i32, !is_load));
            }
            if allow_vfp && (raw & 0xFF20_0F00) == 0xED00_0A00 {
                let rn_s = ((raw >> 16) & 0xF) as u8;
                if rn_s == 15 {
                    return None;
                }
                let is_load = (raw & (1 << 20)) != 0;
                let vt = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as u8;
                let imm = ((raw & 0xFF) * 4) as i32;
                let off = if (raw & (1 << 23)) != 0 { imm } else { -imm };
                let it = if is_load {
                    InitItem::Vldr { pc, vt, off }
                } else {
                    InitItem::Vstr { pc, vt, off }
                };
                return Some((it, rn_s, off, off + 4, !is_load));
            }
            if allow_vfp && (raw & 0xFF60_0F00) == 0xED00_0B00 {
                let rn_s = ((raw >> 16) & 0xF) as u8;
                if rn_s == 15 {
                    return None;
                }
                let is_load = (raw & (1 << 20)) != 0;
                let dbl = ((raw >> 12) & 0xF) as u8;
                let imm = ((raw & 0xFF) * 4) as i32;
                let off = if (raw & (1 << 23)) != 0 { imm } else { -imm };
                let it = if is_load {
                    InitItem::Vldr64 { pc, dbl, off }
                } else {
                    InitItem::Vstr64 { pc, dbl, off }
                };
                return Some((it, rn_s, off, off + 8, !is_load));
            }
            None
        };

        let is_post_inc = (insns[start].raw & 0xFFF0_0FFF) == 0xE480_0004;
        let (it0, rn, mut min_off, mut max_end, is_st0) = if is_post_inc {
            let raw0 = insns[start].raw;
            let rn_s = ((raw0 >> 16) & 0xF) as u8;
            let rt_s = ((raw0 >> 12) & 0xF) as u8;
            if rn_s == 15 || rt_s == 15 || rt_s == rn_s {
                return 0;
            }
            (InitItem::Str { pc: insns[start].pc, sz: 4, rt: rt_s, off: 0 }, rn_s, 0i32, 4i32, true)
        } else {
            let Some(decoded) = decode_mem(insns[start].raw, insns[start].pc) else {
                return 0;
            };
            decoded
        };
        let off0_init = min_off;
        let mut next_post_off = 4i32;
        let mut items = vec![it0];
        let mut mem_count = 1usize;
        let mut store_count = if is_st0 { 1usize } else { 0 };
        let mut load_count = if is_st0 { 0usize } else { 1 };
        let mut alu_count = 0usize;
        let mut last_mem_len = 1usize;
        let mut last_mem_alu_count = 0usize;
        let mut alu_gap = 0usize;
        let mut idx = start + 1;
        let lit_img = if self.ctx.cfg.fold_literals { self.ctx.literal_image } else { None };

        while idx < limit && mem_count < 16 {
            let rk = insns[idx].raw;
            let pc_k = insns[idx].pc;
            if is_post_inc {
                if (rk & 0xFFF0_0FFF) == 0xE480_0004 && ((rk >> 16) & 0xF) as u8 == rn {
                    let rt_k = ((rk >> 12) & 0xF) as u8;
                    if rt_k != 15 && rt_k != rn && next_post_off + 4 <= 256 {
                        items.push(InitItem::Str { pc: pc_k, sz: 4, rt: rt_k, off: next_post_off });
                        next_post_off += 4;
                        max_end = next_post_off;
                        mem_count += 1;
                        store_count += 1;
                        last_mem_len = items.len();
                        last_mem_alu_count = alu_count;
                        alu_gap = 0;
                        idx += 1;
                        continue;
                    }
                    break;
                }
            } else if let Some((itk, rn_k, off_k, end_k, is_st)) = decode_mem(rk, pc_k) {
                if rn_k == rn {
                    let new_min = min_off.min(off_k);
                    let new_end = max_end.max(end_k);
                    if new_end - new_min > 256 {
                        break;
                    }
                    min_off = new_min;
                    max_end = new_end;
                    items.push(itk);
                    mem_count += 1;
                    if is_st { store_count += 1; } else { load_count += 1; }
                    last_mem_len = items.len();
                    last_mem_alu_count = alu_count;
                    alu_gap = 0;
                    idx += 1;
                    continue;
                }
            }
            if alu_gap >= 3 || (rk >> 28) != 0xE {
                break;
            }
            let alu_item = if (rk & 0x0FB0_0000) == 0x0300_0000 {
                let rd = ((rk >> 12) & 0xF) as u8;
                if rd != 15 && rd != rn {
                    let imm16 = ((rk >> 4) & 0xF000) | (rk & 0xFFF);
                    Some(InitItem::Movwt { is_movt: (rk & (1 << 22)) != 0, rd, imm16 })
                } else {
                    None
                }
            } else if (rk & 0x0E10_0000) == 0x0200_0000 {
                let opcode = (rk >> 21) & 0xF;
                let rd = ((rk >> 12) & 0xF) as u8;
                let rn_a = ((rk >> 16) & 0xF) as u8;
                if matches!(opcode, 0x0 | 0x1 | 0x2 | 0x3 | 0x4 | 0xC | 0xD | 0xE | 0xF)
                    && rd != 15
                    && rd != rn
                    && (matches!(opcode, 0xD | 0xF) || (rn_a != 15 && (!is_post_inc || rn_a != rn)))
                {
                    let imm = (rk & 0xFF).rotate_right(((rk >> 8) & 0xF) * 2);
                    Some(InitItem::DpImm { opcode, rd, rn: rn_a, imm })
                } else {
                    None
                }
            } else if (rk & 0x0E10_0010) == 0x0000_0000 && (rk & 0x0190_0000) != 0x0100_0000 {
                let opcode = (rk >> 21) & 0xF;
                let rd = ((rk >> 12) & 0xF) as u8;
                let rn_a = ((rk >> 16) & 0xF) as u8;
                let rm_a = (rk & 0xF) as u8;
                let stype = (rk >> 5) & 3;
                let amount = (rk >> 7) & 0x1F;
                if matches!(opcode, 0x0 | 0x1 | 0x2 | 0x3 | 0x4 | 0xC | 0xD | 0xE | 0xF)
                    && !(stype == 3 && amount == 0)
                    && rd != 15
                    && rd != rn
                    && rm_a != 15
                    && (!is_post_inc || rm_a != rn)
                    && (matches!(opcode, 0xD | 0xF) || (rn_a != 15 && (!is_post_inc || rn_a != rn)))
                {
                    Some(InitItem::DpReg { opcode, rd, rn: rn_a, rm: rm_a, stype, amount })
                } else {
                    None
                }
            } else if (rk & 0xFF7F_0000) == 0xE51F_0000 {
                let rd = ((rk >> 12) & 0xF) as u8;
                if rd != 15 && rd != rn {
                    if let Some(li) = lit_img {
                        let imm = rk & 0xFFF;
                        let addr = if (rk & (1 << 23)) != 0 {
                            pc_k.wrapping_add(8).wrapping_add(imm)
                        } else {
                            pc_k.wrapping_add(8).wrapping_sub(imm)
                        };
                        li.word(addr, 4).map(|v| InitItem::Lit { rd, val: v as u32, addr })
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else if (rk & 0xFFA0_0070) == 0xE7A0_0050 {
                // BP3: UBFX / SBFX (pure bitfield extract).
                let signed = (rk & (1 << 22)) == 0;
                let rd = ((rk >> 12) & 0xF) as u8;
                let rm = (rk & 0xF) as u8;
                let lsb = (rk >> 7) & 0x1F;
                let width = ((rk >> 16) & 0x1F) + 1;
                if rd != 15 && rd != rn && rm != 15 && (!is_post_inc || rm != rn) && lsb + width <= 32 {
                    Some(InitItem::Bfx { signed, rd, rm, lsb, width })
                } else {
                    None
                }
            } else if (rk & 0xFFAF_0FF0) == 0xE6AF_0070 {
                // BP3: UXTB / UXTH / SXTB / SXTH (rot == 0).
                let signed = (rk & (1 << 22)) == 0;
                let width = if (rk & (1 << 20)) != 0 { 16 } else { 8 };
                let rd = ((rk >> 12) & 0xF) as u8;
                let rm = (rk & 0xF) as u8;
                if rd != 15 && rd != rn && rm != 15 && (!is_post_inc || rm != rn) {
                    Some(InitItem::Bfx { signed, rd, rm, lsb: 0, width })
                } else {
                    None
                }
            } else if (rk & 0xFFE0_0070) == 0xE7C0_0010 {
                // BP3: BFI / BFC (pure bitfield insert/clear — hot in PICA cmd-list packing!).
                let rd = ((rk >> 12) & 0xF) as u8;
                let rm = (rk & 0xF) as u8;
                let lsb = (rk >> 7) & 0x1F;
                let msb = (rk >> 16) & 0x1F;
                if rd != 15 && rd != rn && msb >= lsb && (!is_post_inc || rm != rn) {
                    Some(InitItem::Bfi { rd, rm, lsb, width: msb - lsb + 1 })
                } else {
                    None
                }
            } else if (rk & 0xFFD0_00F0) == 0xE000_0090 {
                // BP3: MUL / MLA (non-S).
                let is_mla = (rk & (1 << 21)) != 0;
                let rd = ((rk >> 16) & 0xF) as u8;
                let ra_r = ((rk >> 12) & 0xF) as u8;
                let rs = ((rk >> 8) & 0xF) as u8;
                let rm = (rk & 0xF) as u8;
                if rd != 15
                    && rd != rn
                    && rm != 15
                    && rs != 15
                    && (!is_mla || ra_r != 15)
                    && (!is_post_inc || (rm != rn && rs != rn && (!is_mla || ra_r != rn)))
                    && (is_mla || ra_r == 0)
                {
                    Some(InitItem::Mul { rd, rm, rs, ra: if is_mla { Some(ra_r) } else { None } })
                } else {
                    None
                }
            } else if allow_vfp && (rk & 0xFFE0_0F7F) == 0xEE00_0A10 {
                // BP3: VMOV Sn, Rt / VMOV Rt, Sn.
                let to_arm = (rk & (1 << 20)) != 0;
                let rt = ((rk >> 12) & 0xF) as u8;
                let sn = ((((rk >> 16) & 0xF) << 1) | ((rk >> 7) & 1)) as u8;
                if rt != 15 && (!to_arm || rt != rn) && (!is_post_inc || to_arm || rt != rn) {
                    Some(InitItem::VmovS { to_arm, rt, sn })
                } else {
                    None
                }
            } else if allow_vfp && (rk & 0xFFBF_0FD0) == 0xEEB0_0A40 {
                // BP3: VMOV.F32 Sd, Sm.
                let vd = ((((rk >> 12) & 0xF) << 1) | ((rk >> 22) & 1)) as u8;
                let vm = (((rk & 0xF) << 1) | ((rk >> 5) & 1)) as u8;
                Some(InitItem::VmovF32 { vd, vm })
            } else if allow_vfp && (rk & 0xFF3F_0F00) == 0xED1F_0A00 {
                // BP3: Folded `VLDR.32 Sd, [pc, #±imm]` float literal inside VSTR/STR init runs!
                if let Some(li) = lit_img {
                    let vt = ((((rk >> 12) & 0xF) << 1) | ((rk >> 22) & 1)) as u8;
                    let imm = (rk & 0xFF) << 2;
                    let addr = if (rk & (1 << 23)) != 0 {
                        pc_k.wrapping_add(8).wrapping_add(imm)
                    } else {
                        pc_k.wrapping_add(8).wrapping_sub(imm)
                    };
                    li.word(addr, 4).map(|v| InitItem::Vlit { vt, val: v as u32, addr })
                } else {
                    None
                }
            } else {
                None
            };
            let Some(ai) = alu_item else { break };
            items.push(ai);
            alu_count += 1;
            alu_gap += 1;
            idx += 1;
        }

        if store_count < 1 || mem_count < 2 {
            return 0;
        }
        items.truncate(last_mem_len);
        if load_count == 0 && last_mem_alu_count == 0 {
            if is_post_inc {
                return 0;
            }
            if items.iter().all(|it| matches!(it, InitItem::Vstr { .. })) {
                return 0;
            }
            if items.iter().all(|it| matches!(it, InitItem::Vstr64 { .. })) {
                return 0;
            }
            if items.iter().all(|it| matches!(it, InitItem::Str { sz: 4, .. })) {
                return 0;
            }
        }

        debug_assert!(self.needs_memory_reg && self.plan.needs_mem_writes);
        let had_w8 = self.w8_has_fpscr_bad;
        let span = (max_end - min_off) as u32;
        let mut reuse_wcache = false;
        let mut wcache_base_off = min_off;
        if !is_post_inc && self.in_cond_depth == 0 && self.plan.wcache_fp_reg.is_some() {
            if let Some((wc_rn, c_off)) = self.wcache {
                if wc_rn == rn {
                    let d_min = min_off - c_off;
                    let d_max = max_end - c_off;
                    let pos_ok = d_min >= 0 && d_max <= 4096 && d_min <= 512;
                    let neg_ok = d_min < 0 && (-d_min) <= 512 && span <= 4096;
                    if pos_ok || neg_ok {
                        reuse_wcache = true;
                        wcache_base_off = c_off;
                    }
                }
            }
        }
        if is_post_inc {
            self.invalidate_rcache_reg(rn);
        }
        for &it in &items {
            match it {
                InitItem::Lit { rd, addr, .. } => {
                    self.scratch.folded_literals.insert(addr);
                    self.invalidate_rcache_reg(rd);
                }
                InitItem::Vlit { addr, .. } => {
                    self.scratch.folded_literals.insert(addr);
                }
                InitItem::Movwt { rd, .. }
                | InitItem::DpImm { rd, .. }
                | InitItem::DpReg { rd, .. }
                | InitItem::Bfx { rd, .. }
                | InitItem::Bfi { rd, .. }
                | InitItem::Mul { rd, .. } => self.invalidate_rcache_reg(rd),
                InitItem::VmovS { to_arm: true, rt, .. } => self.invalidate_rcache_reg(rt),
                InitItem::Ldr { rt, .. } => self.invalidate_rcache_reg(rt),
                InitItem::Ldr64 { rt, .. } => {
                    self.invalidate_rcache_reg(rt);
                    self.invalidate_rcache_reg(rt + 1);
                }
                _ => {}
            }
        }
        self.emit_materialize_nzcv();
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;
        let pre_recent = self.recent_gpr;
        let mut saved_cs = self.snapshot_callee_saved_recent();

        let pc0 = insns[start].pc;
        // CR-3: Fold constant global addresses (`block_const_addrs`) in coalesced init-store runs.
        let const_min_addr = if !is_post_inc && self.in_cond_depth == 0 {
            self.block_const_addrs
                .get(&pc0)
                .map(|&c0| c0.wrapping_add((min_off - off0_init) as u32))
                .filter(|&ca| (ca >> 20) < 4096 && (ca & 0xFFF) <= 4096 - span)
        } else {
            None
        };
        let addr_w = if reuse_wcache || const_min_addr.is_some() {
            13u32
        } else if min_off == 0 {
            let aw = self.reg_or_load(13, rn, pc0);
            if is_post_inc && self.plan.reg_map[rn as usize].is_none() && aw != 13 {
                self.hot().mov_w(13, aw);
                13
            } else {
                aw
            }
        } else {
            let base = self.reg_or_load(9, rn, pc0);
            if min_off > 0 {
                self.hot().add_w_imm(13, base, min_off as u32);
            } else {
                self.hot().sub_w_imm(13, base, (-min_off) as u32);
            }
            13
        };

        let items_want_wcache = items.iter().any(|it| match *it {
            InitItem::Str { pc, .. }
            | InitItem::Str64 { pc, .. }
            | InitItem::Vstr { pc, .. }
            | InitItem::Vstr64 { pc, .. } => self.wcache_seed_pcs.contains(&pc),
            _ => false,
        });
        let seed_wcache = !is_post_inc
            && !reuse_wcache
            && self.in_cond_depth == 0
            && self.plan.wcache_fp_reg.is_some()
            && items_want_wcache;

        let slow_lbl = self.new_label();
        let done_lbl = self.new_label();
        let mut wc_miss_info: Option<(LabelId, LabelId, u32)> = None;
        let (fp_reg, base_ptr, init_rel_base) = if reuse_wcache {
            let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
            let d_min_i = min_off - wcache_base_off;
            let (bp, irb) = if d_min_i >= 0 {
                let d_min = d_min_i as u32;
                let d_max = (max_end - wcache_base_off) as u32;
                self.hot().cmp_w_imm(17, 4096 - d_max);
                if d_min == 0 && self.cur_in_loop {
                    let wc_miss_lbl = self.new_label();
                    let store_lbl = self.new_label();
                    self.emit_cold_b(CC_HI, wc_miss_lbl);
                    let bp = if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                        ptr_c as u32
                    } else {
                        self.hot().ldr_x(12, fp_c, 8);
                        self.hot().add_x_uxtw(12, 12, 17, 0);
                        12u32
                    };
                    self.hot().bind(store_lbl);
                    wc_miss_info = Some((wc_miss_lbl, store_lbl, fp_c));
                    (bp, min_off)
                } else {
                    self.emit_cold_b(CC_HI, slow_lbl);
                    if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                        if d_min == 0 {
                            (ptr_c as u32, min_off)
                        } else if (max_end - wcache_base_off) <= 252 {
                            // AU2: Direct [ptr_c, #(off - wcache_base_off)] addressing (0 cold cost).
                            (ptr_c as u32, wcache_base_off)
                        } else {
                            self.hot().add_x_imm(12, ptr_c as u32, d_min);
                            (12u32, min_off)
                        }
                    } else {
                        self.hot().ldr_x(12, fp_c, 8);
                        if d_min == 0 {
                            self.hot().add_x_uxtw(12, 12, 17, 0);
                        } else {
                            self.hot().add_w_imm(9, 17, d_min);
                            self.hot().add_x_uxtw(12, 12, 9, 0);
                        }
                        (12u32, min_off)
                    }
                }
            } else {
                let lo = (-d_min_i) as u32;
                self.hot().sub_w_imm(9, 17, lo);
                self.hot().cmp_w_imm(9, 4096 - span);
                self.emit_cold_b(CC_HI, slow_lbl);
                if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                    self.hot().sub_x_imm(12, ptr_c as u32, lo);
                    (12u32, min_off)
                } else {
                    self.hot().ldr_x(12, fp_c, 8);
                    self.hot().add_x_uxtw(12, 12, 9, 0);
                    (12u32, min_off)
                }
            };
            if !self.wcache_gen_stamped && !self.x3_gen_valid {
                self.hot().ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
                self.x3_gen_valid = true;
            }
            (fp_c, bp, irb)
        } else if seed_wcache {
            let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
            let (fp_r, ptr_r) = if let Some(ca) = const_min_addr {
                self.emit_write_page_resolve_const(ca, slow_lbl, fp_c, Some(17))
            } else {
                self.emit_write_page_resolve_into(addr_w, span, slow_lbl, fp_c, 17)
            };
            let bp = if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                self.hot().add_x_uxtw(ptr_c as u32, ptr_r, 17, 0);
                ptr_c as u32
            } else {
                self.hot().add_x_uxtw(12, ptr_r, 17, 0);
                12u32
            };
            (fp_r, bp, min_off)
        } else if let Some(ca) = const_min_addr {
            let (fp_r, ptr_r) = self.emit_write_page_resolve_const(ca, slow_lbl, 0, None);
            let off = ca & 0xFFF;
            if off != 0 {
                self.hot().add_x_imm(12, ptr_r, off);
            }
            (fp_r, 12u32, min_off)
        } else {
            let (fp_r, ptr_r) = self.emit_write_page_resolve(addr_w, span, slow_lbl, 0);
            self.hot().add_x_uxtw(12, ptr_r, 10, 0);
            (fp_r, 12u32, min_off)
        };

        let reg_map = self.plan.reg_map;
        let vfp_map = self.plan.vfp_map;
        let live_after = self.block_copy_live_after(insns, start + items.len());
        let dead_gpr_after = (!(live_after as u16)) & 0x7FFF;
        let dead_vfp_after = (!((live_after >> 16) as u32)) & 0xFFFF_FFFF;
        let hot_skip_stores = compute_init_hot_skip_stores(&items, &reg_map, init_rel_base, dead_gpr_after);
        let (vfp_skip_stores, vfp_use_s0) =
            compute_init_hot_vfp_plan(&items, &vfp_map, init_rel_base, dead_vfp_after);
        // CW-1: Clear any guest/promoted regs written by `items` (or post-inc `rn`) from `saved_cs`
        // so surviving untouched callee-saved `recent_gpr`/`recent_vfp` entries carry cleanly past `done_lbl`.
        let clear_saved_gpr = |saved: &mut ([u8; 15], [u8; 32]), r: u8| {
            if r < 15 {
                saved.0[r as usize] = 0xFF;
                if let Some(h) = reg_map[r as usize] {
                    for slot in saved.0.iter_mut() {
                        if *slot == h {
                            *slot = 0xFF;
                        }
                    }
                }
            }
        };
        let clear_saved_vfp = |saved: &mut ([u8; 15], [u8; 32]), v: u8| {
            if (v as usize) < 32 {
                saved.1[v as usize] = 0xFF;
                if let Some(s) = vfp_map[v as usize] {
                    for slot in saved.1.iter_mut() {
                        if *slot == s {
                            *slot = 0xFF;
                        }
                    }
                }
            }
        };
        if is_post_inc {
            clear_saved_gpr(&mut saved_cs, rn);
        }
        let mut unstored_gpr_mask = 0u16;
        for (idx_i, &it) in items.iter().enumerate() {
            match it {
                InitItem::Lit { rd, .. }
                | InitItem::Movwt { rd, .. }
                | InitItem::DpImm { rd, .. }
                | InitItem::DpReg { rd, .. }
                | InitItem::Bfx { rd, .. }
                | InitItem::Bfi { rd, .. }
                | InitItem::Mul { rd, .. } => {
                    clear_saved_gpr(&mut saved_cs, rd);
                    if rd < 15 && reg_map[rd as usize].is_none() {
                        if hot_skip_stores[idx_i] {
                            unstored_gpr_mask |= 1u16 << rd;
                        } else {
                            unstored_gpr_mask &= !(1u16 << rd);
                        }
                    }
                }
                InitItem::VmovS { to_arm: true, rt, .. } | InitItem::Ldr { rt, .. } => {
                    clear_saved_gpr(&mut saved_cs, rt);
                    if rt < 15 && reg_map[rt as usize].is_none() {
                        if hot_skip_stores[idx_i] {
                            unstored_gpr_mask |= 1u16 << rt;
                        } else {
                            unstored_gpr_mask &= !(1u16 << rt);
                        }
                    }
                }
                InitItem::Ldr64 { rt, .. } => {
                    clear_saved_gpr(&mut saved_cs, rt);
                    clear_saved_gpr(&mut saved_cs, rt + 1);
                    if rt < 14 {
                        unstored_gpr_mask &= !((1u16 << rt) | (1u16 << (rt + 1)));
                    }
                }
                InitItem::Vldr { vt, .. }
                | InitItem::Vlit { vt, .. }
                | InitItem::VmovS { to_arm: false, sn: vt, .. }
                | InitItem::VmovF32 { vd: vt, .. } => {
                    clear_saved_vfp(&mut saved_cs, vt);
                }
                InitItem::Vldr64 { dbl, .. } => {
                    clear_saved_vfp(&mut saved_cs, dbl * 2);
                    clear_saved_vfp(&mut saved_cs, dbl * 2 + 1);
                }
                _ => {}
            }
        }
        let mut hot_w9: Option<u8> = None;
        let mut hot_zero_mask: u16 = 0;
        for r in 0..15u8 {
            if reg_map[r as usize].is_none() && pre_recent[r as usize] == 31 {
                hot_zero_mask |= 1u16 << r;
            }
        }
        let mut hot_vfp: [Option<u8>; 2] = [None, None];
        let mut hot_vfp_zero_mask: u32 = 0;
        let mut k = 0usize;
        let n_items = items.len();
        while k < n_items {
            let it = items[k];
            if !it.is_mem() {
                emit_pure_alu_item(
                    &mut self.hot(),
                    it,
                    &reg_map,
                    &vfp_map,
                    &mut hot_w9,
                    &mut hot_zero_mask,
                    &mut hot_vfp,
                    &mut hot_vfp_zero_mask,
                    hot_skip_stores[k],
                    vfp_skip_stores[k],
                    vfp_use_s0[k],
                    greg,
                );
                k += 1;
                continue;
            }
            match it {
                InitItem::Ldr { sz, rt, off, signed, .. } => {
                    let rel = (off - init_rel_base) as i32;
                    if sz == 4 && (rel & 3) == 0 && k + 1 < n_items {
                        if let InitItem::Ldr { sz: 4, rt: rt1, off: off1, .. } = items[k + 1] {
                            let rel1 = (off1 - init_rel_base) as i32;
                            if rt1 != rt && (rel1 == rel + 4 || (rel >= 4 && rel1 == rel - 4)) {
                                let (lo_rel, r_lo, r_hi) = if rel1 == rel + 4 {
                                    (rel, rt, rt1)
                                } else {
                                    (rel1, rt1, rt)
                                };
                                let d0 = reg_map[r_lo as usize].map_or(9u32, |h| h as u32);
                                let d1 = reg_map[r_hi as usize].map_or(10u32, |h| h as u32);
                                self.hot().ldp_w(d0, d1, base_ptr, lo_rel);
                                if d0 == 9 && d1 == 10 && r_hi == r_lo + 1 {
                                    self.hot().stp_w(9, 10, 21, (OFF_STATE_R + (r_lo as u32) * 4) as i32);
                                } else if d0 == 9 && d1 == 10 && r_lo == r_hi + 1 {
                                    self.hot().stp_w(10, 9, 21, (OFF_STATE_R + (r_hi as u32) * 4) as i32);
                                } else {
                                    if d0 == 9 {
                                        self.hot().str_w(9, 21, OFF_STATE_R + (r_lo as u32) * 4);
                                    }
                                    if d1 == 10 {
                                        self.hot().str_w(10, 21, OFF_STATE_R + (r_hi as u32) * 4);
                                    }
                                }
                                if d0 == 9 {
                                    hot_w9 = Some(r_lo);
                                } else if hot_w9 == Some(r_lo) {
                                    hot_w9 = None;
                                }
                                if hot_w9 == Some(r_hi) {
                                    hot_w9 = None;
                                }
                                hot_zero_mask &= !((1u16 << r_lo) | (1u16 << r_hi));
                                k += 2;
                                continue;
                            }
                        }
                    }
                    let d = reg_map[rt as usize].map_or(9u32, |h| h as u32);
                    match sz {
                        1 => {
                            if signed { self.hot().ldrsb_w(d, base_ptr, rel as u32); }
                            else { self.hot().ldrb(d, base_ptr, rel as u32); }
                        }
                        2 => {
                            if (rel & 1) == 0 {
                                if signed { self.hot().ldrsh_w(d, base_ptr, rel as u32); }
                                else { self.hot().ldrh(d, base_ptr, rel as u32); }
                            } else if signed {
                                self.hot().ldursh_w(d, base_ptr, rel);
                            } else {
                                self.hot().ldurh(d, base_ptr, rel);
                            }
                        }
                        _ => {
                            if (rel & 3) == 0 { self.hot().ldr_w(d, base_ptr, rel as u32); }
                            else { self.hot().ldur_w(d, base_ptr, rel); }
                        }
                    }
                    if reg_map[rt as usize].is_some() {
                        if hot_w9 == Some(rt) { hot_w9 = None; }
                        hot_zero_mask &= !(1u16 << rt);
                    } else {
                        if !hot_skip_stores[k] {
                            self.hot().str_w(9, 21, OFF_STATE_R + (rt as u32) * 4);
                        }
                        hot_w9 = Some(rt);
                        hot_zero_mask &= !(1u16 << rt);
                    }
                    k += 1;
                }
                InitItem::Vldr { vt, off, .. } => {
                    let rel = (off - init_rel_base) as i32;
                    if (rel & 3) == 0 && k + 1 < n_items {
                        if let InitItem::Vldr { vt: vt1, off: off1, .. } = items[k + 1] {
                            let rel1 = (off1 - init_rel_base) as i32;
                            if vt1 != vt && (rel1 == rel + 4 || (rel >= 4 && rel1 == rel - 4)) {
                                let (lo_rel, v_lo, v_hi) = if rel1 == rel + 4 {
                                    (rel, vt, vt1)
                                } else {
                                    (rel1, vt1, vt)
                                };
                                let d0 = vfp_map[v_lo as usize].map_or(0u32, |s| s as u32);
                                let d1 = vfp_map[v_hi as usize].map_or(1u32, |s| s as u32);
                                self.hot().ldp_s(d0, d1, base_ptr, lo_rel);
                                if vfp_map[v_lo as usize].is_none()
                                    && vfp_map[v_hi as usize].is_none()
                                    && v_hi == v_lo + 1
                                {
                                    self.hot().stp_s(0, 1, greg, (OFF_GUEST_VFP + (v_lo as u32) * 4) as i32);
                                } else if vfp_map[v_lo as usize].is_none()
                                    && vfp_map[v_hi as usize].is_none()
                                    && v_lo == v_hi + 1
                                {
                                    self.hot().stp_s(1, 0, greg, (OFF_GUEST_VFP + (v_hi as u32) * 4) as i32);
                                } else {
                                    if vfp_map[v_lo as usize].is_none() {
                                        self.hot().str_s(0, greg, OFF_GUEST_VFP + (v_lo as u32) * 4);
                                    }
                                    if vfp_map[v_hi as usize].is_none() {
                                        self.hot().str_s(1, greg, OFF_GUEST_VFP + (v_hi as u32) * 4);
                                    }
                                }
                                hot_vfp_zero_mask &= !((1u32 << v_lo) | (1u32 << v_hi));
                                if hot_vfp[0] == Some(v_lo) || hot_vfp[0] == Some(v_hi) {
                                    hot_vfp[0] = None;
                                }
                                if hot_vfp[1] == Some(v_lo) || hot_vfp[1] == Some(v_hi) {
                                    hot_vfp[1] = None;
                                }
                                if d0 == 0 {
                                    hot_vfp[0] = Some(v_lo);
                                }
                                if d1 == 1 {
                                    hot_vfp[1] = Some(v_hi);
                                }
                                k += 2;
                                continue;
                            }
                        }
                    }
                    let d_s = vfp_map[vt as usize].map_or(0u32, |s| s as u32);
                    if (rel & 3) == 0 { self.hot().ldr_s(d_s, base_ptr, rel as u32); }
                    else { self.hot().ldur_s(d_s, base_ptr, rel); }
                    hot_vfp_zero_mask &= !(1u32 << vt);
                    if vfp_map[vt as usize].is_none() {
                        if !vfp_skip_stores[k] {
                            self.hot().str_s(0, greg, OFF_GUEST_VFP + (vt as u32) * 4);
                        }
                        hot_vfp[0] = Some(vt);
                        if hot_vfp[1] == Some(vt) {
                            hot_vfp[1] = None;
                        }
                    } else {
                        if hot_vfp[0] == Some(vt) { hot_vfp[0] = None; }
                        if hot_vfp[1] == Some(vt) { hot_vfp[1] = None; }
                    }
                    k += 1;
                }
                InitItem::Vstr { vt: vt0, off: off0, .. } => {
                    let rel0 = (off0 - init_rel_base) as i32;
                    if (rel0 & 3) == 0 && k + 1 < n_items {
                        if let InitItem::Vstr { vt: vt1, off: off1, .. } = items[k + 1] {
                            let rel1 = (off1 - init_rel_base) as i32;
                            if rel1 == rel0 + 4 || (rel0 >= 4 && rel1 == rel0 - 4) {
                                let (lo_rel, v_lo, v_hi) = if rel1 == rel0 + 4 {
                                    (rel0, vt0, vt1)
                                } else {
                                    (rel1, vt1, vt0)
                                };
                                let z0 = vfp_map[v_lo as usize].is_none()
                                    && (hot_vfp_zero_mask & (1u32 << v_lo)) != 0;
                                let z1 = vfp_map[v_hi as usize].is_none()
                                    && (hot_vfp_zero_mask & (1u32 << v_hi)) != 0;
                                if z0 && z1 {
                                    self.hot().stp_w(WZR, WZR, base_ptr, lo_rel);
                                    k += 2;
                                    continue;
                                }
                                if vfp_map[v_lo as usize].is_none()
                                    && vfp_map[v_hi as usize].is_none()
                                    && v_hi == v_lo + 1
                                    && !z0
                                    && !z1
                                    && hot_vfp[0] != Some(v_lo)
                                    && hot_vfp[1] != Some(v_lo)
                                    && hot_vfp[0] != Some(v_hi)
                                    && hot_vfp[1] != Some(v_hi)
                                {
                                    self.hot().ldp_s(0, 1, greg, (OFF_GUEST_VFP + (v_lo as u32) * 4) as i32);
                                    self.hot().stp_s(0, 1, base_ptr, lo_rel);
                                    hot_vfp[0] = Some(v_lo);
                                    hot_vfp[1] = Some(v_hi);
                                } else if vfp_map[v_lo as usize].is_none()
                                    && vfp_map[v_hi as usize].is_none()
                                    && v_lo == v_hi + 1
                                    && !z0
                                    && !z1
                                    && hot_vfp[0] != Some(v_lo)
                                    && hot_vfp[1] != Some(v_lo)
                                    && hot_vfp[0] != Some(v_hi)
                                    && hot_vfp[1] != Some(v_hi)
                                {
                                    self.hot().ldp_s(1, 0, greg, (OFF_GUEST_VFP + (v_hi as u32) * 4) as i32);
                                    self.hot().stp_s(0, 1, base_ptr, lo_rel);
                                    hot_vfp[0] = Some(v_lo);
                                    hot_vfp[1] = Some(v_hi);
                                } else {
                                    let s0 = if let Some(s) = vfp_map[v_lo as usize] {
                                        s as u32
                                    } else if hot_vfp[0] == Some(v_lo) {
                                        0
                                    } else if hot_vfp[1] == Some(v_lo) {
                                        1
                                    } else {
                                        let sc0 = if hot_vfp[0] == Some(v_hi) { 1u32 } else { 0u32 };
                                        if z0 {
                                            self.hot().fmov_s_w(sc0, WZR);
                                        } else {
                                            self.hot().ldr_s(sc0, greg, OFF_GUEST_VFP + (v_lo as u32) * 4);
                                        }
                                        hot_vfp[sc0 as usize] = Some(v_lo);
                                        sc0
                                    };
                                    let s1 = if v_hi == v_lo {
                                        s0
                                    } else if let Some(s) = vfp_map[v_hi as usize] {
                                        s as u32
                                    } else if hot_vfp[0] == Some(v_hi) {
                                        0
                                    } else if hot_vfp[1] == Some(v_hi) {
                                        1
                                    } else {
                                        let sc1 = if s0 == 1 { 0u32 } else { 1u32 };
                                        if z1 {
                                            self.hot().fmov_s_w(sc1, WZR);
                                        } else {
                                            self.hot().ldr_s(sc1, greg, OFF_GUEST_VFP + (v_hi as u32) * 4);
                                        }
                                        hot_vfp[sc1 as usize] = Some(v_hi);
                                        sc1
                                    };
                                    self.hot().stp_s(s0, s1, base_ptr, lo_rel);
                                }
                                k += 2;
                                continue;
                            }
                        }
                    }
                    if vfp_map[vt0 as usize].is_none() && (hot_vfp_zero_mask & (1u32 << vt0)) != 0 {
                        if (rel0 & 3) == 0 { self.hot().str_w(WZR, base_ptr, rel0 as u32); }
                        else { self.hot().stur_w(WZR, base_ptr, rel0); }
                    } else {
                        let s0 = if let Some(s) = vfp_map[vt0 as usize] {
                            s as u32
                        } else if hot_vfp[0] == Some(vt0) {
                            0
                        } else if hot_vfp[1] == Some(vt0) {
                            1
                        } else {
                            self.hot().ldr_s(0, greg, OFF_GUEST_VFP + (vt0 as u32) * 4);
                            hot_vfp[0] = Some(vt0);
                            0
                        };
                        if (rel0 & 3) == 0 { self.hot().str_s(s0, base_ptr, rel0 as u32); }
                        else { self.hot().stur_s(s0, base_ptr, rel0); }
                    }
                    k += 1;
                }
                InitItem::Str { sz: sz0, rt: rt0, off: off0, .. } => {
                    let rel0 = (off0 - init_rel_base) as i32;
                    if sz0 == 4 && (rel0 & 3) == 0 && k + 1 < n_items {
                        if let InitItem::Str { sz: 4, rt: rt1, off: off1, .. } = items[k + 1] {
                            let rel1 = (off1 - init_rel_base) as i32;
                            if rel1 == rel0 + 4 || (rel0 >= 4 && rel1 == rel0 - 4) {
                                let (lo_rel, r_lo, r_hi) = if rel1 == rel0 + 4 {
                                    (rel0, rt0, rt1)
                                } else {
                                    (rel1, rt1, rt0)
                                };
                                let z_lo = (hot_zero_mask & (1u16 << r_lo)) != 0;
                                let z_hi = (hot_zero_mask & (1u16 << r_hi)) != 0;
                                if reg_map[r_lo as usize].is_none()
                                    && reg_map[r_hi as usize].is_none()
                                    && r_hi == r_lo + 1
                                    && hot_w9 != Some(r_lo)
                                    && !z_lo
                                    && hot_w9 != Some(r_hi)
                                    && !z_hi
                                {
                                    self.hot().ldp_w(9, 10, 21, (OFF_STATE_R + (r_lo as u32) * 4) as i32);
                                    hot_w9 = Some(r_lo);
                                    self.hot().stp_w(9, 10, base_ptr, lo_rel);
                                    k += 2;
                                    continue;
                                }
                                if reg_map[r_lo as usize].is_none()
                                    && reg_map[r_hi as usize].is_none()
                                    && r_lo == r_hi + 1
                                    && hot_w9 != Some(r_lo)
                                    && !z_lo
                                    && hot_w9 != Some(r_hi)
                                    && !z_hi
                                {
                                    self.hot().ldp_w(10, 9, 21, (OFF_STATE_R + (r_hi as u32) * 4) as i32);
                                    hot_w9 = Some(r_lo);
                                    self.hot().stp_w(9, 10, base_ptr, lo_rel);
                                    k += 2;
                                    continue;
                                }
                                let s0 = if let Some(h) = reg_map[r_lo as usize] {
                                    h as u32
                                } else if hot_w9 == Some(r_lo) {
                                    9
                                } else if z_lo {
                                    WZR
                                } else if r_hi != r_lo && reg_map[r_hi as usize].is_none() && hot_w9 == Some(r_hi) {
                                    self.hot().ldr_w(10, 21, OFF_STATE_R + (r_lo as u32) * 4);
                                    10
                                } else {
                                    self.hot().ldr_w(9, 21, OFF_STATE_R + (r_lo as u32) * 4);
                                    hot_w9 = Some(r_lo);
                                    9
                                };
                                let s1 = if r_hi == r_lo {
                                    s0
                                } else if let Some(h) = reg_map[r_hi as usize] {
                                    h as u32
                                } else if hot_w9 == Some(r_hi) {
                                    9
                                } else if z_hi {
                                    WZR
                                } else {
                                    self.hot().ldr_w(10, 21, OFF_STATE_R + (r_hi as u32) * 4);
                                    10
                                };
                                self.hot().stp_w(s0, s1, base_ptr, lo_rel);
                                k += 2;
                                continue;
                            }
                        }
                    }
                    let s0 = if let Some(h) = reg_map[rt0 as usize] {
                        h as u32
                    } else if hot_w9 == Some(rt0) {
                        9
                    } else if (hot_zero_mask & (1u16 << rt0)) != 0 {
                        WZR
                    } else {
                        self.hot().ldr_w(9, 21, OFF_STATE_R + (rt0 as u32) * 4);
                        hot_w9 = Some(rt0);
                        9
                    };
                    match sz0 {
                        1 => self.hot().strb(s0, base_ptr, rel0 as u32),
                        2 => {
                            if (rel0 & 1) == 0 { self.hot().strh(s0, base_ptr, rel0 as u32); }
                            else { self.hot().sturh(s0, base_ptr, rel0); }
                        }
                        _ => {
                            if (rel0 & 3) == 0 { self.hot().str_w(s0, base_ptr, rel0 as u32); }
                            else { self.hot().stur_w(s0, base_ptr, rel0); }
                        }
                    }
                    k += 1;
                }
                InitItem::Ldr64 { rt, off, .. } => {
                    let rel = (off - init_rel_base) as i32;
                    let d0 = reg_map[rt as usize].map_or(9u32, |h| h as u32);
                    let d1 = reg_map[(rt + 1) as usize].map_or(10u32, |h| h as u32);
                    if (rel & 3) == 0 {
                        self.hot().ldp_w(d0, d1, base_ptr, rel);
                    } else {
                        self.hot().ldur_w(d0, base_ptr, rel);
                        self.hot().ldur_w(d1, base_ptr, rel + 4);
                    }
                    if d0 == 9 && d1 == 10 {
                        self.hot().stp_w(9, 10, 21, (OFF_STATE_R + (rt as u32) * 4) as i32);
                    } else {
                        if d0 == 9 {
                            self.hot().str_w(9, 21, OFF_STATE_R + (rt as u32) * 4);
                        }
                        if d1 == 10 {
                            self.hot().str_w(10, 21, OFF_STATE_R + ((rt + 1) as u32) * 4);
                        }
                    }
                    if d0 == 9 {
                        hot_w9 = Some(rt);
                    } else if hot_w9 == Some(rt) || hot_w9 == Some(rt + 1) {
                        hot_w9 = None;
                    }
                    hot_zero_mask &= !((1u16 << rt) | (1u16 << (rt + 1)));
                    k += 1;
                }
                InitItem::Str64 { rt, off, .. } => {
                    let rel = (off - init_rel_base) as i32;
                    let s0 = if let Some(h) = reg_map[rt as usize] {
                        h as u32
                    } else if hot_w9 == Some(rt) {
                        9
                    } else if (hot_zero_mask & (1u16 << rt)) != 0 {
                        WZR
                    } else if reg_map[(rt + 1) as usize].is_none() && hot_w9 == Some(rt + 1) {
                        self.hot().ldr_w(10, 21, OFF_STATE_R + (rt as u32) * 4);
                        10
                    } else {
                        self.hot().ldr_w(9, 21, OFF_STATE_R + (rt as u32) * 4);
                        hot_w9 = Some(rt);
                        9
                    };
                    let s1 = if let Some(h) = reg_map[(rt + 1) as usize] {
                        h as u32
                    } else if hot_w9 == Some(rt + 1) {
                        9
                    } else if (hot_zero_mask & (1u16 << (rt + 1))) != 0 {
                        WZR
                    } else {
                        self.hot().ldr_w(10, 21, OFF_STATE_R + ((rt + 1) as u32) * 4);
                        10
                    };
                    if (rel & 3) == 0 {
                        self.hot().stp_w(s0, s1, base_ptr, rel);
                    } else {
                        self.hot().stur_w(s0, base_ptr, rel);
                        self.hot().stur_w(s1, base_ptr, rel + 4);
                    }
                    k += 1;
                }
                InitItem::Vldr64 { dbl, off, .. } => {
                    let rel = (off - init_rel_base) as i32;
                    if (rel & 7) == 0 {
                        self.hot().ldr_x(9, base_ptr, rel as u32);
                    } else {
                        self.hot().ldur_x(9, base_ptr, rel);
                    }
                    self.hot().stur_x(9, greg, (OFF_GUEST_VFP + (dbl as u32) * 8) as i32);
                    hot_w9 = None;
                    let lo = dbl * 2;
                    let hi = lo + 1;
                    if hot_vfp[0] == Some(lo) || hot_vfp[0] == Some(hi) {
                        hot_vfp[0] = None;
                    }
                    if hot_vfp[1] == Some(lo) || hot_vfp[1] == Some(hi) {
                        hot_vfp[1] = None;
                    }
                    hot_vfp_zero_mask &= !((1u32 << lo) | (1u32 << hi));
                    k += 1;
                }
                InitItem::Vstr64 { dbl, off, .. } => {
                    let rel = (off - init_rel_base) as i32;
                    self.hot().ldur_x(9, greg, (OFF_GUEST_VFP + (dbl as u32) * 8) as i32);
                    if (rel & 7) == 0 {
                        self.hot().str_x(9, base_ptr, rel as u32);
                    } else {
                        self.hot().stur_x(9, base_ptr, rel);
                    }
                    hot_w9 = None;
                    k += 1;
                }
                _ => unreachable!(),
            }
        }

        let wrap_done_lbl = if is_post_inc { self.new_label() } else { done_lbl };
        let wc_was_stamped = self.wcache_gen_stamped;
        if reuse_wcache {
            self.emit_wcache_hit_write_gen_update(fp_reg, store_count as u32, wrap_done_lbl, true);
        } else {
            self.emit_write_gen_update(fp_reg, store_count as u32, wrap_done_lbl, true);
        }
        if is_post_inc {
            if let Some(h) = reg_map[rn as usize] {
                self.hot().add_w_imm(h as u32, h as u32, span);
            } else {
                self.hot().add_w_imm(14, addr_w, span);
                self.hot().str_w(14, 21, OFF_STATE_R + (rn as u32) * 4);
            }
            self.hot().bind(done_lbl);
        }
        self.restore_callee_saved_recent(saved_cs);
        let export_zero_mask = hot_zero_mask & !unstored_gpr_mask & !(if is_post_inc && rn < 15 { 1u16 << rn } else { 0 });
        for r in 0..15u8 {
            if (export_zero_mask & (1u16 << r)) != 0 && reg_map[r as usize].is_none() {
                self.recent_gpr[r as usize] = 31;
            }
        }
        if seed_wcache {
            self.wcache = Some((rn, min_off));
            self.wcache_gen_stamped = self.in_cond_depth == 0;
        }

        if let Some((wc_miss_lbl, store_lbl, fp_c)) = wc_miss_info {
            self.emit_cold_wcache_reseed_stub(
                wc_miss_lbl,
                store_lbl,
                slow_lbl,
                rn,
                min_off,
                span,
                fp_c,
                wc_was_stamped,
            );
        }

        // Cold fallback
        let fault_epi = self.fault_epilogue_label();
        self.scratch.cold.bind(slow_lbl);
        let mut cold_w9: Option<u8> = None;
        let mut cold_zero_mask: u16 = 0;
        let mut cold_vfp: [Option<u8>; 2] = [None, None];
        let mut cold_vfp_zero_mask: u32 = 0;
        for &it in &items {
            if !it.is_mem() {
                emit_pure_alu_item(
                    &mut self.scratch.cold,
                    it,
                    &reg_map,
                    &vfp_map,
                    &mut cold_w9,
                    &mut cold_zero_mask,
                    &mut cold_vfp,
                    &mut cold_vfp_zero_mask,
                    false,
                    false,
                    false,
                    greg,
                );
                continue;
            }
            let off_k = match it {
                InitItem::Ldr { off, .. }
                | InitItem::Str { off, .. }
                | InitItem::Ldr64 { off, .. }
                | InitItem::Str64 { off, .. }
                | InitItem::Vldr { off, .. }
                | InitItem::Vstr { off, .. }
                | InitItem::Vldr64 { off, .. }
                | InitItem::Vstr64 { off, .. } => off,
                _ => unreachable!(),
            };
            if let Some(h) = reg_map[rn as usize] {
                self.scratch.cold.mov_w(1, h as u32);
            } else {
                self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rn as u32) * 4);
            }
            if !is_post_inc {
                if off_k > 0 {
                    self.scratch.cold.add_w_imm(1, 1, off_k as u32);
                } else if off_k < 0 {
                    self.scratch.cold.sub_w_imm(1, 1, (-off_k) as u32);
                }
            }
            match it {
                InitItem::Ldr { pc: pc_k, sz: sz_k, rt: rt_k, signed: signed_k, .. } => {
                    let sh = self.try_rd_helper(sz_k);
                    self.append_shard_mem_call(sh, pc_k, true);
                    self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
                    if signed_k {
                        if sz_k == 1 { self.scratch.cold.sxtb_w(0, 0); }
                        else { self.scratch.cold.sxth_w(0, 0); }
                    }
                    if let Some(h) = reg_map[rt_k as usize] {
                        self.scratch.cold.mov_w(h as u32, 0);
                    } else {
                        self.scratch.cold.str_w(0, 21, OFF_STATE_R + (rt_k as u32) * 4);
                    }
                }
                InitItem::Ldr64 { pc: pc_k, rt: rt_k, .. } => {
                    self.append_shard_mem_call(ShardHelper::Rd64, pc_k, true);
                    self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
                    if let Some(h) = reg_map[rt_k as usize] {
                        self.scratch.cold.mov_w(h as u32, 0);
                    } else {
                        self.scratch.cold.str_w(0, 21, OFF_STATE_R + (rt_k as u32) * 4);
                    }
                    self.scratch.cold.lsr_x_imm(9, 0, 32);
                    if let Some(h) = reg_map[(rt_k + 1) as usize] {
                        self.scratch.cold.mov_w(h as u32, 9);
                    } else {
                        self.scratch.cold.str_w(9, 21, OFF_STATE_R + ((rt_k + 1) as u32) * 4);
                    }
                }
                InitItem::Vldr { pc: pc_k, vt: rt_k, .. } => {
                    let sh = self.try_rd_helper(4);
                    self.append_shard_mem_call(sh, pc_k, true);
                    self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
                    if let Some(s) = vfp_map[rt_k as usize] {
                        self.scratch.cold.fmov_s_w(s as u32, 0);
                    } else {
                        self.scratch.cold.str_w(0, greg, OFF_GUEST_VFP + (rt_k as u32) * 4);
                    }
                }
                InitItem::Vldr64 { pc: pc_k, dbl, .. } => {
                    self.append_shard_mem_call(ShardHelper::Rd64, pc_k, true);
                    self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
                    self.scratch.cold.stur_x(0, greg, (OFF_GUEST_VFP + (dbl as u32) * 8) as i32);
                }
                InitItem::Vstr { pc: pc_k, vt: rt_k, .. } => {
                    if let Some(s) = vfp_map[rt_k as usize] {
                        self.scratch.cold.fmov_w_s(2, s as u32);
                    } else {
                        self.scratch.cold.ldr_w(2, greg, OFF_GUEST_VFP + (rt_k as u32) * 4);
                    }
                    self.append_shard_mem_call(ShardHelper::TryWr32, pc_k, true);
                    self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
                }
                InitItem::Vstr64 { pc: pc_k, dbl, .. } => {
                    self.scratch.cold.ldur_x(2, greg, (OFF_GUEST_VFP + (dbl as u32) * 8) as i32);
                    self.append_shard_mem_call(ShardHelper::Wr64, pc_k, true);
                    self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
                }
                InitItem::Str64 { pc: pc_k, rt: rt_k, .. } => {
                    let s0 = if let Some(h) = reg_map[rt_k as usize] {
                        h as u32
                    } else if cold_w9 == Some(rt_k) {
                        9
                    } else if (cold_zero_mask & (1u16 << rt_k)) != 0 {
                        WZR
                    } else {
                        self.scratch.cold.ldr_w(10, 21, OFF_STATE_R + (rt_k as u32) * 4);
                        10
                    };
                    let s1 = if let Some(h) = reg_map[(rt_k + 1) as usize] {
                        h as u32
                    } else if cold_w9 == Some(rt_k + 1) {
                        9
                    } else if (cold_zero_mask & (1u16 << (rt_k + 1))) != 0 {
                        WZR
                    } else {
                        self.scratch.cold.ldr_w(11, 21, OFF_STATE_R + ((rt_k + 1) as u32) * 4);
                        11
                    };
                    self.scratch.cold.mov_w(2, s0);
                    self.scratch.cold.orr_x_lsl(2, 2, s1, 32);
                    self.append_shard_mem_call(ShardHelper::Wr64, pc_k, true);
                    self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
                }
                InitItem::Str { pc: pc_k, sz: sz_k, rt: rt_k, .. } => {
                    let sh = match sz_k {
                        1 => ShardHelper::TryWr8,
                        2 => ShardHelper::TryWr16,
                        _ => ShardHelper::TryWr32,
                    };
                    if let Some(h) = reg_map[rt_k as usize] {
                        self.scratch.cold.mov_w(2, h as u32);
                    } else if cold_w9 == Some(rt_k) {
                        self.scratch.cold.mov_w(2, 9);
                    } else if (cold_zero_mask & (1u16 << rt_k)) != 0 {
                        self.scratch.cold.mov_w(2, WZR);
                    } else {
                        self.scratch.cold.ldr_w(2, 21, OFF_STATE_R + (rt_k as u32) * 4);
                    }
                    self.append_shard_mem_call(sh, pc_k, true);
                    self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
                    if is_post_inc {
                        if let Some(h) = reg_map[rn as usize] {
                            self.scratch.cold.add_w_imm(h as u32, h as u32, 4);
                        } else {
                            self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                            self.scratch.cold.add_w_imm(9, 9, 4);
                            self.scratch.cold.str_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                        }
                    }
                }
                _ => unreachable!(),
            }
            cold_w9 = None;
            cold_zero_mask = 0;
            cold_vfp = [None, None];
            cold_vfp_zero_mask = 0;
        }
        if seed_wcache || reuse_wcache {
            self.scratch.cold.movz_w(17, 0x2000, 0);
        }
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        self.scratch.cold.b_lbl(done_lbl);
        n_items
    }

    /// AG1 + AI3: Coalesce `PUSH {gprs}` (`STMDB sp!, {regs}`) + `VPUSH {vfp}`
    /// (and optional `SUB sp, sp, #sub_sp_imm`) into 1 write-page lookup, 1 `sp` update,
    /// and 1 `RangeGeneration` update.
    pub fn try_emit_coalesced_push_vpush(
        &mut self,
        push_insn: IrInsn,
        vpush_insn: IrInsn,
        sub_sp_imm: u32,
    ) -> bool {
        if self.in_cond_depth != 0 || !self.plan.needs_mem_writes || !self.plan.needs_guest {
            return false;
        }
        let greg = self.guest_base_reg();
        let raw0 = push_insn.raw;
        let raw1 = vpush_insn.raw;
        if (raw0 & 0xFFFF_0000) != 0xE92D_0000 || (raw1 & 0xFFBF_0E00) != 0xED2D_0A00 {
            return false;
        }
        let gpr_mask = raw0 & 0xFFFF;
        if gpr_mask == 0 || (gpr_mask & ((1 << 13) | (1 << 15))) != 0 {
            return false;
        }
        let mut gprs = [0u8; 16];
        let mut gpr_count = 0usize;
        for r in 0..15u8 {
            if (gpr_mask & (1 << r)) != 0 {
                gprs[gpr_count] = r;
                gpr_count += 1;
            }
        }
        let vfp_words = (raw1 & 0xFF) as usize;
        let is_double = (raw1 & (1 << 8)) != 0;
        let high_bit = (raw1 & (1 << 22)) != 0;
        let first = (((raw1 >> 12) & 0xF) * 2
            + if is_double { 0 } else if high_bit { 1 } else { 0 }) as usize;
        if vfp_words == 0
            || (is_double && (high_bit || (vfp_words & 1) != 0))
            || first + vfp_words > 32
        {
            return false;
        }

        let gpr_bytes = (gpr_count * 4) as u32;
        let vfp_bytes = (vfp_words * 4) as u32;
        let total_bytes = gpr_bytes + vfp_bytes;
        if total_bytes + sub_sp_imm > 0xFFF {
            return false;
        }
        debug_assert!(total_bytes <= 256 && self.needs_memory_reg);

        self.clear_mem_caches();
        let had_w8 = self.w8_has_fpscr_bad;
        let slow_lbl = self.new_label();
        let done_lbl = self.new_label();
        let fail_lbl = self.new_label();

        let base = self.reg_or_load(9, 13, push_insn.pc);
        let seed_wcache = self.plan.wcache_fp_reg.is_some()
            && sub_sp_imm <= 4095
            && (self.wcache_seed_pcs.contains(&push_insn.pc)
                || self.wcache_seed_pcs.contains(&vpush_insn.pc));
        let seed_rcache = !seed_wcache
            && self.plan.needs_mem_reads
            && sub_sp_imm <= 4095
            && (self.rcache_seed_pcs.contains(&push_insn.pc)
                || self.rcache_seed_pcs.contains(&vpush_insn.pc));
        // CX-1: Anchor `wcache`/`rcache` at `sp_final` (`offset 0`) for typical frames so
        // subsequent `[sp, #off]` local accesses use 2-insn positive-delta checks and never
        // miss `wcache` when `sub_sp_imm > 256`.
        let anchor_final = sub_sp_imm > 0 && sub_sp_imm <= 512 && (seed_wcache || seed_rcache);
        let addr_w = if anchor_final {
            self.hot().sub_w_imm(14, base, total_bytes + sub_sp_imm);
            14u32
        } else if sub_sp_imm > 0 {
            self.hot().sub_w_imm(13, base, total_bytes);
            self.hot().sub_w_imm(14, base, total_bytes + sub_sp_imm);
            13u32
        } else {
            self.hot().sub_w_imm(14, base, total_bytes);
            14u32
        };
        let resolve_span = if anchor_final { total_bytes + sub_sp_imm } else { total_bytes };
        let (fp_reg, mut base_ptr) = if seed_wcache {
            let fp_c = self.plan.wcache_fp_reg.unwrap() as u32;
            let (fp_r, ptr_r) = self.emit_write_page_resolve_into(addr_w, resolve_span, slow_lbl, fp_c, 17);
            let bp = if let Some(ptr_c) = self.plan.wcache_ptr_reg {
                self.hot().add_x_uxtw(ptr_c as u32, ptr_r, 17, 0);
                ptr_c as u32
            } else {
                self.hot().add_x_uxtw(12, ptr_r, 17, 0);
                12u32
            };
            (fp_r, bp)
        } else if seed_rcache {
            let (fp_r, ptr_r) = self.emit_write_page_resolve_into(addr_w, resolve_span, slow_lbl, 0, 16);
            self.hot().add_x_uxtw(15, ptr_r, 16, 0);
            (fp_r, 15u32)
        } else {
            let (fp_r, ptr_r) = self.emit_write_page_resolve(addr_w, total_bytes, slow_lbl, 0);
            self.hot().add_x_uxtw(12, ptr_r, 10, 0);
            (fp_r, 12u32)
        };
        let store_bias: i32 = if anchor_final {
            if (sub_sp_imm & 15) == 0 && sub_sp_imm + total_bytes <= 256 {
                sub_sp_imm as i32
            } else {
                self.hot().add_x_imm(12, base_ptr, sub_sp_imm);
                base_ptr = 12;
                0
            }
        } else {
            0
        };

        let vfp_map = self.plan.vfp_map;
        let reg_map = self.plan.reg_map;
        let has_q = vfp_words >= 4
            && (0..=vfp_words - 4)
                .step_by(4)
                .any(|k| (0..4).all(|j| vfp_map[first + k + j].is_none()));
        if has_q {
            self.hot().add_x_imm(10, greg, OFF_GUEST_VFP + (first as u32) * 4);
        }
        let mut idx = 0usize;
        while idx + 1 < vfp_words {
            if has_q
                && (idx & 3) == 0
                && idx + 7 < vfp_words
                && (0..8).all(|j| vfp_map[first + idx + j].is_none())
            {
                self.hot().ldp_q(0, 1, 10, (idx * 4) as i32);
                self.hot().stp_q(0, 1, base_ptr, store_bias + (idx * 4) as i32);
                idx += 8;
                continue;
            }
            if has_q
                && (idx & 3) == 0
                && idx + 3 < vfp_words
                && (0..4).all(|j| vfp_map[first + idx + j].is_none())
            {
                self.hot().ldr_q(0, 10, (idx * 4) as u32);
                self.hot().str_q(0, base_ptr, (store_bias + (idx * 4) as i32) as u32);
                idx += 4;
                continue;
            }
            let l0 = first + idx;
            let l1 = l0 + 1;
            if vfp_map[l0].is_none() && vfp_map[l1].is_none() {
                self.hot().ldp_s(0, 1, greg, (OFF_GUEST_VFP + (l0 as u32) * 4) as i32);
                self.hot().stp_s(0, 1, base_ptr, store_bias + (idx * 4) as i32);
            } else {
                let s0 = if let Some(s) = vfp_map[l0] {
                    s as u32
                } else {
                    self.hot().ldr_s(0, greg, OFF_GUEST_VFP + (l0 as u32) * 4);
                    0
                };
                let s1 = if let Some(s) = vfp_map[l1] {
                    s as u32
                } else {
                    self.hot().ldr_s(1, greg, OFF_GUEST_VFP + (l1 as u32) * 4);
                    1
                };
                self.hot().stp_s(s0, s1, base_ptr, store_bias + (idx * 4) as i32);
            }
            idx += 2;
        }
        if idx < vfp_words {
            let l0 = first + idx;
            let s0 = if let Some(s) = vfp_map[l0] {
                s as u32
            } else {
                self.hot().ldr_s(0, greg, OFF_GUEST_VFP + (l0 as u32) * 4);
                0
            };
            self.hot().str_s(s0, base_ptr, (store_bias + (idx * 4) as i32) as u32);
        }

        let mut i = 0usize;
        while i < gpr_count {
            let r0 = gprs[i];
            let off = store_bias + (vfp_bytes as i32) + (i * 4) as i32;
            if i + 7 < gpr_count
                && (off & 15) == 0
                && (r0 & 3) == 0
                && r0 + 7 < 15
                && (0..8).all(|k| {
                    gprs[i + k] == r0 + k as u8 && reg_map[(r0 + k as u8) as usize].is_none()
                })
            {
                self.hot().ldp_q(0, 1, 21, (OFF_STATE_R + (r0 as u32) * 4) as i32);
                self.hot().stp_q(0, 1, base_ptr, off);
                i += 8;
                continue;
            }
            if i + 3 < gpr_count
                && (off & 7) == 0
                && (r0 & 1) == 0
                && r0 + 3 < 15
                && gprs[i + 1] == r0 + 1
                && gprs[i + 2] == r0 + 2
                && gprs[i + 3] == r0 + 3
                && reg_map[r0 as usize].is_none()
                && reg_map[(r0 + 1) as usize].is_none()
                && reg_map[(r0 + 2) as usize].is_none()
                && reg_map[(r0 + 3) as usize].is_none()
            {
                self.hot().ldp_x(9, 10, 21, (OFF_STATE_R + (r0 as u32) * 4) as i32);
                self.hot().stp_x(9, 10, base_ptr, off);
                i += 4;
                continue;
            }
            if i + 1 < gpr_count {
                let r1 = gprs[i + 1];
                if reg_map[r0 as usize].is_none()
                    && reg_map[r1 as usize].is_none()
                    && r1 == r0 + 1
                {
                    self.hot().ldp_w(9, 10, 21, (OFF_STATE_R + (r0 as u32) * 4) as i32);
                    self.hot().stp_w(9, 10, base_ptr, off);
                } else {
                    let s0 = if let Some(h) = reg_map[r0 as usize] {
                        h as u32
                    } else {
                        self.hot().ldr_w(9, 21, OFF_STATE_R + (r0 as u32) * 4);
                        9
                    };
                    let s1 = if let Some(h) = reg_map[r1 as usize] {
                        h as u32
                    } else {
                        self.hot().ldr_w(10, 21, OFF_STATE_R + (r1 as u32) * 4);
                        10
                    };
                    self.hot().stp_w(s0, s1, base_ptr, off);
                }
                i += 2;
            } else if let Some(h) = reg_map[r0 as usize] {
                self.hot().str_w(h as u32, base_ptr, off as u32);
                i += 1;
            } else {
                self.hot().ldr_w(9, 21, OFF_STATE_R + (r0 as u32) * 4);
                self.hot().str_w(9, base_ptr, off as u32);
                i += 1;
            }
        }

        self.emit_store_guest_reg(14, 13);
        self.emit_write_gen_update(fp_reg, (gpr_count + vfp_words) as u32, done_lbl, true);
        let post_cache_off = if anchor_final { 0 } else { sub_sp_imm as i32 };
        if seed_wcache {
            self.wcache = Some((13, post_cache_off));
            self.wcache_gen_stamped = self.in_cond_depth == 0;
        } else if seed_rcache {
            self.rcache = Some((13, post_cache_off));
        }

        // Cold slow fallback: exact sequential PUSH then VPUSH (+ optional SUB sp) replay
        let _ = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Stm);
        let vstm_lbl = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Vstm);
        let vfp_cpp_lbl = self.new_label();
        let vfp_h = match self.ctx.cfg.vfp_mode {
            0 => ShardHelper::Vfp0,
            1 => ShardHelper::Vfp1,
            _ => ShardHelper::Vfp2,
        };
        let sh_vfp_lbl = self.scratch.helpers.get_or_alloc(self.obj, vfp_h);
        let fault_epi = self.fault_epilogue_label();
        let gpr_f = self.flush_promoted_gpr_items(self.written_promoted_gprs);
        let vfp_f = self.flush_promoted_vfp_items(self.written_promoted_vfp);
        let gpr_r = self.reload_promoted_gpr_items(0x7FFF);
        let vfp_r = self.flush_promoted_vfp_items(0xFFFF_FFFF);

        self.scratch.cold.bind(slow_lbl);
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_f, false);
        Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_f, false, greg);
        self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + 13 * 4);
        self.scratch.cold.sub_w_imm(1, 1, gpr_bytes);
        self.scratch.cold.mov_w(14, 1);
        self.scratch.cold.load_u32(2, gpr_mask);
        self.append_shard_mem_call(ShardHelper::Stm, push_insn.pc, false);
        self.emit_cold_cbnz_to_cold(0, 12, fail_lbl);
        self.scratch.cold.str_w(14, 21, OFF_STATE_R + 13 * 4);
        // AI2: Try two-page Vstm fast path for VPUSH (zero C++ call on page straddle).
        self.scratch.cold.sub_w_imm(1, 14, vfp_bytes);
        self.scratch.cold.mov_w(14, 1);
        self.scratch.cold.movz_w(2, vfp_words as u32, 0);
        self.scratch.cold.movz_w(10, OFF_GUEST_VFP + (first as u32) * 4, 0);
        self.scratch.cold.bl_lbl(vstm_lbl);
        self.emit_cold_cbnz_to_cold(0, 12, vfp_cpp_lbl);
        if sub_sp_imm > 0 {
            self.scratch.cold.sub_w_imm(14, 14, sub_sp_imm);
        }
        self.scratch.cold.str_w(14, 21, OFF_STATE_R + 13 * 4);
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_r, true);
        Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_r, true, greg);
        if seed_wcache || self.plan.wcache_ptr_reg == Some(15) {
            self.scratch.cold.movz_w(17, 0x2000, 0);
        }
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        self.scratch.cold.b_lbl(done_lbl);
        self.scratch.cold.bind(vfp_cpp_lbl);
        self.scratch.cold.load_u32(0, raw1);
        self.scratch.cold.load_u32(1, vpush_insn.pc);
        self.scratch.cold.bl_lbl(sh_vfp_lbl);
        if self.is_abi_v4() {
            self.scratch.cold.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
            self.scratch.cold.ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
        } else {
            self.scratch.cold.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
        }
        if self.plan.needs_mem_reads {
            self.scratch.cold.movz_w(16, 0x2000, 0);
        }
        self.scratch.cold.tst_w_imm(0, 0xFF);
        self.emit_cold_b_to_cold(CC_NE, fail_lbl);
        if sub_sp_imm > 0 {
            self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + 13 * 4);
            self.scratch.cold.sub_w_imm(9, 9, sub_sp_imm);
            self.scratch.cold.str_w(9, 21, OFF_STATE_R + 13 * 4);
        }
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_r, true);
        Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_r, true, greg);
        if seed_wcache || self.plan.wcache_ptr_reg == Some(15) {
            self.scratch.cold.movz_w(17, 0x2000, 0);
        }
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        self.scratch.cold.b_lbl(done_lbl);
        self.scratch.cold.bind(fail_lbl);
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_r, true);
        Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_r, true, greg);
        self.scratch.cold.b_lbl(fault_epi);
        true
    }

    /// AG1 + AI3: Coalesce optional `ADD sp, sp, #pre_add_sp` + `VPOP {vfp}` + `POP {gprs[, pc]}`
    /// into 1 read-page check and 1 `sp` update.
    pub fn try_emit_coalesced_vpop_pop(
        &mut self,
        vpop_insn: IrInsn,
        pop_insn: IrInsn,
        expect_pc: bool,
        pre_add_sp: u32,
    ) -> bool {
        if self.in_cond_depth != 0 || !self.plan.needs_mem_reads || !self.plan.needs_guest {
            return false;
        }
        let greg = self.guest_base_reg();
        let raw0 = vpop_insn.raw;
        let raw1 = pop_insn.raw;
        if (raw0 & 0xFFBF_0E00) != 0xECBD_0A00 || (raw1 & 0xFFFF_0000) != 0xE8BD_0000 {
            return false;
        }
        let gpr_mask = raw1 & 0xFFFF;
        let has_pc = (gpr_mask & (1 << 15)) != 0;
        if gpr_mask == 0 || (gpr_mask & (1 << 13)) != 0 || has_pc != expect_pc {
            return false;
        }
        let mut gprs = [0u8; 16];
        let mut gpr_count = 0usize;
        for r in 0..16u8 {
            if (gpr_mask & (1 << r)) != 0 {
                gprs[gpr_count] = r;
                gpr_count += 1;
            }
        }
        let vfp_words = (raw0 & 0xFF) as usize;
        let is_double = (raw0 & (1 << 8)) != 0;
        let high_bit = (raw0 & (1 << 22)) != 0;
        let first = (((raw0 >> 12) & 0xF) * 2
            + if is_double { 0 } else if high_bit { 1 } else { 0 }) as usize;
        if vfp_words == 0
            || (is_double && (high_bit || (vfp_words & 1) != 0))
            || first + vfp_words > 32
        {
            return false;
        }

        let gpr_bytes = (gpr_count * 4) as u32;
        let vfp_bytes = (vfp_words * 4) as u32;
        let total_bytes = gpr_bytes + vfp_bytes;
        if pre_add_sp + total_bytes > 0xFFF {
            return false;
        }
        debug_assert!(total_bytes <= 256 && self.needs_memory_reg);

        let ret_epi = if has_pc { Some(self.return_epilogue_label(0)) } else { None };
        if let Some(re) = ret_epi {
            if self.is_nf_epilogue(re) && self.in_cond_depth == 0 {
                self.nzcv_in_hw_only = false;
                self.hw_nzcv_valid = false;
                self.hw_nz_valid = false;
            }
        }

        let saved_rc = self.rcache;
        let saved_wc = self.wcache;
        self.clear_mem_caches();
        let had_w8 = self.w8_has_fpscr_bad;
        let slow_lbl = self.new_label();
        let done_lbl = self.new_label();
        let fail_lbl = self.new_label();

        let vfp_map = self.plan.vfp_map;
        let reg_map = self.plan.reg_map;
        let has_q = vfp_words >= 4
            && (0..=vfp_words - 4)
                .step_by(4)
                .any(|k| (0..4).all(|j| vfp_map[first + k + j].is_none()));
        let start_off = pre_add_sp as i32;
        let mut reuse_rcache = false;
        let mut reuse_wcache = false;
        let mut cache_base_off = start_off;
        if let Some((13, c_off)) = saved_rc {
            let d_min = start_off - c_off;
            let d_max = (start_off + total_bytes as i32) - c_off;
            let pos_ok = d_min >= 0 && d_max <= 4096 && d_min <= 512;
            let neg_ok = d_min < 0 && (-d_min) <= 512 && total_bytes <= 4096;
            if pos_ok || neg_ok {
                reuse_rcache = true;
                cache_base_off = c_off;
            }
        }
        if !reuse_rcache && self.plan.wcache_ptr_reg.is_some() {
            if let Some((13, c_off)) = saved_wc {
                let d_min = start_off - c_off;
                let d_max = (start_off + total_bytes as i32) - c_off;
                let pos_ok = d_min >= 0 && d_max <= 4096 && d_min <= 512;
                let neg_ok = d_min < 0 && (-d_min) <= 512 && total_bytes <= 4096;
                if pos_ok || neg_ok {
                    reuse_wcache = true;
                    cache_base_off = c_off;
                }
            }
        }
        let cache_hit_path = reuse_rcache || reuse_wcache;
        let sink_sp_inplace = cache_hit_path && reg_map[13].is_some();
        if !cache_hit_path {
            if pre_add_sp > 0 {
                let base = self.reg_or_load(9, 13, vpop_insn.pc);
                self.hot().add_w_imm(13, base, pre_add_sp);
                self.hot().add_w_imm(14, base, pre_add_sp + total_bytes);
            } else {
                let base = self.reg_or_load(13, 13, vpop_insn.pc);
                if base != 13 {
                    self.hot().mov_w(13, base);
                }
                self.hot().add_w_imm(14, 13, total_bytes);
            }
        } else if !sink_sp_inplace {
            let base = self.reg_or_load(14, 13, vpop_insn.pc);
            self.hot().add_w_imm(14, base, pre_add_sp + total_bytes);
        }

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
                let d_max = ((start_off + total_bytes as i32) - cache_base_off) as u32;
                self.hot().cmp_w_imm(off_reg, 4096 - d_max);
                self.emit_cold_b(CC_HI, slow_lbl);
                if d_min == 0 {
                    (ptr_reg, 0)
                } else if (d_min & 3) == 0
                    && d_min + total_bytes <= 256
                    && (!has_q || (d_min & 15) == 0)
                    && (gpr_count < 4 || (d_min & 7) == 0)
                {
                    (ptr_reg, d_min as i32)
                } else {
                    self.hot().add_x_imm(12, ptr_reg, d_min);
                    (12u32, 0)
                }
            } else {
                let lo = (-d_min_i) as u32;
                self.hot().sub_w_imm(9, off_reg, lo);
                self.hot().cmp_w_imm(9, 4096 - total_bytes);
                self.emit_cold_b(CC_HI, slow_lbl);
                self.hot().sub_x_imm(12, ptr_reg, lo);
                (12u32, 0)
            }
        } else {
            self.emit_fast_read_check(13, total_bytes, slow_lbl, 12);
            self.hot().add_x_uxtw(12, 11, 13, 0);
            (12u32, 0)
        };
        if has_q {
            self.hot().add_x_imm(10, greg, OFF_GUEST_VFP + (first as u32) * 4);
        }
        let mut idx = 0usize;
        while idx + 1 < vfp_words {
            let mem_off = off_bias + (idx * 4) as i32;
            if has_q
                && (idx & 3) == 0
                && (mem_off & 15) == 0
                && idx + 7 < vfp_words
                && (0..8).all(|j| vfp_map[first + idx + j].is_none())
            {
                self.hot().ldp_q(0, 1, base_ptr, mem_off);
                self.hot().stp_q(0, 1, 10, (idx * 4) as i32);
                idx += 8;
                continue;
            }
            if has_q
                && (idx & 3) == 0
                && (mem_off & 15) == 0
                && idx + 3 < vfp_words
                && (0..4).all(|j| vfp_map[first + idx + j].is_none())
            {
                self.hot().ldr_q(0, base_ptr, mem_off as u32);
                self.hot().str_q(0, 10, (idx * 4) as u32);
                idx += 4;
                continue;
            }
            let l0 = first + idx;
            let l1 = l0 + 1;
            let d0 = vfp_map[l0].map_or(0u32, |s| s as u32);
            let d1 = vfp_map[l1].map_or(1u32, |s| s as u32);
            self.hot().ldp_s(d0, d1, base_ptr, mem_off);
            if vfp_map[l0].is_none() && vfp_map[l1].is_none() {
                self.hot().stp_s(0, 1, greg, (OFF_GUEST_VFP + (l0 as u32) * 4) as i32);
            } else {
                if vfp_map[l0].is_none() {
                    self.hot().str_s(0, greg, OFF_GUEST_VFP + (l0 as u32) * 4);
                }
                if vfp_map[l1].is_none() {
                    self.hot().str_s(1, greg, OFF_GUEST_VFP + (l1 as u32) * 4);
                }
            }
            idx += 2;
        }
        if idx < vfp_words {
            let l0 = first + idx;
            let d0 = vfp_map[l0].map_or(0u32, |s| s as u32);
            self.hot().ldr_s(d0, base_ptr, (off_bias + (idx * 4) as i32) as u32);
            if vfp_map[l0].is_none() {
                self.hot().str_s(0, greg, OFF_GUEST_VFP + (l0 as u32) * 4);
            }
        }

        let mut i = 0usize;
        while i < gpr_count {
            let r0 = gprs[i];
            let off = off_bias + (vfp_bytes as i32) + (i * 4) as i32;
            if i + 7 < gpr_count
                && (off & 15) == 0
                && (r0 & 3) == 0
                && r0 + 7 < 15
                && (0..8).all(|k| {
                    gprs[i + k] == r0 + k as u8 && reg_map[(r0 + k as u8) as usize].is_none()
                })
            {
                self.hot().ldp_q(0, 1, base_ptr, off);
                self.hot().stp_q(0, 1, 21, (OFF_STATE_R + (r0 as u32) * 4) as i32);
                i += 8;
                continue;
            }
            if i + 3 < gpr_count
                && (off & 7) == 0
                && (r0 & 1) == 0
                && r0 + 3 < 15
                && gprs[i + 1] == r0 + 1
                && gprs[i + 2] == r0 + 2
                && gprs[i + 3] == r0 + 3
                && reg_map[r0 as usize].is_none()
                && reg_map[(r0 + 1) as usize].is_none()
                && reg_map[(r0 + 2) as usize].is_none()
                && reg_map[(r0 + 3) as usize].is_none()
            {
                self.hot().ldp_x(9, 10, base_ptr, off);
                self.hot().stp_x(9, 10, 21, (OFF_STATE_R + (r0 as u32) * 4) as i32);
                i += 4;
                continue;
            }
            if i + 1 < gpr_count {
                let r1 = gprs[i + 1];
                let d0 = reg_map[r0 as usize].map_or(9u32, |h| h as u32);
                let d1 = if r1 == 15 {
                    0u32
                } else {
                    reg_map[r1 as usize].map_or(10u32, |h| h as u32)
                };
                self.hot().ldp_w(d0, d1, base_ptr, off);
                if d0 == 9 && d1 == 10 && r1 == r0 + 1 {
                    self.hot().stp_w(9, 10, 21, (OFF_STATE_R + (r0 as u32) * 4) as i32);
                } else {
                    if d0 == 9 {
                        self.hot().str_w(9, 21, OFF_STATE_R + (r0 as u32) * 4);
                    }
                    if d1 == 10 {
                        self.hot().str_w(10, 21, OFF_STATE_R + (r1 as u32) * 4);
                    }
                }
                i += 2;
            } else if r0 == 15 {
                self.hot().ldr_w(0, base_ptr, off as u32);
                i += 1;
            } else if let Some(h) = reg_map[r0 as usize] {
                self.hot().ldr_w(h as u32, base_ptr, off as u32);
                i += 1;
            } else {
                self.hot().ldr_w(9, base_ptr, off as u32);
                self.hot().str_w(9, 21, OFF_STATE_R + (r0 as u32) * 4);
                i += 1;
            }
        }

        if sink_sp_inplace {
            let h = reg_map[13].unwrap() as u32;
            self.hot().add_w_imm(h, h, pre_add_sp + total_bytes);
        } else {
            self.emit_store_guest_reg(14, 13);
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
        }

        // Cold slow fallback: exact sequential [ADD sp,] VPOP then POP replay
        let _ = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Ldm);
        let vldm_lbl = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Vldm);
        let vfp_cpp_lbl = self.new_label();
        let pop_ldm_lbl = self.new_label();
        let vfp_h = match self.ctx.cfg.vfp_mode {
            0 => ShardHelper::Vfp0,
            1 => ShardHelper::Vfp1,
            _ => ShardHelper::Vfp2,
        };
        let sh_vfp_lbl = self.scratch.helpers.get_or_alloc(self.obj, vfp_h);
        let fault_epi = self.fault_epilogue_label();
        let gpr_f = self.flush_promoted_gpr_items(self.written_promoted_gprs);
        let vfp_f = self.flush_promoted_vfp_items(self.written_promoted_vfp);
        let gpr_r = self.reload_promoted_gpr_items(0x7FFF);
        let vfp_r = self.flush_promoted_vfp_items(0xFFFF_FFFF);

        self.scratch.cold.bind(slow_lbl);
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_f, false);
        Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_f, false, greg);
        if cache_hit_path {
            self.scratch.cold.ldr_w(13, 21, OFF_STATE_R + 13 * 4);
            if pre_add_sp > 0 {
                self.scratch.cold.add_w_imm(13, 13, pre_add_sp);
            }
        }
        if pre_add_sp > 0 {
            // Commit ADD sp, sp, #pre_add_sp before VPOP so any fault sees updated sp.
            if let Some(h) = self.plan.reg_map[13] {
                self.scratch.cold.mov_w(h as u32, 13);
            }
            self.scratch.cold.str_w(13, 21, OFF_STATE_R + 13 * 4);
        }
        // AI2: Try two-page Vldm fast path for VPOP (zero C++ call on page straddle).
        self.scratch.cold.mov_w(1, 13);
        self.scratch.cold.movz_w(2, vfp_words as u32, 0);
        self.scratch.cold.movz_w(10, OFF_GUEST_VFP + (first as u32) * 4, 0);
        self.scratch.cold.bl_lbl(vldm_lbl);
        self.emit_cold_cbnz_to_cold(0, 12, vfp_cpp_lbl);
        self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + 13 * 4);
        self.scratch.cold.add_w_imm(1, 1, vfp_bytes);
        self.scratch.cold.str_w(1, 21, OFF_STATE_R + 13 * 4);
        self.scratch.cold.b_lbl(pop_ldm_lbl);
        self.scratch.cold.bind(vfp_cpp_lbl);
        self.scratch.cold.load_u32(0, raw0);
        self.scratch.cold.load_u32(1, vpop_insn.pc);
        self.scratch.cold.bl_lbl(sh_vfp_lbl);
        if self.is_abi_v4() {
            self.scratch.cold.ldr_x(9, 21, OFF_V4_RUNSTATE_CTX);
            self.scratch.cold.ldr_w(4, 9, OFF_CTX_BLOCKS_REM);
        } else {
            self.scratch.cold.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
        }
        self.scratch.cold.tst_w_imm(0, 0xFF);
        self.emit_cold_b_to_cold(CC_NE, fail_lbl);
        self.scratch.cold.bind(pop_ldm_lbl);
        self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + 13 * 4);
        self.scratch.cold.add_w_imm(14, 1, gpr_bytes);
        self.scratch.cold.load_u32(2, gpr_mask);
        self.append_shard_mem_call(ShardHelper::Ldm, pop_insn.pc, false);
        self.emit_cold_cbnz_to_cold(0, 12, fail_lbl);
        self.scratch.cold.str_w(14, 21, OFF_STATE_R + 13 * 4);
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_r, true);
        Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_r, true, greg);
        if self.plan.wcache_ptr_reg == Some(15) {
            self.scratch.cold.movz_w(17, 0x2000, 0);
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
            self.scratch.cold.b_lbl(done_lbl);
        }
        self.scratch.cold.bind(fail_lbl);
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_r, true);
        Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_r, true, greg);
        self.scratch.cold.b_lbl(fault_epi);
        true
    }

    /// AG3: Pair two consecutive unconditional plain `MOV rd, rm` / `MOV rd, #0`
    /// instructions that touch adjacent `[x21]` guest-register slots into `ldp`/`stp`.
    pub fn try_emit_paired_movs(&mut self, insn0: IrInsn, insn1: IrInsn) -> bool {
        if self.in_cond_depth != 0 {
            return false;
        }
        #[derive(Clone, Copy)]
        enum PlainMov {
            Reg { rd: u8, rm: u8, pc: u32 },
            Zero { rd: u8 },
        }
        let decode = |insn: IrInsn| -> Option<PlainMov> {
            let raw = insn.raw;
            if (raw & 0xFFFF_0FF0) == 0xE1A0_0000 {
                let rd = ((raw >> 12) & 0xF) as u8;
                let rm = (raw & 0xF) as u8;
                if rd < 15 && rm < 15 && rd != rm {
                    return Some(PlainMov::Reg { rd, rm, pc: insn.pc });
                }
            } else if (raw & 0xFFFF_0FFF) == 0xE3A0_0000 {
                let rd = ((raw >> 12) & 0xF) as u8;
                if rd < 15 {
                    return Some(PlainMov::Zero { rd });
                }
            }
            None
        };
        let (Some(m0), Some(m1)) = (decode(insn0), decode(insn1)) else {
            return false;
        };
        let rd0 = match m0 { PlainMov::Reg { rd, .. } | PlainMov::Zero { rd } => rd };
        let rd1 = match m1 { PlainMov::Reg { rd, .. } | PlainMov::Zero { rd } => rd };
        if rd0 == rd1 {
            return false;
        }
        if let PlainMov::Reg { rm: rm1, .. } = m1 {
            if rm1 == rd0 {
                return false;
            }
        }
        let reg_map = self.plan.reg_map;
        // Case A: Both destinations promoted, both sources unpromoted adjacent [x21] -> single ldp!
        if let (
            PlainMov::Reg { rm: rm0, .. },
            PlainMov::Reg { rm: rm1, .. },
            Some(h0),
            Some(h1),
        ) = (m0, m1, reg_map[rd0 as usize], reg_map[rd1 as usize])
        {
            if reg_map[rm0 as usize].is_none() && reg_map[rm1 as usize].is_none() {
                if rm1 == rm0 + 1 {
                    self.hot().ldp_w(h0 as u32, h1 as u32, 21, (OFF_STATE_R + (rm0 as u32) * 4) as i32);
                    self.invalidate_rcache_reg(rd0);
                    self.invalidate_rcache_reg(rd1);
                    return true;
                }
                if rm0 == rm1 + 1 {
                    self.hot().ldp_w(h1 as u32, h0 as u32, 21, (OFF_STATE_R + (rm1 as u32) * 4) as i32);
                    self.invalidate_rcache_reg(rd0);
                    self.invalidate_rcache_reg(rd1);
                    return true;
                }
            }
            return false;
        }
        // Case B: Both destinations unpromoted & adjacent in [x21] -> single stp!
        if reg_map[rd0 as usize].is_none()
            && reg_map[rd1 as usize].is_none()
            && (rd1 == rd0 + 1 || rd0 == rd1 + 1)
        {
            let (first_rd, lo_m, hi_m) = if rd1 == rd0 + 1 {
                (rd0, m0, m1)
            } else {
                (rd1, m1, m0)
            };
            let (lo_w, hi_w) = match (lo_m, hi_m) {
                (PlainMov::Reg { rm: lrm, .. }, PlainMov::Reg { rm: hrm, .. })
                    if reg_map[lrm as usize].is_none() && reg_map[hrm as usize].is_none() =>
                {
                    if hrm == lrm + 1 {
                        self.hot().ldp_w(9, 10, 21, (OFF_STATE_R + (lrm as u32) * 4) as i32);
                        (9u32, 10u32)
                    } else if lrm == hrm + 1 {
                        self.hot().ldp_w(10, 9, 21, (OFF_STATE_R + (hrm as u32) * 4) as i32);
                        (9u32, 10u32)
                    } else {
                        let a = self.reg_or_load(9, lrm, insn0.pc);
                        let sc = if a == 10 { 9 } else { 10 };
                        let b = self.reg_or_load(sc, hrm, insn1.pc);
                        (a, b)
                    }
                }
                _ => {
                    let a = match lo_m {
                        PlainMov::Zero { .. } => WZR,
                        PlainMov::Reg { rm, pc, .. } => self.reg_or_load(9, rm, pc),
                    };
                    let sc = if a == 10 { 9 } else { 10 };
                    let b = match hi_m {
                        PlainMov::Zero { .. } => WZR,
                        PlainMov::Reg { rm, pc, .. } => self.reg_or_load(sc, rm, pc),
                    };
                    (a, b)
                }
            };
            self.hot().stp_w(lo_w, hi_w, 21, (OFF_STATE_R + (first_rd as u32) * 4) as i32);
            self.invalidate_rcache_reg(rd0);
            self.invalidate_rcache_reg(rd1);
            return true;
        }
        false
    }
}
