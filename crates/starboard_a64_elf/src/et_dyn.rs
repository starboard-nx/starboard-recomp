//! Zero-dependency AArch64 `ET_DYN` shared-object linker.
//!
//! Links one or more in-memory `CompiledObjectUnit`s produced by `A64ObjectBuilder`
//! directly into a standalone AArch64 ELF64 `ET_DYN` shared object (`sm3dl_title_aot.so`)
//! with:
//! - Contiguous split RX (`PT_LOAD[0]`, `PF_R | PF_X`) + RW (`PT_LOAD[1]`, `PF_R | PF_W`)
//!   page-aligned segments compatible with Horizon OS `svcMapProcessCodeMemory` and
//!   dual-`svcCreateCodeMemory` (`SwitchElfLayout::SplitRxRwValid == true`).
//! - Zero `PT_TLS`, zero C++ runtime dependencies, zero `.text` relocations.
//! - Minimal `.plt` / `.got.plt` + `DT_JMPREL` (`R_AARCH64_JUMP_SLOT`) for imported
//!   host helpers, and `DT_RELA` (`R_AARCH64_RELATIVE` / `R_AARCH64_ABS64`) for
//!   relocated descriptor pointers in `.data.rel.ro`.
//! - Unified PC-relative `.eh_frame` with a 4-byte zero CIE terminator so libgcc's
//!   `__register_frame_info` unwinds C++ exceptions across plugin frames cleanly.

use std::collections::BTreeSet;
use crate::fxhash::{fx_map, fx_map_cap, FxHashMap};

use crate::builder::CompiledObjectUnit;
use crate::eh_frame::{build_eh_frame_refs, FdeRecord};
use crate::elf64::{
    DT_JMPREL, DT_NULL, DT_PLTREL, DT_PLTRELSZ, DT_RELA, DT_RELAENT, DT_RELASZ, DT_STRSZ,
    DT_STRTAB, DT_SYMENT, DT_SYMTAB, EM_AARCH64, ET_DYN, PF_R, PF_W, PF_X, PT_DYNAMIC, PT_LOAD,
    R_AARCH64_ABS32, R_AARCH64_ABS64, R_AARCH64_ADD_ABS_LO12_NC, R_AARCH64_ADR_PREL_LO21,
    R_AARCH64_ADR_PREL_PG_HI21, R_AARCH64_CALL26, R_AARCH64_CONDBR19, R_AARCH64_JUMP26,
    R_AARCH64_JUMP_SLOT, R_AARCH64_LDST128_ABS_LO12_NC, R_AARCH64_LDST16_ABS_LO12_NC,
    R_AARCH64_LDST32_ABS_LO12_NC, R_AARCH64_LDST64_ABS_LO12_NC, R_AARCH64_LDST8_ABS_LO12_NC,
    R_AARCH64_PREL32, R_AARCH64_RELATIVE, R_AARCH64_TSTBR14, SHF_ALLOC, SHF_EXECINSTR, SHF_WRITE,
    SHT_DYNAMIC, SHT_DYNSYM, SHT_NOBITS, SHT_NULL, SHT_PROGBITS, SHT_STRTAB, STB_GLOBAL, STB_LOCAL,
    STT_FUNC, STT_NOTYPE, STV_DEFAULT,
};
use crate::encode::{enc_adr, enc_b, enc_br_blr_ret, enc_ldst_uimm, INSN_NOP};

const PAGE_SIZE: u64 = 0x1000;
const PLT_ENTRY_SIZE: u64 = 16;

/// Whether a B/BL at `site` reaches `target` (imm26: within -128 MiB..+128 MiB).
fn branch26_reaches(site: u64, target: u64) -> bool {
    let delta = (target as i64) - (site as i64);
    (delta & 3) == 0 && (-(1i64 << 27)..(1i64 << 27)).contains(&delta)
}

/// Lays out the executable sections from `start`. With `island = Some((k, size))`
/// a 16-byte aligned region of `size` bytes goes before executable section `k`.
/// Returns the end of the text and the island's address (0 without one).
fn place_exec_sections(
    units: &[CompiledObjectUnit],
    exec_secs: &[(usize, usize)],
    sec_vaddr: &mut [Vec<u64>],
    start: u64,
    island: Option<(usize, u64)>,
) -> (u64, u64) {
    let mut cur = start;
    let mut island_vaddr = 0u64;
    for (i, &(u_idx, s_idx)) in exec_secs.iter().enumerate() {
        if let Some((k, size)) = island {
            if i == k {
                cur = align_up_u64(cur, 16);
                island_vaddr = cur;
                cur += size;
            }
        }
        let sec = &units[u_idx].sections[s_idx];
        let align = sec.align.max(4);
        cur = align_up_u64(cur, align);
        sec_vaddr[u_idx][s_idx] = cur;
        cur += sec.data.len() as u64;
    }
    (cur, island_vaddr)
}

/// Targets of the B/BL relocations in executable sections that their site does
/// not reach in the current layout: code in an executable section, or a PLT stub.
#[allow(clippy::too_many_arguments)]
fn far_branch_targets<'a>(
    units: &'a [CompiledObjectUnit],
    exec_secs: &[(usize, usize)],
    sec_vaddr: &[Vec<u64>],
    local_defs: &[FxHashMap<&'a str, (usize, u64)>],
    global_defs: &FxHashMap<&'a str, GlobalDef>,
    plt_idx_map: &FxHashMap<&'a str, usize>,
    plt_vaddr: u64,
) -> Result<BTreeSet<u64>, String> {
    let mut far = BTreeSet::new();
    for &(u_idx, s_idx) in exec_secs {
        let base_vaddr = sec_vaddr[u_idx][s_idx];
        for rel in &units[u_idx].sections[s_idx].relocs {
            if rel.r_type != R_AARCH64_CALL26 && rel.r_type != R_AARCH64_JUMP26 {
                continue;
            }
            let site = base_vaddr + rel.offset;
            let name = rel.sym_name.as_str();
            let section_target = if let Some(t_sec) = rel.target_sec {
                Some((u_idx, t_sec, 0u64))
            } else if let Some(&(l_sec, l_val)) = local_defs[u_idx].get(name) {
                Some((u_idx, l_sec, l_val))
            } else {
                global_defs.get(name).map(|d| (d.unit_idx, d.sec_idx, d.value))
            };
            let target = match section_target {
                Some((t_unit, t_sec, value)) => {
                    // Only code in executable sections has its address yet.
                    if (units[t_unit].sections[t_sec].sh_flags & SHF_EXECINSTR) == 0 {
                        continue;
                    }
                    ((sec_vaddr[t_unit][t_sec] + value) as i64)
                        .checked_add(rel.addend)
                        .ok_or("relocation target overflow")? as u64
                }
                None => match plt_idx_map.get(name) {
                    Some(&p_idx) => plt_vaddr + (p_idx as u64) * PLT_ENTRY_SIZE,
                    None => continue,
                },
            };
            if !branch26_reaches(site, target) {
                far.insert(target);
            }
        }
    }
    Ok(far)
}

/// The island entry (`B target`) for a far branch target, when the branch at
/// `site` reaches it and it reaches the target.
fn island_entry(island_vaddr: u64, entries: &[u64], site: u64, target: u64) -> Option<u64> {
    let index = entries.binary_search(&target).ok()?;
    let entry = island_vaddr + (index as u64) * 4;
    (branch26_reaches(site, entry) && branch26_reaches(entry, target)).then_some(entry)
}

#[inline]
fn align_up_u64(v: u64, align: u64) -> u64 {
    if align <= 1 {
        return v;
    }
    (v + align - 1) & !(align - 1)
}

#[derive(Debug, Clone)]
pub struct LinkedEtDynStats {
    pub total_bytes: usize,
    pub rx_bytes: u64,
    pub rw_file_bytes: u64,
    pub rw_mem_bytes: u64,
    pub export_count: usize,
    pub import_count: usize,
    pub rela_dyn_count: usize,
    pub rela_plt_count: usize,
    pub eh_frame_bytes: u64,
}

struct StrTab {
    buf: Vec<u8>,
    map: FxHashMap<String, u32>,
}

impl StrTab {
    fn new() -> Self {
        Self { buf: vec![0u8], map: fx_map() }
    }

    fn add(&mut self, s: &str) -> u32 {
        if s.is_empty() {
            return 0;
        }
        if let Some(&off) = self.map.get(s) {
            return off;
        }
        let off = self.buf.len() as u32;
        self.buf.extend_from_slice(s.as_bytes());
        self.buf.push(0);
        self.map.insert(s.to_owned(), off);
        off
    }
}

struct GlobalDef {
    unit_idx: usize,
    sec_idx: usize,
    value: u64,
    size: u64,
    sym_type: u8,
    visibility: u8,
}

struct RawDynSym {
    st_name: u32,
    st_info: u8,
    st_other: u8,
    st_shndx: u16,
    st_value: u64,
    st_size: u64,
}

struct RawRela {
    r_offset: u64,
    r_info: u64,
    r_addend: i64,
}

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_i64(out: &mut Vec<u8>, v: i64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_u32_at(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn write_i32_at(buf: &mut [u8], off: usize, v: i32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn read_u32_at(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

/// Link `units` into a single AArch64 `ET_DYN` shared object image.
pub fn link_aarch64_et_dyn(
    units: &[CompiledObjectUnit],
) -> Result<(Vec<u8>, LinkedEtDynStats), String> {
    if units.is_empty() {
        return Err("link_aarch64_et_dyn: no input units".into());
    }

    // 1. Collect all defined local & global symbols (borrowing &str from `units` with zero clones).
    let total_syms: usize = units.iter().map(|u| u.symbols.len()).sum();
    let mut global_defs: FxHashMap<&str, GlobalDef> = fx_map_cap(total_syms);
    let mut local_defs: Vec<FxHashMap<&str, (usize, u64)>> =
        Vec::with_capacity(units.len());

    for (u_idx, unit) in units.iter().enumerate() {
        let mut lmap: FxHashMap<&str, (usize, u64)> = fx_map();
        for sym in &unit.symbols {
            let Some(sec_idx) = sym.sec_idx else {
                continue;
            };
            if sec_idx >= unit.sections.len() {
                return Err(format!(
                    "unit {u_idx} symbol '{}' references invalid section {sec_idx}",
                    sym.name
                ));
            }
            let name = sym.name.as_str();
            if sym.binding == STB_LOCAL {
                if name != "$x" && name != "$d" && !name.is_empty() {
                    lmap.insert(name, (sec_idx, sym.value));
                }
            } else {
                if global_defs.contains_key(name) {
                    return Err(format!(
                        "duplicate global symbol definition '{}' in unit {u_idx}",
                        sym.name
                    ));
                }
                global_defs.insert(
                    name,
                    GlobalDef {
                        unit_idx: u_idx,
                        sec_idx,
                        value: sym.value,
                        size: sym.size,
                        sym_type: sym.sym_type,
                        visibility: sym.visibility,
                    },
                );
            }
        }
        local_defs.push(lmap);
    }

    // Deterministic list of exported symbols (STB_GLOBAL + STV_DEFAULT).
    let mut export_names: Vec<&str> = global_defs
        .iter()
        .filter(|(_, d)| d.visibility == STV_DEFAULT)
        .map(|(&k, _)| k)
        .collect();
    export_names.sort_unstable();

    // 2. Scan all relocations to discover external imports and count dynamic relocs.
    let mut plt_import_set: BTreeSet<&str> = BTreeSet::new();
    let mut data_import_set: BTreeSet<&str> = BTreeSet::new();
    let mut rela_dyn_count: usize = 0;

    for (u_idx, unit) in units.iter().enumerate() {
        for (s_idx, sec) in unit.sections.iter().enumerate() {
            if sec.sh_type == SHT_NOBITS && !sec.relocs.is_empty() {
                return Err(format!(
                    "SHT_NOBITS section '{}' (unit {u_idx}) has relocations",
                    sec.name
                ));
            }
            for rel in &sec.relocs {
                if rel.r_type == R_AARCH64_RELATIVE {
                    if (sec.sh_flags & SHF_WRITE) == 0 {
                        return Err(format!(
                            "R_AARCH64_RELATIVE in non-writable section '{}' (unit {u_idx}, sec {s_idx})",
                            sec.name
                        ));
                    }
                    rela_dyn_count += 1;
                    continue;
                }
                if rel.target_sec.is_some() {
                    if rel.r_type == R_AARCH64_ABS64 {
                        rela_dyn_count += 1;
                    }
                    continue;
                }
                let name = rel.sym_name.as_str();
                let is_internal =
                    local_defs[u_idx].contains_key(name) || global_defs.contains_key(name);
                if is_internal {
                    if rel.r_type == R_AARCH64_ABS64 {
                        if (sec.sh_flags & SHF_WRITE) == 0 {
                            return Err(format!(
                                "R_AARCH64_ABS64 in non-writable section '{}' referencing '{}' (use R_AARCH64_ABS32 for RO offsets)",
                                sec.name, rel.sym_name
                            ));
                        }
                        rela_dyn_count += 1;
                    }
                } else {
                    match rel.r_type {
                        R_AARCH64_CALL26 | R_AARCH64_JUMP26 => {
                            if rel.addend != 0 {
                                return Err(format!(
                                    "non-zero addend {} on PLT branch to external '{}'",
                                    rel.addend, rel.sym_name
                                ));
                            }
                            plt_import_set.insert(name);
                        }
                        R_AARCH64_ABS64 => {
                            if (sec.sh_flags & SHF_WRITE) == 0 {
                                return Err(format!(
                                    "R_AARCH64_ABS64 to external '{}' in non-writable section '{}'",
                                    rel.sym_name, sec.name
                                ));
                            }
                            data_import_set.insert(name);
                            rela_dyn_count += 1;
                        }
                        other => {
                            return Err(format!(
                                "unsupported relocation type {other} referencing external symbol '{}' in section '{}' (unit {u_idx})",
                                rel.sym_name, sec.name
                            ));
                        }
                    }
                }
            }
        }
    }

    let plt_imports: Vec<&str> = plt_import_set.iter().copied().collect();
    let mut all_imports: Vec<&str> = plt_imports.clone();
    for &name in &data_import_set {
        if !plt_import_set.contains(name) {
            all_imports.push(name);
        }
    }

    // 3. Build .dynstr and symbol indices for .dynsym.
    let mut dynstr = StrTab::new();
    let mut export_name_offs: Vec<u32> = Vec::with_capacity(export_names.len());
    for &name in &export_names {
        export_name_offs.push(dynstr.add(name));
    }
    let mut import_name_offs: Vec<u32> = Vec::with_capacity(all_imports.len());
    let mut import_sym_idx: FxHashMap<&str, u32> = fx_map_cap(all_imports.len());
    let mut plt_idx_map: FxHashMap<&str, usize> = fx_map_cap(plt_imports.len());
    for (i, &name) in all_imports.iter().enumerate() {
        let sym_i = (1 + export_names.len() + i) as u32;
        import_name_offs.push(dynstr.add(name));
        import_sym_idx.insert(name, sym_i);
    }
    for (i, &name) in plt_imports.iter().enumerate() {
        plt_idx_map.insert(name, i);
    }

    let dynsym_count = 1 + export_names.len() + all_imports.len();
    let dynsym_size = (dynsym_count * 24) as u64;
    let dynstr_size = dynstr.buf.len() as u64;
    let rela_dyn_size = (rela_dyn_count * 24) as u64;
    let rela_plt_size = (plt_imports.len() * 24) as u64;
    let plt_size = (plt_imports.len() as u64) * PLT_ENTRY_SIZE;

    // 4. Partition sections into RX (exec, ro) and RW (progbits, nobits).
    let mut exec_secs: Vec<(usize, usize)> = Vec::new();
    let mut ro_secs: Vec<(usize, usize)> = Vec::new();
    let mut rw_progbits_secs: Vec<(usize, usize)> = Vec::new();
    let mut bss_secs: Vec<(usize, usize)> = Vec::new();

    for (u_idx, unit) in units.iter().enumerate() {
        for (s_idx, sec) in unit.sections.iter().enumerate() {
            if (sec.sh_flags & SHF_ALLOC) == 0 {
                continue;
            }
            if (sec.sh_flags & SHF_WRITE) != 0 {
                if sec.sh_type == SHT_NOBITS {
                    bss_secs.push((u_idx, s_idx));
                } else {
                    rw_progbits_secs.push((u_idx, s_idx));
                }
            } else if (sec.sh_flags & SHF_EXECINSTR) != 0 {
                exec_secs.push((u_idx, s_idx));
            } else {
                ro_secs.push((u_idx, s_idx));
            }
        }
    }

    if exec_secs.is_empty() {
        return Err("link_aarch64_et_dyn: no executable sections".into());
    }

    // 5. Assign virtual addresses across PT_LOAD[0] (RX) and PT_LOAD[1] (RW).
    // Header layout: Ehdr (64) + 3 Phdrs (3 * 56 = 168) = 232 bytes.
    let phnum: u16 = 3;
    let phoff: u64 = 64;
    let mut cur: u64 = phoff + (phnum as u64) * 56;

    cur = align_up_u64(cur, 8);
    let dynsym_vaddr = cur;
    cur += dynsym_size;

    let dynstr_vaddr = cur;
    cur += dynstr_size;

    cur = align_up_u64(cur, 8);
    let rela_dyn_vaddr = cur;
    cur += rela_dyn_size;

    cur = align_up_u64(cur, 8);
    let rela_plt_vaddr = cur;
    cur += rela_plt_size;

    cur = align_up_u64(cur, 16);
    let plt_vaddr = cur;
    cur += plt_size;

    // Place executable sections.
    let mut sec_vaddr: Vec<Vec<u64>> = units
        .iter()
        .map(|u| vec![0u64; u.sections.len()])
        .collect();

    cur = align_up_u64(cur, 16);
    let text_start_vaddr = cur;
    let (mut text_end_vaddr, _) =
        place_exec_sections(units, &exec_secs, &mut sec_vaddr, text_start_vaddr, None);
    // Branch island: a B or BL whose target is more than 128 MiB away (a plugin
    // with more than 128 MiB of code — e.g. large ARM32 titles with ~3.8M
    // instructions) branches to an entry `B target` in an island between the
    // executable sections nearest the middle of the text. B changes no register,
    // so a BL still returns past its own site and every register the generated
    // code keeps across calls (x16/x17 included) survives. Without a far branch
    // the layout is the one above, byte for byte.
    let mut island_vaddr = 0u64;
    let mut island_entries: Vec<u64> = Vec::new();
    if text_end_vaddr - plt_vaddr >= (1u64 << 27) - 4 {
        let far = far_branch_targets(
            units, &exec_secs, &sec_vaddr, &local_defs, &global_defs, &plt_idx_map, plt_vaddr,
        )?;
        if !far.is_empty() {
            let middle = text_start_vaddr + (text_end_vaddr - text_start_vaddr) / 2;
            // The section boundary nearest the middle.
            let k = (0..exec_secs.len())
                .min_by_key(|&i| {
                    let (u_idx, s_idx) = exec_secs[i];
                    sec_vaddr[u_idx][s_idx].abs_diff(middle)
                })
                .unwrap_or(0);
            // Room for the branches the island's own size moves out of reach.
            let mut capacity = far.len() + 64;
            loop {
                let (end, island) = place_exec_sections(
                    units,
                    &exec_secs,
                    &mut sec_vaddr,
                    text_start_vaddr,
                    Some((k, capacity as u64 * 4)),
                );
                let far = far_branch_targets(
                    units, &exec_secs, &sec_vaddr, &local_defs, &global_defs, &plt_idx_map,
                    plt_vaddr,
                )?;
                if far.len() <= capacity {
                    text_end_vaddr = end;
                    island_vaddr = island;
                    island_entries = far.into_iter().collect();
                    break;
                }
                capacity = far.len() + 64;
            }
        }
    }
    cur = text_end_vaddr;

    // Place read-only data sections in PT_LOAD[0].
    for &(u_idx, s_idx) in &ro_secs {
        let sec = &units[u_idx].sections[s_idx];
        let align = sec.align.max(1);
        cur = align_up_u64(cur, align);
        sec_vaddr[u_idx][s_idx] = cur;
        cur += sec.data.len() as u64;
    }

    // Build unified .eh_frame for all FDEs across all units + 4-byte zero terminator
    // without cloning every FDE's `CfiOp` vector.
    let total_secs: usize = units.iter().map(|u| u.sections.len()).sum();
    let total_fdes: usize = units.iter().map(|u| u.fdes.len()).sum();
    let mut flat_sec_vaddrs: Vec<u64> = Vec::with_capacity(total_secs);
    let mut all_fdes: Vec<(usize, &FdeRecord)> = Vec::with_capacity(total_fdes);
    for (u_idx, unit) in units.iter().enumerate() {
        let base_flat = flat_sec_vaddrs.len();
        flat_sec_vaddrs.extend_from_slice(&sec_vaddr[u_idx]);
        for fde in &unit.fdes {
            all_fdes.push((base_flat + fde.sec_idx, fde));
        }
    }

    let mut eh_built = build_eh_frame_refs(all_fdes.into_iter());
    if !eh_built.bytes.is_empty() {
        // 4-byte zero CIE length terminator required by libgcc __register_frame_info
        // and verified by SwitchElfModule.
        eh_built.bytes.extend_from_slice(&0u32.to_le_bytes());
    }
    cur = align_up_u64(cur, 8);
    let eh_frame_vaddr = cur;
    let eh_frame_size = eh_built.bytes.len() as u64;
    // Patch R_AARCH64_PREL32 FDE initial_location offsets statically!
    for r in &eh_built.relocs {
        let site_vaddr = eh_frame_vaddr + r.eh_offset;
        let target_vaddr = (flat_sec_vaddrs[r.target_sec_idx] as i64)
            .checked_add(r.addend)
            .ok_or("eh_frame target overflow")?;
        let delta = target_vaddr - (site_vaddr as i64);
        if !(i32::MIN as i64..=i32::MAX as i64).contains(&delta) {
            return Err(format!("eh_frame PREL32 out of range ({delta})"));
        }
        write_i32_at(&mut eh_built.bytes, r.eh_offset as usize, delta as i32);
    }
    cur += eh_frame_size;

    let rx_end = cur;
    let rw_start = align_up_u64(rx_end, PAGE_SIZE);

    // Prepare PT_DYNAMIC entries (know exact count now).
    let mut dyn_entries: Vec<(u64, u64)> = vec![
        (DT_STRTAB, dynstr_vaddr),
        (DT_STRSZ, dynstr_size),
        (DT_SYMTAB, dynsym_vaddr),
        (DT_SYMENT, 24),
    ];
    if rela_dyn_size > 0 {
        dyn_entries.push((DT_RELA, rela_dyn_vaddr));
        dyn_entries.push((DT_RELASZ, rela_dyn_size));
        dyn_entries.push((DT_RELAENT, 24));
    }
    if rela_plt_size > 0 {
        dyn_entries.push((DT_JMPREL, rela_plt_vaddr));
        dyn_entries.push((DT_PLTRELSZ, rela_plt_size));
        dyn_entries.push((DT_PLTREL, DT_RELA));
    }
    dyn_entries.push((DT_NULL, 0));
    let dynamic_size = (dyn_entries.len() * 16) as u64;

    // Layout PT_LOAD[1] (RW) starting at rw_start.
    let mut rw_cur = rw_start;
    let dynamic_vaddr = rw_cur;
    rw_cur += dynamic_size;

    rw_cur = align_up_u64(rw_cur, 8);
    let got_plt_vaddr = rw_cur;
    rw_cur += (plt_imports.len() as u64) * 8;

    for &(u_idx, s_idx) in &rw_progbits_secs {
        let sec = &units[u_idx].sections[s_idx];
        let align = sec.align.max(1);
        rw_cur = align_up_u64(rw_cur, align);
        sec_vaddr[u_idx][s_idx] = rw_cur;
        rw_cur += sec.data.len() as u64;
    }
    let rw_file_end = rw_cur;

    let mut rw_mem_cur = rw_file_end;
    for &(u_idx, s_idx) in &bss_secs {
        let sec = &units[u_idx].sections[s_idx];
        let align = sec.align.max(1);
        rw_mem_cur = align_up_u64(rw_mem_cur, align);
        sec_vaddr[u_idx][s_idx] = rw_mem_cur;
        rw_mem_cur += sec.data.len() as u64;
    }
    let rw_mem_end = rw_mem_cur;

    // 6. Build global symbol vaddr lookup and .dynsym table.
    let mut global_vaddrs: FxHashMap<&str, u64> = fx_map_cap(global_defs.len());
    for (&name, def) in &global_defs {
        global_vaddrs.insert(name, sec_vaddr[def.unit_idx][def.sec_idx] + def.value);
    }

    let mut dynsyms: Vec<RawDynSym> = Vec::with_capacity(dynsym_count);
    dynsyms.push(RawDynSym {
        st_name: 0,
        st_info: 0,
        st_other: 0,
        st_shndx: 0,
        st_value: 0,
        st_size: 0,
    });
    // Section header index 2 will be `.text` (for exported symbols).
    for (i, &name) in export_names.iter().enumerate() {
        let def = &global_defs[name];
        let vaddr = sec_vaddr[def.unit_idx][def.sec_idx] + def.value;
        dynsyms.push(RawDynSym {
            st_name: export_name_offs[i],
            st_info: (STB_GLOBAL << 4) | (def.sym_type & 0xF),
            st_other: STV_DEFAULT,
            st_shndx: 2,
            st_value: vaddr,
            st_size: def.size,
        });
    }
    for (i, &name) in all_imports.iter().enumerate() {
        let sym_type = if plt_idx_map.contains_key(name) {
            STT_FUNC
        } else {
            STT_NOTYPE
        };
        dynsyms.push(RawDynSym {
            st_name: import_name_offs[i],
            st_info: (STB_GLOBAL << 4) | sym_type,
            st_other: STV_DEFAULT,
            st_shndx: 0,
            st_value: 0,
            st_size: 0,
        });
    }

    // 7. Build .plt stubs and .rela.plt entries.
    let mut plt_bytes = Vec::with_capacity(plt_size as usize);
    let mut rela_plt: Vec<RawRela> = Vec::with_capacity(plt_imports.len());
    for (i, &name) in plt_imports.iter().enumerate() {
        let stub_vaddr = plt_vaddr + (i as u64) * PLT_ENTRY_SIZE;
        let slot_vaddr = got_plt_vaddr + (i as u64) * 8;
        let page_delta = ((slot_vaddr & !0xFFF) as i64) - ((stub_vaddr & !0xFFF) as i64);
        let imm21 = page_delta >> 12;
        if !(-(1 << 20)..(1 << 20)).contains(&imm21) {
            return Err(format!("PLT ADRP out of range for '{name}' ({page_delta})"));
        }
        let w_adrp = enc_adr(true, 16, imm21 as i32);
        let w_ldr = enc_ldst_uimm(3, false, 1, 16, 16, (slot_vaddr & 0xFFF) as i64)?;
        let w_br = enc_br_blr_ret(0, 16);
        plt_bytes.extend_from_slice(&w_adrp.to_le_bytes());
        plt_bytes.extend_from_slice(&w_ldr.to_le_bytes());
        plt_bytes.extend_from_slice(&w_br.to_le_bytes());
        plt_bytes.extend_from_slice(&INSN_NOP.to_le_bytes());

        let sym_idx = import_sym_idx[name];
        rela_plt.push(RawRela {
            r_offset: slot_vaddr,
            r_info: ((sym_idx as u64) << 32) | (R_AARCH64_JUMP_SLOT as u64),
            r_addend: 0,
        });
    }

    // 8. Assemble output file buffer for [0..rw_file_end], reserving headroom for `.shstrtab`
    //    and the 7-entry section header table so appending them never reallocates the image.
    let mut out = Vec::with_capacity(rw_file_end as usize + 1024);
    out.resize(rw_file_end as usize, 0u8);

    // Copy .plt
    if !plt_bytes.is_empty() {
        out[plt_vaddr as usize..(plt_vaddr + plt_size) as usize].copy_from_slice(&plt_bytes);
    }

    // Copy .eh_frame
    if !eh_built.bytes.is_empty() {
        out[eh_frame_vaddr as usize..(eh_frame_vaddr + eh_frame_size) as usize]
            .copy_from_slice(&eh_built.bytes);
    }

    // Island entries: `B target`.
    for (i, &target) in island_entries.iter().enumerate() {
        let entry = island_vaddr + (i as u64) * 4;
        if !branch26_reaches(entry, target) {
            return Err(format!(
                "branch island entry 0x{entry:x} does not reach 0x{target:x} (text over 256 MiB?)"
            ));
        }
        let delta = (target as i64) - (entry as i64);
        write_u32_at(&mut out, entry as usize, enc_b(false, (delta >> 2) as i32));
    }

    // Copy all in-file sections and apply all static relocations across disjoint section slices
    // (in parallel across CPU cores for large plugins, preserving deterministic `.rela.dyn` order).
    let in_file_secs: Vec<(usize, usize)> = exec_secs
        .iter()
        .chain(ro_secs.iter())
        .chain(rw_progbits_secs.iter())
        .copied()
        .collect();
    let process_section = |u_idx: usize,
                           s_idx: usize,
                           base_vaddr: u64,
                           sec_buf: &mut [u8]|
     -> Result<Vec<RawRela>, String> {
        let sec = &units[u_idx].sections[s_idx];
        if !sec.data.is_empty() {
            sec_buf.copy_from_slice(&sec.data);
        }
        let mut local_rela_dyn: Vec<RawRela> = Vec::new();
        for rel in &sec.relocs {
            let site_vaddr = base_vaddr + rel.offset;
            let site_off = rel.offset as usize;

            if rel.r_type == R_AARCH64_RELATIVE {
                local_rela_dyn.push(RawRela {
                    r_offset: site_vaddr,
                    r_info: R_AARCH64_RELATIVE as u64,
                    r_addend: rel.addend,
                });
                continue;
            }

            let name = rel.sym_name.as_str();
            let internal_target: Option<u64> = if let Some(t_sec) = rel.target_sec {
                Some(sec_vaddr[u_idx][t_sec])
            } else if let Some(&(l_sec, l_val)) = local_defs[u_idx].get(name) {
                Some(sec_vaddr[u_idx][l_sec] + l_val)
            } else {
                global_vaddrs.get(name).copied()
            };

            if let Some(base_target) = internal_target {
                let target_vaddr = (base_target as i64)
                    .checked_add(rel.addend)
                    .ok_or("relocation target overflow")? as u64;
                match rel.r_type {
                    R_AARCH64_ABS64 => {
                        local_rela_dyn.push(RawRela {
                            r_offset: site_vaddr,
                            r_info: R_AARCH64_RELATIVE as u64,
                            r_addend: target_vaddr as i64,
                        });
                    }
                    R_AARCH64_ABS32 => {
                        if target_vaddr > u32::MAX as u64 {
                            return Err(format!(
                                "R_AARCH64_ABS32 overflow for '{}' (0x{target_vaddr:x})",
                                rel.sym_name
                            ));
                        }
                        write_u32_at(sec_buf, site_off, target_vaddr as u32);
                    }
                    R_AARCH64_PREL32 => {
                        let delta = (target_vaddr as i64) - (site_vaddr as i64);
                        if !(i32::MIN as i64..=i32::MAX as i64).contains(&delta) {
                            return Err(format!("R_AARCH64_PREL32 out of range ({delta})"));
                        }
                        write_i32_at(sec_buf, site_off, delta as i32);
                    }
                    R_AARCH64_CALL26 | R_AARCH64_JUMP26 => {
                        let mut delta = (target_vaddr as i64) - (site_vaddr as i64);
                        if !branch26_reaches(site_vaddr, target_vaddr) {
                            let Some(entry) = island_entry(
                                island_vaddr,
                                &island_entries,
                                site_vaddr,
                                target_vaddr,
                            ) else {
                                return Err(format!(
                                    "branch26 out of range ({delta}) to '{}'",
                                    rel.sym_name
                                ));
                            };
                            delta = (entry as i64) - (site_vaddr as i64);
                        }
                        let imm26 = delta >> 2;
                        let w = enc_b(rel.r_type == R_AARCH64_CALL26, imm26 as i32);
                        write_u32_at(sec_buf, site_off, w);
                    }
                    R_AARCH64_CONDBR19 => {
                        let delta = (target_vaddr as i64) - (site_vaddr as i64);
                        let imm19 = delta >> 2;
                        if (delta & 3) != 0 || !(-(1 << 18)..(1 << 18)).contains(&imm19) {
                            return Err(format!("condbr19 out of range ({delta})"));
                        }
                        let cur = read_u32_at(sec_buf, site_off);
                        let w = (cur & !((0x7_FFFFu32) << 5))
                            | (((imm19 as u32) & 0x7_FFFF) << 5);
                        write_u32_at(sec_buf, site_off, w);
                    }
                    R_AARCH64_TSTBR14 => {
                        let delta = (target_vaddr as i64) - (site_vaddr as i64);
                        let imm14 = delta >> 2;
                        if (delta & 3) != 0 || !(-(1 << 13)..(1 << 13)).contains(&imm14) {
                            return Err(format!("tstbr14 out of range ({delta})"));
                        }
                        let cur = read_u32_at(sec_buf, site_off);
                        let w = (cur & !((0x3FFFu32) << 5))
                            | (((imm14 as u32) & 0x3FFF) << 5);
                        write_u32_at(sec_buf, site_off, w);
                    }
                    R_AARCH64_ADR_PREL_LO21 => {
                        let delta = (target_vaddr as i64) - (site_vaddr as i64);
                        if !(-(1 << 20)..(1 << 20)).contains(&delta) {
                            return Err(format!("adr21 out of range ({delta})"));
                        }
                        let cur = read_u32_at(sec_buf, site_off);
                        let u = delta as u32;
                        let w = (cur & 0x9F00_001F)
                            | ((u & 3) << 29)
                            | (((u >> 2) & 0x7_FFFF) << 5);
                        write_u32_at(sec_buf, site_off, w);
                    }
                    R_AARCH64_ADR_PREL_PG_HI21 => {
                        let page_delta =
                            ((target_vaddr & !0xFFF) as i64) - ((site_vaddr & !0xFFF) as i64);
                        let imm21 = page_delta >> 12;
                        if !(-(1 << 20)..(1 << 20)).contains(&imm21) {
                            return Err(format!(
                                "ADRP out of range ({page_delta}) to '{}'",
                                rel.sym_name
                            ));
                        }
                        let cur = read_u32_at(sec_buf, site_off);
                        let u = imm21 as u32;
                        let w = (cur & 0x9F00_001F)
                            | ((u & 3) << 29)
                            | (((u >> 2) & 0x7_FFFF) << 5);
                        write_u32_at(sec_buf, site_off, w);
                    }
                    R_AARCH64_ADD_ABS_LO12_NC => {
                        let imm12 = (target_vaddr & 0xFFF) as u32;
                        let cur = read_u32_at(sec_buf, site_off);
                        let w = (cur & !(0xFFFu32 << 10)) | (imm12 << 10);
                        write_u32_at(sec_buf, site_off, w);
                    }
                    R_AARCH64_LDST8_ABS_LO12_NC
                    | R_AARCH64_LDST16_ABS_LO12_NC
                    | R_AARCH64_LDST32_ABS_LO12_NC
                    | R_AARCH64_LDST64_ABS_LO12_NC
                    | R_AARCH64_LDST128_ABS_LO12_NC => {
                        let shift: u32 = match rel.r_type {
                            R_AARCH64_LDST8_ABS_LO12_NC => 0,
                            R_AARCH64_LDST16_ABS_LO12_NC => 1,
                            R_AARCH64_LDST32_ABS_LO12_NC => 2,
                            R_AARCH64_LDST64_ABS_LO12_NC => 3,
                            R_AARCH64_LDST128_ABS_LO12_NC => 4,
                            _ => unreachable!(),
                        };
                        let align_mask = (1u64 << shift) - 1;
                        if (target_vaddr & align_mask) != 0 {
                            return Err(format!(
                                "unaligned LDST_LO12 target 0x{target_vaddr:x} for '{}' (shift={shift})",
                                rel.sym_name
                            ));
                        }
                        let imm12 = ((target_vaddr & 0xFFF) >> shift) as u32;
                        let cur = read_u32_at(sec_buf, site_off);
                        let w = (cur & !(0xFFFu32 << 10)) | (imm12 << 10);
                        write_u32_at(sec_buf, site_off, w);
                    }
                    other => {
                        return Err(format!(
                            "unsupported internal relocation type {other} for '{}'",
                            rel.sym_name
                        ));
                    }
                }
            } else {
                // External import.
                match rel.r_type {
                    R_AARCH64_CALL26 | R_AARCH64_JUMP26 => {
                        let p_idx = plt_idx_map[name];
                        let stub_vaddr = plt_vaddr + (p_idx as u64) * PLT_ENTRY_SIZE;
                        let mut delta = (stub_vaddr as i64) - (site_vaddr as i64);
                        if !branch26_reaches(site_vaddr, stub_vaddr) {
                            let Some(entry) =
                                island_entry(island_vaddr, &island_entries, site_vaddr, stub_vaddr)
                            else {
                                return Err(format!(
                                    "branch26 to PLT stub out of range ({delta}) for '{}'",
                                    rel.sym_name
                                ));
                            };
                            delta = (entry as i64) - (site_vaddr as i64);
                        }
                        let imm26 = delta >> 2;
                        let w = enc_b(rel.r_type == R_AARCH64_CALL26, imm26 as i32);
                        write_u32_at(sec_buf, site_off, w);
                    }
                    R_AARCH64_ABS64 => {
                        let sym_idx = import_sym_idx[name];
                        local_rela_dyn.push(RawRela {
                            r_offset: site_vaddr,
                            r_info: ((sym_idx as u64) << 32) | (R_AARCH64_ABS64 as u64),
                            r_addend: rel.addend,
                        });
                    }
                    other => {
                        return Err(format!(
                            "unexpected external relocation {other} for '{}'",
                            rel.sym_name
                        ));
                    }
                }
            }
        }
        Ok(local_rela_dyn)
    };

    let mut rela_dyn: Vec<RawRela> = Vec::with_capacity(rela_dyn_count);
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(in_file_secs.len().max(1));
    if workers <= 1 || rw_file_end < 512 * 1024 || in_file_secs.len() < 4 {
        for &(u_idx, s_idx) in &in_file_secs {
            let vaddr = sec_vaddr[u_idx][s_idx] as usize;
            let len = units[u_idx].sections[s_idx].data.len();
            let part = process_section(u_idx, s_idx, vaddr as u64, &mut out[vaddr..vaddr + len])?;
            rela_dyn.extend(part);
        }
    } else {
        let mut cursor = 0usize;
        let mut rem = out.as_mut_slice();
        let mut tasks: Vec<(usize, usize, u64, &mut [u8])> = Vec::with_capacity(in_file_secs.len());
        for &(u_idx, s_idx) in &in_file_secs {
            let vaddr = sec_vaddr[u_idx][s_idx] as usize;
            let len = units[u_idx].sections[s_idx].data.len();
            let (_, after_gap) = rem.split_at_mut(vaddr - cursor);
            let (sec_slice, rest) = after_gap.split_at_mut(len);
            tasks.push((u_idx, s_idx, vaddr as u64, sec_slice));
            cursor = vaddr + len;
            rem = rest;
        }
        let chunk = (tasks.len() + workers - 1) / workers;
        let proc_ref = &process_section;
        let results: Vec<Result<Vec<RawRela>, String>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for slice in tasks.chunks_mut(chunk) {
                handles.push(scope.spawn(move || {
                    let mut out_relas = Vec::new();
                    for (u_idx, s_idx, vaddr, sec_buf) in slice.iter_mut() {
                        let part = proc_ref(*u_idx, *s_idx, *vaddr, sec_buf)?;
                        out_relas.extend(part);
                    }
                    Ok(out_relas)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for res in results {
            rela_dyn.extend(res?);
        }
    }

    debug_assert_eq!(rela_dyn.len(), rela_dyn_count);

    // 9. Serialise .dynsym, .dynstr, .rela.dyn, .rela.plt, .dynamic into `out`.
    {
        let mut p = dynsym_vaddr as usize;
        for s in &dynsyms {
            out[p..p + 4].copy_from_slice(&s.st_name.to_le_bytes());
            out[p + 4] = s.st_info;
            out[p + 5] = s.st_other;
            out[p + 6..p + 8].copy_from_slice(&s.st_shndx.to_le_bytes());
            out[p + 8..p + 16].copy_from_slice(&s.st_value.to_le_bytes());
            out[p + 16..p + 24].copy_from_slice(&s.st_size.to_le_bytes());
            p += 24;
        }
    }
    out[dynstr_vaddr as usize..(dynstr_vaddr + dynstr_size) as usize]
        .copy_from_slice(&dynstr.buf);

    {
        let mut p = rela_dyn_vaddr as usize;
        for r in &rela_dyn {
            out[p..p + 8].copy_from_slice(&r.r_offset.to_le_bytes());
            out[p + 8..p + 16].copy_from_slice(&r.r_info.to_le_bytes());
            out[p + 16..p + 24].copy_from_slice(&r.r_addend.to_le_bytes());
            p += 24;
        }
    }
    {
        let mut p = rela_plt_vaddr as usize;
        for r in &rela_plt {
            out[p..p + 8].copy_from_slice(&r.r_offset.to_le_bytes());
            out[p + 8..p + 16].copy_from_slice(&r.r_info.to_le_bytes());
            out[p + 16..p + 24].copy_from_slice(&r.r_addend.to_le_bytes());
            p += 24;
        }
    }
    {
        let mut p = dynamic_vaddr as usize;
        for &(tag, val) in &dyn_entries {
            out[p..p + 8].copy_from_slice(&tag.to_le_bytes());
            out[p + 8..p + 16].copy_from_slice(&val.to_le_bytes());
            p += 16;
        }
    }

    // 10. Append non-loaded .shstrtab + minimal Section Header Table for
    //     SHT_DYNSYM exact SymCount, .text, and .eh_frame discovery.
    let mut shstrtab = StrTab::new();
    let shname_dynsym = shstrtab.add(".dynsym");
    let shname_text = shstrtab.add(".text");
    let shname_eh_frame = shstrtab.add(".eh_frame");
    let shname_dynstr = shstrtab.add(".dynstr");
    let shname_dynamic = shstrtab.add(".dynamic");
    let shname_shstrtab = shstrtab.add(".shstrtab");

    let shstrtab_off = out.len() as u64;
    out.extend_from_slice(&shstrtab.buf);
    let shoff = align_up_u64(out.len() as u64, 8);
    out.resize(shoff as usize, 0);

    // 7 sections:
    //   0: SHT_NULL
    //   1: .dynsym (sh_link = 4 (.dynstr))
    //   2: .text
    //   3: .eh_frame
    //   4: .dynstr
    //   5: .dynamic (sh_link = 4 (.dynstr))
    //   6: .shstrtab
    let shnum: u16 = 7;
    let shstrndx: u16 = 6;
    let write_shdr = |buf: &mut Vec<u8>,
                      sh_name: u32,
                      sh_type: u32,
                      sh_flags: u64,
                      sh_addr: u64,
                      sh_offset: u64,
                      sh_size: u64,
                      sh_link: u32,
                      sh_info: u32,
                      sh_addralign: u64,
                      sh_entsize: u64| {
        push_u32(buf, sh_name);
        push_u32(buf, sh_type);
        push_u64(buf, sh_flags);
        push_u64(buf, sh_addr);
        push_u64(buf, sh_offset);
        push_u64(buf, sh_size);
        push_u32(buf, sh_link);
        push_u32(buf, sh_info);
        push_u64(buf, sh_addralign);
        push_u64(buf, sh_entsize);
    };

    // [0] SHT_NULL
    write_shdr(&mut out, 0, SHT_NULL, 0, 0, 0, 0, 0, 0, 0, 0);
    // [1] .dynsym
    write_shdr(
        &mut out,
        shname_dynsym,
        SHT_DYNSYM,
        SHF_ALLOC,
        dynsym_vaddr,
        dynsym_vaddr,
        dynsym_size,
        4, // sh_link -> .dynstr
        1, // sh_info -> first global symbol
        8,
        24,
    );
    // [2] .text
    write_shdr(
        &mut out,
        shname_text,
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        text_start_vaddr,
        text_start_vaddr,
        text_end_vaddr - text_start_vaddr,
        0,
        0,
        16,
        0,
    );
    // [3] .eh_frame
    write_shdr(
        &mut out,
        shname_eh_frame,
        SHT_PROGBITS,
        SHF_ALLOC,
        eh_frame_vaddr,
        eh_frame_vaddr,
        eh_frame_size,
        0,
        0,
        8,
        0,
    );
    // [4] .dynstr
    write_shdr(
        &mut out,
        shname_dynstr,
        SHT_STRTAB,
        SHF_ALLOC,
        dynstr_vaddr,
        dynstr_vaddr,
        dynstr_size,
        0,
        0,
        1,
        0,
    );
    // [5] .dynamic
    write_shdr(
        &mut out,
        shname_dynamic,
        SHT_DYNAMIC,
        SHF_ALLOC | SHF_WRITE,
        dynamic_vaddr,
        dynamic_vaddr,
        dynamic_size,
        4, // sh_link -> .dynstr
        0,
        8,
        16,
    );
    // [6] .shstrtab
    write_shdr(
        &mut out,
        shname_shstrtab,
        SHT_STRTAB,
        0,
        0,
        shstrtab_off,
        shstrtab.buf.len() as u64,
        0,
        0,
        1,
        0,
    );

    // 11. Write ELF64 Header (bytes 0..64) and Program Headers (bytes 64..232).
    {
        let mut hdr = Vec::with_capacity(64 + (phnum as usize) * 56);
        // e_ident
        hdr.extend_from_slice(&[
            0x7F, b'E', b'L', b'F', // magic
            2,    // ELFCLASS64
            1,    // ELFDATA2LSB
            1,    // EV_CURRENT
            0,    // ELFOSABI_NONE
            0, 0, 0, 0, 0, 0, 0, 0,
        ]);
        push_u16(&mut hdr, ET_DYN);
        push_u16(&mut hdr, EM_AARCH64);
        push_u32(&mut hdr, 1); // e_version
        push_u64(&mut hdr, 0); // e_entry
        push_u64(&mut hdr, phoff);
        push_u64(&mut hdr, shoff);
        push_u32(&mut hdr, 0); // e_flags
        push_u16(&mut hdr, 64); // e_ehsize
        push_u16(&mut hdr, 56); // e_phentsize
        push_u16(&mut hdr, phnum);
        push_u16(&mut hdr, 64); // e_shentsize
        push_u16(&mut hdr, shnum);
        push_u16(&mut hdr, shstrndx);

        let write_phdr = |buf: &mut Vec<u8>,
                          p_type: u32,
                          p_flags: u32,
                          p_offset: u64,
                          p_vaddr: u64,
                          p_filesz: u64,
                          p_memsz: u64,
                          p_align: u64| {
            push_u32(buf, p_type);
            push_u32(buf, p_flags);
            push_u64(buf, p_offset);
            push_u64(buf, p_vaddr);
            push_u64(buf, p_vaddr); // p_paddr == p_vaddr
            push_u64(buf, p_filesz);
            push_u64(buf, p_memsz);
            push_u64(buf, p_align);
        };

        // PT_LOAD[0]: RX (PF_R | PF_X)
        write_phdr(&mut hdr, PT_LOAD, PF_R | PF_X, 0, 0, rx_end, rx_end, PAGE_SIZE);
        // PT_LOAD[1]: RW (PF_R | PF_W)
        write_phdr(
            &mut hdr,
            PT_LOAD,
            PF_R | PF_W,
            rw_start,
            rw_start,
            rw_file_end - rw_start,
            rw_mem_end - rw_start,
            PAGE_SIZE,
        );
        // PT_DYNAMIC
        write_phdr(
            &mut hdr,
            PT_DYNAMIC,
            PF_R | PF_W,
            dynamic_vaddr,
            dynamic_vaddr,
            dynamic_size,
            dynamic_size,
            8,
        );

        out[..hdr.len()].copy_from_slice(&hdr);
    }

    let _ = push_i64; // silence unused warning if any
    let stats = LinkedEtDynStats {
        total_bytes: out.len(),
        rx_bytes: rx_end,
        rw_file_bytes: rw_file_end - rw_start,
        rw_mem_bytes: rw_mem_end - rw_start,
        export_count: export_names.len(),
        import_count: all_imports.len(),
        rela_dyn_count,
        rela_plt_count: plt_imports.len(),
        eh_frame_bytes: eh_frame_size,
    };
    Ok((out, stats))
}
