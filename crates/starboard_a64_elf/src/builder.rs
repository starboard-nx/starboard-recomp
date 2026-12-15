//! Zero-allocation programmatic AArch64 machine-code + DWARF `.eh_frame` + ELF64 `.o` builder.
//!
//! Used directly by Crate 3 (`starboard_arm32_to_a64`) and future Starboard
//! static AOT compilers (3DS, Wii, etc.) to emit relocatable `.o` objects in memory
//! without ever formatting or parsing `.S` assembly text.

#![allow(dead_code)]

use crate::fxhash::{fx_map, fx_map_cap, FxHashMap};

use crate::eh_frame::{build_eh_frame, CfiOp, FdeRecord};
use crate::elf64::{
    write_elf64, ElfReloc, ElfSection, ElfSymbol, R_AARCH64_ABS32, R_AARCH64_ABS64,
    R_AARCH64_ADD_ABS_LO12_NC, R_AARCH64_ADR_PREL_LO21, R_AARCH64_ADR_PREL_PG_HI21,
    R_AARCH64_CALL26, R_AARCH64_CONDBR19, R_AARCH64_JUMP26, R_AARCH64_LDST128_ABS_LO12_NC,
    R_AARCH64_LDST16_ABS_LO12_NC, R_AARCH64_LDST32_ABS_LO12_NC, R_AARCH64_LDST64_ABS_LO12_NC,
    R_AARCH64_LDST8_ABS_LO12_NC, R_AARCH64_PREL32, R_AARCH64_RELATIVE, R_AARCH64_TSTBR14,
    SHF_ALLOC, SHF_EXECINSTR, SHF_WRITE, SHT_NOBITS, SHT_PROGBITS, STB_GLOBAL, STB_LOCAL,
    STT_FUNC, STT_NOTYPE, STT_OBJECT, STV_DEFAULT, STV_HIDDEN,
};
use crate::encode::*;

/// Finalized in-memory object unit ready for either ELF64 `.o` emission or
/// pure-Rust `ET_DYN` shared-object linking without round-tripping through disk.
#[derive(Debug, Clone)]
pub struct CompiledObjectUnit {
    pub sections: Vec<ElfSection>,
    pub symbols: Vec<ElfSymbol>,
    pub fdes: Vec<FdeRecord>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LabelId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SymId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalFixupKind {
    Branch26 { is_bl: bool },
    CondBr19,
    TstBr14,
    Adr21,
    Adrp21,
    AddLo12,
    /// Write `(label_off - base_label_off) as u32` at `pos`.
    WordDiff { base: LabelId },
}

#[derive(Debug, Clone, Copy)]
struct LocalFixup {
    sec_idx: usize,
    offset: usize,
    target: LabelId,
    kind: LocalFixupKind,
}

#[derive(Debug, Clone, Copy)]
struct LabelDef {
    sec_idx: usize,
    offset: usize,
    bound: bool,
}

#[derive(Debug, Clone)]
struct SymEntry {
    name: String,
    binding: u8,
    sym_type: u8,
    visibility: u8,
    sec_idx: Option<usize>,
    value: u64,
    size: u64,
    defined: bool,
}

struct ActiveCfi {
    sec_idx: usize,
    start_off: u32,
    ops: Vec<CfiOp>,
}

/// High-speed in-memory AArch64 object builder.
pub struct A64ObjectBuilder {
    sections: Vec<ElfSection>,
    sec_map: FxHashMap<String, usize>,
    cur_sec: usize,
    labels: Vec<LabelDef>,
    local_fixups: Vec<LocalFixup>,
    syms: Vec<SymEntry>,
    sym_map: FxHashMap<String, SymId>,
    sym_fixups: Vec<(usize, usize, SymId, u32, i64)>, // (sec_idx, offset, sym_id, r_type, addend)
    fdes: Vec<FdeRecord>,
    active_cfi: Option<ActiveCfi>,
    sec_map_state: Vec<u8>, // 0 = unset, 1 = $x (code), 2 = $d (data)
    mapping_syms: Vec<(usize, u64, bool)>,
    /// If true, intra-section `.hidden` `b`/`bl` calls are resolved directly without ELF relocs.
    pub resolve_hidden_intra_section: bool,
}

impl A64ObjectBuilder {
    pub fn new() -> Self {
        Self::with_capacity_hint(0, 0)
    }

    /// Create a builder with section and table capacities pre-sized for a shard of roughly
    /// `estimated_insns` guest ARM32 instructions across `estimated_fns` functions.
    pub fn with_capacity_hint(estimated_insns: usize, estimated_fns: usize) -> Self {
        let label_cap = estimated_insns.max(4096);
        let fixup_cap = (estimated_insns.saturating_mul(2)).max(4096);
        let sym_cap = estimated_fns.saturating_mul(2).saturating_add(256);
        let sym_fixup_cap = estimated_fns.saturating_mul(8).saturating_add(512);
        let fde_cap = estimated_fns.saturating_add(128);
        let text_cap = estimated_insns.saturating_mul(48).max(65536);
        let mut b = Self {
            sections: Vec::with_capacity(8),
            sec_map: fx_map(),
            cur_sec: 0,
            labels: Vec::with_capacity(label_cap),
            local_fixups: Vec::with_capacity(fixup_cap),
            syms: Vec::with_capacity(sym_cap),
            sym_map: fx_map_cap(sym_cap),
            sym_fixups: Vec::with_capacity(sym_fixup_cap),
            fdes: Vec::with_capacity(fde_cap),
            active_cfi: None,
            sec_map_state: Vec::with_capacity(8),
            mapping_syms: Vec::with_capacity(64),
            resolve_hidden_intra_section: true,
        };
        b.switch_text();
        if text_cap > b.sections[0].data.capacity() {
            b.sections[0].data.reserve(text_cap);
        }
        b
    }

    pub fn switch_section(&mut self, name: &str, sh_flags: u64, align: u64) -> usize {
        if let Some(&idx) = self.sec_map.get(name) {
            self.cur_sec = idx;
            return idx;
        }
        let idx = self.sections.len();
        self.sections.push(ElfSection {
            name: name.to_owned(),
            sh_type: SHT_PROGBITS,
            sh_flags,
            align,
            data: Vec::with_capacity(if (sh_flags & SHF_EXECINSTR) != 0 { 65536 } else { 4096 }),
            relocs: Vec::new(),
        });
        self.sec_map_state.push(0);
        self.sec_map.insert(name.to_owned(), idx);
        self.cur_sec = idx;
        idx
    }

    pub fn switch_text(&mut self) -> usize {
        self.switch_section(".text", SHF_ALLOC | SHF_EXECINSTR, 4)
    }

    pub fn switch_rodata(&mut self) -> usize {
        self.switch_section(".rodata", SHF_ALLOC, 8)
    }

    pub fn switch_data_rel_ro(&mut self) -> usize {
        self.switch_section(".data.rel.ro", SHF_ALLOC | SHF_WRITE, 8)
    }

    pub fn switch_bss(&mut self, align: u64) -> usize {
        if let Some(&idx) = self.sec_map.get(".bss") {
            if align > self.sections[idx].align {
                self.sections[idx].align = align;
            }
            self.cur_sec = idx;
            return idx;
        }
        let idx = self.sections.len();
        self.sections.push(ElfSection {
            name: ".bss".to_owned(),
            sh_type: SHT_NOBITS,
            sh_flags: SHF_ALLOC | SHF_WRITE,
            align: align.max(1),
            data: Vec::new(),
            relocs: Vec::new(),
        });
        self.sec_map_state.push(0);
        self.sec_map.insert(".bss".to_owned(), idx);
        self.cur_sec = idx;
        idx
    }

    /// Emit raw data bytes into the current section (or advance length for `.bss`).
    pub fn emit_bytes(&mut self, bytes: &[u8]) {
        self.mark_mapping(false);
        self.sections[self.cur_sec].data.extend_from_slice(bytes);
    }

    /// Emit `len` zero bytes into the current section (takes zero file bytes in `SHT_NOBITS`).
    pub fn emit_zero_bytes(&mut self, len: usize) {
        self.mark_mapping(false);
        let data = &mut self.sections[self.cur_sec].data;
        data.resize(data.len() + len, 0);
    }

    #[inline]
    pub fn cur_offset(&self) -> usize {
        self.sections[self.cur_sec].data.len()
    }

    #[inline]
    fn mark_mapping(&mut self, is_code: bool) {
        let s = self.cur_sec;
        let want = if is_code { 1u8 } else { 2u8 };
        if self.sec_map_state[s] != want {
            self.sec_map_state[s] = want;
            let off = self.sections[s].data.len() as u64;
            self.mapping_syms.push((s, off, is_code));
        }
    }

    pub fn align(&mut self, align: usize) {
        if align <= 1 {
            return;
        }
        let sec = &mut self.sections[self.cur_sec];
        if (align as u64) > sec.align {
            sec.align = align as u64;
        }
        let rem = sec.data.len() % align;
        if rem != 0 {
            let pad = align - rem;
            if (sec.sh_flags & SHF_EXECINSTR) != 0 && (pad % 4) == 0 {
                for _ in 0..(pad / 4) {
                    sec.data.extend_from_slice(&INSN_NOP.to_le_bytes());
                }
            } else {
                sec.data.resize(sec.data.len() + pad, 0);
            }
        }
    }

    #[inline]
    pub fn emit_u32(&mut self, word: u32) {
        let is_exec = (self.sections[self.cur_sec].sh_flags & SHF_EXECINSTR) != 0;
        self.mark_mapping(is_exec);
        self.sections[self.cur_sec].data.extend_from_slice(&word.to_le_bytes());
    }

    /// Emit a contiguous slice of 32-bit instructions/words into the current section,
    /// marking the section mapping state and reserving capacity once for the whole batch.
    #[inline]
    pub fn emit_u32_slice(&mut self, words: &[u32]) {
        if words.is_empty() {
            return;
        }
        let s = self.cur_sec;
        let is_exec = (self.sections[s].sh_flags & SHF_EXECINSTR) != 0;
        self.mark_mapping(is_exec);
        let data = &mut self.sections[s].data;
        data.reserve(words.len() * 4);
        for &w in words {
            data.extend_from_slice(&w.to_le_bytes());
        }
    }

    #[inline]
    pub fn emit_data_u32(&mut self, word: u32) {
        self.mark_mapping(false);
        self.sections[self.cur_sec].data.extend_from_slice(&word.to_le_bytes());
    }

    #[inline]
    pub fn emit_u64(&mut self, val: u64) {
        self.mark_mapping(false);
        self.sections[self.cur_sec].data.extend_from_slice(&val.to_le_bytes());
    }

    /// Insert a slice of pre-encoded instructions at `byte_offset` in the current section
    /// (used for deferred prologue insertion after discovering saved register count).
    /// Note: only safe before any labels or fixups after `byte_offset` are finalized —
    /// shifts all label/fixup/symbol/CFI offsets >= `byte_offset` in `cur_sec` automatically!
    pub fn insert_words_at(&mut self, byte_offset: usize, words: &[u32]) {
        if words.is_empty() {
            return;
        }
        let shift = words.len() * 4;
        let sec_idx = self.cur_sec;
        let data = &mut self.sections[sec_idx].data;
        let mut raw = Vec::with_capacity(shift);
        for &w in words {
            raw.extend_from_slice(&w.to_le_bytes());
        }
        data.splice(byte_offset..byte_offset, raw);

        for lbl in &mut self.labels {
            if lbl.bound && lbl.sec_idx == sec_idx && lbl.offset >= byte_offset {
                lbl.offset += shift;
            }
        }
        for fx in &mut self.local_fixups {
            if fx.sec_idx == sec_idx && fx.offset >= byte_offset {
                fx.offset += shift;
            }
        }
        for fx in &mut self.sym_fixups {
            if fx.0 == sec_idx && fx.1 >= byte_offset {
                fx.1 += shift;
            }
        }
        for sym in &mut self.syms {
            if sym.defined && sym.sec_idx == Some(sec_idx) && (sym.value as usize) > byte_offset {
                sym.value += shift as u64;
            }
        }
        for m in &mut self.mapping_syms {
            if m.0 == sec_idx && (m.1 as usize) > byte_offset {
                m.1 += shift as u64;
            }
        }
        if let Some(ref mut cfi) = self.active_cfi {
            if cfi.sec_idx == sec_idx {
                let rel = byte_offset.saturating_sub(cfi.start_off as usize) as u32;
                for op in &mut cfi.ops {
                    let off_mut = match op {
                        CfiOp::DefCfaOffset { offset_in_fn, .. }
                        | CfiOp::Offset { offset_in_fn, .. }
                        | CfiOp::RememberState { offset_in_fn }
                        | CfiOp::RestoreState { offset_in_fn } => offset_in_fn,
                    };
                    if *off_mut >= rel {
                        *off_mut += shift as u32;
                    }
                }
            }
        }
    }

    #[inline]
    pub fn new_label(&mut self) -> LabelId {
        let id = LabelId(self.labels.len() as u32);
        self.labels.push(LabelDef { sec_idx: 0, offset: 0, bound: false });
        id
    }

    #[inline]
    pub fn bind(&mut self, lbl: LabelId) {
        let off = self.sections[self.cur_sec].data.len();
        let entry = &mut self.labels[lbl.0 as usize];
        entry.sec_idx = self.cur_sec;
        entry.offset = off;
        entry.bound = true;
    }

    pub fn intern_sym(&mut self, name: &str) -> SymId {
        if let Some(&id) = self.sym_map.get(name) {
            return id;
        }
        let id = SymId(self.syms.len() as u32);
        self.syms.push(SymEntry {
            name: name.to_owned(),
            binding: STB_GLOBAL,
            sym_type: 0,
            visibility: STV_DEFAULT,
            sec_idx: None,
            value: 0,
            size: 0,
            defined: false,
        });
        self.sym_map.insert(name.to_owned(), id);
        id
    }

    pub fn define_func_sym(&mut self, name: &str, hidden: bool) -> SymId {
        let id = self.intern_sym(name);
        let off = self.sections[self.cur_sec].data.len() as u64;
        let sym = &mut self.syms[id.0 as usize];
        sym.binding = STB_GLOBAL;
        sym.sym_type = STT_FUNC;
        sym.visibility = if hidden { STV_HIDDEN } else { STV_DEFAULT };
        sym.sec_idx = Some(self.cur_sec);
        sym.value = off;
        sym.defined = true;
        id
    }

    /// Define a local (`STB_LOCAL`, `STT_FUNC`) function symbol at the current offset.
    /// Produces zero dynamic symbols or relocations while giving `objdump` and
    /// profilers an exact function name and `st_size` range for shard-local helpers.
    pub fn define_local_func_sym(&mut self, name: &str) -> SymId {
        let id = self.intern_sym(name);
        let off = self.sections[self.cur_sec].data.len() as u64;
        let sym = &mut self.syms[id.0 as usize];
        sym.binding = STB_LOCAL;
        sym.sym_type = STT_FUNC;
        sym.visibility = STV_DEFAULT;
        sym.sec_idx = Some(self.cur_sec);
        sym.value = off;
        sym.defined = true;
        id
    }

    pub fn define_object_sym(&mut self, name: &str, hidden: bool) -> SymId {
        let id = self.intern_sym(name);
        let off = self.sections[self.cur_sec].data.len() as u64;
        let sym = &mut self.syms[id.0 as usize];
        sym.binding = STB_GLOBAL;
        sym.sym_type = STT_OBJECT;
        sym.visibility = if hidden { STV_HIDDEN } else { STV_DEFAULT };
        sym.sec_idx = Some(self.cur_sec);
        sym.value = off;
        sym.defined = true;
        id
    }

    pub fn end_sym_size(&mut self, id: SymId) {
        let cur = self.sections[self.cur_sec].data.len() as u64;
        let sym = &mut self.syms[id.0 as usize];
        sym.size = cur.saturating_sub(sym.value);
    }

    // --- DWARF CFI ---
    pub fn cfi_startproc(&mut self) {
        self.active_cfi = Some(ActiveCfi {
            sec_idx: self.cur_sec,
            start_off: self.sections[self.cur_sec].data.len() as u32,
            ops: Vec::with_capacity(8),
        });
    }

    pub fn cfi_def_cfa_offset(&mut self, cfa_offset: u32) {
        if let Some(ref mut cfi) = self.active_cfi {
            let off = self.sections[cfi.sec_idx].data.len() as u32 - cfi.start_off;
            cfi.ops.push(CfiOp::DefCfaOffset { offset_in_fn: off, cfa_offset });
        }
    }

    pub fn cfi_offset(&mut self, reg: u32, signed_offset: i32) {
        if let Some(ref mut cfi) = self.active_cfi {
            let off = self.sections[cfi.sec_idx].data.len() as u32 - cfi.start_off;
            cfi.ops.push(CfiOp::Offset { offset_in_fn: off, reg, signed_offset });
        }
    }

    pub fn cfi_remember_state(&mut self) {
        if let Some(ref mut cfi) = self.active_cfi {
            let off = self.sections[cfi.sec_idx].data.len() as u32 - cfi.start_off;
            cfi.ops.push(CfiOp::RememberState { offset_in_fn: off });
        }
    }

    pub fn cfi_restore_state(&mut self) {
        if let Some(ref mut cfi) = self.active_cfi {
            let off = self.sections[cfi.sec_idx].data.len() as u32 - cfi.start_off;
            cfi.ops.push(CfiOp::RestoreState { offset_in_fn: off });
        }
    }

    pub fn cfi_endproc(&mut self) {
        if let Some(cfi) = self.active_cfi.take() {
            let end_off = self.sections[cfi.sec_idx].data.len() as u32;
            self.fdes.push(FdeRecord {
                sec_idx: cfi.sec_idx,
                start_off: cfi.start_off,
                size: end_off.saturating_sub(cfi.start_off),
                ops: cfi.ops,
            });
        }
    }

    // --- Branches, relocations, and data words ---
    #[inline]
    pub fn b_lbl(&mut self, lbl: LabelId) {
        let off = self.cur_offset();
        self.emit_u32(enc_b(false, 0));
        self.local_fixups.push(LocalFixup {
            sec_idx: self.cur_sec,
            offset: off,
            target: lbl,
            kind: LocalFixupKind::Branch26 { is_bl: false },
        });
    }

    #[inline]
    pub fn bl_lbl(&mut self, lbl: LabelId) {
        let off = self.cur_offset();
        self.emit_u32(enc_b(true, 0));
        self.local_fixups.push(LocalFixup {
            sec_idx: self.cur_sec,
            offset: off,
            target: lbl,
            kind: LocalFixupKind::Branch26 { is_bl: true },
        });
    }

    #[inline]
    pub fn b_cond_lbl(&mut self, cond: u32, lbl: LabelId) {
        let off = self.cur_offset();
        self.emit_u32(enc_b_cond(cond, 0));
        self.local_fixups.push(LocalFixup {
            sec_idx: self.cur_sec,
            offset: off,
            target: lbl,
            kind: LocalFixupKind::CondBr19,
        });
    }

    #[inline]
    pub fn cbz_lbl(&mut self, sf: u32, rt: u32, lbl: LabelId) {
        let off = self.cur_offset();
        self.emit_u32(enc_cbz(sf, false, rt, 0));
        self.local_fixups.push(LocalFixup {
            sec_idx: self.cur_sec,
            offset: off,
            target: lbl,
            kind: LocalFixupKind::CondBr19,
        });
    }

    #[inline]
    pub fn cbnz_lbl(&mut self, sf: u32, rt: u32, lbl: LabelId) {
        let off = self.cur_offset();
        self.emit_u32(enc_cbz(sf, true, rt, 0));
        self.local_fixups.push(LocalFixup {
            sec_idx: self.cur_sec,
            offset: off,
            target: lbl,
            kind: LocalFixupKind::CondBr19,
        });
    }

    #[inline]
    pub fn tbz_lbl(&mut self, rt: u32, bit: u32, lbl: LabelId) {
        let off = self.cur_offset();
        self.emit_u32(enc_tbz(false, rt, bit, 0));
        self.local_fixups.push(LocalFixup {
            sec_idx: self.cur_sec,
            offset: off,
            target: lbl,
            kind: LocalFixupKind::TstBr14,
        });
    }

    #[inline]
    pub fn tbnz_lbl(&mut self, rt: u32, bit: u32, lbl: LabelId) {
        let off = self.cur_offset();
        self.emit_u32(enc_tbz(true, rt, bit, 0));
        self.local_fixups.push(LocalFixup {
            sec_idx: self.cur_sec,
            offset: off,
            target: lbl,
            kind: LocalFixupKind::TstBr14,
        });
    }

    #[inline]
    pub fn adr_lbl(&mut self, rd: u32, lbl: LabelId) {
        let off = self.cur_offset();
        self.emit_u32(enc_adr(false, rd, 0));
        self.local_fixups.push(LocalFixup {
            sec_idx: self.cur_sec,
            offset: off,
            target: lbl,
            kind: LocalFixupKind::Adr21,
        });
    }

    #[inline]
    pub fn adrp_lbl(&mut self, rd: u32, lbl: LabelId) {
        let off = self.cur_offset();
        self.emit_u32(enc_adr(true, rd, 0));
        self.local_fixups.push(LocalFixup {
            sec_idx: self.cur_sec,
            offset: off,
            target: lbl,
            kind: LocalFixupKind::Adrp21,
        });
    }

    #[inline]
    pub fn add_lo12_lbl(&mut self, rd: u32, rn: u32, lbl: LabelId) {
        let off = self.cur_offset();
        self.emit_u32(enc_add_sub_imm(1, 0, 0, rd, rn, 0, false).unwrap());
        self.local_fixups.push(LocalFixup {
            sec_idx: self.cur_sec,
            offset: off,
            target: lbl,
            kind: LocalFixupKind::AddLo12,
        });
    }

    #[inline]
    pub fn emit_word_label_diff(&mut self, target: LabelId, base: LabelId) {
        self.mark_mapping(false);
        let off = self.cur_offset();
        self.sections[self.cur_sec].data.extend_from_slice(&0u32.to_le_bytes());
        self.local_fixups.push(LocalFixup {
            sec_idx: self.cur_sec,
            offset: off,
            target,
            kind: LocalFixupKind::WordDiff { base },
        });
    }

    #[inline]
    pub fn b_sym(&mut self, sym: SymId) {
        let off = self.cur_offset();
        self.emit_u32(enc_b(false, 0));
        self.sym_fixups.push((self.cur_sec, off, sym, R_AARCH64_JUMP26, 0));
    }

    #[inline]
    pub fn bl_sym(&mut self, sym: SymId) {
        let off = self.cur_offset();
        self.emit_u32(enc_b(true, 0));
        self.sym_fixups.push((self.cur_sec, off, sym, R_AARCH64_CALL26, 0));
    }

    #[inline]
    pub fn adrp_sym(&mut self, rd: u32, sym: SymId) {
        let off = self.cur_offset();
        self.emit_u32(enc_adr(true, rd, 0));
        self.sym_fixups.push((self.cur_sec, off, sym, R_AARCH64_ADR_PREL_PG_HI21, 0));
    }

    #[inline]
    pub fn add_lo12_sym(&mut self, rd: u32, rn: u32, sym: SymId) {
        let off = self.cur_offset();
        self.emit_u32(enc_add_sub_imm(1, 0, 0, rd, rn, 0, false).unwrap());
        self.sym_fixups.push((self.cur_sec, off, sym, R_AARCH64_ADD_ABS_LO12_NC, 0));
    }

    #[inline]
    pub fn ldr_lo12_sym(&mut self, size: u32, is_fp: bool, opc: u32, rt: u32, rn: u32, sym: SymId) {
        let off = self.cur_offset();
        self.emit_u32(enc_ldst_uimm(size, is_fp, opc, rt, rn, 0).unwrap());
        let r_type = match (is_fp, size, opc) {
            (true, 0, 2 | 3) => R_AARCH64_LDST128_ABS_LO12_NC,
            (_, 0, _) => R_AARCH64_LDST8_ABS_LO12_NC,
            (_, 1, _) => R_AARCH64_LDST16_ABS_LO12_NC,
            (_, 2, _) => R_AARCH64_LDST32_ABS_LO12_NC,
            _ => R_AARCH64_LDST64_ABS_LO12_NC,
        };
        self.sym_fixups.push((self.cur_sec, off, sym, r_type, 0));
    }

    #[inline]
    pub fn emit_abs64_sym(&mut self, sym: SymId, addend: i64) {
        let off = self.cur_offset();
        self.emit_u64(0);
        self.sym_fixups.push((self.cur_sec, off, sym, R_AARCH64_ABS64, addend));
    }

    /// Emit a 32-bit unsigned word resolved statically by the `ET_DYN` linker
    /// to `(target_vaddr + addend) as u32` (relative to the module load base).
    #[inline]
    pub fn emit_abs32_sym(&mut self, sym: SymId, addend: i64) {
        let off = self.cur_offset();
        self.emit_data_u32(0);
        self.sym_fixups.push((self.cur_sec, off, sym, R_AARCH64_ABS32, addend));
    }

    /// Emit a 64-bit pointer relocated to `runtimeLoadBias + vaddr_addend` (`R_AARCH64_RELATIVE`).
    #[inline]
    pub fn emit_relative_base(&mut self, vaddr_addend: i64) {
        let off = self.cur_offset();
        self.emit_u64(0);
        self.sections[self.cur_sec].relocs.push(ElfReloc {
            offset: off as u64,
            sym_name: String::new(),
            target_sec: None,
            r_type: R_AARCH64_RELATIVE,
            addend: vaddr_addend,
        });
    }

    /// Resolve all local fixups + intra-section hidden symbol calls and return
    /// an in-memory `CompiledObjectUnit` suitable for direct `ET_DYN` linking or
    /// `.o` serialization.
    pub fn into_compiled_unit(mut self) -> Result<CompiledObjectUnit, String> {
        for fx in self.local_fixups {
            let tdef = self.labels[fx.target.0 as usize];
            if !tdef.bound {
                return Err(format!("unbound local label {:?}", fx.target));
            }
            if let LocalFixupKind::WordDiff { base } = fx.kind {
                let bdef = self.labels[base.0 as usize];
                if !bdef.bound || bdef.sec_idx != tdef.sec_idx {
                    return Err("invalid WordDiff label pair".into());
                }
                let diff = (tdef.offset as i64).wrapping_sub(bdef.offset as i64) as u32;
                self.sections[fx.sec_idx].data[fx.offset..fx.offset + 4]
                    .copy_from_slice(&diff.to_le_bytes());
                continue;
            }
            if matches!(fx.kind, LocalFixupKind::Adrp21 | LocalFixupKind::AddLo12)
                || tdef.sec_idx != fx.sec_idx
            {
                let r_type = match fx.kind {
                    LocalFixupKind::Branch26 { is_bl: false } => R_AARCH64_JUMP26,
                    LocalFixupKind::Branch26 { is_bl: true } => R_AARCH64_CALL26,
                    LocalFixupKind::CondBr19 => R_AARCH64_CONDBR19,
                    LocalFixupKind::TstBr14 => R_AARCH64_TSTBR14,
                    LocalFixupKind::Adr21 => R_AARCH64_ADR_PREL_LO21,
                    LocalFixupKind::Adrp21 => R_AARCH64_ADR_PREL_PG_HI21,
                    LocalFixupKind::AddLo12 => R_AARCH64_ADD_ABS_LO12_NC,
                    LocalFixupKind::WordDiff { .. } => unreachable!(),
                };
                self.sections[fx.sec_idx].relocs.push(ElfReloc {
                    offset: fx.offset as u64,
                    sym_name: String::new(),
                    target_sec: Some(tdef.sec_idx),
                    r_type,
                    addend: tdef.offset as i64,
                });
                continue;
            }
            let delta = (tdef.offset as isize) - (fx.offset as isize);
            let data = &mut self.sections[fx.sec_idx].data;
            // A B, B.cond, CBZ/CBNZ or TBZ/TBNZ to the next instruction does what a NOP does,
            // so it becomes one. Ryujinx 1.3.3's JIT mis-runs some of them: in A Link Between
            // Worlds (JP) and Mario Kart 7 the `ret` of a short callee with `b.ne <next>` or
            // `cbnz w12, <next>` returned to a wrong address every run; with them as NOPs both
            // games run on. A BL keeps its branch (it sets x30), an ADR is not a branch.
            if delta == 4
                && !matches!(
                    fx.kind,
                    LocalFixupKind::Branch26 { is_bl: true } | LocalFixupKind::Adr21
                )
            {
                data[fx.offset..fx.offset + 4].copy_from_slice(&INSN_NOP.to_le_bytes());
                continue;
            }
            let cur = u32::from_le_bytes(data[fx.offset..fx.offset + 4].try_into().unwrap());
            let patched = match fx.kind {
                LocalFixupKind::Branch26 { is_bl } => {
                    let imm26 = delta >> 2;
                    if (delta & 3) != 0 || !(-(1 << 25)..(1 << 25)).contains(&imm26) {
                        return Err(format!("branch26 out of range ({delta})"));
                    }
                    enc_b(is_bl, imm26 as i32)
                }
                LocalFixupKind::CondBr19 => {
                    let imm19 = delta >> 2;
                    if (delta & 3) != 0 || !(-(1 << 18)..(1 << 18)).contains(&imm19) {
                        return Err(format!("condbr19 out of range ({delta})"));
                    }
                    (cur & !((0x7_FFFFu32) << 5)) | (((imm19 as u32) & 0x7_FFFF) << 5)
                }
                LocalFixupKind::TstBr14 => {
                    let imm14 = delta >> 2;
                    if (delta & 3) != 0 || !(-(1 << 13)..(1 << 13)).contains(&imm14) {
                        return Err(format!("tstbr14 out of range ({delta})"));
                    }
                    (cur & !((0x3FFFu32) << 5)) | (((imm14 as u32) & 0x3FFF) << 5)
                }
                LocalFixupKind::Adr21 => {
                    if !(-(1 << 20)..(1 << 20)).contains(&delta) {
                        return Err(format!("adr21 out of range ({delta})"));
                    }
                    let u = delta as u32;
                    (cur & 0x9F00_001F) | ((u & 3) << 29) | (((u >> 2) & 0x7_FFFF) << 5)
                }
                LocalFixupKind::Adrp21
                | LocalFixupKind::AddLo12
                | LocalFixupKind::WordDiff { .. } => unreachable!(),
            };
            data[fx.offset..fx.offset + 4].copy_from_slice(&patched.to_le_bytes());
        }

        // Resolve symbol fixups (optionally collapsing intra-section hidden CALL26/JUMP26!).
        for (sec_idx, off, sym_id, r_type, addend) in self.sym_fixups {
            let sym = &self.syms[sym_id.0 as usize];
            if self.resolve_hidden_intra_section
                && addend == 0
                && sym.defined
                && sym.visibility == STV_HIDDEN
                && sym.sec_idx == Some(sec_idx)
                && (r_type == R_AARCH64_CALL26 || r_type == R_AARCH64_JUMP26)
            {
                let delta = (sym.value as isize) - (off as isize);
                let imm26 = delta >> 2;
                if (delta & 3) == 0 && (-(1 << 25)..(1 << 25)).contains(&imm26) {
                    let w = enc_b(r_type == R_AARCH64_CALL26, imm26 as i32);
                    self.sections[sec_idx].data[off..off + 4].copy_from_slice(&w.to_le_bytes());
                    continue;
                }
            }
            self.sections[sec_idx].relocs.push(ElfReloc {
                offset: off as u64,
                sym_name: sym.name.clone(),
                target_sec: None,
                r_type,
                addend,
            });
        }

        let mut elf_syms: Vec<ElfSymbol> =
            Vec::with_capacity(self.mapping_syms.len() + self.syms.len());
        for (sec_idx, value, is_code) in self.mapping_syms {
            elf_syms.push(ElfSymbol {
                name: if is_code { "$x" } else { "$d" }.to_owned(),
                binding: STB_LOCAL,
                sym_type: STT_NOTYPE,
                visibility: STV_DEFAULT,
                sec_idx: Some(sec_idx),
                value,
                size: 0,
            });
        }
        for s in self.syms {
            elf_syms.push(ElfSymbol {
                name: s.name,
                binding: if s.defined { s.binding } else { STB_GLOBAL },
                sym_type: s.sym_type,
                visibility: s.visibility,
                sec_idx: s.sec_idx,
                value: s.value,
                size: s.size,
            });
        }

        Ok(CompiledObjectUnit {
            sections: self.sections,
            symbols: elf_syms,
            fdes: self.fdes,
        })
    }

    /// Resolve all local fixups + symbol relocations and emit the final ELF64 `.o` bytes.
    pub fn finish_elf64(self) -> Result<Vec<u8>, String> {
        let mut unit = self.into_compiled_unit()?;
        if !unit.fdes.is_empty() {
            let eh = build_eh_frame(&unit.fdes);
            let relocs = eh
                .relocs
                .into_iter()
                .map(|r| ElfReloc {
                    offset: r.eh_offset,
                    sym_name: String::new(),
                    target_sec: Some(r.target_sec_idx),
                    r_type: R_AARCH64_PREL32,
                    addend: r.addend,
                })
                .collect();
            unit.sections.push(ElfSection {
                name: ".eh_frame".to_owned(),
                sh_type: SHT_PROGBITS,
                sh_flags: SHF_ALLOC,
                align: 8,
                data: eh.bytes,
                relocs,
            });
        }

        Ok(write_elf64(&unit.sections, &unit.symbols))
    }
}

impl Default for A64ObjectBuilder {
    fn default() -> Self {
        Self::new()
    }
}
