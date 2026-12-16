//! ELF64 little-endian AArch64 relocatable object (`.o`) writer.
//!
//! Zero dependencies. Produces standard `ET_REL` / `EM_AARCH64` objects
//! accepted directly by GNU `ld.bfd`, `lld`, `readelf`, and `objdump`.

use crate::fxhash::{fx_map, fx_map_cap, FxHashMap};

pub const EM_AARCH64: u16 = 183;
pub const ET_REL: u16 = 1;
pub const ET_DYN: u16 = 3;

pub const PT_LOAD: u32 = 1;
pub const PT_DYNAMIC: u32 = 2;

pub const PF_X: u32 = 1;
pub const PF_W: u32 = 2;
pub const PF_R: u32 = 4;

pub const SHT_NULL: u32 = 0;
pub const SHT_PROGBITS: u32 = 1;
pub const SHT_SYMTAB: u32 = 2;
pub const SHT_STRTAB: u32 = 3;
pub const SHT_RELA: u32 = 4;
pub const SHT_DYNAMIC: u32 = 6;
pub const SHT_NOBITS: u32 = 8;
pub const SHT_DYNSYM: u32 = 11;

pub const DT_NULL: u64 = 0;
pub const DT_PLTRELSZ: u64 = 2;
pub const DT_STRTAB: u64 = 5;
pub const DT_SYMTAB: u64 = 6;
pub const DT_RELA: u64 = 7;
pub const DT_RELASZ: u64 = 8;
pub const DT_RELAENT: u64 = 9;
pub const DT_STRSZ: u64 = 10;
pub const DT_SYMENT: u64 = 11;
pub const DT_PLTREL: u64 = 20;
pub const DT_JMPREL: u64 = 23;

pub const SHF_WRITE: u64 = 0x1;
pub const SHF_ALLOC: u64 = 0x2;
pub const SHF_EXECINSTR: u64 = 0x4;
pub const SHF_INFO_LINK: u64 = 0x40;

pub const STB_LOCAL: u8 = 0;
pub const STB_GLOBAL: u8 = 1;

pub const STT_NOTYPE: u8 = 0;
pub const STT_OBJECT: u8 = 1;
pub const STT_FUNC: u8 = 2;
pub const STT_SECTION: u8 = 3;

pub const STV_DEFAULT: u8 = 0;
pub const STV_HIDDEN: u8 = 2;

// Standard AArch64 ELF64 relocation types.
pub const R_AARCH64_ABS64: u32 = 257;
pub const R_AARCH64_ABS32: u32 = 258;
pub const R_AARCH64_PREL32: u32 = 261;
pub const R_AARCH64_ADR_PREL_LO21: u32 = 274;
pub const R_AARCH64_ADR_PREL_PG_HI21: u32 = 275;
pub const R_AARCH64_ADD_ABS_LO12_NC: u32 = 277;
pub const R_AARCH64_LDST8_ABS_LO12_NC: u32 = 278;
pub const R_AARCH64_TSTBR14: u32 = 279;
pub const R_AARCH64_CONDBR19: u32 = 280;
pub const R_AARCH64_JUMP26: u32 = 282;
pub const R_AARCH64_CALL26: u32 = 283;
pub const R_AARCH64_LDST16_ABS_LO12_NC: u32 = 284;
pub const R_AARCH64_LDST32_ABS_LO12_NC: u32 = 285;
pub const R_AARCH64_LDST64_ABS_LO12_NC: u32 = 286;
pub const R_AARCH64_LDST128_ABS_LO12_NC: u32 = 299;
pub const R_AARCH64_GLOB_DAT: u32 = 1025;
pub const R_AARCH64_JUMP_SLOT: u32 = 1026;
pub const R_AARCH64_RELATIVE: u32 = 1027;

#[derive(Debug, Clone)]
pub struct ElfReloc {
    pub offset: u64,
    pub sym_name: String,
    pub target_sec: Option<usize>, // if Some, relocate against section symbol
    pub r_type: u32,
    pub addend: i64,
}

#[derive(Debug, Clone)]
pub struct ElfSection {
    pub name: String,
    pub sh_type: u32,
    pub sh_flags: u64,
    pub align: u64,
    pub data: Vec<u8>,
    pub relocs: Vec<ElfReloc>,
}

#[derive(Debug, Clone)]
pub struct ElfSymbol {
    pub name: String,
    pub binding: u8,
    pub sym_type: u8,
    pub visibility: u8,
    pub sec_idx: Option<usize>, // None = SHN_UNDEF
    pub value: u64,
    pub size: u64,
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

struct ShdrEntry {
    sh_name: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_addr: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
}

fn align_up(v: usize, align: usize) -> usize {
    if align <= 1 {
        return v;
    }
    (v + align - 1) & !(align - 1)
}

/// Serialise sections and symbols into a valid ELF64 AArch64 `.o` byte vector.
pub fn write_elf64(sections: &[ElfSection], symbols: &[ElfSymbol]) -> Vec<u8> {
    let mut shstrtab = StrTab::new();
    let mut strtab = StrTab::new();

    // Assign final ELF section indices:
    //   0: SHT_NULL
    //   1..=N: user sections (sec_idx i -> elf_shndx = (i + 1) as u16)
    //   then `.rela.<name>` sections for each section with relocs
    //   then `.symtab`, `.strtab`, `.shstrtab`
    let num_user = sections.len();
    let mut rela_sec_indices: Vec<(usize, u32)> = Vec::new();
    let mut next_shndx = (num_user + 1) as u32;
    for (i, sec) in sections.iter().enumerate() {
        if !sec.relocs.is_empty() {
            rela_sec_indices.push((i, next_shndx));
            next_shndx += 1;
        }
    }
    let symtab_shndx = next_shndx;
    let strtab_shndx = next_shndx + 1;
    let shstrtab_shndx = next_shndx + 2;
    let total_sections = (next_shndx + 3) as usize;

    // Build symbol table with ELF ordering:
    //   0: STN_UNDEF
    //   1..=num_user: STT_SECTION local symbols for each user section
    //   remaining STB_LOCAL symbols
    //   then STB_GLOBAL symbols (defined and undefined)
    struct RawSym {
        st_name: u32,
        st_info: u8,
        st_other: u8,
        st_shndx: u16,
        st_value: u64,
        st_size: u64,
    }

    let mut raw_syms: Vec<RawSym> = Vec::with_capacity(1 + num_user + symbols.len());
    raw_syms.push(RawSym {
        st_name: 0,
        st_info: 0,
        st_other: 0,
        st_shndx: 0,
        st_value: 0,
        st_size: 0,
    });
    for i in 0..num_user {
        raw_syms.push(RawSym {
            st_name: 0,
            st_info: (STB_LOCAL << 4) | STT_SECTION,
            st_other: STV_DEFAULT,
            st_shndx: (i + 1) as u16,
            st_value: 0,
            st_size: 0,
        });
    }

    let mut sym_name_to_idx: FxHashMap<String, u32> = fx_map_cap(symbols.len() * 2);

    // Local symbols first.
    for sym in symbols.iter().filter(|s| s.binding == STB_LOCAL) {
        let idx = raw_syms.len() as u32;
        let name_off = strtab.add(&sym.name);
        let shndx = sym.sec_idx.map(|s| (s + 1) as u16).unwrap_or(0);
        raw_syms.push(RawSym {
            st_name: name_off,
            st_info: (STB_LOCAL << 4) | (sym.sym_type & 0xF),
            st_other: sym.visibility,
            st_shndx: shndx,
            st_value: sym.value,
            st_size: sym.size,
        });
        if sym.name != "$x" && sym.name != "$d" {
            sym_name_to_idx.insert(sym.name.clone(), idx);
        }
    }

    let first_global_idx = raw_syms.len() as u32;

    // Global symbols next.
    for sym in symbols.iter().filter(|s| s.binding != STB_LOCAL) {
        if sym_name_to_idx.contains_key(&sym.name) {
            continue;
        }
        let idx = raw_syms.len() as u32;
        let name_off = strtab.add(&sym.name);
        let shndx = sym.sec_idx.map(|s| (s + 1) as u16).unwrap_or(0);
        raw_syms.push(RawSym {
            st_name: name_off,
            st_info: ((sym.binding & 0xF) << 4) | (sym.sym_type & 0xF),
            st_other: sym.visibility,
            st_shndx: shndx,
            st_value: sym.value,
            st_size: sym.size,
        });
        sym_name_to_idx.insert(sym.name.clone(), idx);
    }

    // Ensure every relocation target symbol exists in symtab (as SHN_UNDEF STB_GLOBAL if external).
    for sec in sections {
        for rel in &sec.relocs {
            if rel.target_sec.is_none() && !sym_name_to_idx.contains_key(&rel.sym_name) {
                let idx = raw_syms.len() as u32;
                let name_off = strtab.add(&rel.sym_name);
                raw_syms.push(RawSym {
                    st_name: name_off,
                    st_info: (STB_GLOBAL << 4) | STT_NOTYPE,
                    st_other: STV_DEFAULT,
                    st_shndx: 0,
                    st_value: 0,
                    st_size: 0,
                });
                sym_name_to_idx.insert(rel.sym_name.clone(), idx);
            }
        }
    }

    // Pre-register all section names in shstrtab.
    let user_shnames: Vec<u32> = sections.iter().map(|s| shstrtab.add(&s.name)).collect();
    let rela_shnames: Vec<u32> = rela_sec_indices
        .iter()
        .map(|&(i, _)| shstrtab.add(&format!(".rela{}", sections[i].name)))
        .collect();
    let symtab_shname = shstrtab.add(".symtab");
    let strtab_shname = shstrtab.add(".strtab");
    let shstrtab_shname = shstrtab.add(".shstrtab");

    // Layout file bytes: ELF header (64 bytes) followed by section data, then shdrs.
    let est_size: usize = 64
        + sections.iter().map(|s| s.data.len() + s.relocs.len() * 24 + 16).sum::<usize>()
        + raw_syms.len() * 24
        + strtab.buf.len()
        + shstrtab.buf.len()
        + total_sections * 64
        + 128;
    let mut out = Vec::with_capacity(est_size);
    out.resize(64, 0); // ELF header placeholder

    let mut shdrs: Vec<ShdrEntry> = Vec::with_capacity(total_sections);
    // 0: SHT_NULL
    shdrs.push(ShdrEntry {
        sh_name: 0,
        sh_type: SHT_NULL,
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: 0,
        sh_size: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 0,
        sh_entsize: 0,
    });

    // 1..=N: user sections
    for (i, sec) in sections.iter().enumerate() {
        let align = sec.align.max(1) as usize;
        let offset = if sec.sh_type == SHT_NOBITS {
            out.len() as u64
        } else {
            let off = align_up(out.len(), align);
            out.resize(off, 0);
            out.extend_from_slice(&sec.data);
            off as u64
        };
        shdrs.push(ShdrEntry {
            sh_name: user_shnames[i],
            sh_type: sec.sh_type,
            sh_flags: sec.sh_flags,
            sh_addr: 0,
            sh_offset: offset,
            sh_size: sec.data.len() as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: sec.align.max(1),
            sh_entsize: 0,
        });
    }

    // .rela.* sections
    for (idx_in_list, &(user_idx, _)) in rela_sec_indices.iter().enumerate() {
        let off = align_up(out.len(), 8);
        out.resize(off, 0);
        let relocs = &sections[user_idx].relocs;
        for rel in relocs {
            let sym_idx: u32 = if let Some(tsec) = rel.target_sec {
                (tsec + 1) as u32 // section symbol
            } else {
                sym_name_to_idx[&rel.sym_name]
            };
            let r_info = ((sym_idx as u64) << 32) | (rel.r_type as u64);
            out.extend_from_slice(&rel.offset.to_le_bytes());
            out.extend_from_slice(&r_info.to_le_bytes());
            out.extend_from_slice(&rel.addend.to_le_bytes());
        }
        shdrs.push(ShdrEntry {
            sh_name: rela_shnames[idx_in_list],
            sh_type: SHT_RELA,
            sh_flags: SHF_INFO_LINK,
            sh_addr: 0,
            sh_offset: off as u64,
            sh_size: (relocs.len() * 24) as u64,
            sh_link: symtab_shndx,
            sh_info: (user_idx + 1) as u32,
            sh_addralign: 8,
            sh_entsize: 24,
        });
    }

    // .symtab
    let symtab_off = align_up(out.len(), 8);
    out.resize(symtab_off, 0);
    for sym in &raw_syms {
        out.extend_from_slice(&sym.st_name.to_le_bytes());
        out.push(sym.st_info);
        out.push(sym.st_other);
        out.extend_from_slice(&sym.st_shndx.to_le_bytes());
        out.extend_from_slice(&sym.st_value.to_le_bytes());
        out.extend_from_slice(&sym.st_size.to_le_bytes());
    }
    shdrs.push(ShdrEntry {
        sh_name: symtab_shname,
        sh_type: SHT_SYMTAB,
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: symtab_off as u64,
        sh_size: (raw_syms.len() * 24) as u64,
        sh_link: strtab_shndx,
        sh_info: first_global_idx,
        sh_addralign: 8,
        sh_entsize: 24,
    });

    // .strtab
    let strtab_off = out.len();
    out.extend_from_slice(&strtab.buf);
    shdrs.push(ShdrEntry {
        sh_name: strtab_shname,
        sh_type: SHT_STRTAB,
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: strtab_off as u64,
        sh_size: strtab.buf.len() as u64,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
    });

    // .shstrtab
    let shstrtab_off = out.len();
    out.extend_from_slice(&shstrtab.buf);
    shdrs.push(ShdrEntry {
        sh_name: shstrtab_shname,
        sh_type: SHT_STRTAB,
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: shstrtab_off as u64,
        sh_size: shstrtab.buf.len() as u64,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
    });

    // Section header table (8-byte aligned)
    let shoff = align_up(out.len(), 8);
    out.resize(shoff, 0);
    for sh in &shdrs {
        out.extend_from_slice(&sh.sh_name.to_le_bytes());
        out.extend_from_slice(&sh.sh_type.to_le_bytes());
        out.extend_from_slice(&sh.sh_flags.to_le_bytes());
        out.extend_from_slice(&sh.sh_addr.to_le_bytes());
        out.extend_from_slice(&sh.sh_offset.to_le_bytes());
        out.extend_from_slice(&sh.sh_size.to_le_bytes());
        out.extend_from_slice(&sh.sh_link.to_le_bytes());
        out.extend_from_slice(&sh.sh_info.to_le_bytes());
        out.extend_from_slice(&sh.sh_addralign.to_le_bytes());
        out.extend_from_slice(&sh.sh_entsize.to_le_bytes());
    }

    // Write 64-byte ELF64 header at offset 0.
    // Note: if total_sections >= SHN_LORESERVE (0xff00), write extended shnum/shstrndx in shdr[0].
    let (e_shnum, e_shstrndx) = if total_sections >= 0xFF00 {
        // Store real shnum in shdr[0].sh_size and real shstrndx in shdr[0].sh_link.
        out[shoff + 32..shoff + 40].copy_from_slice(&(total_sections as u64).to_le_bytes());
        out[shoff + 40..shoff + 44].copy_from_slice(&shstrtab_shndx.to_le_bytes());
        (0u16, 0xFFFFu16)
    } else {
        (total_sections as u16, shstrtab_shndx as u16)
    };

    out[0..4].copy_from_slice(b"\x7fELF");
    out[4] = 2; // ELFCLASS64
    out[5] = 1; // ELFDATA2LSB
    out[6] = 1; // EV_CURRENT
    out[7] = 0; // ELFOSABI_NONE
    out[16..18].copy_from_slice(&ET_REL.to_le_bytes());
    out[18..20].copy_from_slice(&EM_AARCH64.to_le_bytes());
    out[20..24].copy_from_slice(&1u32.to_le_bytes()); // e_version
    out[40..48].copy_from_slice(&(shoff as u64).to_le_bytes()); // e_shoff
    out[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    out[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    out[60..62].copy_from_slice(&e_shnum.to_le_bytes());
    out[62..64].copy_from_slice(&e_shstrndx.to_le_bytes());

    out
}
