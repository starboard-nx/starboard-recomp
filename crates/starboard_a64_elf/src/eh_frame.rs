//! DWARF `.eh_frame` (CIE + FDE) builder for AArch64 ELF64 objects.
//!
//! Supports all CFI directives emitted by `whole_aot_aarch64_asm.py`:
//! `.cfi_startproc`, `.cfi_endproc`, `.cfi_def_cfa_offset`, `.cfi_offset`,
//! `.cfi_remember_state`, and `.cfi_restore_state`.

#[derive(Debug, Clone)]
pub enum CfiOp {
    DefCfaOffset { offset_in_fn: u32, cfa_offset: u32 },
    Offset { offset_in_fn: u32, reg: u32, signed_offset: i32 },
    RememberState { offset_in_fn: u32 },
    RestoreState { offset_in_fn: u32 },
}

#[derive(Debug, Clone)]
pub struct FdeRecord {
    pub sec_idx: usize,
    pub start_off: u32,
    pub size: u32,
    pub ops: Vec<CfiOp>,
}

#[derive(Debug, Clone)]
pub struct EhFrameReloc {
    pub eh_offset: u64,
    pub target_sec_idx: usize,
    pub addend: i64,
}

pub struct EhFrameBuilt {
    pub bytes: Vec<u8>,
    pub relocs: Vec<EhFrameReloc>,
}

fn push_uleb128(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn push_advance(out: &mut Vec<u8>, delta_bytes: u32) {
    if delta_bytes == 0 {
        return;
    }
    debug_assert!(delta_bytes % 4 == 0);
    let delta = delta_bytes / 4;
    if delta <= 0x3F {
        out.push(0x40 | (delta as u8));
    } else if delta <= 0xFF {
        out.push(0x02); // DW_CFA_advance_loc1
        out.push(delta as u8);
    } else if delta <= 0xFFFF {
        out.push(0x03); // DW_CFA_advance_loc2
        out.extend_from_slice(&(delta as u16).to_le_bytes());
    } else {
        out.push(0x04); // DW_CFA_advance_loc4
        out.extend_from_slice(&delta.to_le_bytes());
    }
}

/// Parse a DWARF AArch64 register number or register name (`x29`, `x30`, `x19`..`x28`, or integer `64..95`).
pub fn parse_cfi_reg(s: &str) -> Option<u32> {
    if let Ok(n) = s.parse::<u32>() {
        return Some(n);
    }
    match s {
        "sp" => return Some(31),
        "lr" => return Some(30),
        "fp" => return Some(29),
        _ => {}
    }
    let b = s.as_bytes();
    if b.len() >= 2 && (b[0] == b'x' || b[0] == b'X') {
        let n: u32 = s[1..].parse().ok()?;
        if n <= 30 {
            return Some(n);
        }
    } else if b.len() >= 2 && (b[0] == b'd' || b[0] == b'D' || b[0] == b'v' || b[0] == b'V') {
        let n: u32 = s[1..].parse().ok()?;
        if n <= 31 {
            return Some(64 + n);
        }
    }
    None
}

/// Build the `.eh_frame` section bytes and `R_AARCH64_PREL32` relocations.
pub fn build_eh_frame(fdes: &[FdeRecord]) -> EhFrameBuilt {
    build_eh_frame_refs(fdes.iter().map(|f| (f.sec_idx, f)))
}

/// Build the `.eh_frame` section bytes and `R_AARCH64_PREL32` relocations from borrowed
/// `(flat_sec_idx, &FdeRecord)` pairs without cloning `FdeRecord::ops`.
pub fn build_eh_frame_refs<'a, I>(fdes: I) -> EhFrameBuilt
where
    I: ExactSizeIterator<Item = (usize, &'a FdeRecord)>,
{
    let count = fdes.len();
    if count == 0 {
        return EhFrameBuilt { bytes: Vec::new(), relocs: Vec::new() };
    }
    let mut bytes = Vec::with_capacity(24 + count * 40);
    let mut relocs = Vec::with_capacity(count);

    // Emit standard AArch64 CIE (total 24 bytes = 8-byte aligned).
    let cie_len_pos = bytes.len();
    bytes.extend_from_slice(&0u32.to_le_bytes()); // length placeholder
    bytes.extend_from_slice(&0u32.to_le_bytes()); // CIE_id = 0
    bytes.push(1); // version = 1
    bytes.extend_from_slice(b"zR\0"); // augmentation string
    push_uleb128(&mut bytes, 4); // code_alignment_factor = 4
    bytes.push(0x78); // data_alignment_factor = -8 (SLEB128)
    push_uleb128(&mut bytes, 30); // return_address_register = x30
    push_uleb128(&mut bytes, 1); // augmentation data length = 1
    bytes.push(0x1b); // DW_EH_PE_pcrel | DW_EH_PE_sdata4
    // Initial instructions: DW_CFA_def_cfa(sp=31, 0)
    bytes.push(0x0c);
    push_uleb128(&mut bytes, 31);
    push_uleb128(&mut bytes, 0);
    while bytes.len() % 8 != 0 {
        bytes.push(0x00); // DW_CFA_nop
    }
    let cie_len = (bytes.len() - cie_len_pos - 4) as u32;
    bytes[cie_len_pos..cie_len_pos + 4].copy_from_slice(&cie_len.to_le_bytes());

    // Emit one FDE per procedure.
    for (sec_idx, fde) in fdes {
        let fde_start = bytes.len();
        bytes.extend_from_slice(&0u32.to_le_bytes()); // length placeholder
        let cie_ptr = (fde_start + 4) as u32; // distance back to CIE at offset 0
        bytes.extend_from_slice(&cie_ptr.to_le_bytes());
        let pc_begin_off = bytes.len() as u64;
        bytes.extend_from_slice(&0i32.to_le_bytes()); // patched by R_AARCH64_PREL32
        relocs.push(EhFrameReloc {
            eh_offset: pc_begin_off,
            target_sec_idx: sec_idx,
            addend: fde.start_off as i64,
        });
        bytes.extend_from_slice(&fde.size.to_le_bytes());
        bytes.push(0x00); // augmentation data length = 0

        let mut cur_off = 0u32;
        for op in &fde.ops {
            let op_off = match *op {
                CfiOp::DefCfaOffset { offset_in_fn, .. }
                | CfiOp::Offset { offset_in_fn, .. }
                | CfiOp::RememberState { offset_in_fn }
                | CfiOp::RestoreState { offset_in_fn } => offset_in_fn,
            };
            if op_off > cur_off {
                push_advance(&mut bytes, op_off - cur_off);
                cur_off = op_off;
            }
            match *op {
                CfiOp::DefCfaOffset { cfa_offset, .. } => {
                    bytes.push(0x0e); // DW_CFA_def_cfa_offset
                    push_uleb128(&mut bytes, cfa_offset as u64);
                }
                CfiOp::Offset { reg, signed_offset, .. } => {
                    debug_assert!(signed_offset <= 0 && (signed_offset % 8) == 0);
                    let factored = (-signed_offset / 8) as u64;
                    if reg < 64 {
                        bytes.push(0x80 | (reg as u8)); // DW_CFA_offset
                        push_uleb128(&mut bytes, factored);
                    } else {
                        bytes.push(0x05); // DW_CFA_offset_extended
                        push_uleb128(&mut bytes, reg as u64);
                        push_uleb128(&mut bytes, factored);
                    }
                }
                CfiOp::RememberState { .. } => {
                    bytes.push(0x0a); // DW_CFA_remember_state
                }
                CfiOp::RestoreState { .. } => {
                    bytes.push(0x0b); // DW_CFA_restore_state
                }
            }
        }
        while bytes.len() % 8 != 0 {
            bytes.push(0x00); // DW_CFA_nop
        }
        let fde_len = (bytes.len() - fde_start - 4) as u32;
        bytes[fde_start..fde_start + 4].copy_from_slice(&fde_len.to_le_bytes());
    }

    EhFrameBuilt { bytes, relocs }
}
