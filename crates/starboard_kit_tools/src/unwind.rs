//! Strip / verify ARMv9.4 FEAT_GCS instructions (`mrs *, gcspr_el0`, `gcspopm`)
//! in devkitA64 ELF64 AArch64 objects and linked executables.
//!
//! Bit-for-bit replacement for `port/patch-switch-libgcc-unwind.py` (B46).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const EM_AARCH64: u16 = 183;
const SHT_PROGBITS: u32 = 1;
const SHF_EXECINSTR: u64 = 0x4;

pub const INSN_NOP: u32 = 0xD503_201F;
pub const INSN_CHKFEAT_X16: u32 = 0xD503_251F;
pub const MASK_GCSPR_MRS: u32 = 0xFFFF_FFE0;
pub const MATCH_GCSPR_MRS: u32 = 0xD53B_2520;
pub const MASK_GCSPOPM: u32 = 0xFFFF_FFE0;
pub const MATCH_GCSPOPM: u32 = 0xD52B_7720;
pub const CHKFEAT_GUARD_WINDOW: usize = 16;

#[inline]
fn read_u16(data: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([data[off], data[off + 1]])
}

#[inline]
fn read_u32(data: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

#[inline]
fn read_u64(data: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        data[off],
        data[off + 1],
        data[off + 2],
        data[off + 3],
        data[off + 4],
        data[off + 5],
        data[off + 6],
        data[off + 7],
    ])
}

pub fn iter_exec_sections(data: &[u8]) -> Result<Vec<(usize, usize)>, String> {
    if data.len() < 64 || data[0..4] != ELF_MAGIC {
        return Err("not an ELF file".into());
    }
    if data[4] != ELFCLASS64 || data[5] != ELFDATA2LSB {
        return Err("expected ELF64 little-endian object".into());
    }
    let e_machine = read_u16(data, 18);
    if e_machine != EM_AARCH64 {
        return Err(format!("expected EM_AARCH64 (183), got {e_machine}"));
    }
    let e_shoff = read_u64(data, 40) as usize;
    let e_shentsize = read_u16(data, 58) as usize;
    let e_shnum = read_u16(data, 60) as usize;
    if e_shoff == 0 || e_shnum == 0 || e_shentsize < 64 {
        return Err("ELF has no section header table".into());
    }

    let mut sections = Vec::new();
    for i in 0..e_shnum {
        let sh_at = e_shoff
            .checked_add(i.checked_mul(e_shentsize).ok_or("section offset overflow")?)
            .ok_or("section offset overflow")?;
        if sh_at + 64 > data.len() {
            return Err("truncated ELF section header table".into());
        }
        let sh_type = read_u32(data, sh_at + 4);
        let sh_flags = read_u64(data, sh_at + 8);
        let sh_offset = read_u64(data, sh_at + 24) as usize;
        let sh_size = read_u64(data, sh_at + 32) as usize;
        if sh_type == SHT_PROGBITS && (sh_flags & SHF_EXECINSTR) != 0 && sh_size > 0 {
            let end = sh_offset.checked_add(sh_size).ok_or("section bounds overflow")?;
            if (sh_size & 3) != 0 || end > data.len() {
                return Err(format!("invalid executable section bounds at index {i}"));
            }
            sections.push((sh_offset, sh_size));
        }
    }
    Ok(sections)
}

/// Count `(mrs *, gcspr_el0, gcspopm)` in all executable sections of an ELF64 AArch64 binary.
pub fn count_elf_gcs_instructions(data: &[u8]) -> Result<(usize, usize), String> {
    let sections = iter_exec_sections(data)?;
    let mut mrs_count = 0usize;
    let mut popm_count = 0usize;
    for (sh_offset, sh_size) in sections {
        let slice = &data[sh_offset..sh_offset + sh_size];
        for chunk in slice.as_chunks::<4>().0 {
            let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let masked = word & MASK_GCSPR_MRS;
            if masked == MATCH_GCSPR_MRS {
                mrs_count += 1;
            } else if masked == MATCH_GCSPOPM {
                popm_count += 1;
            }
        }
    }
    Ok((mrs_count, popm_count))
}

/// Patch `chkfeat`-guarded `mrs *, gcspr_el0` and `gcspopm` instructions to `NOP`.
pub fn patch_elf_gcs_instructions(data: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
    let sections = iter_exec_sections(data)?;
    let mut buf = data.to_vec();
    let mut mrs_count = 0usize;
    let mut popm_count = 0usize;
    for (sh_offset, sh_size) in sections {
        let mut chkfeat_age = CHKFEAT_GUARD_WINDOW + 1;
        let mut off = sh_offset;
        let end = sh_offset + sh_size;
        while off < end {
            let word = read_u32(&buf, off);
            if word == INSN_CHKFEAT_X16 {
                chkfeat_age = 0;
                off += 4;
                continue;
            }
            let is_mrs = (word & MASK_GCSPR_MRS) == MATCH_GCSPR_MRS;
            let is_popm = (word & MASK_GCSPOPM) == MATCH_GCSPOPM;
            if is_mrs || is_popm {
                if chkfeat_age > CHKFEAT_GUARD_WINDOW {
                    let kind = if is_mrs { "mrs *, gcspr_el0" } else { "gcspopm" };
                    return Err(format!(
                        "refusing to patch unguarded {kind} (0x{word:08x}) at file offset 0x{off:x}"
                    ));
                }
                buf[off..off + 4].copy_from_slice(&INSN_NOP.to_le_bytes());
                if is_mrs {
                    mrs_count += 1;
                } else {
                    popm_count += 1;
                }
            }
            if chkfeat_age <= CHKFEAT_GUARD_WINDOW {
                chkfeat_age += 1;
            }
            off += 4;
        }
    }
    Ok((buf, mrs_count, popm_count))
}

pub fn check_elf_file(path: &Path) -> Result<(), String> {
    let data = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let (mrs_n, popm_n) = count_elf_gcs_instructions(&data)?;
    if mrs_n != 0 || popm_n != 0 {
        return Err(format!(
            "FAIL: {} still contains {mrs_n} gcspr_el0 MRS and {popm_n} gcspopm",
            path.display()
        ));
    }
    println!("ok: {} has 0 gcspr_el0 MRS and 0 gcspopm", path.display());
    Ok(())
}

pub fn resolve_libgcc(compiler: &str, extra_flags: &[String]) -> Result<PathBuf, String> {
    let out = Command::new(compiler)
        .args(extra_flags)
        .arg("-print-libgcc-file-name")
        .output()
        .map_err(|e| format!("failed to run {compiler}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "{compiler} -print-libgcc-file-name failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let path = PathBuf::from(&s);
    if !path.is_file() {
        return Err(format!("libgcc not found at {}", path.display()));
    }
    Ok(path)
}

pub fn extract_ar_member(ar_tool: &str, archive: &Path, member: &str) -> Result<Vec<u8>, String> {
    let out = Command::new(ar_tool)
        .arg("p")
        .arg(archive)
        .arg(member)
        .output()
        .map_err(|e| format!("failed to run {ar_tool}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "{ar_tool} p {} {member} failed: {}",
            archive.display(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    if out.stdout.is_empty() {
        return Err(format!("member {member} not found in {}", archive.display()));
    }
    Ok(out.stdout)
}

pub fn write_if_changed(target: &Path, content: &[u8]) -> Result<(), String> {
    if let Some(parent) = target.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    if let Ok(existing) = fs::read(target) {
        if existing == content {
            return Ok(());
        }
    }
    let tmp = target.with_extension(format!("tmp.{}", std::process::id()));
    fs::write(&tmp, content).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o644));
    }
    fs::rename(&tmp, target).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), target.display())
    })
}

pub fn build_synthetic_elf(text_words: &[u32], rodata_words: &[u32]) -> Vec<u8> {
    let mut text_bytes = Vec::with_capacity(text_words.len() * 4);
    for &w in text_words {
        text_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let mut rodata_bytes = Vec::with_capacity(rodata_words.len() * 4);
    for &w in rodata_words {
        rodata_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let text_off = 64u64;
    let rodata_off = text_off + text_bytes.len() as u64;
    let shoff = rodata_off + rodata_bytes.len() as u64;

    let mut ehdr = [0u8; 64];
    ehdr[0..4].copy_from_slice(&ELF_MAGIC);
    ehdr[4] = ELFCLASS64;
    ehdr[5] = ELFDATA2LSB;
    ehdr[6] = 1;
    ehdr[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
    ehdr[18..20].copy_from_slice(&EM_AARCH64.to_le_bytes());
    ehdr[20..24].copy_from_slice(&1u32.to_le_bytes());
    ehdr[40..48].copy_from_slice(&shoff.to_le_bytes());
    ehdr[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    ehdr[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    ehdr[60..62].copy_from_slice(&3u16.to_le_bytes()); // e_shnum

    let make_shdr = |sh_flags: u64, sh_offset: u64, sh_size: u64| -> [u8; 64] {
        let mut s = [0u8; 64];
        s[4..8].copy_from_slice(&SHT_PROGBITS.to_le_bytes());
        s[8..16].copy_from_slice(&sh_flags.to_le_bytes());
        s[24..32].copy_from_slice(&sh_offset.to_le_bytes());
        s[32..40].copy_from_slice(&sh_size.to_le_bytes());
        s[48..56].copy_from_slice(&4u64.to_le_bytes());
        s
    };

    let mut out = Vec::with_capacity(shoff as usize + 192);
    out.extend_from_slice(&ehdr);
    out.extend_from_slice(&text_bytes);
    out.extend_from_slice(&rodata_bytes);
    out.extend_from_slice(&[0u8; 64]);
    out.extend_from_slice(&make_shdr(SHF_EXECINSTR | 0x2, text_off, text_bytes.len() as u64));
    out.extend_from_slice(&make_shdr(0x2, rodata_off, rodata_bytes.len() as u64));
    out
}

pub fn run_self_test() -> Result<(), String> {
    let guarded_text = [
        0xD280_0030,
        INSN_CHKFEAT_X16,
        0xB500_00D0,
        0xD53B_2521,
        0xD52B_773F,
        0xD65F_03C0,
    ];
    let rodata = [0xD53B_2521, 0xD52B_773F];
    let elf = build_synthetic_elf(&guarded_text, &rodata);
    let (patched, mrs_n, popm_n) = patch_elf_gcs_instructions(&elf)?;
    if mrs_n != 1 || popm_n != 1 {
        return Err(format!("expected (1,1), got ({mrs_n},{popm_n})"));
    }
    let (rem_mrs, rem_popm) = count_elf_gcs_instructions(&patched)?;
    if rem_mrs != 0 || rem_popm != 0 {
        return Err(format!("expected (0,0) after patch, got ({rem_mrs},{rem_popm})"));
    }
    let ro_off = 64 + guarded_text.len() * 4;
    if patched[ro_off..ro_off + 8] != elf[ro_off..ro_off + 8] {
        return Err("rodata must stay untouched".into());
    }

    let clean_elf = build_synthetic_elf(&[0xD503_201F, 0xD65F_03C0], &rodata);
    let (clean_out, c_mrs, c_popm) = patch_elf_gcs_instructions(&clean_elf)?;
    if c_mrs != 0 || c_popm != 0 || clean_out != clean_elf {
        return Err("clean object modified".into());
    }

    let unguarded = build_synthetic_elf(&[0xD503_201F, 0xD53B_2521, 0xD65F_03C0], &[]);
    if patch_elf_gcs_instructions(&unguarded).is_ok() {
        return Err("expected error on unguarded mrs gcspr_el0".into());
    }

    let mut decoys = vec![
        0x3B25_2100,
        0x0000_00D5,
        0xD53B_2500,
        0xD53B_2540,
        0xD52B_7700,
    ];
    for rt in 0..32u32 {
        decoys.push(MATCH_GCSPR_MRS | rt);
    }
    for rt in 0..32u32 {
        decoys.push(MATCH_GCSPOPM | rt);
    }
    let decoy_elf = build_synthetic_elf(&decoys, &rodata);
    let (d_mrs, d_popm) = count_elf_gcs_instructions(&decoy_elf)?;
    if d_mrs != 32 || d_popm != 32 {
        return Err(format!("expected (32,32), got ({d_mrs},{d_popm})"));
    }
    println!("patch-switch-libgcc-unwind: self-test ok");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unwind_self_test_passes() {
        run_self_test().unwrap();
    }
}
