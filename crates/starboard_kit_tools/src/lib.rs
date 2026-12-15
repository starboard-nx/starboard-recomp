//! Zero-dependency Rust build-kit & Switch toolchain utilities.

pub mod ctr_extract;
pub mod dev_checks;
pub mod fingerprint;
pub mod jpeg;
pub mod log_tools;
pub mod manifest;
pub mod ninja;
pub mod port_tools;
pub mod release_manifest;
pub mod shader_pack;
pub mod switch_setup;
pub mod ui;
pub mod unwind;
pub mod zip_store;

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("starboard_kit_tools_{tag}_{nanos}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_synthetic_cxi(code: &[u8], exheader: &[u8], romfs: &[u8], icon_rgb565: u16) -> Vec<u8> {
        let mut smdh = vec![0u8; 0x36C0];
        smdh[0..4].copy_from_slice(b"SMDH");
        // English title at offset 0x08 + 1*0x200 = 0x208 (UTF-16LE "Synthetic Test")
        for (i, ch) in "Synthetic Test".encode_utf16().enumerate() {
            smdh[0x208 + i * 2..0x208 + i * 2 + 2].copy_from_slice(&ch.to_le_bytes());
        }
        // Large 48x48 RGB565 icon at offset 0x24C0 (4608 bytes)
        for p in 0..(48 * 48) {
            smdh[0x24C0 + p * 2..0x24C0 + p * 2 + 2].copy_from_slice(&icon_rgb565.to_le_bytes());
        }

        // ExeFS: 0x200 header + .code (512-aligned) + icon (512-aligned)
        let code_aligned = (code.len() + 0x1FF) & !0x1FF;
        let icon_aligned = (smdh.len() + 0x1FF) & !0x1FF;
        let mut exefs = vec![0u8; 0x200 + code_aligned + icon_aligned];
        // Entry 0: ".code"
        exefs[0..5].copy_from_slice(b".code");
        exefs[8..12].copy_from_slice(&0u32.to_le_bytes());
        exefs[12..16].copy_from_slice(&(code.len() as u32).to_le_bytes());
        // Entry 1: "icon"
        exefs[16..20].copy_from_slice(b"icon");
        exefs[24..28].copy_from_slice(&(code_aligned as u32).to_le_bytes());
        exefs[28..32].copy_from_slice(&(smdh.len() as u32).to_le_bytes());
        exefs[0x200..0x200 + code.len()].copy_from_slice(code);
        exefs[0x200 + code_aligned..0x200 + code_aligned + smdh.len()].copy_from_slice(&smdh);

        let exefs_off = 0x200 + 0x800; // after NCCH header + exheader
        let exefs_units = (exefs.len() / 0x200) as u32;
        let romfs_off = exefs_off + exefs.len();
        let romfs_aligned = (romfs.len() + 0x1FF) & !0x1FF;
        let romfs_units = (romfs_aligned / 0x200) as u32;
        let total = romfs_off + romfs_aligned;
        let mut cxi = vec![0u8; total];
        cxi[0x100..0x104].copy_from_slice(b"NCCH");
        cxi[0x104..0x108].copy_from_slice(&((total / 0x200) as u32).to_le_bytes());
        // Title ID (0x108..0x110) = 0x0004000000054000
        cxi[0x108..0x110].copy_from_slice(&0x0004_0000_0005_4000u64.to_le_bytes());
        cxi[0x150..0x15A].copy_from_slice(b"CTR-P-AREE");
        cxi[0x180..0x184].copy_from_slice(&0x400u32.to_le_bytes()); // exheader size
        cxi[0x188 + 5] = 0x02; // Executable flag
        cxi[0x188 + 7] = 0x04; // NoCrypto flag
        cxi[0x1A0..0x1A4].copy_from_slice(&((exefs_off / 0x200) as u32).to_le_bytes());
        cxi[0x1A4..0x1A8].copy_from_slice(&exefs_units.to_le_bytes());
        cxi[0x1B0..0x1B4].copy_from_slice(&((romfs_off / 0x200) as u32).to_le_bytes());
        cxi[0x1B4..0x1B8].copy_from_slice(&romfs_units.to_le_bytes());
        cxi[0x200..0x200 + exheader.len()].copy_from_slice(exheader);
        cxi[exefs_off..exefs_off + exefs.len()].copy_from_slice(&exefs);
        cxi[romfs_off..romfs_off + romfs.len()].copy_from_slice(romfs);
        cxi
    }

    #[test]
    fn extract_synthetic_cxi_and_build_manifest_and_digest() {
        let dir = tmp_dir("cxi_e2e");
        let mut code = vec![0u8; 0x3000];
        code[0..8].copy_from_slice(&[0x1E, 0xFF, 0x2F, 0xE1, 0x00, 0x00, 0xA0, 0xE1]);
        let mut exheader = vec![0u8; 0x800];
        exheader[0x00..0x06].copy_from_slice(b"RedPep");
        // text (0x10), ro (0x20), data (0x30) segments: 1 page each
        exheader[0x10..0x14].copy_from_slice(&0x0010_0000u32.to_le_bytes());
        exheader[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
        exheader[0x18..0x1C].copy_from_slice(&8u32.to_le_bytes());
        exheader[0x1C..0x20].copy_from_slice(&0x4000u32.to_le_bytes()); // stack size
        exheader[0x20..0x24].copy_from_slice(&0x0010_1000u32.to_le_bytes());
        exheader[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        exheader[0x28..0x2C].copy_from_slice(&4u32.to_le_bytes());
        exheader[0x30..0x34].copy_from_slice(&0x0010_2000u32.to_le_bytes());
        exheader[0x34..0x38].copy_from_slice(&1u32.to_le_bytes());
        exheader[0x38..0x3C].copy_from_slice(&4u32.to_le_bytes());
        let mut romfs = vec![0u8; 0x1200];
        romfs[0..4].copy_from_slice(b"IVFC");
        romfs[0x1000..0x1004].copy_from_slice(&0x28u32.to_le_bytes());

        let cxi_bytes = make_synthetic_cxi(&code, &exheader, &romfs, 0xF800);
        let cxi_path = dir.join("game.cxi");
        fs::write(&cxi_path, &cxi_bytes).unwrap();

        let code_sha = starboard_arm32::sha256::sha256_hex(&code);
        let exh_sha = starboard_arm32::sha256::sha256_hex(&exheader);
        assert_eq!(ctr_extract::sha256_file(&cxi_path).unwrap().len(), 64);

        let sup_path = dir.join("supported.json");
        fs::write(
            &sup_path,
            format!(
                r#"{{"versions":[{{"name":"Synthetic Test v0","code_sha256":"{code_sha}","exheader_sha256":"{exh_sha}"}}]}}"#
            ),
        )
        .unwrap();

        let check_msg = ctr_extract::check_only_dump(&cxi_path, &sup_path).unwrap();
        assert!(check_msg.contains("Synthetic Test v0"), "check={check_msg}");

        let out_game = dir.join("game");
        ctr_extract::extract_dump(&cxi_path, &out_game, &sup_path).unwrap();
        assert_eq!(fs::read(out_game.join("code.bin")).unwrap(), code);
        assert_eq!(fs::read(out_game.join("exheader.bin")).unwrap(), exheader);
        assert_eq!(fs::read(out_game.join("title.txt")).unwrap(), b"Synthetic Test");
        let jpg = fs::read(out_game.join("icon.jpg")).unwrap();
        assert_eq!(&jpg[0..2], &[0xFF, 0xD8]);
        assert_eq!(&jpg[jpg.len() - 2..], &[0xFF, 0xD9]);

        // Process manifest (--relative-paths)
        let man_res = manifest::build_process_manifest(
            &out_game.join("exheader.bin"),
            &out_game.join("code.bin"),
            &out_game.join("romfs.bin"),
            Some(&out_game.join("exefs")),
            true,
        )
        .unwrap();
        assert!(man_res.json.contains("\"code_bin_path\": \"code.bin\""));
        assert!(man_res.json.contains("\"romfs_image_path\": \"romfs.bin\""));

        // Generated digest determinism
        let gen_dir = dir.join("gen");
        fs::create_dir_all(&gen_dir).unwrap();
        fs::write(gen_dir.join("sm3dl_whole_aot_generated.h"), b"// hdr\n").unwrap();
        fs::write(gen_dir.join("sm3dl_whole_aot_shard_00.o"), b"OBJ").unwrap();
        let d1 = fingerprint::compute_generated_digest(&gen_dir).unwrap();
        let d2 = fingerprint::compute_generated_digest(&gen_dir).unwrap();
        assert_eq!(d1, d2);
        assert_eq!(d1.len(), 64);

        // FEAT_GCS check rejects MRS x0, GCSPR_EL0 (0xD53B_2520) and accepts NOP (0xD503_201F)
        let bad_elf = unwind::build_synthetic_elf(&[0xD53B_2520], &[]);
        let bad_path = dir.join("bad.elf");
        fs::write(&bad_path, &bad_elf).unwrap();
        assert!(unwind::check_elf_file(&bad_path).is_err());

        let good_elf = unwind::build_synthetic_elf(&[0xD503_201F], &[]);
        let good_path = dir.join("good.elf");
        fs::write(&good_path, &good_elf).unwrap();
        assert!(unwind::check_elf_file(&good_path).is_ok());

        // Universal future-port extraction (--allow-any, no supported.json allowlist).
        let out_any = dir.join("out_any");
        ctr_extract::extract_dump_opt(&cxi_path, &out_any, None).expect("extract_dump_opt any");
        assert!(out_any.join("code.bin").is_file());
        assert!(out_any.join("icon.jpg").is_file());
        // Second call hits the reuse stamp cleanly.
        ctr_extract::extract_dump_opt(&cxi_path, &out_any, None).expect("extract_dump_opt reuse");

        let _ = fs::remove_dir_all(&dir);
    }
}
