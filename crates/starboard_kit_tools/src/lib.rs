//! Zero-dependency Rust build-kit & Switch toolchain utilities.

pub mod ctr_extract;
pub mod dev_checks;
pub mod fingerprint;
pub mod ips;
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

    #[test]
    fn switch_setup_auto_discovers_and_reverts_code_ips_patch() {
        let dir = tmp_dir("ips_e2e");
        // Single ARM32 function at 0x00100000: MOV R0, #0; BX LR
        let mut code = vec![0u8; 0x3000];
        code[0..4].copy_from_slice(&0xE3A0_0000u32.to_le_bytes()); // MOV R0, #0
        code[4..8].copy_from_slice(&0xE12F_FF1Eu32.to_le_bytes()); // BX LR

        let mut exheader = vec![0u8; 0x800];
        exheader[0x00..0x06].copy_from_slice(b"Demo3D");
        exheader[0x10..0x14].copy_from_slice(&0x0010_0000u32.to_le_bytes());
        exheader[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
        exheader[0x18..0x1C].copy_from_slice(&8u32.to_le_bytes());
        exheader[0x1C..0x20].copy_from_slice(&0x4000u32.to_le_bytes());
        exheader[0x20..0x24].copy_from_slice(&0x0010_1000u32.to_le_bytes());
        exheader[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        exheader[0x28..0x2C].copy_from_slice(&4u32.to_le_bytes());
        exheader[0x30..0x34].copy_from_slice(&0x0010_2000u32.to_le_bytes());
        exheader[0x34..0x38].copy_from_slice(&1u32.to_le_bytes());
        exheader[0x38..0x3C].copy_from_slice(&4u32.to_le_bytes());
        // Access control program ID at 0x200: 0x0004000000054000
        exheader[0x200..0x208].copy_from_slice(&0x0004_0000_0005_4000u64.to_le_bytes());

        let mut romfs = vec![0u8; 0x1200];
        romfs[0..4].copy_from_slice(b"IVFC");
        romfs[0x1000..0x1004].copy_from_slice(&0x28u32.to_le_bytes());

        let cxi_path = dir.join("game.cxi");
        fs::write(&cxi_path, make_synthetic_cxi(&code, &exheader, &romfs, 0x07E0)).unwrap();

        let code_sha = starboard_arm32::sha256::sha256_hex(&code);
        let exh_sha = starboard_arm32::sha256::sha256_hex(&exheader);
        let game_cfg_path = dir.join("starboard-game.json");
        fs::write(
            &game_cfg_path,
            format!(
                r#"{{
  "slug": "demo",
  "display_name": "Demo Game",
  "sd_dir": "switch/demo",
  "nro_name": "demo.nro",
  "plugin_name": "demo_title_aot.so",
  "process_manifest_name": "demo_process_manifest.json",
  "supported_versions": [
    {{"name": "Demo v0", "code_sha256": "{code_sha}", "exheader_sha256": "{exh_sha}"}}
  ],
  "default_config": {{}}
}}"#
            ),
        )
        .unwrap();

        let sd_root = dir.join("sd");
        let run_once = || {
            switch_setup::run_switch_setup(&switch_setup::SwitchSetupOptions {
                dump_path: cxi_path.clone(),
                nro_path: None,
                out_sd_root: sd_root.clone(),
                game_config_path: Some(game_cfg_path.clone()),
                supported_path: None,
                ips_patch_path: None,
                allow_any: false,
                jobs: 1,
                sample_profile: false,
                version_override: Some("0.2.0".to_string()),
                shader_pack_tool: None,
                skip_shaders: true,
            })
        };

        // 1. Unpatched run
        let s1 = run_once().expect("unpatched setup");
        assert_eq!(s1.ips_patch_applied, None);
        let code_out = sd_root.join("switch/demo/game/code.bin");
        assert_eq!(&fs::read(&code_out).unwrap()[0..4], &0xE3A0_0000u32.to_le_bytes());
        let plugin_unpatched = fs::read(&s1.plugin_path).unwrap();

        // 2. Drop <TITLE_ID>.ips next to game.cxi: patch MOV R0, #0 -> MOV R0, #42
        let ips_path = dir.join("0004000000054000.ips");
        let mut ips = Vec::new();
        ips.extend_from_slice(b"PATCH");
        ips.extend_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x04]);
        ips.extend_from_slice(&0xE3A0_002Au32.to_le_bytes()); // MOV R0, #42
        ips.extend_from_slice(b"EOF");
        fs::write(&ips_path, &ips).unwrap();

        let s2 = run_once().expect("patched setup");
        assert_eq!(s2.ips_patch_applied, Some(("0004000000054000.ips".to_string(), 1)));
        assert_eq!(&fs::read(&code_out).unwrap()[0..4], &0xE3A0_002Au32.to_le_bytes());
        let plugin_patched = fs::read(&s2.plugin_path).unwrap();
        assert_ne!(plugin_patched, plugin_unpatched, "patched AOT plugin must reflect IPS edit");
        let build_info = fs::read_to_string(sd_root.join("switch/demo/logs/build-info.txt")).unwrap();
        assert!(build_info.contains("code patch: 0004000000054000.ips (IPS, 1 records, 4 bytes"), "{build_info}");

        // 3. Remove the IPS file and re-run: must cleanly restore unpatched code.bin & plugin.
        fs::remove_file(&ips_path).unwrap();
        let s3 = run_once().expect("reverted setup");
        assert_eq!(s3.ips_patch_applied, None);
        assert_eq!(&fs::read(&code_out).unwrap()[0..4], &0xE3A0_0000u32.to_le_bytes());
        assert_eq!(fs::read(&s3.plugin_path).unwrap(), plugin_unpatched);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn repo_contains_no_private_or_third_party_title_references() {
        fn fnv1a64(s: &str) -> u64 {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for b in s.as_bytes() {
                h ^= u64::from(*b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            h
        }

        // Opaque FNV-1a 64-bit hashes of restricted non-public or unrelated
        // third-party title identifiers so public CI catches accidental leaks
        // without embedding those identifiers in source.
        const FORBIDDEN_TOKEN_HASHES: &[u64] = &[
            0x0715_4e48_176b_5fff,
            0x07fb_1a19_175c_197a,
            0x2357_49b2_b3b7_57fd,
            0x25c8_940c_26ae_5fa1,
            0x3584_da06_7aa3_89eb,
            0x3683_b85f_5920_0f5a,
            0x4fe0_c268_b1ab_9cb2,
            0x70bd_346c_ef3c_36f9,
            0x729c_e5e4_56b1_9270,
            0x7747_7549_ef92_ba0e,
            0x7bb3_20e4_5bf5_f63b,
            0x8167_359c_2c49_17d9,
            0x8167_489c_2c49_3822,
            0x8167_4b9c_2c49_3d3b,
            0x8490_5e83_aad1_ee23,
            0xb043_190f_371f_b6d0,
            0xb959_540f_3c64_1a9b,
            0xc496_6531_4a5f_254b,
            0xc708_2dfc_d304_e686,
            0xccb8_81cb_06ce_59c4,
            0xd22f_e8a2_a31d_33e4,
            0xd233_e8a2_a321_1cbb,
            0xe647_f2cb_1529_83e5,
            0xe731_d55c_dda9_f4b2,
            0xedbe_d60f_5a30_415d,
            0xfaa9_dea3_0052_3f3c,
        ];
        const FORBIDDEN_BIGRAM_HASHES: &[u64] = &[
            0x56f8_8c61_d675_87ec,
            0x5e9f_3da1_23ad_c297,
            0x74bd_ba6b_64dc_53c1,
            0x9b29_cdd5_5ce8_a438,
            0xae73_4664_7c55_fdf6,
            0xb962_3099_00d0_870a,
            0xdc7b_32d1_e804_8805,
            0xeb0e_a94c_42dc_07ab,
        ];

        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        assert!(
            repo_root.join("Cargo.toml").is_file(),
            "unexpected repo root: {}",
            repo_root.display()
        );

        let mut stack = vec![repo_root.clone()];
        let mut violations = Vec::new();
        while let Some(dir) = stack.pop() {
            let entries = fs::read_dir(&dir)
                .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()));
            for entry in entries {
                let entry = entry.expect("dir entry");
                let path = entry.path();
                let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if name == ".git" || name == "target" {
                    continue;
                }
                if path.is_dir() {
                    stack.push(path);
                    continue;
                }
                if !path.is_file() {
                    continue;
                }
                let Ok(bytes) = fs::read(&path) else {
                    continue;
                };
                let Ok(text) = std::str::from_utf8(&bytes) else {
                    continue;
                };
                let rel = path
                    .strip_prefix(&repo_root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .into_owned();

                // Tokenise words (splitting underscores, punctuation, and CamelCase boundaries).
                let mut words: Vec<String> = Vec::new();
                let mut cur = String::new();
                let mut prev_lower = false;
                for ch in text.chars() {
                    if ch.is_ascii_alphanumeric() {
                        if prev_lower && ch.is_ascii_uppercase() && !cur.is_empty() {
                            words.push(std::mem::take(&mut cur));
                        }
                        prev_lower = ch.is_ascii_lowercase();
                        cur.push(ch.to_ascii_lowercase());
                    } else {
                        if !cur.is_empty() {
                            words.push(std::mem::take(&mut cur));
                        }
                        prev_lower = false;
                    }
                }
                if !cur.is_empty() {
                    words.push(cur);
                }
                for w in &words {
                    let trimmed = w.strip_prefix("0x").unwrap_or(w.as_str());
                    if FORBIDDEN_TOKEN_HASHES.binary_search(&fnv1a64(w)).is_ok()
                        || (trimmed != w
                            && FORBIDDEN_TOKEN_HASHES
                                .binary_search(&fnv1a64(trimmed))
                                .is_ok())
                    {
                        violations.push(format!("{rel}: matched restricted identifier token"));
                    }
                }
                for pair in words.windows(2) {
                    let bigram = format!("{} {}", pair[0], pair[1]);
                    if FORBIDDEN_BIGRAM_HASHES
                        .binary_search(&fnv1a64(&bigram))
                        .is_ok()
                    {
                        violations.push(format!("{rel}: matched restricted identifier phrase"));
                    }
                }
                // Also inspect underscore-stripped hex runs for 16-digit title IDs.
                let mut hex_run = String::new();
                for ch in text.chars() {
                    if ch.is_ascii_hexdigit() {
                        hex_run.push(ch.to_ascii_lowercase());
                    } else if ch == '_' {
                        continue;
                    } else {
                        if hex_run.len() == 16
                            && FORBIDDEN_TOKEN_HASHES
                                .binary_search(&fnv1a64(&hex_run))
                                .is_ok()
                        {
                            violations.push(format!("{rel}: matched restricted 64-bit title ID"));
                        }
                        hex_run.clear();
                    }
                }
                if hex_run.len() == 16
                    && FORBIDDEN_TOKEN_HASHES
                        .binary_search(&fnv1a64(&hex_run))
                        .is_ok()
                {
                    violations.push(format!("{rel}: matched restricted 64-bit title ID"));
                }
            }
        }
        assert!(
            violations.is_empty(),
            "restricted third-party or non-public title references detected:\n{}",
            violations.join("\n")
        );
    }
}
