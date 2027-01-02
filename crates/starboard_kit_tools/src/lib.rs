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
pub mod sevenz_read;
pub mod shader_pack;
pub mod switch_setup;
pub mod ui;
pub mod unwind;
pub mod zip_read;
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
                extra_patch_search_dirs: Vec::new(),
                dual_payload: false,
                allow_any: false,
                jobs: 1,
                sample_profile: false,
                version_override: Some("0.2.0".to_string()),
                shader_pack_tool: None,
                extra_fragment_states_path: None,
                skip_shaders: true,
                compress_plugin: true,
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

    fn build_bps1_patch(src: &[u8], dst: &[u8]) -> Vec<u8> {
        fn push_vlq(out: &mut Vec<u8>, mut v: usize) {
            loop {
                let x = (v & 0x7F) as u8;
                v >>= 7;
                if v == 0 {
                    out.push(x | 0x80);
                    break;
                }
                out.push(x);
                v -= 1;
            }
        }
        let mut patch = b"BPS1".to_vec();
        push_vlq(&mut patch, src.len());
        push_vlq(&mut patch, dst.len());
        push_vlq(&mut patch, 0);
        push_vlq(&mut patch, ((dst.len() - 1) << 2) | 1);
        patch.extend_from_slice(dst);
        patch.extend_from_slice(&zip_store::crc32_ieee(src).to_le_bytes());
        patch.extend_from_slice(&zip_store::crc32_ieee(dst).to_le_bytes());
        let pcrc = zip_store::crc32_ieee(&patch);
        patch.extend_from_slice(&pcrc.to_le_bytes());
        patch
    }

    fn make_demo_code_and_exheader() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        // Single ARM32 function at 0x00100000: MOV R0, #0; BX LR
        let mut code = vec![0u8; 0x3000];
        code[0..4].copy_from_slice(&0xE3A0_0000u32.to_le_bytes());
        code[4..8].copy_from_slice(&0xE12F_FF1Eu32.to_le_bytes());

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
        exheader[0x3C..0x40].copy_from_slice(&0x4000u32.to_le_bytes()); // bss
        exheader[0x200..0x208].copy_from_slice(&0x0004_0000_0005_4000u64.to_le_bytes());

        let mut romfs = vec![0u8; 0x1200];
        romfs[0..4].copy_from_slice(b"IVFC");
        romfs[0x1000..0x1004].copy_from_slice(&0x28u32.to_le_bytes());
        (code, exheader, romfs)
    }

    fn write_demo_game_config(path: &std::path::Path, code: &[u8], exheader: &[u8]) {
        let code_sha = starboard_arm32::sha256::sha256_hex(code);
        let exh_sha = starboard_arm32::sha256::sha256_hex(exheader);
        fs::write(
            path,
            format!(
                r#"{{
  "slug": "demo",
  "display_name": "Demo Game",
  "sd_dir": "switch/demo",
  "nro_name": "demo.nro",
  "plugin_name": "demo_title_aot.so",
  "process_manifest_name": "demo_process_manifest.json",
  "supported_versions": [
    {{"name": "Demo v1.1", "code_sha256": "{code_sha}", "exheader_sha256": "{exh_sha}"}}
  ],
  "default_config": {{}}
}}"#
            ),
        )
        .unwrap();
    }

    #[test]
    fn switch_setup_dual_payload_from_zip_keeps_vanilla_intact_and_stages_patch_slot() {
        let dir = tmp_dir("dual_payload_zip");
        let (code, exheader, romfs) = make_demo_code_and_exheader();

        let cxi_path = dir.join("game.cxi");
        fs::write(&cxi_path, make_synthetic_cxi(&code, &exheader, &romfs, 0x07E0)).unwrap();
        let game_cfg_path = dir.join("starboard-game.json");
        write_demo_game_config(&game_cfg_path, &code, &exheader);

        // Create a patched code image that changes MOV R0, #0 -> MOV R0, #42 AND
        // appends a non-page-aligned extended payload to verify page-aligned padding.
        let mut patched_code = code.clone();
        patched_code[0..4].copy_from_slice(&0xE3A0_002Au32.to_le_bytes());
        patched_code.resize(0x3200, 0);
        patched_code[0x3000..0x3004].copy_from_slice(&0xE3A0_0007u32.to_le_bytes());
        patched_code[0x3004..0x3008].copy_from_slice(&0xE12F_FF1Eu32.to_le_bytes());

        // Companion ExHeader with another region's Title ID (must NOT overwrite dump's Title ID).
        let mut comp_exheader = exheader.clone();
        comp_exheader[0x34..0x38].copy_from_slice(&2u32.to_le_bytes());
        comp_exheader[0x38..0x3C].copy_from_slice(&0x1200u32.to_le_bytes());
        comp_exheader[0x3C..0x40].copy_from_slice(&0x3000u32.to_le_bytes());
        comp_exheader[0x200..0x208].copy_from_slice(&0x0004_0000_0009_9900u64.to_le_bytes());

        let mut wrong_rev_code = code.clone();
        wrong_rev_code[0x10] = 0xFF;
        let bps_v100 = build_bps1_patch(&wrong_rev_code, &patched_code);
        let bps_v110 = build_bps1_patch(&code, &patched_code);
        let bps_sha = starboard_arm32::sha256::sha256_hex(&bps_v110);

        let tool_dir = dir.join("tool");
        fs::create_dir_all(&tool_dir).unwrap();
        // Decoy ROM zip sitting right next to the tool must be ignored.
        let rom_zip = zip_store::build_store_zip(&[("game.3ds", b"NOT_A_PATCH")]);
        fs::write(tool_dir.join("DemoGame.3ds.zip"), &rom_zip).unwrap();

        // Multi-revision HD HUD code patch zip next to the tool.
        let patch_zip = zip_store::build_store_zip(&[
            ("v100/3ds/code.bps", &bps_v100),
            ("v110/3ds/code.bps", &bps_v110),
            ("v110/3ds/exheader.bin", &comp_exheader),
            ("layout/hud_overlay.bin", b"OVERLAY_DATA_V1"),
        ]);
        let patch_zip_path = tool_dir.join("example_patch_v1.5_plus_hd_hud.zip");
        fs::write(&patch_zip_path, &patch_zip).unwrap();

        let sd_root = dir.join("sd");
        let run_dual = || {
            switch_setup::run_switch_setup(&switch_setup::SwitchSetupOptions {
                dump_path: cxi_path.clone(),
                nro_path: None,
                out_sd_root: sd_root.clone(),
                game_config_path: Some(game_cfg_path.clone()),
                supported_path: None,
                ips_patch_path: None,
                extra_patch_search_dirs: vec![tool_dir.clone()],
                dual_payload: true,
                allow_any: false,
                jobs: 1,
                sample_profile: false,
                version_override: Some("0.3.0".to_string()),
                shader_pack_tool: None,
                extra_fragment_states_path: None,
                skip_shaders: true,
                compress_plugin: true,
            })
        };

        let s1 = run_dual().expect("dual-payload setup from zip");
        let game_dir = sd_root.join("switch/demo/game");
        let slot_dir = game_dir.join("patches/code_patch");

        // Vanilla game/ payload must stay 100% untouched.
        assert_eq!(fs::read(game_dir.join("code.bin")).unwrap(), code);
        assert_eq!(fs::read(game_dir.join("exheader.bin")).unwrap(), exheader);
        let vanilla_manifest = fs::read_to_string(game_dir.join("demo_process_manifest.json")).unwrap();
        assert!(vanilla_manifest.contains("\"code_bin_path\": \"code.bin\""), "{vanilla_manifest}");
        assert!(vanilla_manifest.contains("\"romfs_image_path\": \"romfs.bin\""), "{vanilla_manifest}");
        let vanilla_plugin = fs::read(&s1.plugin_path).unwrap();

        // Side-by-side patched slot must be complete and distinct from vanilla.
        assert_eq!(s1.code_patch_slot_dir.as_deref(), Some(slot_dir.as_path()));
        assert_eq!(s1.code_patch_name.as_deref(), Some("example_patch_v1.5_plus_hd_hud"));
        assert_eq!(s1.code_patch_variant.as_deref(), Some("hd_hud"));
        assert_eq!(s1.code_patch_romfs_files, 1);

        let slot_code = fs::read(slot_dir.join("code.bin")).unwrap();
        assert_eq!(&slot_code[0..4], &0xE3A0_002Au32.to_le_bytes());
        assert_eq!(slot_code.len(), 0x4000, "patched code.bin must be page-aligned to ExHeader total");

        let slot_exh = fs::read(slot_dir.join("exheader.bin")).unwrap();
        assert_eq!(
            u64::from_le_bytes(slot_exh[0x200..0x208].try_into().unwrap()),
            0x0004_0000_0005_4000u64,
            "dump Title ID must be preserved"
        );
        assert_eq!(u32::from_le_bytes(slot_exh[0x34..0x38].try_into().unwrap()), 2);

        let slot_plugin = fs::read(slot_dir.join("demo_title_aot.so")).unwrap();
        assert_ne!(slot_plugin, vanilla_plugin, "patched AOT plugin must differ from vanilla");

        let slot_manifest = fs::read_to_string(slot_dir.join("demo_process_manifest.json")).unwrap();
        assert!(slot_manifest.contains("\"code_bin_path\": \"code.bin\""), "{slot_manifest}");
        assert!(slot_manifest.contains("\"exheader_path\": \"exheader.bin\""), "{slot_manifest}");
        assert!(slot_manifest.contains("\"romfs_image_path\": \"../../romfs.bin\""), "{slot_manifest}");
        assert!(slot_manifest.contains("\"exefs_directory\": \"../../exefs\""), "{slot_manifest}");

        assert_eq!(
            fs::read(slot_dir.join("romfs/layout/hud_overlay.bin")).unwrap(),
            b"OVERLAY_DATA_V1"
        );

        let patch_json = fs::read_to_string(slot_dir.join("patch.json")).unwrap();
        assert!(patch_json.contains("\"name\": \"example_patch_v1.5_plus_hd_hud\""), "{patch_json}");
        assert!(patch_json.contains("\"patch_file\": \"v110/3ds/code.bps\""), "{patch_json}");
        assert!(patch_json.contains(&format!("\"ips_sha256\": \"{bps_sha}\"")), "{patch_json}");
        assert!(patch_json.contains("\"variant\": \"hd_hud\""), "{patch_json}");
        assert!(patch_json.contains("\"has_romfs\": true"), "{patch_json}");

        // config/code_patch_enabled is defaulted to 1 when unset, and preserved if user flips it.
        let toggle_cfg = sd_root.join("switch/demo/config/code_patch_enabled");
        assert_eq!(fs::read_to_string(&toggle_cfg).unwrap(), "1\n");
        fs::write(&toggle_cfg, b"0\n").unwrap();

        let _s2 = run_dual().expect("re-run preserves user code_patch_enabled=0");
        assert_eq!(fs::read_to_string(&toggle_cfg).unwrap(), "0\n");

        // Removing the patch zip and re-running full setup removes the stale patch slot cleanly.
        fs::remove_file(&patch_zip_path).unwrap();
        let s3 = run_dual().expect("vanilla re-run clears patch slot");
        assert_eq!(s3.code_patch_slot_dir, None);
        assert!(!slot_dir.exists());
        assert_eq!(fs::read(game_dir.join("code.bin")).unwrap(), code);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn switch_setup_existing_install_fast_path_adds_patch_without_rom_and_preserves_user_files() {
        let dir = tmp_dir("fast_patch_existing");
        let (code, exheader, romfs) = make_demo_code_and_exheader();

        let cxi_path = dir.join("game.cxi");
        fs::write(&cxi_path, make_synthetic_cxi(&code, &exheader, &romfs, 0x07E0)).unwrap();
        let game_cfg_path = dir.join("starboard-game.json");
        write_demo_game_config(&game_cfg_path, &code, &exheader);

        let sd_root = dir.join("sd");
        let base_summary = switch_setup::run_switch_setup(&switch_setup::SwitchSetupOptions {
            dump_path: cxi_path.clone(),
            nro_path: None,
            out_sd_root: sd_root.clone(),
            game_config_path: Some(game_cfg_path.clone()),
            supported_path: None,
            ips_patch_path: None,
            extra_patch_search_dirs: Vec::new(),
            dual_payload: true,
            allow_any: false,
            jobs: 1,
            sample_profile: false,
            version_override: Some("0.3.0".to_string()),
            shader_pack_tool: None,
            extra_fragment_states_path: None,
            skip_shaders: true,
            compress_plugin: true,
        })
        .expect("initial vanilla install");

        // Delete the .cxi ROM completely to simulate a user who no longer has their dump!
        fs::remove_file(&cxi_path).unwrap();

        let install_dir = sd_root.join("switch/demo");
        let game_dir = install_dir.join("game");
        let save_file = install_dir.join("savedata/GameData.bin");
        let tex_file = install_dir.join("textures/custom.dds");
        let shader_file = install_dir.join("shadercache/shaders.dkp");
        fs::create_dir_all(tex_file.parent().unwrap()).unwrap();
        fs::write(&save_file, b"PLAYER_SAVE_BYTES").unwrap();
        fs::write(&tex_file, b"HD_TEX_PACK_BYTES").unwrap();
        fs::write(&shader_file, b"PRECOMPILED_SHADERS").unwrap();

        let orig_romfs = fs::read(game_dir.join("romfs.bin")).unwrap();
        let orig_vanilla_plugin = fs::read(&base_summary.plugin_path).unwrap();

        // Verify find_existing_switch_install locates the existing SD tree automatically.
        let cfg = switch_setup::resolve_game_config(Some(&game_cfg_path)).unwrap();
        let found = switch_setup::find_existing_switch_install(None, &dir, None, false, &cfg)
            .expect("must find existing Switch install");
        assert_eq!(found.1, install_dir);

        // 1. Place an HD HUD patch .zip inside `<sd_root>/switch/demo/` and run fast patch-add!
        let mut patched_code = code.clone();
        patched_code[0..4].copy_from_slice(&0xE3A0_002Au32.to_le_bytes());
        let bps = build_bps1_patch(&code, &patched_code);
        let zip_hd = zip_store::build_store_zip(&[
            ("v110/3ds/code.bps", &bps),
            ("romfs/layout/hud_overlay.bin", b"HD_HUD_V2"),
        ]);
        let zip_hd_path = install_dir.join("example_mod_v2_plus_hd_hud.zip");
        fs::write(&zip_hd_path, &zip_hd).unwrap();

        let s_hd = switch_setup::run_switch_patch_install(&switch_setup::SwitchPatchInstallOptions {
            install_dir: install_dir.clone(),
            out_sd_root: sd_root.clone(),
            game_config_path: Some(game_cfg_path.clone()),
            ips_patch_path: None,
            extra_patch_search_dirs: Vec::new(),
            jobs: 1,
            sample_profile: false,
            shader_pack_tool: None,
            compress_plugin: true,
        })
        .expect("fast patch-add from existing install");

        assert!(s_hd.patch_only_fast_path);
        assert_eq!(s_hd.code_patch_variant.as_deref(), Some("hd_hud"));
        assert_eq!(s_hd.code_patch_romfs_files, 1);

        let slot_dir = game_dir.join("patches/code_patch");
        assert_eq!(fs::read(slot_dir.join("romfs/layout/hud_overlay.bin")).unwrap(), b"HD_HUD_V2");
        assert_eq!(fs::read_to_string(install_dir.join("config/code_patch_enabled")).unwrap(), "1\n");
        assert_ne!(fs::read(slot_dir.join("demo_title_aot.so")).unwrap(), orig_vanilla_plugin);

        // Vanilla game files & user data must remain 100% untouched!
        assert_eq!(fs::read(game_dir.join("code.bin")).unwrap(), code);
        assert_eq!(fs::read(game_dir.join("exheader.bin")).unwrap(), exheader);
        assert_eq!(fs::read(game_dir.join("romfs.bin")).unwrap(), orig_romfs);
        assert_eq!(fs::read(&base_summary.plugin_path).unwrap(), orig_vanilla_plugin);
        assert_eq!(fs::read(&save_file).unwrap(), b"PLAYER_SAVE_BYTES");
        assert_eq!(fs::read(&tex_file).unwrap(), b"HD_TEX_PACK_BYTES");
        assert_eq!(fs::read(&shader_file).unwrap(), b"PRECOMPILED_SHADERS");

        // 2. Replace with a base patch (no romfs/): stale romfs/ must be cleaned and patch.json updated!
        fs::remove_file(&zip_hd_path).unwrap();
        let base_folder = dir.join("example_mod_v2_base");
        fs::create_dir_all(base_folder.join("v110/3ds")).unwrap();
        fs::write(base_folder.join("v110/3ds/code.bps"), &bps).unwrap();

        let s_base = switch_setup::run_switch_patch_install(&switch_setup::SwitchPatchInstallOptions {
            install_dir: install_dir.clone(),
            out_sd_root: sd_root.clone(),
            game_config_path: Some(game_cfg_path.clone()),
            ips_patch_path: None,
            extra_patch_search_dirs: vec![dir.clone()],
            jobs: 1,
            sample_profile: false,
            shader_pack_tool: None,
            compress_plugin: true,
        })
        .expect("fast patch-add replacing with base variant");

        assert_eq!(s_base.code_patch_variant.as_deref(), Some("base"));
        assert_eq!(s_base.code_patch_romfs_files, 0);
        assert!(!slot_dir.join("romfs").exists(), "stale romfs/ dir must be removed");
        let pjson = fs::read_to_string(slot_dir.join("patch.json")).unwrap();
        assert!(pjson.contains("\"variant\": \"base\""), "{pjson}");
        assert!(pjson.contains("\"has_romfs\": false"), "{pjson}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn switch_setup_and_fast_patch_report_incompatible_region_patch_zip_clearly() {
        let dir = tmp_dir("incompat_region_patch");
        let (code, exheader, romfs) = make_demo_code_and_exheader();
        let cxi_path = dir.join("game.cxi");
        fs::write(&cxi_path, make_synthetic_cxi(&code, &exheader, &romfs, 0x07E0)).unwrap();
        let game_cfg_path = dir.join("starboard-game.json");
        write_demo_game_config(&game_cfg_path, &code, &exheader);

        // Build a BPS1 patch zip targeting a different region's code.bin.
        let mut other_region_code = code.clone();
        other_region_code[0x10] ^= 0xFF;
        let mut other_patched = other_region_code.clone();
        other_patched[0..4].copy_from_slice(&0xE3A0_002Au32.to_le_bytes());
        let other_bps = build_bps1_patch(&other_region_code, &other_patched);
        let tool_dir = dir.join("tool");
        fs::create_dir_all(&tool_dir).unwrap();
        let incompat_zip = zip_store::build_store_zip(&[("v100/3ds/code.bps", &other_bps)]);
        let incompat_zip_path = tool_dir.join("other_region_mod.zip");
        fs::write(&incompat_zip_path, &incompat_zip).unwrap();

        let sd_root = dir.join("sd");
        // 1. Full setup auto-discovery skips the incompatible zip cleanly, builds vanilla,
        //    and surfaces the skipped filename on SwitchSetupSummary.
        let summary = switch_setup::run_switch_setup(&switch_setup::SwitchSetupOptions {
            dump_path: cxi_path.clone(),
            nro_path: None,
            out_sd_root: sd_root.clone(),
            game_config_path: Some(game_cfg_path.clone()),
            supported_path: None,
            ips_patch_path: None,
            extra_patch_search_dirs: vec![tool_dir.clone()],
            dual_payload: true,
            allow_any: false,
            jobs: 1,
            sample_profile: false,
            version_override: Some("0.3.0".to_string()),
            shader_pack_tool: None,
            extra_fragment_states_path: None,
            skip_shaders: true,
            compress_plugin: true,
        })
        .expect("vanilla setup succeeds when auto-discovered patch is for another region");
        assert_eq!(summary.ips_patch_applied, None);
        assert_eq!(
            summary.skipped_code_patches,
            vec!["other_region_mod.zip".to_string()]
        );

        // 2. Existing-install fast path with only that incompatible zip reports a clear
        //    region/revision mismatch instead of claiming no code patch was found.
        let install_dir = sd_root.join("switch/demo");
        let fast_err = match switch_setup::run_switch_patch_install(
            &switch_setup::SwitchPatchInstallOptions {
                install_dir: install_dir.clone(),
                out_sd_root: sd_root.clone(),
                game_config_path: Some(game_cfg_path.clone()),
                ips_patch_path: None,
                extra_patch_search_dirs: vec![tool_dir.clone()],
                jobs: 1,
                sample_profile: false,
                shader_pack_tool: None,
                compress_plugin: true,
            },
        ) {
            Ok(_) => panic!("incompatible patch zip must fail fast patch install"),
            Err(e) => e,
        };
        assert!(fast_err.contains("other_region_mod.zip"), "{fast_err}");
        assert!(
            fast_err.contains("different game region or revision"),
            "{fast_err}"
        );
        assert!(
            !fast_err.contains("no code patch"),
            "must not falsely claim no code patch was found: {fast_err}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn switch_setup_in_place_clears_stale_slot_and_fast_patch_hints_modified_code() {
        let dir = tmp_dir("inplace_cleanup_and_hint");
        let (code, exheader, romfs) = make_demo_code_and_exheader();
        let cxi_path = dir.join("game.cxi");
        fs::write(&cxi_path, make_synthetic_cxi(&code, &exheader, &romfs, 0x07E0)).unwrap();
        let game_cfg_path = dir.join("starboard-game.json");
        write_demo_game_config(&game_cfg_path, &code, &exheader);

        let mut patched_code = code.clone();
        patched_code[0..4].copy_from_slice(&0xE3A0_002Au32.to_le_bytes());
        let bps = build_bps1_patch(&code, &patched_code);
        let patch_path = dir.join("code.bps");
        fs::write(&patch_path, &bps).unwrap();

        let sd_root = dir.join("sd");
        let slot_dir = sd_root.join("switch/demo/game/patches/code_patch");

        // 1. Dual-payload setup stages `game/patches/code_patch/`.
        switch_setup::run_switch_setup(&switch_setup::SwitchSetupOptions {
            dump_path: cxi_path.clone(),
            nro_path: None,
            out_sd_root: sd_root.clone(),
            game_config_path: Some(game_cfg_path.clone()),
            supported_path: None,
            ips_patch_path: Some(patch_path.clone()),
            extra_patch_search_dirs: Vec::new(),
            dual_payload: true,
            allow_any: false,
            jobs: 1,
            sample_profile: false,
            version_override: Some("0.3.0".to_string()),
            shader_pack_tool: None,
            extra_fragment_states_path: None,
            skip_shaders: true,
            compress_plugin: true,
        })
        .expect("dual-payload setup");
        assert!(slot_dir.is_dir());

        // 2. Switching to --in-place-patch on the same SD tree removes the stale slot.
        switch_setup::run_switch_setup(&switch_setup::SwitchSetupOptions {
            dump_path: cxi_path.clone(),
            nro_path: None,
            out_sd_root: sd_root.clone(),
            game_config_path: Some(game_cfg_path.clone()),
            supported_path: None,
            ips_patch_path: Some(patch_path.clone()),
            extra_patch_search_dirs: Vec::new(),
            dual_payload: false,
            allow_any: false,
            jobs: 1,
            sample_profile: false,
            version_override: Some("0.3.0".to_string()),
            shader_pack_tool: None,
            extra_fragment_states_path: None,
            skip_shaders: true,
            compress_plugin: true,
        })
        .expect("in-place setup");
        assert!(!slot_dir.exists(), "stale dual-payload slot must be cleared in --in-place-patch mode");

        // 3. Running fast patch install against that in-place-patched game/code.bin hints clearly
        //    that game/code.bin does not match a known vanilla release.
        let install_dir = sd_root.join("switch/demo");
        let err = match switch_setup::run_switch_patch_install(
            &switch_setup::SwitchPatchInstallOptions {
                install_dir,
                out_sd_root: sd_root.clone(),
                game_config_path: Some(game_cfg_path.clone()),
                ips_patch_path: Some(patch_path.clone()),
                extra_patch_search_dirs: Vec::new(),
                jobs: 1,
                sample_profile: false,
                shader_pack_tool: None,
                compress_plugin: true,
            },
        ) {
            Ok(_) => panic!("bps targeting vanilla code must fail against already-patched code.bin"),
            Err(e) => e,
        };
        assert!(err.contains("--in-place-patch"), "{err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn switch_setup_and_fast_patch_support_7z_exheader_legacy_and_companion_romfs() {
        let dir = tmp_dir("switch_7z_companion_e2e");
        let (code, exheader, romfs) = make_demo_code_and_exheader();
        let cxi_path = dir.join("game.cxi");
        fs::write(&cxi_path, make_synthetic_cxi(&code, &exheader, &romfs, 0x07E0)).unwrap();
        let game_cfg_path = dir.join("starboard-game.json");
        write_demo_game_config(&game_cfg_path, &code, &exheader);

        let mut patched_code = code.clone();
        patched_code[0..4].copy_from_slice(&0xE3A0_002Au32.to_le_bytes());
        patched_code.resize(0x3200, 0);
        patched_code[0x3000..0x3004].copy_from_slice(&0xE12F_FF1Eu32.to_le_bytes());
        let bps_v110 = build_bps1_patch(&code, &patched_code);

        // Wrong-revision BPS inside the same archive to verify multi-revision selection in .7z.
        let mut alt_code = code.clone();
        alt_code[0x10] ^= 0x5A;
        let bps_v100 = build_bps1_patch(&alt_code, &patched_code);

        // Companion `exheader_legacy.bin` expanding .data to 2 pages with a different region TID
        // (must preserve the dump's own Title ID 0x0004000000054000!).
        let mut legacy_exh = exheader.clone();
        legacy_exh[0x34..0x38].copy_from_slice(&2u32.to_le_bytes());
        legacy_exh[0x38..0x3C].copy_from_slice(&0x2000u32.to_le_bytes());
        legacy_exh[0x3C..0x40].copy_from_slice(&0x3000u32.to_le_bytes());
        legacy_exh[0x200..0x208].copy_from_slice(&0x0004_0000_0099_9999u64.to_le_bytes());

        let tool_dir = dir.join("tool");
        fs::create_dir_all(&tool_dir).unwrap();

        // 1. Drop an HD HUD .7z WITHOUT any companion layout archive -> full setup must
        //    refuse to write a crashing patch slot, build vanilla, and record the skipped name.
        let hd_7z = sevenz_read::build_store_7z(&[
            ("v100/3ds/code.bps", &bps_v100),
            ("v110/3ds/code.bps", &bps_v110),
            ("v110/3ds/exheader_legacy.bin", &legacy_exh),
        ]);
        let hd_7z_path = tool_dir.join("example_mod_v1.5_plus_hd_hud.7z");
        fs::write(&hd_7z_path, &hd_7z).unwrap();

        let sd_root = dir.join("sd");
        let s_vanilla = switch_setup::run_switch_setup(&switch_setup::SwitchSetupOptions {
            dump_path: cxi_path.clone(),
            nro_path: None,
            out_sd_root: sd_root.clone(),
            game_config_path: Some(game_cfg_path.clone()),
            supported_path: None,
            ips_patch_path: None,
            extra_patch_search_dirs: vec![tool_dir.clone()],
            dual_payload: true,
            allow_any: false,
            jobs: 1,
            sample_profile: false,
            version_override: Some("0.4.0".to_string()),
            shader_pack_tool: None,
            extra_fragment_states_path: None,
            skip_shaders: true,
            compress_plugin: true,
        })
        .expect("vanilla build succeeds when hd_hud .7z lacks companion layout");

        let install_dir = sd_root.join("switch/demo");
        let game_dir = install_dir.join("game");
        let slot_dir = game_dir.join("patches/code_patch");
        assert_eq!(s_vanilla.ips_patch_applied, None);
        assert_eq!(
            s_vanilla.skipped_missing_romfs_patches,
            vec!["example_mod_v1.5_plus_hd_hud.7z".to_string()]
        );
        assert!(
            !slot_dir.exists(),
            "incomplete hd_hud patch must NEVER be staged into game/patches/code_patch"
        );

        // 2. Patch-only fast install against existing SD tree with only that incomplete HD HUD .7z
        //    must fail with a clear actionable error (never staging a broken slot).
        let fast_err = match switch_setup::run_switch_patch_install(
            &switch_setup::SwitchPatchInstallOptions {
                install_dir: install_dir.clone(),
                out_sd_root: sd_root.clone(),
                game_config_path: Some(game_cfg_path.clone()),
                ips_patch_path: None,
                extra_patch_search_dirs: vec![tool_dir.clone()],
                jobs: 1,
                sample_profile: false,
                shader_pack_tool: None,
                compress_plugin: true,
            },
        ) {
            Ok(_) => panic!("incomplete hd_hud .7z must fail fast patch install"),
            Err(e) => e,
        };
        assert!(fast_err.contains("HD HUD"), "{fast_err}");
        assert!(fast_err.contains("romfs/layout"), "{fast_err}");
        assert!(!slot_dir.exists());

        // 3. Drop the companion RomFS layout .7z beside the HD HUD .7z -> fast patch install
        //    auto-pairs it, merges romfs/layout/, applies exheader_legacy.bin, and keeps vanilla intact!
        let layout_7z = sevenz_read::build_store_7z(&[(
            "romfs/layout/hud_overlay.gar",
            b"COMPANION_LAYOUT_PAYLOAD",
        )]);
        fs::write(tool_dir.join("example_big_screen_layout.7z"), &layout_7z).unwrap();

        let s_paired = switch_setup::run_switch_patch_install(
            &switch_setup::SwitchPatchInstallOptions {
                install_dir: install_dir.clone(),
                out_sd_root: sd_root.clone(),
                game_config_path: Some(game_cfg_path.clone()),
                ips_patch_path: None,
                extra_patch_search_dirs: vec![tool_dir.clone()],
                jobs: 1,
                sample_profile: false,
                shader_pack_tool: None,
                compress_plugin: true,
            },
        )
        .expect("fast patch install with auto-paired companion layout .7z");

        assert!(s_paired.patch_only_fast_path);
        assert_eq!(s_paired.code_patch_variant.as_deref(), Some("hd_hud"));
        assert_eq!(s_paired.code_patch_romfs_files, 1);
        assert_eq!(
            s_paired.code_patch_companion_romfs.as_deref(),
            Some("example_big_screen_layout.7z")
        );
        assert_eq!(
            fs::read(slot_dir.join("romfs/layout/hud_overlay.gar")).unwrap(),
            b"COMPANION_LAYOUT_PAYLOAD"
        );
        let slot_exh = fs::read(slot_dir.join("exheader.bin")).unwrap();
        assert_eq!(
            u64::from_le_bytes(slot_exh[0x200..0x208].try_into().unwrap()),
            0x0004_0000_0005_4000u64,
            "exheader_legacy.bin merge must preserve dump Title ID"
        );
        assert_eq!(
            u32::from_le_bytes(slot_exh[0x34..0x38].try_into().unwrap()),
            2,
            "exheader_legacy.bin .data page expansion must apply"
        );
        assert_eq!(
            fs::read_to_string(install_dir.join("config/code_patch_enabled")).unwrap(),
            "1\n"
        );
        assert_eq!(fs::read(game_dir.join("code.bin")).unwrap(), code);
        let patch_json = fs::read_to_string(slot_dir.join("patch.json")).unwrap();
        assert!(patch_json.contains("\"variant\": \"hd_hud\""), "{patch_json}");
        assert!(patch_json.contains("\"has_romfs\": true"), "{patch_json}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn switch_setup_and_fast_patch_stage_base_hdhud_slots_and_companion_textures() {
        let dir = tmp_dir("switch_dual_variant_hdhud_e2e");
        let (code, exheader, romfs) = make_demo_code_and_exheader();
        let cxi_path = dir.join("game.cxi");
        fs::write(&cxi_path, make_synthetic_cxi(&code, &exheader, &romfs, 0x07E0)).unwrap();
        let game_cfg_path = dir.join("starboard-game.json");
        write_demo_game_config(&game_cfg_path, &code, &exheader);

        let mut base_code = code.clone();
        base_code[0..4].copy_from_slice(&0xE3A0_0011u32.to_le_bytes());
        let bps_base = build_bps1_patch(&code, &base_code);

        let mut hd_code = code.clone();
        hd_code[0..4].copy_from_slice(&0xE3A0_0022u32.to_le_bytes());
        let bps_hd = build_bps1_patch(&code, &hd_code);

        let tool_dir = dir.join("tool");
        fs::create_dir_all(&tool_dir).unwrap();

        // Base patch archive includes a code-patch-scoped companion texture pack under textures/.
        let base_7z = sevenz_read::build_store_7z(&[
            ("v110/3ds/code.bps", &bps_base),
            (
                "textures/HD HUD/pack.json",
                b"{\"name\":\"HD HUD\",\"author\":\"Test\"}",
            ),
            ("textures/HD HUD/tex1_16x16_test.png", b"FAKE_PNG_DATA"),
        ]);
        fs::write(tool_dir.join("example_mod_v1.5.7z"), &base_7z).unwrap();

        // Companion HD HUD patch archive + paired layout RomFS archive.
        let hd_7z = sevenz_read::build_store_7z(&[("v110/3ds/code.bps", &bps_hd)]);
        let hd_7z_path = tool_dir.join("example_mod_v1.5_plus_hd_hud.7z");
        fs::write(&hd_7z_path, &hd_7z).unwrap();
        let layout_7z = sevenz_read::build_store_7z(&[(
            "romfs/layout/hud_overlay.gar",
            b"HD_HUD_LAYOUT_DATA",
        )]);
        fs::write(tool_dir.join("example_big_screen_layout.7z"), &layout_7z).unwrap();

        // 1. Full dual-payload setup stages BOTH code_patch/ (base + textures/) and
        //    code_patch_hdhud/ (hd_hud + romfs/layout/), leaving config/code_patch_hd_hud unset.
        let sd_root = dir.join("sd");
        let summary = switch_setup::run_switch_setup(&switch_setup::SwitchSetupOptions {
            dump_path: cxi_path.clone(),
            nro_path: None,
            out_sd_root: sd_root.clone(),
            game_config_path: Some(game_cfg_path.clone()),
            supported_path: None,
            ips_patch_path: None,
            extra_patch_search_dirs: vec![tool_dir.clone()],
            dual_payload: true,
            allow_any: false,
            jobs: 1,
            sample_profile: false,
            version_override: Some("0.5.0".to_string()),
            shader_pack_tool: None,
            extra_fragment_states_path: None,
            skip_shaders: true,
            compress_plugin: true,
        })
        .expect("dual-variant setup");

        let install_dir = sd_root.join("switch/demo");
        let game_dir = install_dir.join("game");
        let base_slot = game_dir.join("patches/code_patch");
        let hdhud_slot = game_dir.join("patches/code_patch_hdhud");

        assert_eq!(summary.code_patch_variant.as_deref(), Some("base"));
        assert_eq!(summary.code_patch_texture_files, 2);
        assert_eq!(summary.code_patch_hdhud_slot_dir.as_deref(), Some(hdhud_slot.as_path()));
        assert_eq!(summary.code_patch_hdhud_romfs_files, 1);
        assert!(summary.code_patch_hdhud_functions > 0);
        assert_eq!(fs::read(game_dir.join("code.bin")).unwrap(), code);
        assert_eq!(fs::read(base_slot.join("code.bin")).unwrap(), base_code);
        assert_eq!(fs::read(hdhud_slot.join("code.bin")).unwrap(), hd_code);
        assert_eq!(
            fs::read(base_slot.join("textures/HD HUD/tex1_16x16_test.png")).unwrap(),
            b"FAKE_PNG_DATA"
        );
        assert_eq!(
            fs::read(hdhud_slot.join("romfs/layout/hud_overlay.gar")).unwrap(),
            b"HD_HUD_LAYOUT_DATA"
        );
        assert!(fs::read_to_string(base_slot.join("patch.json"))
            .unwrap()
            .contains("\"variant\": \"base\""));
        assert!(fs::read_to_string(hdhud_slot.join("patch.json"))
            .unwrap()
            .contains("\"variant\": \"hd_hud\""));
        assert_eq!(
            fs::read_to_string(install_dir.join("config/code_patch_enabled")).unwrap(),
            "1\n"
        );
        assert!(
            !install_dir.join("config/code_patch_hd_hud").exists(),
            "dual-variant setup must leave config/code_patch_hd_hud unset so Base is default"
        );

        // 2. Fast patch-only install with both archives refreshes both slots cleanly.
        let fast_both = switch_setup::run_switch_patch_install(
            &switch_setup::SwitchPatchInstallOptions {
                install_dir: install_dir.clone(),
                out_sd_root: sd_root.clone(),
                game_config_path: Some(game_cfg_path.clone()),
                ips_patch_path: None,
                extra_patch_search_dirs: vec![tool_dir.clone()],
                jobs: 1,
                sample_profile: false,
                shader_pack_tool: None,
                compress_plugin: true,
            },
        )
        .expect("fast dual-variant patch install");
        assert!(fast_both.patch_only_fast_path);
        assert_eq!(fast_both.code_patch_variant.as_deref(), Some("base"));
        assert_eq!(fast_both.code_patch_texture_files, 2);
        assert_eq!(fast_both.code_patch_hdhud_romfs_files, 1);
        assert!(hdhud_slot.join("demo_title_aot.so").is_file());

        // 3. Removing the HD HUD archive and re-running fast patch install clears stale code_patch_hdhud/.
        fs::remove_file(&hd_7z_path).unwrap();
        let fast_base_only = switch_setup::run_switch_patch_install(
            &switch_setup::SwitchPatchInstallOptions {
                install_dir: install_dir.clone(),
                out_sd_root: sd_root.clone(),
                game_config_path: Some(game_cfg_path.clone()),
                ips_patch_path: None,
                extra_patch_search_dirs: vec![tool_dir.clone()],
                jobs: 1,
                sample_profile: false,
                shader_pack_tool: None,
                compress_plugin: true,
            },
        )
        .expect("fast base-only patch install");
        assert!(fast_base_only.code_patch_hdhud_slot_dir.is_none());
        assert!(base_slot.is_dir());
        assert!(
            !hdhud_slot.exists(),
            "stale code_patch_hdhud slot must be cleared when HD HUD archive is removed"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn switch_setup_stages_extra_fragment_states_and_stamps_shader_pack() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tmp_dir("switch_extra_states_e2e");
        let kit_dir = dir.join("kit");
        fs::create_dir_all(&kit_dir).unwrap();
        let (code, exheader, romfs) = make_demo_code_and_exheader();
        let cxi_path = dir.join("game.cxi");
        fs::write(&cxi_path, make_synthetic_cxi(&code, &exheader, &romfs, 0x07E0)).unwrap();
        let game_cfg_path = kit_dir.join("starboard-game.json");
        write_demo_game_config(&game_cfg_path, &code, &exheader);

        // Synthetic valid DKSH response payload for the mock --uam-worker:
        // 5-byte response header [ok=1, dksh_len=96] + 96-byte DKSH blob.
        let mut dksh = vec![0x42u8; 96];
        dksh[0..4].copy_from_slice(&shader_pack::DKSH_MAGIC.to_le_bytes());
        dksh[4..8].copy_from_slice(&24u32.to_le_bytes());
        dksh[8..12].copy_from_slice(&64u32.to_le_bytes());
        dksh[12..16].copy_from_slice(&32u32.to_le_bytes());
        dksh[16..20].copy_from_slice(&24u32.to_le_bytes());
        dksh[20..24].copy_from_slice(&1u32.to_le_bytes());
        dksh[44..48].copy_from_slice(&1024u32.to_le_bytes());
        let mut worker_resp = Vec::with_capacity(5 + dksh.len());
        worker_resp.push(1);
        worker_resp.extend_from_slice(&(dksh.len() as u32).to_le_bytes());
        worker_resp.extend_from_slice(&dksh);

        let glsl = b"void main(){}";
        let mut spjb = Vec::new();
        spjb.extend_from_slice(&shader_pack::SPJB_MAGIC.to_le_bytes());
        spjb.extend_from_slice(&shader_pack::SPJB_VERSION.to_le_bytes());
        spjb.extend_from_slice(&13u32.to_le_bytes());
        spjb.push(1);
        let uam_id = b"e876af5a8ae43fb2";
        spjb.push(uam_id.len() as u8);
        spjb.extend_from_slice(uam_id);
        spjb.extend_from_slice(&(romfs.len() as u64).to_le_bytes());
        spjb.extend_from_slice(&(code.len() as u64).to_le_bytes());
        spjb.extend_from_slice(&1u32.to_le_bytes());
        spjb.push(1);
        spjb.extend_from_slice(&0x1234_5678u64.to_le_bytes());
        spjb.extend_from_slice(&(glsl.len() as u32).to_le_bytes());
        spjb.extend_from_slice(glsl);

        let spjb_path = dir.join("bundle.spjb");
        let resp_path = dir.join("worker.resp");
        let extract_log = dir.join("extract.log");
        fs::write(&spjb_path, &spjb).unwrap();
        fs::write(&resp_path, &worker_resp).unwrap();

        let mock_tool = dir.join("mock-shader-pack.sh");
        let req_bytes = 5 + glsl.len();
        fs::write(
            &mock_tool,
            format!(
                "#!/bin/sh\n\
                 case \"$1\" in\n\
                   --info)\n\
                     printf 'uam_identity=e876af5a8ae43fb2\\nrecipe_version=13\\nper_warp_scratch=16384\\n'\n\
                     ;;\n\
                   --extract)\n\
                     printf '%s\\n' \"$@\" > \"{}\"\n\
                     cat \"{}\"\n\
                     ;;\n\
                   --uam-worker)\n\
                     dd bs=1 count={req_bytes} >/dev/null 2>&1\n\
                     cat \"{}\"\n\
                     ;;\n\
                   *) exit 2 ;;\n\
                 esac\n",
                extract_log.display(),
                spjb_path.display(),
                resp_path.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&mock_tool, fs::Permissions::from_mode(0o755)).unwrap();

        let sd_root = dir.join("sd");
        let shadercache_dir = sd_root.join("switch/demo/shadercache");
        let staged_extra = shadercache_dir.join(shader_pack::EXTRA_FRAGMENT_STATES_FILE);
        let stamp_path = shadercache_dir.join("precompile-fast.stamp");

        let run_setup = |tool: Option<std::path::PathBuf>, skip_shaders: bool| {
            switch_setup::run_switch_setup(&switch_setup::SwitchSetupOptions {
                dump_path: cxi_path.clone(),
                nro_path: None,
                out_sd_root: sd_root.clone(),
                game_config_path: Some(game_cfg_path.clone()),
                supported_path: None,
                ips_patch_path: None,
                extra_patch_search_dirs: Vec::new(),
                dual_payload: true,
                allow_any: false,
                jobs: 1,
                sample_profile: false,
                version_override: Some("0.5.0".to_string()),
                shader_pack_tool: tool,
                extra_fragment_states_path: None,
                skip_shaders,
                compress_plugin: true,
            })
        };

        // 1. No kit/extra_fragment_states.txt -> byte-identical legacy stamp (no extra=),
        //    no shadercache/extra_fragment_states.txt, and no --extra-fragment-states flag.
        let s_none = run_setup(Some(mock_tool.clone()), false).expect("setup without extra");
        assert_eq!(s_none.shaders_compiled, 1);
        assert!(!s_none.shaders_reused);
        assert!(!staged_extra.exists());
        let stamp_none = fs::read_to_string(&stamp_path).unwrap();
        assert_eq!(
            stamp_none,
            format!(
                "recipe=13 uam=e876af5a8ae43fb2 fast=1 romfs={} code={}\n",
                romfs.len(),
                code.len()
            )
        );
        let args_none = fs::read_to_string(&extract_log).unwrap();
        assert!(!args_none.contains("--extra-fragment-states"), "{args_none}");

        // 2. Empty kit/extra_fragment_states.txt -> reuses exact same stamp cleanly.
        let kit_extra = kit_dir.join(shader_pack::EXTRA_FRAGMENT_STATES_FILE);
        fs::write(&kit_extra, b"").unwrap();
        let s_empty = run_setup(Some(mock_tool.clone()), false).expect("setup with empty extra");
        assert!(s_empty.shaders_reused);
        assert!(!staged_extra.exists());
        assert_eq!(fs::read_to_string(&stamp_path).unwrap(), stamp_none);

        // 3. Non-empty kit/extra_fragment_states.txt -> copies into shadercache/, passes
        //    --extra-fragment-states to --extract, and appends exact C++-matching extra= hex.
        let states_a = b"080=1 0e0=5 explicit_depth=1\n";
        fs::write(&kit_extra, states_a).unwrap();
        let _ = fs::remove_file(&extract_log);
        let s_a = run_setup(Some(mock_tool.clone()), false).expect("setup with extra A");
        assert_eq!(s_a.shaders_compiled, 1);
        assert!(!s_a.shaders_reused);
        assert_eq!(fs::read(&staged_extra).unwrap(), states_a);
        let stamp_a = fs::read_to_string(&stamp_path).unwrap();
        assert_eq!(
            stamp_a,
            format!(
                "recipe=13 uam=e876af5a8ae43fb2 fast=1 romfs={} code={} extra=1381e4385a22822d\n",
                romfs.len(),
                code.len()
            )
        );
        let args_a = fs::read_to_string(&extract_log).unwrap();
        assert!(args_a.contains("--extra-fragment-states"), "{args_a}");
        assert!(args_a.contains(&staged_extra.display().to_string()), "{args_a}");

        // 4. Re-running with unchanged kit/extra_fragment_states.txt reuses the pack without
        //    invoking --extract again.
        let _ = fs::remove_file(&extract_log);
        let s_a_reuse = run_setup(Some(mock_tool.clone()), false).expect("reuse with extra A");
        assert!(s_a_reuse.shaders_reused);
        assert!(!extract_log.exists(), "cached pack must skip --extract");

        // 5. Updating kit/extra_fragment_states.txt invalidates stamp, updates staged file,
        //    re-extracts, and emits the new fingerprint.
        let states_b = b"080=3 0e0=5 explicit_depth=1\n";
        fs::write(&kit_extra, states_b).unwrap();
        let s_b = run_setup(Some(mock_tool.clone()), false).expect("setup with extra B");
        assert!(!s_b.shaders_reused);
        assert_eq!(fs::read(&staged_extra).unwrap(), states_b);
        assert_eq!(
            fs::read_to_string(&stamp_path).unwrap(),
            format!(
                "recipe=13 uam=e876af5a8ae43fb2 fast=1 romfs={} code={} extra=dfcee2b077f23593\n",
                romfs.len(),
                code.len()
            )
        );

        // 6. Even with skip_shaders=true, kit/extra_fragment_states.txt is still staged for
        //    on-console precompilation.
        let sd_skip = dir.join("sd_skip");
        switch_setup::run_switch_setup(&switch_setup::SwitchSetupOptions {
            dump_path: cxi_path.clone(),
            nro_path: None,
            out_sd_root: sd_skip.clone(),
            game_config_path: Some(game_cfg_path.clone()),
            supported_path: None,
            ips_patch_path: None,
            extra_patch_search_dirs: Vec::new(),
            dual_payload: true,
            allow_any: false,
            jobs: 1,
            sample_profile: false,
            version_override: Some("0.5.0".to_string()),
            shader_pack_tool: None,
            extra_fragment_states_path: None,
            skip_shaders: true,
            compress_plugin: true,
        })
        .expect("setup with skip_shaders");
        assert_eq!(
            fs::read(
                sd_skip
                    .join("switch/demo/shadercache")
                    .join(shader_pack::EXTRA_FRAGMENT_STATES_FILE)
            )
            .unwrap(),
            states_b
        );

        // 7. A legacy starboard-shader-pack rejecting --extra-fragment-states falls back cleanly:
        //    shadercache/extra_fragment_states.txt is still staged, pack builds, and stamp omits
        //    extra= so the console knows the extra states were not compiled into the pack.
        let legacy_tool = dir.join("mock-legacy-shader-pack.sh");
        fs::write(
            &legacy_tool,
            format!(
                "#!/bin/sh\n\
                 case \"$1\" in\n\
                   --info)\n\
                     printf 'uam_identity=e876af5a8ae43fb2\\nrecipe_version=13\\nper_warp_scratch=16384\\n'\n\
                     ;;\n\
                   --extract)\n\
                     for a in \"$@\"; do\n\
                       if [ \"$a\" = \"--extra-fragment-states\" ]; then\n\
                         echo 'unknown argument: --extra-fragment-states' >&2\n\
                         exit 2\n\
                       fi\n\
                     done\n\
                     cat \"{}\"\n\
                     ;;\n\
                   --uam-worker)\n\
                     dd bs=1 count={req_bytes} >/dev/null 2>&1\n\
                     cat \"{}\"\n\
                     ;;\n\
                   *) exit 2 ;;\n\
                 esac\n",
                spjb_path.display(),
                resp_path.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&legacy_tool, fs::Permissions::from_mode(0o755)).unwrap();

        let sd_legacy = dir.join("sd_legacy");
        let s_legacy = switch_setup::run_switch_setup(&switch_setup::SwitchSetupOptions {
            dump_path: cxi_path.clone(),
            nro_path: None,
            out_sd_root: sd_legacy.clone(),
            game_config_path: Some(game_cfg_path.clone()),
            supported_path: None,
            ips_patch_path: None,
            extra_patch_search_dirs: Vec::new(),
            dual_payload: true,
            allow_any: false,
            jobs: 1,
            sample_profile: false,
            version_override: Some("0.5.0".to_string()),
            shader_pack_tool: Some(legacy_tool),
            extra_fragment_states_path: None,
            skip_shaders: false,
            compress_plugin: true,
        })
        .expect("legacy shader pack tool fallback");
        assert_eq!(s_legacy.shaders_compiled, 1);
        assert_eq!(
            fs::read(
                sd_legacy
                    .join("switch/demo/shadercache")
                    .join(shader_pack::EXTRA_FRAGMENT_STATES_FILE)
            )
            .unwrap(),
            states_b
        );
        assert_eq!(
            fs::read_to_string(sd_legacy.join("switch/demo/shadercache/precompile-fast.stamp"))
                .unwrap(),
            stamp_none
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn switch_setup_compresses_plugins_and_handles_opt_out_and_fallback() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tmp_dir("switch_zstd_elf_e2e");
        let (code, exheader, romfs) = make_demo_code_and_exheader();
        let cxi_path = dir.join("game.cxi");
        fs::write(&cxi_path, make_synthetic_cxi(&code, &exheader, &romfs, 0x07E0)).unwrap();
        let game_cfg_path = dir.join("starboard-game.json");
        write_demo_game_config(&game_cfg_path, &code, &exheader);

        // Dual-variant patches (base + HD HUD) so we exercise vanilla, code_patch/,
        // and code_patch_hdhud/ .so outputs in both full setup and patch-only fast-path.
        let mut base_code = code.clone();
        base_code[0..4].copy_from_slice(&0xE3A0_0011u32.to_le_bytes());
        let bps_base = build_bps1_patch(&code, &base_code);

        let mut hd_code = code.clone();
        hd_code[0..4].copy_from_slice(&0xE3A0_0022u32.to_le_bytes());
        let bps_hd = build_bps1_patch(&code, &hd_code);

        let patch_dir = dir.join("patches");
        fs::create_dir_all(&patch_dir).unwrap();
        let base_zip = zip_store::build_store_zip(&[("v110/3ds/code.bps", &bps_base)]);
        fs::write(patch_dir.join("example_mod_v1.5.zip"), &base_zip).unwrap();
        let hd_zip = zip_store::build_store_zip(&[("v110/3ds/code.bps", &bps_hd)]);
        fs::write(patch_dir.join("example_mod_v1.5_plus_hd_hud.zip"), &hd_zip).unwrap();
        let layout_zip = zip_store::build_store_zip(&[(
            "romfs/layout/hud_overlay.gar",
            b"HD_HUD_LAYOUT_DATA",
        )]);
        fs::write(patch_dir.join("example_big_screen_layout.zip"), &layout_zip).unwrap();

        let args_log = dir.join("compress_invocations.log");
        let zstd_magic = [0x28u8, 0xB5u8, 0x2Fu8, 0xFDu8];
        let elf_magic = [0x7Fu8, b'E', b'L', b'F'];

        // Mock modern starboard-shader-pack advertising zstd_elf=1.
        // Replaces --in file with a synthetic ZSTD-magic payload and prints status=0.
        let modern_tool = dir.join("mock-modern-zstd-pack.sh");
        fs::write(
            &modern_tool,
            format!(
                "#!/bin/sh\n\
                 case \"$1\" in\n\
                   --info)\n\
                     printf 'uam_identity=deadbeef01234567\\nrecipe_version=13\\nper_warp_scratch=16384\\nzstd_elf=1\\n'\n\
                     ;;\n\
                   --compress-elf)\n\
                     printf 'CALL:%s\\n' \"$*\" >> \"{}\"\n\
                     in_path=\"\"\n\
                     prev=\"\"\n\
                     for a in \"$@\"; do\n\
                       if [ \"$prev\" = \"--in\" ]; then in_path=\"$a\"; fi\n\
                       prev=\"$a\"\n\
                     done\n\
                     orig=$(wc -c < \"$in_path\" | tr -d ' ')\n\
                     printf '\\050\\265\\057\\375SEEKABLE_ZSTD_MOCK' > \"$in_path\"\n\
                     comp=$(wc -c < \"$in_path\" | tr -d ' ')\n\
                     printf 'status=0 orig=%s comp=%s frames=1\\n' \"$orig\" \"$comp\"\n\
                     ;;\n\
                   *) exit 2 ;;\n\
                 esac\n",
                args_log.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&modern_tool, fs::Permissions::from_mode(0o755)).unwrap();

        // 1. Full setup with skip_shaders=true, compress_plugin=true, dual_payload=true:
        //    vanilla, code_patch/, AND code_patch_hdhud/ plugins are all compressed.
        let sd_modern = dir.join("sd_modern");
        let s_modern = switch_setup::run_switch_setup(&switch_setup::SwitchSetupOptions {
            dump_path: cxi_path.clone(),
            nro_path: None,
            out_sd_root: sd_modern.clone(),
            game_config_path: Some(game_cfg_path.clone()),
            supported_path: None,
            ips_patch_path: None,
            extra_patch_search_dirs: vec![patch_dir.clone()],
            dual_payload: true,
            allow_any: false,
            jobs: 2,
            sample_profile: false,
            version_override: Some("0.6.0".to_string()),
            shader_pack_tool: Some(modern_tool.clone()),
            extra_fragment_states_path: None,
            skip_shaders: true,
            compress_plugin: true,
        })
        .expect("modern compressed setup");

        assert!(s_modern.plugin_compressed);
        assert!(s_modern.code_patch_plugin_compressed);
        let install_modern = sd_modern.join("switch/demo");
        let game_modern = install_modern.join("game");
        let vanilla_bytes = fs::read(game_modern.join("demo_title_aot.so")).unwrap();
        let patch_bytes = fs::read(game_modern.join("patches/code_patch/demo_title_aot.so")).unwrap();
        let hdhud_bytes =
            fs::read(game_modern.join("patches/code_patch_hdhud/demo_title_aot.so")).unwrap();
        assert_eq!(&vanilla_bytes[0..4], &zstd_magic);
        assert_eq!(&patch_bytes[0..4], &zstd_magic);
        assert_eq!(&hdhud_bytes[0..4], &zstd_magic);
        assert_eq!(s_modern.plugin_bytes, vanilla_bytes.len());
        assert_eq!(s_modern.code_patch_plugin_bytes, patch_bytes.len());
        assert_eq!(s_modern.code_patch_hdhud_plugin_bytes, hdhud_bytes.len());

        let build_info = fs::read_to_string(install_modern.join("logs/build-info.txt")).unwrap();
        assert!(build_info.contains("ET_DYN, seekable ZSTD-6"), "{build_info}");

        let logged = fs::read_to_string(&args_log).unwrap();
        assert_eq!(logged.lines().count(), 3, "expected 3 plugin compressions:\n{logged}");
        for line in logged.lines() {
            assert!(
                line.contains("--compress-elf --in ")
                    && line.contains("--level 6 --frame-bytes 2097152 --jobs 2"),
                "unexpected compress flags: {line}"
            );
        }

        // 2. Patch-only fast-path with modern tool compresses code_patch/ + code_patch_hdhud/.
        let _ = fs::remove_file(&args_log);
        let s_fast = switch_setup::run_switch_patch_install(&switch_setup::SwitchPatchInstallOptions {
            install_dir: install_modern.clone(),
            out_sd_root: sd_modern.clone(),
            game_config_path: Some(game_cfg_path.clone()),
            ips_patch_path: None,
            extra_patch_search_dirs: vec![patch_dir.clone()],
            jobs: 3,
            sample_profile: false,
            shader_pack_tool: Some(modern_tool.clone()),
            compress_plugin: true,
        })
        .expect("modern compressed fast patch install");
        assert!(s_fast.patch_only_fast_path);
        assert!(!s_fast.plugin_compressed, "vanilla plugin untouched in patch-only fast-path");
        assert!(s_fast.code_patch_plugin_compressed);
        assert_eq!(
            &fs::read(game_modern.join("patches/code_patch/demo_title_aot.so")).unwrap()[0..4],
            &zstd_magic
        );
        assert_eq!(
            &fs::read(game_modern.join("patches/code_patch_hdhud/demo_title_aot.so")).unwrap()[0..4],
            &zstd_magic
        );
        let fast_logged = fs::read_to_string(&args_log).unwrap();
        assert_eq!(fast_logged.lines().count(), 2, "{fast_logged}");
        for line in fast_logged.lines() {
            assert!(
                line.contains("--level 6 --frame-bytes 2097152 --jobs 3"),
                "unexpected fast-path flags: {line}"
            );
        }

        // 3. --no-compress-plugin (compress_plugin: false) skips compression even with modern tool.
        let _ = fs::remove_file(&args_log);
        let sd_opt_out = dir.join("sd_opt_out");
        let s_opt_out = switch_setup::run_switch_setup(&switch_setup::SwitchSetupOptions {
            dump_path: cxi_path.clone(),
            nro_path: None,
            out_sd_root: sd_opt_out.clone(),
            game_config_path: Some(game_cfg_path.clone()),
            supported_path: None,
            ips_patch_path: None,
            extra_patch_search_dirs: vec![patch_dir.clone()],
            dual_payload: true,
            allow_any: false,
            jobs: 1,
            sample_profile: false,
            version_override: Some("0.6.0".to_string()),
            shader_pack_tool: Some(modern_tool.clone()),
            extra_fragment_states_path: None,
            skip_shaders: true,
            compress_plugin: false,
        })
        .expect("opt-out uncompressed setup");
        assert!(!s_opt_out.plugin_compressed);
        assert!(!s_opt_out.code_patch_plugin_compressed);
        assert!(!args_log.exists(), "opt-out must never invoke --compress-elf");
        let game_opt_out = sd_opt_out.join("switch/demo/game");
        assert_eq!(&fs::read(game_opt_out.join("demo_title_aot.so")).unwrap()[0..4], &elf_magic);
        assert_eq!(
            &fs::read(game_opt_out.join("patches/code_patch/demo_title_aot.so")).unwrap()[0..4],
            &elf_magic
        );
        let opt_out_info =
            fs::read_to_string(sd_opt_out.join("switch/demo/logs/build-info.txt")).unwrap();
        assert!(!opt_out_info.contains("seekable ZSTD-6"), "{opt_out_info}");

        let s_fast_opt_out =
            switch_setup::run_switch_patch_install(&switch_setup::SwitchPatchInstallOptions {
                install_dir: sd_opt_out.join("switch/demo"),
                out_sd_root: sd_opt_out.clone(),
                game_config_path: Some(game_cfg_path.clone()),
                ips_patch_path: None,
                extra_patch_search_dirs: vec![patch_dir.clone()],
                jobs: 1,
                sample_profile: false,
                shader_pack_tool: Some(modern_tool.clone()),
                compress_plugin: false,
            })
            .expect("opt-out fast patch install");
        assert!(!s_fast_opt_out.code_patch_plugin_compressed);
        assert!(!args_log.exists(), "fast-path opt-out must never invoke --compress-elf");
        assert_eq!(
            &fs::read(game_opt_out.join("patches/code_patch/demo_title_aot.so")).unwrap()[0..4],
            &elf_magic
        );

        // 4. Legacy tool (no zstd_elf=1 in --info): clean skip, uncompressed .so preserved.
        let legacy_called = dir.join("legacy_called.log");
        let legacy_tool = dir.join("mock-legacy-zstd-pack.sh");
        fs::write(
            &legacy_tool,
            format!(
                "#!/bin/sh\n\
                 case \"$1\" in\n\
                   --info)\n\
                     printf 'uam_identity=deadbeef01234567\\nrecipe_version=13\\nper_warp_scratch=16384\\n'\n\
                     ;;\n\
                   *)\n\
                     echo \"unexpected:$*\" >> \"{}\"\n\
                     echo 'unknown argument: --compress-elf' >&2\n\
                     exit 2\n\
                     ;;\n\
                 esac\n",
                legacy_called.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&legacy_tool, fs::Permissions::from_mode(0o755)).unwrap();

        let sd_legacy = dir.join("sd_legacy_zstd");
        let s_legacy = switch_setup::run_switch_setup(&switch_setup::SwitchSetupOptions {
            dump_path: cxi_path.clone(),
            nro_path: None,
            out_sd_root: sd_legacy.clone(),
            game_config_path: Some(game_cfg_path.clone()),
            supported_path: None,
            ips_patch_path: None,
            extra_patch_search_dirs: vec![patch_dir.clone()],
            dual_payload: true,
            allow_any: false,
            jobs: 1,
            sample_profile: false,
            version_override: Some("0.6.0".to_string()),
            shader_pack_tool: Some(legacy_tool),
            extra_fragment_states_path: None,
            skip_shaders: true,
            compress_plugin: true,
        })
        .expect("legacy tool clean skip");
        assert!(!s_legacy.plugin_compressed);
        assert!(!s_legacy.code_patch_plugin_compressed);
        assert!(
            !legacy_called.exists(),
            "legacy tool without zstd_elf=1 must not be invoked with --compress-elf"
        );
        let game_legacy = sd_legacy.join("switch/demo/game");
        assert_eq!(&fs::read(game_legacy.join("demo_title_aot.so")).unwrap()[0..4], &elf_magic);
        assert_eq!(
            &fs::read(game_legacy.join("patches/code_patch/demo_title_aot.so")).unwrap()[0..4],
            &elf_magic
        );

        // 5. Failing --compress-elf tool (non-zero exit, leaves file untouched):
        //    non-fatal warning, uncompressed .so preserved!
        let failing_tool = dir.join("mock-failing-zstd-pack.sh");
        fs::write(
            &failing_tool,
            "#!/bin/sh\n\
             case \"$1\" in\n\
               --info)\n\
                 printf 'uam_identity=deadbeef01234567\\nrecipe_version=13\\nper_warp_scratch=16384\\nzstd_elf=1\\n'\n\
                 ;;\n\
               --compress-elf)\n\
                 echo 'starboard-shader-pack: compress-elf failed (status=7): verify mismatch' >&2\n\
                 exit 1\n\
                 ;;\n\
               *) exit 2 ;;\n\
             esac\n",
        )
        .unwrap();
        fs::set_permissions(&failing_tool, fs::Permissions::from_mode(0o755)).unwrap();

        let sd_fail = dir.join("sd_fail");
        let s_fail = switch_setup::run_switch_setup(&switch_setup::SwitchSetupOptions {
            dump_path: cxi_path.clone(),
            nro_path: None,
            out_sd_root: sd_fail.clone(),
            game_config_path: Some(game_cfg_path.clone()),
            supported_path: None,
            ips_patch_path: None,
            extra_patch_search_dirs: vec![patch_dir.clone()],
            dual_payload: true,
            allow_any: false,
            jobs: 1,
            sample_profile: false,
            version_override: Some("0.6.0".to_string()),
            shader_pack_tool: Some(failing_tool.clone()),
            extra_fragment_states_path: None,
            skip_shaders: true,
            compress_plugin: true,
        })
        .expect("failing compress-elf must remain non-fatal");
        assert!(!s_fail.plugin_compressed);
        assert!(!s_fail.code_patch_plugin_compressed);
        let game_fail = sd_fail.join("switch/demo/game");
        assert_eq!(&fs::read(game_fail.join("demo_title_aot.so")).unwrap()[0..4], &elf_magic);
        assert_eq!(
            &fs::read(game_fail.join("patches/code_patch/demo_title_aot.so")).unwrap()[0..4],
            &elf_magic
        );
        let fail_info = fs::read_to_string(sd_fail.join("switch/demo/logs/build-info.txt")).unwrap();
        assert!(!fail_info.contains("seekable ZSTD-6"), "{fail_info}");

        let s_fast_fail =
            switch_setup::run_switch_patch_install(&switch_setup::SwitchPatchInstallOptions {
                install_dir: sd_fail.join("switch/demo"),
                out_sd_root: sd_fail.clone(),
                game_config_path: Some(game_cfg_path),
                ips_patch_path: None,
                extra_patch_search_dirs: vec![patch_dir],
                jobs: 1,
                sample_profile: false,
                shader_pack_tool: Some(failing_tool),
                compress_plugin: true,
            })
            .expect("failing compress-elf in patch-only fast-path must remain non-fatal");
        assert!(!s_fast_fail.code_patch_plugin_compressed);
        assert_eq!(
            &fs::read(game_fail.join("patches/code_patch/demo_title_aot.so")).unwrap()[0..4],
            &elf_magic
        );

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
