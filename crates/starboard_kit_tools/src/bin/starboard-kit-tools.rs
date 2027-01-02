//! `starboard-kit-tools`: Zero-dependency Rust CLI replacing all Python build-kit scripts.
//!
//! Subcommands:
//!   check-elf <ELF>
//!   patch-unwind [--self-test] [--compiler CC | --libgcc PATH] [--ar AR] [--member M] --output OUT [-- FLAGS...]
//!   runtime-fingerprint [REPO_DIR]
//!   generated-digest <GENERATED_DIR>
//!   process-manifest --exheader E --code-bin C --romfs-image R [--exefs-dir D] --output O [--expected-code-sha256 H] [--relative-paths]
//!   extract-dump [--check-only] [--supported PATH] <DUMP> [OUT_DIR]
//!   ninja-progress <LOG_FILE> -- <CMD> [ARGS...]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;

use starboard_kit_tools::{
    ctr_extract, dev_checks, fingerprint, log_tools, manifest, ninja, port_tools,
    release_manifest, switch_setup, unwind,
};

fn print_usage() {
    eprintln!(
        "Usage: starboard-kit-tools <subcommand> [args...]\n\
         Subcommands:\n\
         \x20 setup-switch [DUMP] [--nro N] [--out DIR]          Zero-dep Switch SD card setup (~0.6s)\n\
         \x20 pack-switch-release-manifest --nro N ...           Emit/verify <slug>-switch-release.json\n\
         \x20 check-elf <ELF>                                    Verify 0 FEAT_GCS unwind insns\n\
         \x20 patch-unwind [--self-test | --compiler/--libgcc]   Strip FEAT_GCS from unwind-dw2.o\n\
         \x20 runtime-fingerprint [REPO_DIR]                     Compute Switch runtime SHA-256\n\
         \x20 generated-digest <DIR>                             Compute generated C++/H SHA-256\n\
         \x20 process-manifest --exheader ... --output ...       Build CTR process manifest JSON\n\
         \x20 extract-dump [--check-only] [--supported P] D [O]  Extract decrypted 3DS dump + icon.jpg\n\
         \x20 ninja-progress <LOG_FILE> -- <CMD> [ARGS...]       Run Ninja with concise live progress\n\
         \x20 check-menu-defaults [FILE]                         Static check settings menu off-values\n\
         \x20 check-pica-shaders [PATHS...]                      Verify PICA shader inventory hashes\n\
         \x20 check-legacy-names [REPO_DIR]                      Verify 0 legacy project names outside LICENSES/\n\
         \x20 console-log-summary <LOGDIR>                       Summarise Switch perf.txt + deko3d.txt\n\
         \x20 soak-summary <LOGDIR> [LABEL]                      Summarise long soak perf/deko3d/hang\n\
         \x20 abcycle-summary <LOGDIR|PERF> [FIELD ...]          Summarise config/ab_cycle comparisons\n\
         \x20 held-split <PERF> [PERF ...]                       Split pica_submit in held vs even windows\n\
         \x20 hang-symbols <REPORT> <ELF> [--module M] ...       Symbolize hang.txt / Atmosphere crashes\n\
         \x20 runs-table <LOGDIR>                                Per-run table for perf-split folders\n\
         \x20 sweep-compare [--dir DIR] <NEW> [OLD ...]          Compare flicker sweeps against baselines\n\
         \x20 perf-split <LOGDIR>                                Split appended perf.txt/hitches.txt into runN\n\
         \x20 save-craft <OUTDIR> [off=hex ...]                  Patch GameData.bin + update CRC32\n\
         \x20 deko3d-shader-pack [--src D] [--glsl D] -o PACK    Compile/merge deko3d DKP1 shader packs\n\
         \x20 pack-check <PACK> <SRCDIR>...                      Check PGS1 .src shader keys against DKP1 pack\n\
         \x20 fast-shader-texts <SRC_DIR> <OUT_DIR>              Derive fast-math fragment GLSL texts\n\
         \x20 perf-threads <FLAT.txt> [N] [MS]                   Summarise perf script flat samples per thread\n\
         \x20 save-window-summary <LABEL>...                     Late pictures in save window (frames 2420..2700)\n\
         \x20 pm-callers <TAG> <LEAF> [N]                        Non-libc callers of LEAF in perf-cg-TAG.data\n\
         \x20 pm-inclusive <TAG> <ROLEKEY> <PAT>...              Inclusive share in perf-cg-TAG.data\n\
         \x20 flick-steps <LIST> <SHOTS_DIR>                     Join flicker list with temporal_sample JSON"
    );
}

fn cmd_patch_unwind(args: &[String]) -> Result<i32, String> {
    let mut self_test = false;
    let mut check_elf: Option<PathBuf> = None;
    let mut compiler: Option<String> = None;
    let mut ar_tool = String::from("aarch64-none-elf-ar");
    let mut libgcc: Option<PathBuf> = None;
    let mut member = String::from("unwind-dw2.o");
    let mut output: Option<PathBuf> = None;
    let mut extra_flags: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            extra_flags.extend(args[i + 1..].iter().cloned());
            break;
        }
        let next = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing argument for {flag}"))
        };
        match a {
            "--self-test" => self_test = true,
            "--check-elf" => check_elf = Some(PathBuf::from(next(&mut i, a)?)),
            "--compiler" => compiler = Some(next(&mut i, a)?),
            "--ar" => ar_tool = next(&mut i, a)?,
            "--libgcc" => libgcc = Some(PathBuf::from(next(&mut i, a)?)),
            "--member" => member = next(&mut i, a)?,
            "--output" => output = Some(PathBuf::from(next(&mut i, a)?)),
            other => extra_flags.push(other.to_string()),
        }
        i += 1;
    }

    if self_test {
        unwind::run_self_test()?;
        return Ok(0);
    }
    if let Some(elf) = check_elf {
        unwind::check_elf_file(&elf)?;
        return Ok(0);
    }
    let out_path = output.ok_or("--output is required unless --self-test or --check-elf is used")?;
    let libgcc_path = if let Some(p) = libgcc {
        p
    } else if let Some(cc) = compiler {
        unwind::resolve_libgcc(&cc, &extra_flags)?
    } else {
        return Err("either --compiler or --libgcc is required".into());
    };
    let raw = unwind::extract_ar_member(&ar_tool, &libgcc_path, &member)?;
    let (patched, mrs_n, popm_n) = unwind::patch_elf_gcs_instructions(&raw)?;
    unwind::write_if_changed(&out_path, &patched)?;
    println!(
        "patch-switch-libgcc-unwind: {}({member}) -> {} (patched {mrs_n} gcspr_el0 MRS, {popm_n} gcspopm)",
        libgcc_path.display(),
        out_path.display()
    );
    Ok(0)
}

fn cmd_process_manifest(args: &[String]) -> Result<i32, String> {
    let mut exheader: Option<PathBuf> = None;
    let mut code_bin: Option<PathBuf> = None;
    let mut romfs_image: Option<PathBuf> = None;
    let mut exefs_dir: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut expected_sha: Option<String> = None;
    let mut relative_paths = false;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing argument for {flag}"))
        };
        match a {
            "--exheader" => exheader = Some(PathBuf::from(next(&mut i, a)?)),
            "--code-bin" => code_bin = Some(PathBuf::from(next(&mut i, a)?)),
            "--romfs-image" => romfs_image = Some(PathBuf::from(next(&mut i, a)?)),
            "--exefs-dir" => exefs_dir = Some(PathBuf::from(next(&mut i, a)?)),
            "--output" => output = Some(PathBuf::from(next(&mut i, a)?)),
            "--expected-code-sha256" => expected_sha = Some(next(&mut i, a)?),
            "--relative-paths" => relative_paths = true,
            other => return Err(format!("unknown argument for process-manifest: {other}")),
        }
        i += 1;
    }

    let exheader = exheader.ok_or("missing --exheader")?;
    let code_bin = code_bin.ok_or("missing --code-bin")?;
    let romfs_image = romfs_image.ok_or("missing --romfs-image")?;
    let output = output.ok_or("missing --output")?;

    let built = manifest::build_process_manifest(
        &exheader,
        &code_bin,
        &romfs_image,
        exefs_dir.as_deref(),
        relative_paths,
    )?;
    if let Some(ref exp) = expected_sha {
        if !built.code_sha256.eq_ignore_ascii_case(exp) {
            return Err(format!(
                "code.bin SHA-256 mismatch: expected {exp}, got {}",
                built.code_sha256
            ));
        }
    }
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    fs::write(&output, built.json.as_bytes())
        .map_err(|e| format!("write {}: {e}", output.display()))?;
    println!(
        "SM3DL process manifest: entry=0x{:08x} segments={} output={}",
        built.entrypoint,
        built.segment_count,
        output.display()
    );
    Ok(0)
}

fn cmd_extract_dump(args: &[String]) -> Result<i32, String> {
    let mut check_only = false;
    let mut allow_any = false;
    let mut supported: Option<PathBuf> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--check-only" => check_only = true,
            "--allow-any" => allow_any = true,
            "--supported" => {
                i += 1;
                supported = Some(PathBuf::from(
                    args.get(i).ok_or("missing argument for --supported")?,
                ));
            }
            other => positional.push(other.to_string()),
        }
        i += 1;
    }
    let supported_path = supported.unwrap_or_else(|| PathBuf::from("kit/supported.json"));
    if check_only {
        if positional.len() != 1 {
            return Err("usage: extract-dump --check-only [--supported PATH] <DUMP>".into());
        }
        ctr_extract::check_only_dump(Path::new(&positional[0]), &supported_path)?;
        return Ok(0);
    }
    if positional.len() != 2 {
        return Err(
            "usage: extract-dump [--supported PATH | --allow-any] <DUMP> <OUT_DIR>".into(),
        );
    }
    ctr_extract::extract_dump_opt(
        Path::new(&positional[0]),
        Path::new(&positional[1]),
        if allow_any {
            None
        } else {
            Some(supported_path.as_path())
        },
    )?;
    Ok(0)
}

fn cmd_ninja_progress(args: &[String]) -> Result<i32, String> {
    let Some(sep) = args.iter().position(|a| a == "--") else {
        eprintln!("usage: ninja-progress LOG_FILE -- ninja [args...]");
        return Ok(64);
    };
    if sep != 1 || sep + 1 >= args.len() {
        eprintln!("usage: ninja-progress LOG_FILE -- ninja [args...]");
        return Ok(64);
    }
    ninja::run_ninja_progress(Path::new(&args[0]), &args[sep + 1..])
}

fn cmd_setup_switch(args: &[String]) -> Result<i32, String> {
    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let exe_dir = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let mut positional: Vec<PathBuf> = Vec::new();
    let mut nro_path: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut game_config_path: Option<PathBuf> = None;
    let mut supported_path: Option<PathBuf> = None;
    let mut ips_patch_path: Option<PathBuf> = None;
    let mut in_place_patch = false;
    let mut allow_any = false;
    let mut sample_profile = false;
    let mut version_override: Option<String> = None;
    let mut shader_pack_tool: Option<PathBuf> = None;
    let mut extra_fragment_states_path: Option<PathBuf> = None;
    let mut skip_shaders = false;
    let mut compress_plugin = true;
    let mut jobs = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing argument for {flag}"))
        };
        match a {
            "--nro" => nro_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--out" | "-o" => out_dir = Some(PathBuf::from(next(&mut i, a)?)),
            "--game-config" => game_config_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--supported" => supported_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--ips" | "--patch" => ips_patch_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--in-place-patch" => in_place_patch = true,
            "--allow-any" => allow_any = true,
            "--aot-sample-profile" => sample_profile = true,
            "--shader-pack-tool" => shader_pack_tool = Some(PathBuf::from(next(&mut i, a)?)),
            "--extra-fragment-states" => {
                extra_fragment_states_path = Some(PathBuf::from(next(&mut i, a)?))
            }
            "--skip-shaders" => skip_shaders = true,
            "--no-compress-plugin" => compress_plugin = false,
            "--version" => version_override = Some(next(&mut i, a)?),
            "--jobs" | "-j" => {
                jobs = next(&mut i, a)?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --jobs: {e}"))?;
                if jobs == 0 {
                    return Err("--jobs must be at least 1".to_string());
                }
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option for setup-switch: {other}"));
            }
            pos => {
                positional.push(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let mut extra_patch_search_dirs = vec![cwd.clone()];
    if let Some(ref ed) = exe_dir {
        if ed != &cwd {
            extra_patch_search_dirs.push(ed.clone());
        }
    }

    let mut dump_path: Option<PathBuf> = None;
    match positional.len() {
        0 => {}
        1 => {
            let only = positional.remove(0);
            if ips_patch_path.is_none() && starboard_kit_tools::ips::looks_like_code_patch_path(&only)
            {
                ips_patch_path = Some(only);
            } else {
                dump_path = Some(only);
            }
        }
        2 => {
            let second = positional.pop().unwrap();
            let first = positional.pop().unwrap();
            if ips_patch_path.is_some() {
                return Err(format!(
                    "unexpected extra argument for setup-switch: {}",
                    second.display()
                ));
            }
            let first_patch = starboard_kit_tools::ips::looks_like_code_patch_path(&first);
            let second_patch = starboard_kit_tools::ips::looks_like_code_patch_path(&second);
            match (first_patch, second_patch) {
                (true, false) => {
                    ips_patch_path = Some(first);
                    dump_path = Some(second);
                }
                (false, true) => {
                    dump_path = Some(first);
                    ips_patch_path = Some(second);
                }
                (true, true) => {
                    return Err(format!(
                        "two code patches supplied ('{}' and '{}'); pass at most one code patch",
                        first.display(),
                        second.display(),
                    ));
                }
                (false, false) => {
                    return Err(format!(
                        "unexpected extra argument for setup-switch: {}",
                        second.display()
                    ));
                }
            }
        }
        _ => {
            return Err(format!(
                "unexpected extra argument for setup-switch: {}",
                positional[2].display()
            ));
        }
    }

    let mut explicit_existing_install: Option<(PathBuf, PathBuf)> = None;
    if let Some(ref candidate) = dump_path {
        if candidate.is_dir() {
            if let Ok(cfg) = switch_setup::resolve_game_config(game_config_path.as_deref()) {
                if let Some(target) =
                    switch_setup::resolve_existing_switch_install_target(candidate, &cfg)
                {
                    explicit_existing_install = Some(target);
                    dump_path = None;
                }
            }
        }
    }

    let located_dump = if explicit_existing_install.is_some() {
        None
    } else {
        match dump_path {
            Some(p) => Some(p),
            None => switch_setup::find_single_dump_in_dir(&cwd)?,
        }
    };

    let summary = if let Some(dump_path) = located_dump {
        if nro_path.is_none() {
            let cfg = switch_setup::resolve_game_config(game_config_path.as_deref())?;
            nro_path = switch_setup::find_default_nro_named(exe_dir.as_deref(), &cwd, &cfg.nro_name);
        }
        if (!skip_shaders || compress_plugin) && shader_pack_tool.is_none() {
            shader_pack_tool =
                starboard_kit_tools::shader_pack::find_shader_pack_tool(exe_dir.as_deref(), &cwd);
        }
        if extra_fragment_states_path.is_none() && game_config_path.is_none() {
            extra_fragment_states_path =
                starboard_kit_tools::shader_pack::find_extra_fragment_states(
                    exe_dir.as_deref(),
                    &cwd,
                );
        }
        let out_sd_root = out_dir.unwrap_or_else(|| cwd.join("sd"));
        switch_setup::run_switch_setup(&switch_setup::SwitchSetupOptions {
            dump_path,
            nro_path,
            out_sd_root,
            game_config_path,
            supported_path,
            ips_patch_path,
            extra_patch_search_dirs,
            dual_payload: !in_place_patch,
            allow_any,
            jobs,
            sample_profile,
            version_override,
            shader_pack_tool,
            extra_fragment_states_path,
            skip_shaders,
            compress_plugin,
        })?
    } else {
        let cfg = switch_setup::resolve_game_config(game_config_path.as_deref())?;
        let existing_install = explicit_existing_install.or_else(|| {
            switch_setup::find_existing_switch_install(
                out_dir.as_deref(),
                &cwd,
                exe_dir.as_deref(),
                false,
                &cfg,
            )
        });
        let Some((existing_sd_root, existing_install_dir)) = existing_install else {
            if let Some(ref patch) = ips_patch_path {
                return Err(format!(
                    "code patch '{}' found, but no game dump or existing Switch install ({}/game/) was found; pass a dump or --out <SD_DIR>",
                    patch.display(),
                    cfg.sd_dir,
                ));
            }
            return Err(
                "usage: starboard-kit-tools setup-switch <DUMP> [PATCH] [--nro <nro>] [--out DIR]"
                    .to_string(),
            );
        };
        if compress_plugin && shader_pack_tool.is_none() {
            shader_pack_tool =
                starboard_kit_tools::shader_pack::find_shader_pack_tool(exe_dir.as_deref(), &cwd);
        }
        switch_setup::run_switch_patch_install(&switch_setup::SwitchPatchInstallOptions {
            install_dir: existing_install_dir,
            out_sd_root: existing_sd_root,
            game_config_path,
            ips_patch_path,
            extra_patch_search_dirs,
            jobs,
            sample_profile,
            shader_pack_tool,
            compress_plugin,
        })?
    };
    if summary.patch_only_fast_path {
        println!(
            "setup-switch code patch complete in {:.2}s ({} functions, {:.1} MB patch plugin -> {})",
            summary.elapsed_secs,
            summary.code_patch_functions,
            summary.code_patch_plugin_bytes as f64 / (1024.0 * 1024.0),
            summary
                .code_patch_plugin_path
                .as_deref()
                .unwrap_or(&summary.plugin_path)
                .display(),
        );
    } else {
        println!(
            "setup-switch complete in {:.2}s ({} functions, {:.1} MB plugin -> {})",
            summary.elapsed_secs,
            summary.total_functions,
            summary.plugin_bytes as f64 / (1024.0 * 1024.0),
            summary.plugin_path.display()
        );
    }
    Ok(0)
}

fn cmd_pack_release_manifest(args: &[String]) -> Result<i32, String> {
    let mut nro: Option<PathBuf> = None;
    let mut verify: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut version = String::new();
    let mut nro_url = String::new();
    let mut tag = String::new();
    let mut commit = String::new();
    let mut published_at = String::new();
    let mut title_plugin_abi: Option<u32> = None;
    let mut memory_write_obs_abi: Option<u32> = None;
    let mut notes = String::new();
    let mut check_elf: Option<PathBuf> = None;
    let mut repo_root: Option<PathBuf> = None;
    let mut write_sha256 = false;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing argument for {flag}"))
        };
        match a {
            "--nro" => nro = Some(PathBuf::from(next(&mut i, a)?)),
            "--verify" => verify = Some(PathBuf::from(next(&mut i, a)?)),
            "--out" => out = Some(PathBuf::from(next(&mut i, a)?)),
            "--version" => version = next(&mut i, a)?,
            "--nro-url" => nro_url = next(&mut i, a)?,
            "--tag" => tag = next(&mut i, a)?,
            "--commit" => commit = next(&mut i, a)?,
            "--published-at" => published_at = next(&mut i, a)?,
            "--title-plugin-abi" => {
                title_plugin_abi = Some(
                    next(&mut i, a)?
                        .parse::<u32>()
                        .map_err(|e| format!("invalid --title-plugin-abi: {e}"))?,
                );
            }
            "--memory-write-obs-abi" => {
                memory_write_obs_abi = Some(
                    next(&mut i, a)?
                        .parse::<u32>()
                        .map_err(|e| format!("invalid --memory-write-obs-abi: {e}"))?,
                );
            }
            "--notes" => notes = next(&mut i, a)?,
            "--check-elf" => check_elf = Some(PathBuf::from(next(&mut i, a)?)),
            "--repo-root" => repo_root = Some(PathBuf::from(next(&mut i, a)?)),
            "--write-sha256" => write_sha256 = true,
            other => return Err(format!("unknown argument for pack-switch-release-manifest: {other}")),
        }
        i += 1;
    }

    let nro_path = nro.ok_or("missing required --nro")?;
    if let Some(verify_path) = verify {
        let m = match release_manifest::verify_manifest_against_nro(&verify_path, &nro_path) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("pack-switch-release-manifest: {e}");
                return Ok(2);
            }
        };
        println!(
            "verified {} against {} (version={} abi={}/{} size={} sha256={}...)",
            verify_path.display(),
            nro_path.display(),
            m.version,
            m.title_plugin_abi,
            m.memory_write_obs_abi,
            m.nro_size,
            &m.nro_sha256[..12.min(m.nro_sha256.len())]
        );
        return Ok(0);
    }

    let out_path = out.ok_or("--version, --nro-url, and --out are required unless --verify is used")?;
    if version.is_empty() || nro_url.is_empty() {
        return Err("--version, --nro-url, and --out are required unless --verify is used".into());
    }
    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let eff_repo = repo_root.or_else(|| {
        if cwd
            .join("tools/sm3dl/native_game_runtime/sm3dl_title_whole_aot_abi.h")
            .is_file()
        {
            Some(cwd.clone())
        } else {
            None
        }
    });
    if commit.is_empty() {
        if let Some(ref rr) = eff_repo {
            commit = release_manifest::git_head_short(rr);
        }
    }

    let m = match release_manifest::build_manifest(
        &nro_path,
        &release_manifest::BuildManifestOptions {
            version: &version,
            nro_url: &nro_url,
            tag: &tag,
            commit: &commit,
            published_at: &published_at,
            title_plugin_abi,
            memory_write_obs_abi,
            notes: &notes,
            check_elf: check_elf.as_deref(),
            repo_root: eff_repo.as_deref(),
        },
    ) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("pack-switch-release-manifest: {e}");
            return Ok(2);
        }
    };

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    fs::write(&out_path, m.to_json_pretty().as_bytes())
        .map_err(|e| format!("write {}: {e}", out_path.display()))?;
    if write_sha256 {
        let nro_name = nro_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("sm3dl.nro");
        let sha_path = out_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(format!("{nro_name}.sha256"));
        fs::write(&sha_path, format!("{}  {nro_name}\n", m.nro_sha256))
            .map_err(|e| format!("write {}: {e}", sha_path.display()))?;
    }
    println!(
        "wrote {} (version={} abi={}/{} size={} sha256={})",
        out_path.display(),
        m.version,
        m.title_plugin_abi,
        m.memory_write_obs_abi,
        m.nro_size,
        m.nro_sha256
    );
    Ok(0)
}

fn cmd_check_menu_defaults(args: &[String]) -> Result<i32, String> {
    let path = args.first().map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from("tools/sm3dl/native_game_runtime/sm3dl_native_settings_menu_runtime.cpp")
    });
    let text = fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let bad = dev_checks::check_menu_defaults_text(&text);
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("file");
    if !bad.is_empty() {
        eprintln!(
            "{fname}: rows on by default without an explicit off text (std::string(\"0\")): {}",
            bad.join(", ")
        );
        return Ok(1);
    }
    println!("check-menu-defaults: every default-on row of {fname} writes 0 for off");
    Ok(0)
}

fn cmd_check_pica_shaders(args: &[String]) -> Result<i32, String> {
    let targets: Vec<PathBuf> = if args.is_empty() {
        vec![PathBuf::from("tools/sm3dl/native_pica_frontend/profiles")]
    } else {
        args.iter().map(PathBuf::from).collect()
    };
    match dev_checks::check_pica_shader_inventories(&targets) {
        Ok((files, shaders)) => {
            println!("check-pica-shaders: ok ({files} file(s), {shaders} shaders verified)");
            Ok(0)
        }
        Err(errs) => {
            for e in errs.iter().take(20) {
                eprintln!("FAIL: {e}");
            }
            if errs.len() > 20 {
                eprintln!("... and {} more error(s)", errs.len() - 20);
            }
            Ok(1)
        }
    }
}

fn run() -> Result<i32, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_usage();
        return Ok(0);
    }
    let sub = args[0].as_str();
    let rest = &args[1..];
    match sub {
        "setup-switch" => cmd_setup_switch(rest),
        "pack-switch-release-manifest" => cmd_pack_release_manifest(rest),
        "check-elf" => {
            if rest.len() != 1 {
                return Err("usage: starboard-kit-tools check-elf <ELF>".into());
            }
            unwind::check_elf_file(Path::new(&rest[0]))?;
            Ok(0)
        }
        "patch-unwind" => cmd_patch_unwind(rest),
        "runtime-fingerprint" => {
            let repo = rest
                .first()
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            let fp = fingerprint::compute_runtime_fingerprint(&repo)?;
            println!("{fp}");
            Ok(0)
        }
        "generated-digest" => {
            if rest.len() != 1 {
                return Err("usage: starboard-kit-tools generated-digest <DIR>".into());
            }
            let d = fingerprint::compute_generated_digest(Path::new(&rest[0]))?;
            println!("{d}");
            Ok(0)
        }
        "process-manifest" => cmd_process_manifest(rest),
        "extract-dump" => cmd_extract_dump(rest),
        "ninja-progress" => cmd_ninja_progress(rest),
        "check-menu-defaults" => cmd_check_menu_defaults(rest),
        "check-pica-shaders" => cmd_check_pica_shaders(rest),
        "check-legacy-names" => {
            let repo = rest
                .first()
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            let (bad_paths, bad_files) = dev_checks::check_legacy_names(&repo)?;
            if !bad_paths.is_empty() {
                eprintln!("Paths still matching ({}):", bad_paths.len());
                for p in bad_paths.iter().take(30) {
                    eprintln!("  {p}");
                }
            }
            if !bad_files.is_empty() {
                eprintln!("Files still matching ({}):", bad_files.len());
                for p in bad_files.iter().take(30) {
                    eprintln!("  {p}");
                }
            }
            if bad_paths.is_empty() && bad_files.is_empty() {
                println!("check-legacy-names: ok (zero legacy matches outside LICENSES/)");
                Ok(0)
            } else {
                Ok(1)
            }
        }
        "console-log-summary" => {
            if rest.len() != 1 {
                return Err("usage: starboard-kit-tools console-log-summary <LOGDIR>".into());
            }
            print!("{}", dev_checks::format_console_log_summary(Path::new(&rest[0]))?);
            Ok(0)
        }
        "soak-summary" => {
            if rest.is_empty() {
                return Err("usage: starboard-kit-tools soak-summary <LOGDIR> [LABEL]".into());
            }
            let dir = Path::new(&rest[0]);
            let label = rest
                .get(1)
                .map(|s| s.as_str())
                .or_else(|| dir.file_name().and_then(|s| s.to_str()))
                .unwrap_or("soak");
            print!("{}", dev_checks::format_soak_summary(dir, label)?);
            Ok(0)
        }
        "abcycle-summary" => {
            if rest.is_empty() {
                return Err(
                    "usage: starboard-kit-tools abcycle-summary <LOGDIR_OR_PERF> [FIELD ...]".into(),
                );
            }
            print!(
                "{}",
                log_tools::format_abcycle_summary(Path::new(&rest[0]), &rest[1..])?
            );
            Ok(0)
        }
        "held-split" => {
            if rest.is_empty() {
                return Err("usage: starboard-kit-tools held-split <PERF> [PERF ...]".into());
            }
            let paths: Vec<PathBuf> = rest.iter().map(PathBuf::from).collect();
            print!("{}", log_tools::format_held_split(&paths)?);
            Ok(0)
        }
        "hang-symbols" => {
            let mut opts = log_tools::HangSymbolsOptions::default();
            let mut pos: Vec<String> = Vec::new();
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--module" => {
                        i += 1;
                        opts.module = Some(rest.get(i).ok_or("missing --module")?.clone());
                    }
                    "--nm" => {
                        i += 1;
                        opts.nm = rest.get(i).ok_or("missing --nm")?.clone();
                    }
                    "--cxxfilt" => {
                        i += 1;
                        opts.cxxfilt = rest.get(i).ok_or("missing --cxxfilt")?.clone();
                    }
                    "--only-named" => opts.only_named = true,
                    other if other.starts_with('-') => {
                        return Err(format!("unknown option for hang-symbols: {other}"));
                    }
                    p => pos.push(p.to_string()),
                }
                i += 1;
            }
            if pos.len() != 2 {
                return Err(
                    "usage: starboard-kit-tools hang-symbols <REPORT> <ELF> [--module M] [--nm NM] [--cxxfilt F] [--only-named]".into(),
                );
            }
            let (stdout, stderr) =
                log_tools::format_hang_symbols(Path::new(&pos[0]), Path::new(&pos[1]), &opts)?;
            print!("{stdout}");
            eprint!("{stderr}");
            Ok(0)
        }
        "runs-table" => {
            if rest.len() != 1 {
                return Err("usage: starboard-kit-tools runs-table <LOGDIR>".into());
            }
            print!("{}", log_tools::format_runs_table(Path::new(&rest[0]))?);
            Ok(0)
        }
        "sweep-compare" => {
            let mut flicker_dir =
                PathBuf::from(env::var("FLICKER_DIR").unwrap_or_else(|_| "work/flicker".into()));
            let mut slice = rest;
            if slice.len() >= 2 && slice[0] == "--dir" {
                flicker_dir = PathBuf::from(&slice[1]);
                slice = &slice[2..];
            }
            if slice.is_empty() {
                return Err(
                    "usage: starboard-kit-tools sweep-compare [--dir DIR] <NEW> [OLD ...]".into(),
                );
            }
            print!(
                "{}",
                log_tools::format_sweep_compare(&flicker_dir, &slice[0], &slice[1..])?
            );
            Ok(0)
        }
        "perf-split" => {
            if rest.len() != 1 {
                return Err("usage: starboard-kit-tools perf-split <LOGDIR>".into());
            }
            print!("{}", log_tools::run_perf_split(Path::new(&rest[0]))?);
            Ok(0)
        }
        "save-craft" => {
            if rest.is_empty() {
                return Err("usage: starboard-kit-tools save-craft <OUTDIR> [off=hex ...]".into());
            }
            print!("{}", port_tools::run_save_craft(Path::new(&rest[0]), &rest[1..], None, None)?);
            Ok(0)
        }
        "deko3d-shader-pack" => {
            let mut opts = port_tools::ShaderPackOptions::default();
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--src" => {
                        i += 1;
                        opts.src_dirs.push(PathBuf::from(rest.get(i).ok_or("missing --src")?));
                    }
                    "--glsl" => {
                        i += 1;
                        opts.glsl_dirs.push(PathBuf::from(rest.get(i).ok_or("missing --glsl")?));
                    }
                    "--pack" => {
                        i += 1;
                        opts.in_packs.push(PathBuf::from(rest.get(i).ok_or("missing --pack")?));
                    }
                    "-o" | "--output" => {
                        i += 1;
                        opts.output = Some(PathBuf::from(rest.get(i).ok_or("missing --output")?));
                    }
                    "--uam" => {
                        i += 1;
                        opts.uam = rest.get(i).ok_or("missing --uam")?.clone();
                    }
                    "-j" | "--jobs" => {
                        i += 1;
                        opts.jobs = rest
                            .get(i)
                            .ok_or("missing --jobs")?
                            .parse::<usize>()
                            .map_err(|_| "invalid --jobs")?;
                    }
                    "--selftest" => opts.selftest = true,
                    other => return Err(format!("unknown option for deko3d-shader-pack: {other}")),
                }
                i += 1;
            }
            let (code, msg) = port_tools::run_deko3d_shader_pack(&opts)?;
            print!("{msg}");
            Ok(code)
        }
        "pack-check" => {
            if rest.len() < 2 {
                return Err("usage: starboard-kit-tools pack-check <PACK> <SRCDIR>...".into());
            }
            let dirs: Vec<PathBuf> = rest[1..].iter().map(PathBuf::from).collect();
            print!("{}", port_tools::run_pack_check(Path::new(&rest[0]), &dirs)?);
            Ok(0)
        }
        "fast-shader-texts" => {
            if rest.len() != 2 {
                return Err("usage: starboard-kit-tools fast-shader-texts <SRC_DIR> <OUT_DIR>".into());
            }
            print!(
                "{}",
                port_tools::run_fast_shader_texts(Path::new(&rest[0]), Path::new(&rest[1]))?
            );
            Ok(0)
        }
        "perf-threads" => {
            if rest.is_empty() || rest.len() > 3 {
                return Err("usage: starboard-kit-tools perf-threads <FLAT.txt> [N] [MS]".into());
            }
            let n = rest.get(1).map(|s| s.parse::<usize>()).transpose().map_err(|_| "invalid N")?.unwrap_or(25);
            let ms = rest.get(2).map(|s| s.parse::<f64>()).transpose().map_err(|_| "invalid MS")?.unwrap_or(0.5);
            print!("{}", port_tools::format_perf_threads(Path::new(&rest[0]), n, ms)?);
            Ok(0)
        }
        "save-window-summary" => {
            if rest.is_empty() {
                return Err("usage: starboard-kit-tools save-window-summary <LABEL>...".into());
            }
            print!("{}", port_tools::format_save_window_summary(rest, Path::new("work/ab"))?);
            Ok(0)
        }
        "pm-callers" => {
            if rest.len() < 2 || rest.len() > 3 {
                return Err("usage: starboard-kit-tools pm-callers <TAG> <LEAF> [N]".into());
            }
            let n = rest.get(2).map(|s| s.parse::<usize>()).transpose().map_err(|_| "invalid N")?.unwrap_or(8);
            print!("{}", port_tools::run_pm_callers(&rest[0], &rest[1], n)?);
            Ok(0)
        }
        "pm-inclusive" => {
            if rest.len() < 3 {
                return Err("usage: starboard-kit-tools pm-inclusive <TAG> <ROLEKEY> <PAT>...".into());
            }
            print!("{}", port_tools::run_pm_inclusive(&rest[0], &rest[1], &rest[2..])?);
            Ok(0)
        }
        "flick-steps" => {
            if rest.len() != 2 {
                return Err("usage: starboard-kit-tools flick-steps <LIST> <SHOTS_DIR>".into());
            }
            print!("{}", port_tools::format_flick_steps(Path::new(&rest[0]), Path::new(&rest[1]))?);
            Ok(0)
        }
        other => Err(format!("unknown subcommand: {other} (run with --help)")),
    }
}

fn main() {
    match run() {
        Ok(code) => process::exit(code),
        Err(e) => {
            eprintln!("{e}");
            process::exit(1);
        }
    }
}
