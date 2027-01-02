//! `sm3dl-aot-gen`: Zero-dependency direct ARM32 -> AArch64 ELF64 `.o` AOT compiler CLI.
//!
//! Supports two modes:
//!   1. Drop-in program/selection JSON mode:
//!        sm3dl-aot-gen --program <aot_program.json> --selection <selection.json> \
//!                      --code <code.bin> --out-dir <dir> [--shards 16] [--jobs J] \
//!                      [--vfp-mode 2] [--block-entry-hooks | --no-block-entry-hooks] \
//!                      [--lean-stats | --no-lean-stats] [--no-fast-indirect] \
//!                      [--no-literal-folding] [--code-base 0x100000]
//!
//!   2. One-shot 3DS CTR ROM mode (Crate 2 discover + Crate 3 compile in one process!):
//!        sm3dl-aot-gen --code <code.bin> --exheader <exheader.bin> --out-dir <dir> \
//!                      [--shards 16] [--jobs J] [--write-program-dir <dir>] ...

use std::collections::{BTreeSet, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use starboard_arm32::sha256::sha256_hex;
use starboard_arm32_to_a64::abi::builtin_title_tables_for_code;
use starboard_arm32_to_a64::cpp_emitter::{compile_program_to_cpp_dir, CppCompileOptions};
use starboard_arm32_to_a64::game_config::load_game_config;
use starboard_arm32_to_a64::ir::build_ir_from_program;
use starboard_arm32_to_a64::json_loader::{load_program_and_selection, load_selection_only};
use starboard_arm32_to_a64::shard::{
    compile_program_to_dir, compile_program_to_switch_plugin, CompileOptions,
};
use starboard_ctr_discover::{
    discover_program, discover_program_fast, parse_exheader_segments, render_closed_selection_json,
    render_inventory_csv,
    render_program_manifest_json,
};

fn parse_u32_hex_or_dec(s: &str) -> Result<u32, String> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).map_err(|e| format!("bad hex u32 '{s}': {e}"))
    } else {
        s.parse::<u32>().map_err(|e| format!("bad u32 '{s}': {e}"))
    }
}

fn parse_start_len(s: &str) -> Result<(u32, u32), String> {
    let (a, b) = s
        .split_once(':')
        .or_else(|| s.split_once('+'))
        .ok_or_else(|| format!("expected START:LEN range, got '{s}'"))?;
    Ok((parse_u32_hex_or_dec(a)?, parse_u32_hex_or_dec(b)?))
}

fn print_usage() {
    eprintln!(
        "Usage:\n\
         \x20 Mode 1 (JSON): sm3dl-aot-gen --program <json> --selection <json> --code <bin> --out-dir <dir> [opts]\n\
         \x20 Mode 2 (ROM):  sm3dl-aot-gen --code <bin> --exheader <bin> [--selection <json>] --out-dir <dir> [opts]\n\
         Options:\n\
         \x20 --emit-switch-plugin PATH   Emit a standalone zero-dependency AArch64 ET_DYN Switch plugin (.so)\n\
         \x20 --emit-cpp                  Emit portable C++20 shards (.cpp) instead of AArch64 ELF64 .o\n\
         \x20 --shards N                  Number of output shards (default: 16)\n\
         \x20 --jobs N                    Parallel worker threads (default: available CPUs)\n\
         \x20 --vfp-mode 0|1|2            ELF64 .o VFP mode: 0=soft, 1=native, 2=native+zero-aware (default: 2)\n\
         \x20 --abi-version 3|4           AArch64 AOT ABI version: 3=legacy v3 (default), 4=Phase-2A v4\n\
         \x20 --native-vfp-aarch64        In --emit-cpp mode, emit AArch64 native VFP fast paths\n\
         \x20 --vfp-zero-aware            In --emit-cpp mode, guard native VFP ops on +/-0.0\n\
         \x20 --no-tail-calls             In --emit-cpp mode, disable direct tail calls\n\
         \x20 --huge-function-instructions N   In --emit-cpp mode, no-O2 threshold (default: 4000)\n\
         \x20 --giant-function-instructions N  In --emit-cpp mode, separate-TU threshold (default: 0)\n\
         \x20 --block-entry-hooks         Enable block entry hook checks (default in --emit-cpp; disables fast ABI in .o)\n\
         \x20 --no-block-entry-hooks      Disable block entry hooks (default in .o mode)\n\
         \x20 --lean-stats                Omit per-call stats counters (default)\n\
         \x20 --no-lean-stats             Emit per-call stats counters\n\
         \x20 --no-fast-indirect          Disable fast-ABI indirect dispatch\n\
         \x20 --no-literal-folding        Disable immutable PC-relative literal folding\n\
         \x20 --aot-sample-profile        Emit opt-in 500us sampling profiler + slow-path counters (also via SM3DL_AOT_SAMPLE_PROFILE=1)\n\
         \x20 --no-wcache                 Disable write-page cache registers (also via SM3DL_AOT_NO_WCACHE=1)\n\
         \x20 --za-outline                Outline zero-aware VFP checks to `.cold` (default; inline in `.cold` for loops, `Za*` helper outside loops)\n\
         \x20 --no-za-outline             Opt-out: keep zero-aware VFP checks inline in `.hot` (also via SM3DL_AOT_NO_ZA_OUTLINE=1)\n\
         \x20 --game-config PATH          Load game external_access & excluded_literal_ranges from starboard-game.json\n\
         \x20 --no-sm3dl-defaults         Disable built-in SM3DL external access & excluded literal ranges\n\
         \x20 --code-base ADDR            Guest code base address (default: 0x00100000)\n\
         \x20 --exclude-literal START:LEN Exclude host-written text range from literal folding\n\
         \x20 --profile NAME              Discovery profile name for inventory.csv (default: ctr)\n\
         \x20 --write-program-dir DIR     In ROM mode, also write aot_program.json/functions.json/inventory.csv"
    );
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return Ok(());
    }

    let mut program_path: Option<PathBuf> = None;
    let mut selection_path: Option<PathBuf> = None;
    let mut code_path: Option<PathBuf> = None;
    let mut exheader_path: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut switch_plugin_out: Option<PathBuf> = None;
    let mut write_program_dir: Option<PathBuf> = None;
    let mut profile = String::from("ctr");

    let mut emit_cpp = false;
    let mut opts = CompileOptions::default();
    let mut cpp_opts = CppCompileOptions::default();
    let mut explicit_block_entry_hooks: Option<bool> = None;
    let mut explicit_sample_profile: Option<bool> = None;
    let mut explicit_wcache: Option<bool> = None;
    let mut explicit_za_outline: Option<bool> = None;
    let mut use_sm3dl_defaults = true;
    let mut game_config_path: Option<PathBuf> = None;
    let mut extra_excluded_literals: Vec<(u32, u32)> = Vec::new();
    let mut explicit_code_base: Option<u32> = None;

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
            "--program" => program_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--selection" => selection_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--code" => code_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--exheader" => exheader_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--out-dir" | "--output" => out_dir = Some(PathBuf::from(next(&mut i, a)?)),
            "--emit-switch-plugin" => switch_plugin_out = Some(PathBuf::from(next(&mut i, a)?)),
            "--write-program-dir" => write_program_dir = Some(PathBuf::from(next(&mut i, a)?)),
            "--profile" => profile = next(&mut i, a)?,
            "--emit-cpp" => emit_cpp = true,
            "--shards" => {
                let n = next(&mut i, a)?
                    .parse::<usize>()
                    .map_err(|e| format!("bad --shards: {e}"))?;
                opts.shard_count = n;
                cpp_opts.shard_count = n;
            }
            "--jobs" | "-j" => {
                let n = next(&mut i, a)?
                    .parse::<usize>()
                    .map_err(|e| format!("bad --jobs: {e}"))?;
                opts.jobs = n;
                cpp_opts.jobs = n;
            }
            "--vfp-mode" => {
                let m = next(&mut i, a)?
                    .parse::<u8>()
                    .map_err(|e| format!("bad --vfp-mode: {e}"))?;
                if m > 2 {
                    return Err(format!("--vfp-mode must be 0, 1, or 2 (got {m})"));
                }
                opts.emit.vfp_mode = m;
            }
            "--abi-version" => {
                let v = next(&mut i, a)?
                    .parse::<u32>()
                    .map_err(|e| format!("bad --abi-version: {e}"))?;
                if v != 3 && v != 4 {
                    return Err(format!("--abi-version must be 3 or 4 (got {v})"));
                }
                opts.emit.abi_version = v;
            }
            s if s.starts_with("--abi-version=") => {
                let val = &s["--abi-version=".len()..];
                let v = val
                    .parse::<u32>()
                    .map_err(|e| format!("bad --abi-version: {e}"))?;
                if v != 3 && v != 4 {
                    return Err(format!("--abi-version must be 3 or 4 (got {v})"));
                }
                opts.emit.abi_version = v;
            }
            "--native-vfp-aarch64" => cpp_opts.native_vfp_aarch64 = true,
            "--vfp-zero-aware" => cpp_opts.vfp_zero_aware = true,
            "--no-tail-calls" => cpp_opts.allow_tail_calls = false,
            "--huge-function-instructions" => {
                cpp_opts.huge_function_instructions = next(&mut i, a)?
                    .parse::<usize>()
                    .map_err(|e| format!("bad --huge-function-instructions: {e}"))?;
            }
            "--giant-function-instructions" => {
                cpp_opts.giant_function_instructions = next(&mut i, a)?
                    .parse::<usize>()
                    .map_err(|e| format!("bad --giant-function-instructions: {e}"))?;
            }
            "--block-entry-hooks" => explicit_block_entry_hooks = Some(true),
            "--no-block-entry-hooks" => explicit_block_entry_hooks = Some(false),
            "--lean-stats" => opts.emit.lean_stats = true,
            "--no-lean-stats" => opts.emit.lean_stats = false,
            "--no-fast-indirect" => opts.emit.fast_indirect = false,
            "--no-literal-folding" => {
                opts.emit.fold_literals = false;
                cpp_opts.fold_literals = false;
            }
            "--aot-sample-profile" => explicit_sample_profile = Some(true),
            "--no-aot-sample-profile" => explicit_sample_profile = Some(false),
            "--wcache" => explicit_wcache = Some(true),
            "--no-wcache" => explicit_wcache = Some(false),
            "--za-outline" => explicit_za_outline = Some(true),
            "--no-za-outline" => explicit_za_outline = Some(false),
            "--game-config" => game_config_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--no-sm3dl-defaults" | "--no-sm3dl-ext-access" => use_sm3dl_defaults = false,
            "--code-base" => explicit_code_base = Some(parse_u32_hex_or_dec(&next(&mut i, a)?)?),
            "--exclude-literal" => {
                extra_excluded_literals.push(parse_start_len(&next(&mut i, a)?)?);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    if let Some(hooks) = explicit_block_entry_hooks {
        opts.emit.block_entry_hooks = hooks;
        cpp_opts.block_entry_hooks = hooks;
    }
    let env_flag = |name: &str| -> bool {
        env::var(name)
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
            .unwrap_or(false)
    };
    opts.emit.sample_profile = explicit_sample_profile.unwrap_or_else(|| env_flag("SM3DL_AOT_SAMPLE_PROFILE"));
    opts.emit.enable_wcache = explicit_wcache.unwrap_or_else(|| !env_flag("SM3DL_AOT_NO_WCACHE"));
    opts.emit.enable_za_outline = explicit_za_outline.unwrap_or_else(|| !env_flag("SM3DL_AOT_NO_ZA_OUTLINE"));

    if switch_plugin_out.is_none() && out_dir.is_none() {
        return Err("missing required --out-dir or --emit-switch-plugin <PATH>".into());
    }
    if switch_plugin_out.is_some() && emit_cpp {
        return Err("--emit-switch-plugin cannot be combined with --emit-cpp".into());
    }
    if emit_cpp && opts.emit.abi_version != 3 {
        return Err("--abi-version 4 cannot be combined with --emit-cpp".into());
    }
    let t0 = Instant::now();

    let code_bytes = if let Some(ref cp) = code_path {
        fs::read(cp).map_err(|e| format!("read code {}: {e}", cp.display()))?
    } else {
        Vec::new()
    };

    if let Some(ref cfg_path) = game_config_path {
        let cfg = load_game_config(cfg_path)?;
        if code_bytes.is_empty() {
            opts.external_access = cfg.external_access;
            opts.excluded_literal_ranges = cfg.excluded_literal_ranges;
        } else {
            // A supported release with its own addresses (another region) uses its tables.
            let (external, excluded) =
                cfg.tables_for_code_sha256(&starboard_arm32::sha256::sha256_hex(&code_bytes));
            opts.external_access = external;
            opts.excluded_literal_ranges = excluded;
        }
    } else if let Some((external, excluded)) =
        builtin_title_tables_for_code(&code_bytes).filter(|_| use_sm3dl_defaults)
    {
        opts.external_access = external;
        opts.excluded_literal_ranges = excluded;
    } else {
        if use_sm3dl_defaults {
            if code_bytes.is_empty() {
                eprintln!(
                    "sm3dl-aot-gen: no --game-config and no --code provided: \
                     no external-access table or excluded literal ranges applied"
                );
            } else {
                eprintln!(
                    "sm3dl-aot-gen: no --game-config and code.bin is not Super Mario 3D Land: \
                     no external-access table or excluded literal ranges applied"
                );
            }
        }
        opts.external_access.clear();
        opts.excluded_literal_ranges.clear();
    }
    opts.excluded_literal_ranges.extend(extra_excluded_literals);
    cpp_opts.excluded_literal_ranges = opts.excluded_literal_ranges.clone();

    let (functions, external_entries, program_sha256, selection_sha256, literal_text_size) =
        if let Some(ref pp) = program_path {
            let sp = selection_path
                .as_ref()
                .ok_or("JSON mode (--program) requires --selection <functions.json>")?;
            let loaded = load_program_and_selection(pp, sp, &code_bytes)?;
            opts.code_base = explicit_code_base.unwrap_or(loaded.base);
            let mut ext: Vec<u32> = loaded.external_entries.into_iter().collect();
            ext.sort_unstable();
            (
                loaded.functions,
                ext,
                loaded.program_sha256,
                loaded.selection_sha256,
                loaded.executable_size,
            )
        } else if let Some(ref ep) = exheader_path {
            if code_bytes.is_empty() {
                return Err("ROM mode requires --code <code.bin>".into());
            }
            let ex_bytes =
                fs::read(ep).map_err(|e| format!("read exheader {}: {e}", ep.display()))?;
            let segs = parse_exheader_segments(&ex_bytes)?;
            opts.code_base = explicit_code_base.unwrap_or(segs.text.address);
            let (disc, _) = if write_program_dir.is_some() {
                discover_program(&code_bytes, &ex_bytes, &profile)?
            } else {
                discover_program_fast(&code_bytes, &ex_bytes, &profile)?
            };

            let prog_sha = if let Some(ref wdir) = write_program_dir {
                fs::create_dir_all(wdir)
                    .map_err(|e| format!("create write-program-dir {}: {e}", wdir.display()))?;
                let pjson = render_program_manifest_json(&disc);
                let (fjson, _, _) = render_closed_selection_json(&disc);
                let icvs = render_inventory_csv(&disc, &profile);
                let psha = sha256_hex(pjson.as_bytes());
                fs::write(wdir.join("aot_program.json"), pjson.as_bytes())
                    .map_err(|e| format!("write aot_program.json: {e}"))?;
                fs::write(wdir.join("functions.json"), fjson.as_bytes())
                    .map_err(|e| format!("write functions.json: {e}"))?;
                fs::write(wdir.join("inventory.csv"), icvs.as_bytes())
                    .map_err(|e| format!("write inventory.csv: {e}"))?;
                psha
            } else {
                sha256_hex(&code_bytes)
            };

            let (selected_opt, ext_entries, sel_sha) = if let Some(ref sp) = selection_path {
                let (sel_set, ext_set, sha) = load_selection_only(sp)?;
                let mut ext_vec: Vec<u32> = ext_set.into_iter().collect();
                ext_vec.sort_unstable();
                (Some(sel_set), ext_vec, sha)
            } else {
                let closed_entries: HashSet<u32> = disc
                    .functions
                    .iter()
                    .filter(|f| f.closed_static_cfg)
                    .map(|f| f.entry)
                    .collect();
                let mut ext_set: BTreeSet<u32> = BTreeSet::new();
                for f in &disc.functions {
                    if f.closed_static_cfg {
                        for &(_, tgt) in &f.direct_calls {
                            if !closed_entries.contains(&tgt) {
                                ext_set.insert(tgt);
                            }
                        }
                    }
                }
                let ext_vec: Vec<u32> = ext_set.into_iter().collect();
                (None, ext_vec, String::new())
            };

            let excluded_empty: HashSet<u32> = HashSet::new();
            let ir_funcs =
                build_ir_from_program(&disc, &code_bytes, selected_opt.as_ref(), &excluded_empty);
            let text_sz = if segs.text.size > 0 && segs.text.size <= code_bytes.len() {
                Some(segs.text.size)
            } else {
                None
            };
            (ir_funcs, ext_entries, prog_sha, sel_sha, text_sz)
        } else {
            return Err("must provide either --program <json> or --exheader <bin>".into());
        };

    cpp_opts.code_base = opts.code_base;

    // Match whole_aot_cpp.py: only fold literals from the immutable executable text slice
    // when executable_size / text_size is known.
    let literal_bytes: &[u8] = match literal_text_size {
        Some(sz) if sz > 0 && sz <= code_bytes.len() => &code_bytes[..sz],
        _ => &[],
    };

    let t_load = t0.elapsed();
    if let Some(ref plugin_path) = switch_plugin_out {
        let result = compile_program_to_switch_plugin(
            &functions,
            &external_entries,
            literal_bytes,
            plugin_path,
            &opts,
        )?;
        let t_total = t0.elapsed();
        eprintln!(
            "sm3dl-aot-gen: compiled {} functions ({} ARM32 insns) -> {} ({:.2} MB ET_DYN, abi=v{}, rx={:.2} MB, rw={:.2} KB mem, {} imports, {} relocs, {} folded literals, sample_profile={}) in {:.3}s (load/discover={:.3}s, codegen+link={:.3}s)",
            result.total_functions,
            result.total_instructions,
            result.output_path.display(),
            result.elf_stats.total_bytes as f64 / (1024.0 * 1024.0),
            opts.emit.abi_version,
            result.elf_stats.rx_bytes as f64 / (1024.0 * 1024.0),
            result.elf_stats.rw_mem_bytes as f64 / 1024.0,
            result.elf_stats.import_count,
            result.elf_stats.rela_dyn_count + result.elf_stats.rela_plt_count,
            result.folded_literals,
            opts.emit.sample_profile,
            t_total.as_secs_f64(),
            t_load.as_secs_f64(),
            (t_total - t_load).as_secs_f64(),
        );
    } else if emit_cpp {
        let out_dir = out_dir.as_ref().unwrap();
        let result = compile_program_to_cpp_dir(
            &functions,
            &external_entries,
            literal_bytes,
            &program_sha256,
            &selection_sha256,
            Path::new(out_dir),
            &cpp_opts,
        )?;
        let t_total = t0.elapsed();
        eprintln!(
            "sm3dl-aot-gen: compiled {} functions ({} ARM32 insns) -> {} C++20 shards ({:.2} MB, {} folded literals, hooks={}) in {:.3}s (load/discover={:.3}s, codegen={:.3}s)",
            result.total_functions,
            result.total_instructions,
            result.shard_files.len(),
            result.total_cpp_bytes as f64 / (1024.0 * 1024.0),
            result.folded_literals,
            cpp_opts.block_entry_hooks,
            t_total.as_secs_f64(),
            t_load.as_secs_f64(),
            (t_total - t_load).as_secs_f64(),
        );
    } else {
        let out_dir = out_dir.as_ref().unwrap();
        let result = compile_program_to_dir(
            &functions,
            &external_entries,
            literal_bytes,
            &program_sha256,
            &selection_sha256,
            Path::new(out_dir),
            &opts,
        )?;
        let t_total = t0.elapsed();

        eprintln!(
            "sm3dl-aot-gen: compiled {} functions ({} ARM32 insns) -> {} ELF64 .o shards ({:.2} MB, abi=v{}, {} folded literals, fast_dispatch={}, wcache={}, za_outline={}) in {:.3}s (load/discover={:.3}s, codegen={:.3}s)",
            result.total_functions,
            result.total_instructions,
            result.shard_files.len(),
            result.total_elf_bytes as f64 / (1024.0 * 1024.0),
            opts.emit.abi_version,
            result.folded_literals,
            result.fast_dispatch,
            opts.emit.enable_wcache,
            opts.emit.enable_za_outline,
            t_total.as_secs_f64(),
            t_load.as_secs_f64(),
            (t_total - t_load).as_secs_f64(),
        );
    }

    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("sm3dl-aot-gen error: {e}");
        process::exit(1);
    }
}
