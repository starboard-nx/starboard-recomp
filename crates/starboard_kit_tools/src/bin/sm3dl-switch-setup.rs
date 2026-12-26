//! `sm3dl-switch-setup`: Zero-dependency `< 1 s` Nintendo Switch SD card setup.
//!
//! Usage:
//!   sm3dl-switch-setup [<dump.3ds|.cci|.cia|.cxi|folder>] [--nro sm3dl.nro] [--out <sd-dir>]
//!
//! If no dump path is passed, searches the current directory (and executable directory)
//! for a single `.3ds`/`.cci`/`.cia`/`.cxi` file so end users can simply drop their dump
//! next to `sm3dl-switch-setup` + `sm3dl.nro` and run it.

use std::env;
use std::ffi::OsString;
use std::path::PathBuf;
use std::process;

use starboard_kit_tools::ips::looks_like_code_patch_path;
use starboard_kit_tools::shader_pack::find_shader_pack_tool;
use starboard_kit_tools::switch_setup::{
    default_out_sd_root, find_default_nro_named, find_existing_switch_install, locate_dump,
    no_dump_found_message_for_tool_in_dirs, resolve_game_config, run_switch_patch_install,
    run_switch_setup, setup_tool_name, wait_before_console_closes, SwitchPatchInstallOptions,
    SwitchSetupOptions,
};
use starboard_kit_tools::ui::{format_count, init_terminal, Theme};

fn resolve_tool_identity(game_config_path: Option<&PathBuf>) -> (String, String, String) {
    match resolve_game_config(game_config_path.map(|p| p.as_path())) {
        Ok(cfg) => (
            cfg.display_name,
            setup_tool_name(&cfg.slug),
            cfg.nro_name,
        ),
        Err(_) => (
            "Nintendo Switch Port".to_string(),
            "sm3dl-switch-setup".to_string(),
            "<nro_name>".to_string(),
        ),
    }
}

fn game_config_arg(args: &[String]) -> Option<PathBuf> {
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == "--game-config" {
            return Some(PathBuf::from(&args[i + 1]));
        }
        i += 1;
    }
    None
}

fn print_usage(game_config_path: Option<&PathBuf>) {
    let theme = Theme::for_stderr();
    let (title, tool_name, nro_name) = resolve_tool_identity(game_config_path);
    eprint!(
        "{}",
        theme.format_banner(
            &title,
            "Nintendo Switch SD card setup",
        )
    );
    eprintln!(
        "\nUsage:\n\
         \x20 {tool_name} [DUMP] [--nro PATH] [--out DIR] [options]\n\n\
         Arguments:\n\
         \x20 DUMP                 Path to your decrypted .3ds, .cci, .cia, .cxi, or extracted folder\n\
         \x20                      (auto-detected if a single dump sits next to this tool)\n\n\
         Options:\n\
         \x20 --nro PATH           Path to dump-free runtime NRO (default: ./{nro_name} next to tool)\n\
         \x20 --out DIR            Output SD card root directory (default: ./sd, or sd next to\n\
         \x20                      this tool when started from Explorer or when the dump\n\
         \x20                      was found next to this tool)\n\
         \x20 --game-config PATH   Override built-in starboard-game.json manifest\n\
         \x20 --supported PATH     Override built-in supported.json hash table\n\
         \x20 --ips, --patch PATH  Apply a Luma3DS code patch (.bps/.ips file, mod folder, or .zip archive)\n\
         \x20                      (auto-discovered next to dump, next to tool, or in <sd>/<sd_dir>/;\n\
         \x20                      installed side-by-side in game/patches/code_patch/ and toggleable in Settings)\n\
         \x20 --in-place-patch     Overwrite game/code.bin & plugin directly instead of side-by-side dual payload\n\
         \x20 --allow-any          Skip supported-version SHA-256 verification\n\
         \x20 --jobs N             Parallel worker threads (default: available CPUs)\n\
         \x20 --shader-pack-tool P Path to starboard-shader-pack helper (auto-detected if present)\n\
         \x20 --skip-shaders       Skip PC-side Switch shader precompilation\n\
         \x20 --version STR        Override version.txt string\n\
         \x20 --aot-sample-profile Emit sampling profiler instrumentation in title AOT plugin\n\
         \x20 -h, --help           Show this help"
    );
}

fn run(raw_args: Vec<OsString>, started_by_file_manager: bool) -> Result<(), String> {
    // Paths may be any bytes the OS allows (not only UTF-8): options are text,
    // a dump path is kept as the OS gave it.
    let args: Vec<String> = raw_args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage(game_config_arg(&args).as_ref());
        return Ok(());
    }

    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let exe_dir = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()));

    let mut dump_path: Option<PathBuf> = None;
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
    let mut skip_shaders = false;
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
            "--skip-shaders" => skip_shaders = true,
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
                return Err(format!("unknown option: {other} (run with --help)"));
            }
            pos => {
                if dump_path.is_some() {
                    return Err(format!("unexpected extra argument: {pos}"));
                }
                dump_path = Some(PathBuf::from(raw_args[i].clone()));
            }
        }
        i += 1;
    }

    let (_, tool_name, _) = resolve_tool_identity(game_config_path.as_ref());

    // If the user dragged and dropped a code patch (.bps/.ips/patch .zip/patch folder)
    // onto the setup executable as the positional argument, treat it as --patch!
    if ips_patch_path.is_none() {
        if let Some(ref candidate) = dump_path {
            if looks_like_code_patch_path(candidate) {
                ips_patch_path = dump_path.take();
            }
        }
    }

    let build_search_dirs = |prefer_exe: bool| -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        if prefer_exe {
            if let Some(ref ed) = exe_dir {
                dirs.push(ed.clone());
            }
            if exe_dir.as_deref() != Some(cwd.as_path()) {
                dirs.push(cwd.clone());
            }
        } else {
            dirs.push(cwd.clone());
            if let Some(ref ed) = exe_dir {
                if ed != &cwd {
                    dirs.push(ed.clone());
                }
            }
        }
        dirs
    };

    let located_dump = match dump_path {
        Some(p) => Some((p, false)),
        None => locate_dump(&cwd, exe_dir.as_deref())?,
    };

    let (summary, out_sd_root) = if let Some((dump_path, dump_next_to_tool)) = located_dump {
        if nro_path.is_none() {
            let cfg = resolve_game_config(game_config_path.as_deref())?;
            nro_path = find_default_nro_named(exe_dir.as_deref(), &cwd, &cfg.nro_name);
        }

        if !skip_shaders && shader_pack_tool.is_none() {
            shader_pack_tool = find_shader_pack_tool(exe_dir.as_deref(), &cwd);
        }

        let out_sd_root = out_dir.unwrap_or_else(|| {
            default_out_sd_root(
                &cwd,
                exe_dir.as_deref(),
                started_by_file_manager || dump_next_to_tool,
            )
        });
        let extra_patch_search_dirs =
            build_search_dirs(started_by_file_manager || dump_next_to_tool);
        let summary = run_switch_setup(&SwitchSetupOptions {
            dump_path,
            nro_path,
            out_sd_root: out_sd_root.clone(),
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
            skip_shaders,
        })?;
        (summary, out_sd_root)
    } else {
        // No .3ds/.cci/.cia/.cxi dump present: check for an existing Switch SD
        // installation so users can add a code patch in < 1s without their ROM!
        let cfg = resolve_game_config(game_config_path.as_deref())?;
        if let Some((existing_sd_root, existing_install_dir)) = find_existing_switch_install(
            out_dir.as_deref(),
            &cwd,
            exe_dir.as_deref(),
            started_by_file_manager,
            &cfg,
        ) {
            let prefer_exe = started_by_file_manager
                || exe_dir
                    .as_deref()
                    .is_some_and(|ed| existing_install_dir.starts_with(ed));
            let extra_patch_search_dirs = build_search_dirs(prefer_exe);
            let summary = run_switch_patch_install(&SwitchPatchInstallOptions {
                install_dir: existing_install_dir,
                out_sd_root: existing_sd_root.clone(),
                game_config_path,
                ips_patch_path,
                extra_patch_search_dirs,
                jobs,
                sample_profile,
            })?;
            (summary, existing_sd_root)
        } else if let Some(ref patch) = ips_patch_path {
            return Err(format!(
                "code patch '{}' found, but no game dump or existing Switch install ({}/game/) was found.\n\
                 Place your decrypted .3ds / .cci / .cia / .cxi dump next to {tool_name}, or pass\n\
                 --out <path-to-your-switch-sd-card> to add the patch to an existing Switch install.",
                patch.display(),
                cfg.sd_dir,
            ));
        } else {
            return Err(no_dump_found_message_for_tool_in_dirs(
                Some(&cwd),
                exe_dir.as_deref(),
                &tool_name,
            ));
        }
    };

    let theme = Theme::for_stdout();
    if summary.patch_only_fast_path {
        theme.print_ready(&format!(
            "Code patch installed in {:.2}s (vanilla game untouched)",
            summary.elapsed_secs,
        ));
        if let Some((ref patch_name, records)) = summary.ips_patch_applied {
            let display = summary
                .code_patch_name
                .as_deref()
                .unwrap_or(patch_name.as_str());
            let variant = summary.code_patch_variant.as_deref().unwrap_or("base");
            theme.print_kv(
                "Code patch",
                &format!(
                    "{display} ({patch_name}, {records} {}, variant: {variant})",
                    if records == 1 { "record" } else { "records" },
                ),
            );
        }
        if let Some(ref slot_plugin) = summary.code_patch_plugin_path {
            theme.print_kv(
                "Patch AOT",
                &format!(
                    "{} ({:.1} MB, {} {})",
                    slot_plugin.display(),
                    summary.code_patch_plugin_bytes as f64 / (1024.0 * 1024.0),
                    format_count(summary.code_patch_functions),
                    if summary.code_patch_functions == 1 {
                        "function"
                    } else {
                        "functions"
                    },
                ),
            );
        }
        if summary.code_patch_romfs_files > 0 {
            theme.print_kv(
                "RomFS",
                &format!(
                    "{} overlay {} (loaded only when code patch is ON)",
                    summary.code_patch_romfs_files,
                    if summary.code_patch_romfs_files == 1 {
                        "file"
                    } else {
                        "files"
                    },
                ),
            );
        }
        theme.print_kv(
            "Toggle",
            "Enabled by default. Switch Off / On anytime in Settings.",
        );
        if out_sd_root.join("switch").is_dir() && out_sd_root != summary.sm3dl_dir {
            theme.print_kv_accent(
                "Next step",
                &format!(
                    "Copy '{}' to the root of your Switch SD card (merge into /{}/)",
                    out_sd_root.join("switch").display(),
                    summary.sd_dir,
                ),
            );
        }
        println!();
        return Ok(());
    }

    theme.print_ready(&format!("Ready in {:.2}s", summary.elapsed_secs));
    if let Some((ref patch_name, records)) = summary.ips_patch_applied {
        let display = summary
            .code_patch_name
            .as_deref()
            .unwrap_or(patch_name.as_str());
        let variant_suffix = summary
            .code_patch_variant
            .as_deref()
            .map(|v| format!(", variant: {v}"))
            .unwrap_or_default();
        theme.print_kv(
            "Code patch",
            &format!(
                "{display} ({patch_name}, {records} {}{variant_suffix})",
                if records == 1 { "record" } else { "records" },
            ),
        );
    }
    theme.print_kv(
        "Functions",
        &format!("{} compiled", format_count(summary.total_functions)),
    );
    theme.print_kv(
        "Plugin",
        &format!(
            "{} ({:.1} MB)",
            summary.plugin_path.display(),
            summary.plugin_bytes as f64 / (1024.0 * 1024.0),
        ),
    );
    if let Some(ref slot_plugin) = summary.code_patch_plugin_path {
        theme.print_kv(
            "Patch AOT",
            &format!(
                "{} ({:.1} MB, {} {})",
                slot_plugin.display(),
                summary.code_patch_plugin_bytes as f64 / (1024.0 * 1024.0),
                format_count(summary.code_patch_functions),
                if summary.code_patch_functions == 1 {
                    "function"
                } else {
                    "functions"
                },
            ),
        );
        if summary.code_patch_romfs_files > 0 {
            theme.print_kv(
                "RomFS",
                &format!(
                    "{} overlay {} (loaded only when code patch is ON)",
                    summary.code_patch_romfs_files,
                    if summary.code_patch_romfs_files == 1 {
                        "file"
                    } else {
                        "files"
                    },
                ),
            );
        }
        theme.print_kv(
            "Toggle",
            "Enabled by default. Switch Off / On anytime in Settings.",
        );
    }
    if summary.shaders_compiled > 0 {
        theme.print_kv(
            "Shaders",
            &format!(
                "{} {} ({:.1} MB, instant Switch launch)",
                format_count(summary.shaders_compiled),
                if summary.shaders_reused { "cached" } else { "precompiled" },
                summary.shader_pack_bytes as f64 / (1024.0 * 1024.0),
            ),
        );
    }
    if summary.nro_copied {
        theme.print_kv(
            "Runtime",
            &format!(
                "{} ({})",
                summary.sm3dl_dir.join(&summary.nro_name).display(),
                if summary.icon_patched {
                    "3DS icon embedded"
                } else {
                    "included"
                },
            ),
        );
        theme.print_kv_accent(
            "Next step",
            &format!(
                "Copy '{}' to the root of your Switch SD card (merge into /{}/)",
                out_sd_root.join("switch").display(),
                summary.sd_dir,
            ),
        );
    } else {
        theme.print_warn(&format!(
            "{} was not found next to this tool. Download {} from GitHub Releases\n        and place it at '{}', then copy '{}' to your Switch SD card.",
            summary.nro_name,
            summary.nro_name,
            summary.sm3dl_dir.join(&summary.nro_name).display(),
            out_sd_root.join("switch").display(),
        ));
    }
    println!();
    Ok(())
}

/// How many processes share this program's console (Windows); 0 if unknown.
#[cfg(windows)]
fn console_process_count() -> u32 {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetConsoleProcessList(process_list: *mut u32, process_count: u32) -> u32;
    }
    let mut list = [0u32; 8];
    // SAFETY: the buffer holds `list.len()` process ids; the call writes at most that many.
    unsafe { GetConsoleProcessList(list.as_mut_ptr(), list.len() as u32) }
}

#[cfg(not(windows))]
fn console_process_count() -> u32 {
    0
}

/// Windows: a program started from Explorer (double-click, or a dump dropped
/// onto it) gets its own console window, which closes when the program ends:
/// wait for Enter so the result can be read.
fn wait_for_enter() {
    use std::io::{BufRead, Write};
    print!("\nPress Enter to close this window.");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    let _ = std::io::stdin().lock().read_line(&mut line);
}

fn main() {
    init_terminal();
    let raw_args: Vec<OsString> = env::args_os().skip(1).collect();
    let console_processes = console_process_count();
    let wait = cfg!(windows) && wait_before_console_closes(console_processes, raw_args.is_empty());
    let args_lossy: Vec<String> = raw_args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    let (_, tool_name, _) = resolve_tool_identity(game_config_arg(&args_lossy).as_ref());
    let result = run(raw_args, console_processes == 1);
    if let Err(e) = &result {
        Theme::for_stderr().eprint_err(&format!("{tool_name} error"), e);
    }
    if wait {
        wait_for_enter();
    }
    if result.is_err() {
        process::exit(1);
    }
}
