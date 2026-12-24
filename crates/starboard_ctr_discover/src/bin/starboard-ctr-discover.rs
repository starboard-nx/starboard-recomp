//! CLI drop-in replacement for `discover_functions.py`.
//!
//! Usage:
//!   starboard-ctr-discover --code code.bin --exheader exheader.bin --output inventory.csv
//!       [--profile title] [--program-output aot_program.json] [--selection-output functions.json]

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;

use starboard_ctr_discover::{
    discover_program_with_options, parse_exheader_segments, render_closed_selection_json,
    render_inventory_csv, render_program_manifest_json, thumb_interworking_report, DiscoverOptions,
};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        println!(
            "Usage: starboard-ctr-discover --code <code.bin> --exheader <exheader.bin> --output <inventory.csv> [--profile <name>] [--program-output <json>] [--selection-output <json>]"
        );
        return;
    }
    let mut code_path: Option<PathBuf> = None;
    let mut exheader_path: Option<PathBuf> = None;
    let mut output_csv: Option<PathBuf> = None;
    let mut program_out: Option<PathBuf> = None;
    let mut selection_out: Option<PathBuf> = None;
    let mut extended_range: Option<(u32, u32)> = None;
    let mut profile = String::from("title");

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--code" => { i += 1; code_path = Some(PathBuf::from(&args[i])); }
            "--exheader" => { i += 1; exheader_path = Some(PathBuf::from(&args[i])); }
            "--output" => { i += 1; output_csv = Some(PathBuf::from(&args[i])); }
            "--profile" => { i += 1; profile = args[i].clone(); }
            "--program-output" => { i += 1; program_out = Some(PathBuf::from(&args[i])); }
            "--selection-output" => { i += 1; selection_out = Some(PathBuf::from(&args[i])); }
            "--extended" => {
                i += 1;
                let parts: Vec<&str> = args[i].split(':').collect();
                if parts.len() != 2 {
                    eprintln!("starboard-ctr-discover: --extended expects <start_hex>:<end_hex>");
                    process::exit(2);
                }
                let s = u32::from_str_radix(parts[0].trim_start_matches("0x"), 16).expect("start hex");
                let e = u32::from_str_radix(parts[1].trim_start_matches("0x"), 16).expect("end hex");
                extended_range = Some((s, e));
            }
            other => {
                eprintln!("starboard-ctr-discover: unknown arg '{other}'");
                process::exit(2);
            }
        }
        i += 1;
    }

    let code_p = code_path.expect("--code required");
    let exh_p = exheader_path.expect("--exheader required");
    let out_p = output_csv.expect("--output required");

    let code = fs::read(&code_p).unwrap_or_else(|e| {
        eprintln!("read {}: {e}", code_p.display());
        process::exit(1);
    });
    let exheader = fs::read(&exh_p).unwrap_or_else(|e| {
        eprintln!("read {}: {e}", exh_p.display());
        process::exit(1);
    });

    let mut opts = DiscoverOptions::full();
    opts.extended_code_range = extended_range;
    let (prog, ptr_count) =
        discover_program_with_options(&code, &exheader, &profile, opts).unwrap_or_else(|e| {
            eprintln!("discover_program failed: {e}");
            process::exit(1);
        });

    let csv = render_inventory_csv(&prog, &profile);
    fs::write(&out_p, csv).unwrap_or_else(|e| {
        eprintln!("write {}: {e}", out_p.display());
        process::exit(1);
    });

    if let Some(pp) = program_out {
        let json = render_program_manifest_json(&prog);
        fs::write(&pp, json).unwrap_or_else(|e| {
            eprintln!("write {}: {e}", pp.display());
            process::exit(1);
        });
    }

    if let Some(sp) = selection_out {
        let (sel_json, n_sel, n_ext) = render_closed_selection_json(&prog);
        fs::write(&sp, sel_json).unwrap_or_else(|e| {
            eprintln!("write {}: {e}", sp.display());
            process::exit(1);
        });
        println!("selection: {n_sel} functions with a closed CFG, {n_ext} external");
    }

    // Thumb code is not translated: say so before a port finds it at run time.
    if let Ok(segs) = parse_exheader_segments(&exheader) {
        let thumb = thumb_interworking_report(&code, &segs, prog.blocks.iter().map(|b| (b.pc, b.instruction_count)));
        if thumb.is_empty() {
            println!("Thumb interworking: none found");
        } else {
            let first = thumb
                .blx_immediate_sites
                .first()
                .map(|&(site, target)| format!(" (first: 0x{site:08X} -> 0x{target:08X})"))
                .unwrap_or_default();
            println!(
                "Thumb interworking: {} BLX <imm> call sites{}, {} data pointers to Thumb functions; \
                 Thumb code is not translated (see starboard-ctr PORTING.md)",
                thumb.blx_immediate_sites.len(),
                first,
                thumb.thumb_function_pointers.len()
            );
        }
    }

    let total_insns: usize = prog.blocks.iter().map(|b| b.instruction_count).sum();
    let unresolved: usize = prog.functions.iter().map(|f| f.unresolved_static_edges.len()).sum();
    println!(
        "{} functions, {} instructions, {} blocks without an owner, {} edges without a target; {} code pointers in ro/data -> {}",
        prog.functions.len(),
        total_insns,
        prog.unclaimed_blocks.len(),
        unresolved,
        ptr_count,
        out_p.display()
    );
}
