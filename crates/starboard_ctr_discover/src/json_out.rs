//! Zero-dependency JSON & CSV writers matching `discover_functions.py` and
//! `whole_aot_program.py` output format byte-for-byte.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use starboard_arm32::{hex_digest, SemanticCat};

use crate::discover::{AotEdge, AotProgram, ALL_SEMANTIC_CATS, NUM_SEMANTIC_CATS};

pub const PROGRAM_FORMAT: &str = "sm3dl_whole_aot_program_v1";
pub const SELECTION_FORMAT: &str = "sm3dl_whole_aot_function_selection_v1";

fn write_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_edge_compact(out: &mut String, e: &AotEdge) {
    out.push('{');
    let mut first = true;
    if let Some(c) = e.condition {
        out.push_str("\"condition\":");
        write_json_str(out, c);
        first = false;
    }
    if !first {
        out.push(',');
    }
    out.push_str("\"kind\":");
    write_json_str(out, e.kind);
    let _ = write!(out, ",\"site\":{}", e.site);
    if let Some(t) = e.target {
        let _ = write!(out, ",\"target\":{t}");
    }
    if let Some(v) = e.value {
        let _ = write!(out, ",\"value\":{v}");
    }
    out.push('}');
}

/// Render `aot_program.json` (compact `separators=(",",":")`, matching `discover_functions.py` line 225).
pub fn render_program_manifest_json(prog: &AotProgram) -> String {
    let mut cat_totals = [0usize; NUM_SEMANTIC_CATS];
    let mut total_insns = 0usize;
    for blk in &prog.blocks {
        total_insns += blk.instruction_count;
        for (idx, &cnt) in blk.categories.iter().enumerate() {
            cat_totals[idx] += cnt as usize;
        }
    }

    let mut direct_calls = 0usize;
    let mut tail_calls = 0usize;
    let mut indirect_sites = 0usize;
    let mut unresolved = 0usize;
    let mut inv_fns = 0usize;
    let mut closed_fns = 0usize;
    for f in &prog.functions {
        direct_calls += f.direct_calls.len();
        tail_calls += f.tail_calls.len();
        indirect_sites += f.indirect_sites.len();
        unresolved += f.unresolved_static_edges.len();
        if f.origin == "inventory" {
            inv_fns += 1;
        }
        if f.closed_static_cfg {
            closed_fns += 1;
        }
    }

    let est = prog.blocks.len() * 220 + prog.functions.len() * 260 + 4096;
    let mut out = String::with_capacity(est);

    let _ = write!(out, "{{\"base\":{},\"blocks\":[", prog.base);
    for (bi, blk) in prog.blocks.iter().enumerate() {
        if bi > 0 {
            out.push(',');
        }
        let bhex = hex_digest(&blk.body_sha256);
        let _ = write!(out, "{{\"body_sha256\":\"{bhex}\",\"categories\":{{");
        let mut first_cat = true;
        for (idx, &cnt) in blk.categories.iter().enumerate() {
            if cnt > 0 {
                if !first_cat {
                    out.push(',');
                }
                first_cat = false;
                let _ = write!(out, "\"{}\":{cnt}", ALL_SEMANTIC_CATS[idx].as_str());
            }
        }
        let _ = write!(
            out,
            "}},\"end_pc\":{},\"id\":{},\"instruction_count\":{},\"pc\":{},\"successors\":[",
            blk.end_pc, blk.id, blk.instruction_count, blk.pc
        );
        for (ei, e) in blk.successors.iter().enumerate() {
            if ei > 0 {
                out.push(',');
            }
            write_edge_compact(&mut out, e);
        }
        out.push_str("]}");
    }

    let _ = write!(
        out,
        "],\"code_sha256\":\"{}\",\"configuration\":{{\"instructions_embedded\":false,\"literal_cfg_fixed_point_iterations\":{}}},\"counts\":{{\"blocks\":{},\"closed_static_cfg_functions\":{},\"direct_calls\":{},\"functions\":{},\"indirect_sites\":{},\"instructions\":{},\"inventory_functions\":{},\"literal_words\":{},\"pointer_roots\":{},\"synthetic_functions\":{},\"tail_calls\":{},\"unclaimed_blocks\":{},\"unresolved_static_edges\":{}}},\"executable_size\":{},\"format\":\"{}\",\"functions\":[",
        prog.code_sha256,
        prog.fixed_point_iterations,
        prog.blocks.len(),
        closed_fns,
        direct_calls,
        prog.functions.len(),
        indirect_sites,
        total_insns,
        inv_fns,
        prog.literal_words_count,
        prog.pointer_roots_count,
        prog.functions.len() - inv_fns,
        tail_calls,
        prog.unclaimed_blocks.len(),
        unresolved,
        prog.executable_size,
        PROGRAM_FORMAT,
    );

    for (fi, f) in prog.functions.iter().enumerate() {
        if fi > 0 {
            out.push(',');
        }
        out.push_str("{\"blocks\":[");
        for (i, &bid) in f.block_ids.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{bid}");
        }
        let fhex = hex_digest(&f.body_sha256);
        let _ = write!(
            out,
            "],\"body_sha256\":\"{fhex}\",\"closed_static_cfg\":{},\"direct_calls\":[",
            if f.closed_static_cfg { "true" } else { "false" }
        );
        for (i, &(site, target)) in f.direct_calls.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{{\"site\":{site},\"target\":{target}}}");
        }
        out.push(']');
        if let Some(end) = f.end {
            let _ = write!(out, ",\"end\":{end}");
        }
        let _ = write!(out, ",\"entry\":{},\"indirect_sites\":[", f.entry);
        for (i, &(site, kind)) in f.indirect_sites.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{{\"kind\":\"{kind}\",\"site\":{site}}}");
        }
        out.push_str("],\"name\":");
        write_json_str(&mut out, &f.name);
        let _ = write!(out, ",\"origin\":\"{}\",\"tail_calls\":[", f.origin);
        for (i, &(site, target)) in f.tail_calls.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{{\"site\":{site},\"target\":{target}}}");
        }
        out.push_str("],\"unresolved_static_edges\":[");
        for (i, e) in f.unresolved_static_edges.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_edge_compact(&mut out, e);
        }
        out.push_str("]}");
    }

    let _ = write!(
        out,
        "],\"inputs\":{{\"boundary_audit_sha256\":\"{}\",\"inventory_sha256\":\"{}\"}},\"instruction_categories\":{{",
        prog.boundary_audit_sha256, prog.inventory_sha256
    );
    let mut first_cat = true;
    for (idx, &cnt) in cat_totals.iter().enumerate() {
        if cnt > 0 {
            if !first_cat {
                out.push(',');
            }
            first_cat = false;
            let _ = write!(out, "\"{}\":{cnt}", ALL_SEMANTIC_CATS[idx].as_str());
        }
    }
    out.push_str("},\"unclaimed_blocks\":[");
    for (i, &u) in prog.unclaimed_blocks.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{u}");
    }
    out.push_str("]}\n");
    out
}

/// Render `functions.json` (closed-CFG selection matching `discover_functions.closed_selection`).
pub fn render_closed_selection_json(prog: &AotProgram) -> (String, usize, usize) {
    let selected: BTreeMap<u32, &str> = prog
        .functions
        .iter()
        .filter(|f| f.closed_static_cfg)
        .map(|f| (f.entry, f.name.as_str()))
        .collect();
    let mut external: BTreeSet<u32> = BTreeSet::new();
    for f in &prog.functions {
        if f.closed_static_cfg {
            for &(_, tgt) in &f.direct_calls {
                if !selected.contains_key(&tgt) {
                    external.insert(tgt);
                }
            }
        }
    }

    let mut out = String::with_capacity(selected.len() * 110 + external.len() * 60 + 256);
    out.push_str("{\n");
    let _ = writeln!(out, "  \"format\": \"{SELECTION_FORMAT}\",");
    out.push_str("  \"selection_mode\": \"all_lowerable\",\n");
    if selected.is_empty() {
        out.push_str("  \"functions\": [],\n");
    } else {
        out.push_str("  \"functions\": [\n");
        let len = selected.len();
        for (i, (&entry, &name)) in selected.iter().enumerate() {
            out.push_str("    {\n");
            let _ = writeln!(out, "      \"entry\": {entry},");
            out.push_str("      \"name\": ");
            write_json_str(&mut out, name);
            out.push_str(",\n");
            out.push_str("      \"reason\": \"discovered closed CFG\"\n");
            out.push_str(if i + 1 < len { "    },\n" } else { "    }\n" });
        }
        out.push_str("  ],\n");
    }
    if external.is_empty() {
        out.push_str("  \"external_functions\": [],\n");
    } else {
        out.push_str("  \"external_functions\": [\n");
        let len = external.len();
        for (i, &entry) in external.iter().enumerate() {
            out.push_str("    {\n");
            let _ = writeln!(out, "      \"entry\": {entry},");
            out.push_str("      \"reason\": \"open CFG\"\n");
            out.push_str(if i + 1 < len { "    },\n" } else { "    }\n" });
        }
        out.push_str("  ],\n");
    }
    out.push_str("  \"performance_exclusions\": [],\n");
    out.push_str("  \"selection_conflicts\": [],\n");
    out.push_str("  \"closure_groups\": []\n");
    out.push_str("}\n");
    (out, selected.len(), external.len())
}

/// Render `inventory.csv` matching `discover_functions.py`.
pub fn render_inventory_csv(prog: &AotProgram, profile: &str) -> String {
    let mut out = String::with_capacity(prog.functions.len() * 64 + 64);
    out.push_str("profile,entry,end,size,name,status\r\n");
    for f in &prog.functions {
        if let Some(end) = f.end {
            let size = end - f.entry + 1;
            let _ = write!(
                out,
                "{profile},0x{:08X},0x{:08X},{size},{},{}\r\n",
                f.entry, end, f.name, f.origin
            );
        } else {
            let _ = write!(out, "{profile},0x{:08X},,,{},{}\r\n", f.entry, f.name, f.origin);
        }
    }
    out
}

#[allow(dead_code)]
fn _assert_cat_ref(_: SemanticCat) {}
