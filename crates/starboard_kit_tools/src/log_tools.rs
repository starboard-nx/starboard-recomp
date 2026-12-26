//! Zero-dependency Rust Switch console & benchmark log analysis tools.
//!
//! Replaces:
//! - `port/abcycle-summary.py` (`abcycle-summary`)
//! - `port/held-split.py` (`held-split`)
//! - `port/hang-symbols.py` (`hang-symbols`)
//! - `port/runs-table.py` (`runs-table`)
//! - `port/sweep-compare.py` (`sweep-compare`)
//! - `port/perf-split.py` (`perf-split`)

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// The rotated copy of a console log: the runtime renames `perf.txt` to
/// `perf.old.txt` (and `hitches.txt`, `spikes.txt` the same way) when it
/// passes its size limit, then starts the file again.
pub fn rotated_log_path(path: &Path) -> PathBuf {
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
    let rotated = match name.strip_suffix(".txt") {
        Some(stem) => format!("{stem}.old.txt"),
        None => format!("{name}.old"),
    };
    path.with_file_name(rotated)
}

/// A console log with its rotated part first (the older lines), so a run
/// longer than one rotation reads in order; `None` when neither file exists.
pub fn read_log_with_rotation(path: &Path) -> Result<Option<String>, String> {
    let mut text = String::new();
    let mut found = false;
    for part in [rotated_log_path(path), path.to_path_buf()] {
        if !part.is_file() {
            continue;
        }
        let bytes = fs::read(&part).map_err(|e| format!("read {}: {e}", part.display()))?;
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        text.push_str(&String::from_utf8_lossy(&bytes));
        found = true;
    }
    Ok(found.then_some(text))
}

fn read_text_maybe_xz(path: &Path) -> Result<String, String> {
    if path.extension().and_then(|s| s.to_str()) == Some("xz") {
        let out = Command::new("xz")
            .args(["-dc"])
            .arg(path)
            .output()
            .map_err(|e| format!("failed to run xz -dc {}: {e}", path.display()))?;
        if !out.status.success() {
            return Err(format!("xz -dc {} failed", path.display()));
        }
        return Ok(String::from_utf8_lossy(&out.stdout).into_owned());
    }
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn parse_kv_pairs(line: &str) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    for tok in line.split_whitespace() {
        if let Some(eq) = tok.find('=') {
            let k = &tok[..eq];
            let v = &tok[eq + 1..];
            if !k.is_empty()
                && !v.is_empty()
                && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            {
                pairs.push((k.to_string(), v.to_string()));
            }
        }
    }
    pairs
}

fn parse_kv_map(line: &str) -> BTreeMap<String, String> {
    parse_kv_pairs(line).into_iter().collect()
}

fn median_opt(values: &[f64]) -> Option<f64> {
    let mut v: Vec<f64> = values.iter().copied().filter(|x| !x.is_nan()).collect();
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        Some(v[n / 2])
    } else {
        Some(0.5 * (v[n / 2 - 1] + v[n / 2]))
    }
}

fn median_or_nan(values: &[f64]) -> f64 {
    median_opt(values).unwrap_or(f64::NAN)
}

fn fmt_num(value: f64, signed: bool) -> String {
    if value.is_nan() {
        "    n/a".to_string()
    } else if signed {
        format!("{value:+7.2}")
    } else {
        format!("{value:7.2}")
    }
}

// ---------------------------------------------------------------------------
// 1. Comparison cycle summary (abcycle-summary)
// ---------------------------------------------------------------------------

const ABCYCLE_DEFAULT_FIELDS: &[&str] = &[
    "gpu_ms_step",
    "gx_work_ms",
    "gx_wait_ms",
    "gx_jobs",
    "guest",
    "game_pair_ms",
    "plan_worker_ms",
    "rt_ms_step",
    "pictures_fps",
];

fn parse_float_map(m: &BTreeMap<String, String>, key: &str) -> f64 {
    m.get(key)
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(f64::NAN)
}

pub fn format_abcycle_summary(path_arg: &Path, raw_args: &[String]) -> Result<String, String> {
    let path = if path_arg.is_dir() {
        let plain = path_arg.join("perf.txt");
        if plain.is_file() {
            plain
        } else {
            let xz = path_arg.join("perf.txt.xz");
            if xz.is_file() {
                xz
            } else {
                plain
            }
        }
    } else {
        path_arg.to_path_buf()
    };

    let mut raw_fields: Vec<String> = Vec::new();
    for arg in raw_args {
        for part in arg.split(',') {
            let trimmed = part.trim();
            if !trimmed.is_empty() {
                raw_fields.push(trimmed.to_string());
            }
        }
    }
    let single_field_mode = raw_fields.len() == 1;
    let fields: Vec<String> = if raw_fields.is_empty() {
        ABCYCLE_DEFAULT_FIELDS.iter().map(|s| (*s).to_string()).collect()
    } else {
        raw_fields
    };

    let text = read_text_maybe_xz(&path)?;
    let mut intervals: Vec<BTreeMap<String, String>> = Vec::new();
    let mut windows: Vec<(String, i64, BTreeMap<String, f64>)> = Vec::new();
    let mut cur: BTreeMap<String, String> = BTreeMap::new();

    for line in text.lines() {
        if line.starts_with("host_frames=") {
            cur = parse_kv_map(line);
            intervals.push(cur.clone());
        } else if line.starts_with("dkperf") {
            for (k, v) in parse_kv_pairs(line) {
                let key = if cur.contains_key(&k) {
                    format!("dk_{k}")
                } else {
                    k
                };
                cur.insert(key.clone(), v.clone());
                if let Some(last) = intervals.last_mut() {
                    last.insert(key, v);
                }
            }
        } else if line.starts_with("abcycle") {
            let d = parse_kv_map(line);
            let name = d.get("name").cloned().unwrap_or_else(|| "?".to_string());
            let win = d
                .get("window")
                .and_then(|s| s.parse::<i64>().ok())
                .unwrap_or(0);
            if let Some(last) = intervals.last_mut() {
                last.insert("ab_name".to_string(), name.clone());
                last.insert("ab_window".to_string(), win.to_string());
            }
            let mut vals = BTreeMap::new();
            for f in &fields {
                vals.insert(f.clone(), parse_float_map(&cur, f));
            }
            vals.insert("right_eye_skip".to_string(), parse_float_map(&cur, "right_eye_skip"));
            windows.push((name, win, vals));
            cur.clear();
        }
    }

    let mut out = String::new();

    // right_eye_skip per interval (compressed into consecutive runs).
    let mut eye_intervals: Vec<(String, String, String)> = Vec::new();
    for (idx, row) in intervals.iter().enumerate() {
        if let Some(val) = row.get("right_eye_skip") {
            let hf = row
                .get("host_frames")
                .cloned()
                .unwrap_or_else(|| (idx + 1).to_string());
            let ab_name = row
                .get("ab_name")
                .cloned()
                .unwrap_or_else(|| "-".to_string());
            eye_intervals.push((hf, ab_name, val.clone()));
        }
    }
    if !eye_intervals.is_empty() {
        let mut spans: Vec<((String, String), String, String, usize)> = Vec::new();
        for (hf, ab_name, val) in &eye_intervals {
            let key = (ab_name.clone(), val.clone());
            if spans.last().map(|s| &s.0) != Some(&key) {
                spans.push((key, hf.clone(), hf.clone(), 1));
            } else if let Some(last) = spans.last_mut() {
                last.2 = hf.clone();
                last.3 += 1;
            }
        }
        let parts: Vec<String> = spans
            .into_iter()
            .map(|((ab, val), start, end, cnt)| {
                if cnt > 1 {
                    format!("{ab}:{val} ({cnt} int, hf {start}..{end})")
                } else {
                    format!("{ab}:{val} (hf {start})")
                }
            })
            .collect();
        let _ = writeln!(
            out,
            "right_eye_skip per interval ({} intervals): {}",
            eye_intervals.len(),
            parts.join(", ")
        );
    } else {
        let _ = writeln!(out, "right_eye_skip per interval: not recorded in this log");
    }

    // Group consecutive windows of the same variant into visits (window == 0 starts a visit
    // and is excluded from per-visit medians).
    struct Visit {
        name: String,
        rows: Vec<BTreeMap<String, f64>>,
        eyes: Vec<i64>,
    }
    let mut visits: Vec<Visit> = Vec::new();
    for (name, window, vals) in &windows {
        let start_new = visits.last().map(|v| v.name.as_str()) != Some(name.as_str()) || *window == 0;
        if start_new {
            visits.push(Visit {
                name: name.clone(),
                rows: Vec::new(),
                eyes: Vec::new(),
            });
        }
        let v = visits.last_mut().unwrap();
        if *window != 0 {
            v.rows.push(vals.clone());
        }
        if let Some(&eye_val) = vals.get("right_eye_skip") {
            if !eye_val.is_nan() {
                v.eyes.push(eye_val as i64);
            }
        }
    }

    let mut names: Vec<String> = Vec::new();
    for v in &visits {
        if v.name != "base" && !names.contains(&v.name) {
            names.push(v.name.clone());
        }
    }

    if single_field_mode {
        let field = &fields[0];
        let _ = writeln!(
            out,
            "{}: {} windows, {} visits, field {field}",
            path.display(),
            windows.len(),
            visits.len()
        );
        for name in &names {
            let mut inside = Vec::new();
            let mut around = Vec::new();
            let mut paired = Vec::new();
            let mut skipped = 0usize;
            let mut eye_seen = Vec::new();
            for (i, v) in visits.iter().enumerate() {
                if &v.name != name {
                    continue;
                }
                eye_seen.extend_from_slice(&v.eyes);
                let values: Vec<f64> = v
                    .rows
                    .iter()
                    .filter_map(|r| r.get(field).copied().filter(|x| !x.is_nan()))
                    .collect();
                if values.is_empty() {
                    continue;
                }
                let before: Vec<f64> = if i > 0 && visits[i - 1].name == "base" {
                    visits[i - 1]
                        .rows
                        .iter()
                        .filter_map(|r| r.get(field).copied().filter(|x| !x.is_nan()))
                        .collect()
                } else {
                    Vec::new()
                };
                let after: Vec<f64> = if i + 1 < visits.len() && visits[i + 1].name == "base" {
                    visits[i + 1]
                        .rows
                        .iter()
                        .filter_map(|r| r.get(field).copied().filter(|x| !x.is_nan()))
                        .collect()
                } else {
                    Vec::new()
                };
                inside.extend_from_slice(&values);
                around.extend_from_slice(&before);
                around.extend_from_slice(&after);
                if !before.is_empty() && !after.is_empty() {
                    let b = median_or_nan(&before);
                    let a = median_or_nan(&after);
                    let denom = a.abs().max(b.abs());
                    if denom > 0.0 && (a - b).abs() / denom <= 0.15 {
                        paired.push(median_or_nan(&values) - (a + b) / 2.0);
                    } else if denom == 0.0 && a == b {
                        paired.push(median_or_nan(&values));
                    } else {
                        skipped += 1;
                    }
                }
            }
            let eye_tag = if !eye_seen.is_empty() {
                let ones = eye_seen.iter().filter(|&&x| x != 0).count();
                format!("  right_eye_skip={ones}/{}", eye_seen.len())
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "  {name:<10} variant {}  base next to it {}  paired difference {} ({} visits, {skipped} left out){eye_tag}",
                fmt_num(median_or_nan(&inside), false),
                fmt_num(median_or_nan(&around), false),
                fmt_num(median_or_nan(&paired), true),
                paired.len()
            );
        }
        return Ok(out);
    }

    let _ = writeln!(
        out,
        "{}: {} windows, {} visits",
        path.display(),
        windows.len(),
        visits.len()
    );
    let base_rows: Vec<&BTreeMap<String, f64>> = visits
        .iter()
        .filter(|v| v.name == "base")
        .flat_map(|v| v.rows.iter())
        .collect();
    let col_w = fields
        .iter()
        .map(|f| f.len().min(14))
        .max()
        .unwrap_or(9)
        .max(9);
    let short = |f: &str| -> String {
        let trunc: String = f.chars().take(col_w).collect();
        format!("{trunc:>col_w$}")
    };
    let mut header = format!("  {:<10} {:>4} {:>5}", "variant", "win", "eye");
    for f in &fields {
        header.push(' ');
        header.push_str(&short(f));
    }
    let _ = writeln!(out, "  medians (window > 0):");
    let _ = writeln!(out, "{header}");
    if !base_rows.is_empty() {
        let base_eyes: Vec<i64> = visits
            .iter()
            .filter(|v| v.name == "base")
            .flat_map(|v| v.eyes.iter().copied())
            .collect();
        let eye_str = if !base_eyes.is_empty() {
            let ones = base_eyes.iter().filter(|&&x| x != 0).count();
            format!("{ones}/{}", base_eyes.len())
        } else {
            "  n/a".to_string()
        };
        let mut line = format!("  {:<10} {:4} {:>5}", "base", base_rows.len(), eye_str);
        for f in &fields {
            let vals: Vec<f64> = base_rows
                .iter()
                .filter_map(|r| r.get(f).copied().filter(|x| !x.is_nan()))
                .collect();
            let s = fmt_num(median_or_nan(&vals), false);
            let _ = write!(line, " {s:>col_w$}");
        }
        let _ = writeln!(out, "{line}");
    }
    for name in &names {
        let var_rows: Vec<&BTreeMap<String, f64>> = visits
            .iter()
            .filter(|v| &v.name == name)
            .flat_map(|v| v.rows.iter())
            .collect();
        let var_eyes: Vec<i64> = visits
            .iter()
            .filter(|v| &v.name == name)
            .flat_map(|v| v.eyes.iter().copied())
            .collect();
        let eye_str = if !var_eyes.is_empty() {
            let ones = var_eyes.iter().filter(|&&x| x != 0).count();
            format!("{ones}/{}", var_eyes.len())
        } else {
            "  n/a".to_string()
        };
        let mut line = format!("  {name:<10} {:4} {:>5}", var_rows.len(), eye_str);
        for f in &fields {
            let vals: Vec<f64> = var_rows
                .iter()
                .filter_map(|r| r.get(f).copied().filter(|x| !x.is_nan()))
                .collect();
            let s = fmt_num(median_or_nan(&vals), false);
            let _ = write!(line, " {s:>col_w$}");
        }
        let _ = writeln!(out, "{line}");
    }

    let _ = writeln!(out, "  paired difference vs adjacent base visits (base drift <= 15%):");
    let mut p_header = format!("  {:<10} {:>4} {:>5}", "variant", "vis", "skip");
    for f in &fields {
        p_header.push(' ');
        p_header.push_str(&short(f));
    }
    let _ = writeln!(out, "{p_header}");
    for name in &names {
        let mut deltas_by_field: BTreeMap<String, Vec<f64>> = fields
            .iter()
            .map(|f| (f.clone(), Vec::new()))
            .collect();
        let mut paired_visits = 0usize;
        let mut skipped_visits = 0usize;
        let ref_field = &fields[0];
        for (i, v) in visits.iter().enumerate() {
            if &v.name != name || v.rows.is_empty() {
                continue;
            }
            let before_rows = if i > 0 && visits[i - 1].name == "base" {
                &visits[i - 1].rows[..]
            } else {
                &[]
            };
            let after_rows = if i + 1 < visits.len() && visits[i + 1].name == "base" {
                &visits[i + 1].rows[..]
            } else {
                &[]
            };
            if before_rows.is_empty() || after_rows.is_empty() {
                continue;
            }
            let mut counted_visit = false;
            let mut drifted_visit = false;
            for f in &fields {
                let vals: Vec<f64> = v
                    .rows
                    .iter()
                    .filter_map(|r| r.get(f).copied().filter(|x| !x.is_nan()))
                    .collect();
                let bef: Vec<f64> = before_rows
                    .iter()
                    .filter_map(|r| r.get(f).copied().filter(|x| !x.is_nan()))
                    .collect();
                let aft: Vec<f64> = after_rows
                    .iter()
                    .filter_map(|r| r.get(f).copied().filter(|x| !x.is_nan()))
                    .collect();
                if vals.is_empty() || bef.is_empty() || aft.is_empty() {
                    continue;
                }
                let b = median_or_nan(&bef);
                let a = median_or_nan(&aft);
                let denom = a.abs().max(b.abs());
                if (denom > 0.0 && (a - b).abs() / denom <= 0.15) || (denom == 0.0 && a == b) {
                    deltas_by_field
                        .get_mut(f)
                        .unwrap()
                        .push(median_or_nan(&vals) - (a + b) / 2.0);
                    if f == ref_field {
                        counted_visit = true;
                    }
                } else if f == ref_field {
                    drifted_visit = true;
                }
            }
            if counted_visit {
                paired_visits += 1;
            } else if drifted_visit {
                skipped_visits += 1;
            }
        }
        let mut line = format!("  {name:<10} {paired_visits:4} {skipped_visits:5}");
        for f in &fields {
            let s = fmt_num(median_or_nan(&deltas_by_field[f]), true);
            let _ = write!(line, " {s:>col_w$}");
        }
        let _ = writeln!(out, "{line}");
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// 2. Held-window pica_submit split (held-split)
// ---------------------------------------------------------------------------

struct HeldWindow {
    fps: f64,
    pica_submit: f64,
    resumed: f64,
    boost_ms: Option<f64>,
    rest: f64,
    gx_wait: f64,
    boosted: f64,
}

fn parse_held_windows(path: &Path) -> Result<Vec<HeldWindow>, String> {
    let text = read_text_maybe_xz(path)?;
    let mut rows: Vec<BTreeMap<String, f64>> = Vec::new();
    for line in text.lines() {
        if !line.starts_with("host_frames=") {
            continue;
        }
        let mut row = BTreeMap::new();
        for tok in line.split_whitespace() {
            if let Some((k, v)) = tok.split_once('=') {
                if let Ok(val) = v.parse::<f64>() {
                    row.insert(k.to_string(), val);
                }
            }
        }
        if row.contains_key("pictures_fps") && row.contains_key("guest_in_pica") {
            rows.push(row);
        }
    }
    let mut out = Vec::new();
    for pair in rows.windows(2) {
        let before = &pair[0];
        let row = &pair[1];
        let frames = row.get("host_frames").copied().unwrap_or(0.0)
            - before.get("host_frames").copied().unwrap_or(0.0);
        if frames <= 0.0 {
            continue;
        }
        let pica_submit = row.get("pica_submit").copied().unwrap_or(0.0);
        let (resumed, boost_ms, rest) = if let (Some(&gm), Some(&bm)) = (
            row.get("pica_submit_guest_ms"),
            row.get("pica_submit_boost_ms"),
        ) {
            (gm, Some(bm), pica_submit - gm - bm)
        } else {
            let r = (row["guest_in_pica"] - before["guest_in_pica"]) * 1000.0 / frames;
            (r, None, pica_submit - r)
        };
        out.push(HeldWindow {
            fps: row["pictures_fps"],
            pica_submit,
            resumed,
            boost_ms,
            rest,
            gx_wait: row.get("gx_wait_ms").copied().unwrap_or(0.0),
            boosted: row.get("load_boosted").copied().unwrap_or(0.0)
                - before.get("load_boosted").copied().unwrap_or(0.0),
        });
    }
    if out.len() > 2 {
        Ok(out.split_off(2))
    } else {
        Ok(Vec::new())
    }
}

pub fn format_held_split(paths: &[PathBuf]) -> Result<String, String> {
    let mut out = String::new();
    for path in paths {
        let rows = parse_held_windows(path)?;
        let held: Vec<&HeldWindow> = rows.iter().filter(|r| r.fps < 58.0).collect();
        let even: Vec<&HeldWindow> = rows.iter().filter(|r| r.fps >= 59.0).collect();
        let has_boost_ms = rows.iter().any(|r| r.boost_ms.is_some());
        let _ = writeln!(
            out,
            "{}: {} windows, held {}, even {}",
            path.display(),
            rows.len(),
            held.len(),
            even.len()
        );
        for (name, group) in [("held", &held), ("even", &even)] {
            if group.is_empty() {
                continue;
            }
            let med_ps = median_or_nan(&group.iter().map(|r| r.pica_submit).collect::<Vec<_>>());
            let med_res = median_or_nan(&group.iter().map(|r| r.resumed).collect::<Vec<_>>());
            let med_rest = median_or_nan(&group.iter().map(|r| r.rest).collect::<Vec<_>>());
            let med_gx = median_or_nan(&group.iter().map(|r| r.gx_wait).collect::<Vec<_>>());
            let med_boo = median_or_nan(&group.iter().map(|r| r.boosted).collect::<Vec<_>>());
            let boost_vals: Vec<f64> = group.iter().filter_map(|r| r.boost_ms).collect();
            if has_boost_ms && !boost_vals.is_empty() {
                let med_bm = median_or_nan(&boost_vals);
                let _ = writeln!(
                    out,
                    "  {name}: pica_submit {med_ps:.2}  resumed game code {med_res:.2}  boost {med_bm:.2}  rest {med_rest:.2}  gx_wait {med_gx:.2}  boosted refreshes {med_boo:.0}  (ms per frame, medians)"
                );
            } else {
                let _ = writeln!(
                    out,
                    "  {name}: pica_submit {med_ps:.2}  resumed game code {med_res:.2}  rest {med_rest:.2}  gx_wait {med_gx:.2}  boosted refreshes {med_boo:.0}  (ms per frame, medians)"
                );
            }
        }
        for r in &held {
            if let Some(bm) = r.boost_ms.filter(|_| has_boost_ms) {
                let _ = writeln!(
                    out,
                    "    held: pictures {:.1}  pica_submit {:.1}  resumed {:.1}  boost {bm:.1}  rest {:.1}  gx_wait {:.1}  boosted {:.0}",
                    r.fps, r.pica_submit, r.resumed, r.rest, r.gx_wait, r.boosted
                );
            } else {
                let _ = writeln!(
                    out,
                    "    held: pictures {:.1}  pica_submit {:.1}  resumed {:.1}  rest {:.1}  gx_wait {:.1}  boosted {:.0}",
                    r.fps, r.pica_submit, r.resumed, r.rest, r.gx_wait, r.boosted
                );
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 3. Console hang/crash address symbolizer (hang-symbols)
// ---------------------------------------------------------------------------

pub struct HangSymbolsOptions {
    pub module: Option<String>,
    pub nm: String,
    pub cxxfilt: String,
    pub only_named: bool,
}

impl Default for HangSymbolsOptions {
    fn default() -> Self {
        Self {
            module: None,
            nm: "nm".to_string(),
            cxxfilt: "c++filt".to_string(),
            only_named: false,
        }
    }
}

fn load_nm_symbols(elf: &Path, nm: &str) -> Result<(Vec<u64>, Vec<String>), String> {
    let out = Command::new(nm)
        .args(["-n", "--defined-only"])
        .arg(elf)
        .output()
        .map_err(|e| format!("failed to run {nm}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "{nm} failed on {}: {}",
            elf.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut addrs = Vec::new();
    let mut names = Vec::new();
    for line in stdout.lines() {
        let mut parts = line.splitn(3, char::is_whitespace);
        let Some(addr_s) = parts.next() else { continue };
        let Some(kind) = parts.next() else { continue };
        let Some(name_raw) = parts.next() else { continue };
        let name = name_raw.trim_start();
        if !matches!(kind, "t" | "T" | "w" | "W") || name.starts_with('$') || name.is_empty() {
            continue;
        }
        if let Ok(addr) = u64::from_str_radix(addr_s, 16) {
            addrs.push(addr);
            names.push(name.to_string());
        }
    }
    Ok((addrs, names))
}

fn demangle_names(names: &[String], cxxfilt: &str) -> BTreeMap<String, String> {
    let wanted: Vec<String> = names
        .iter()
        .filter(|n| n.starts_with("_Z"))
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if wanted.is_empty() {
        return BTreeMap::new();
    }
    let Ok(mut child) = Command::new(cxxfilt)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        return BTreeMap::new();
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(wanted.join("\n").as_bytes());
    }
    let Ok(out) = child.wait_with_output() else {
        return BTreeMap::new();
    };
    if !out.status.success() {
        return BTreeMap::new();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    wanted
        .into_iter()
        .zip(text.lines().map(|s| s.to_string()))
        .collect()
}

/// Match `^sm3dl_afast_([0-9a-fA-F]{8})$` or
/// `GeneratedWholeAot\d+Execute_[A-Za-z0-9_]*?_([0-9a-fA-F]{8})(?:E|$)`.
fn extract_game_addr(sym: &str) -> Option<String> {
    if let Some(hex) = sym.strip_prefix("sm3dl_afast_") {
        if hex.len() == 8 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Some(hex.to_ascii_lowercase());
        }
    }
    if let Some(pos) = sym.find("GeneratedWholeAot") {
        let after = &sym[pos + "GeneratedWholeAot".len()..];
        let digits = after.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits > 0 {
            let after_d = &after[digits..];
            if let Some(exec_rest) = after_d.strip_prefix("Execute_") {
                // Trim optional trailing 'E...' from Itanium mangling or match end
                let bytes = exec_rest.as_bytes();
                for i in 0..bytes.len() {
                    if bytes[i] == b'_' && i + 9 <= bytes.len() {
                        let cand = &exec_rest[i + 1..i + 9];
                        let next_ok = i + 9 == bytes.len() || bytes[i + 9] == b'E';
                        if next_ok
                            && exec_rest[..i]
                                .bytes()
                                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                            && cand.bytes().all(|b| b.is_ascii_hexdigit())
                        {
                            return Some(cand.to_ascii_lowercase());
                        }
                    }
                }
            }
        }
    }
    None
}

fn is_mod_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'.' || b == b'-'
}

/// Find `(start, end, offset)` spans for `0xHEX(+0xHEX)`.
fn find_port_addrs(line: &str) -> Vec<(usize, usize, u64)> {
    let b = line.as_bytes();
    let mut res = Vec::new();
    let mut i = 0;
    while i + 8 <= b.len() {
        if b[i] == b'0' && b[i + 1] == b'x' {
            let mut j = i + 2;
            while j < b.len() && b[j].is_ascii_hexdigit() {
                j += 1;
            }
            if j > i + 2 && b[j..].starts_with(b"(+0x") {
                let off_start = j + 4;
                let mut k = off_start;
                while k < b.len() && b[k].is_ascii_hexdigit() {
                    k += 1;
                }
                if k > off_start && b.get(k) == Some(&b')') {
                    if let Ok(off) = u64::from_str_radix(&line[off_start..k], 16) {
                        res.push((i, k + 1, off));
                        i = k + 1;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    res
}

/// Find `(start, end, module, offset)` spans for `(MODULE + 0xHEX)`.
fn find_atmo_addrs(line: &str) -> Vec<(usize, usize, String, u64)> {
    let b = line.as_bytes();
    let mut res = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'(' {
            let mod_start = i + 1;
            let mut j = mod_start;
            while j < b.len() && is_mod_char(b[j]) {
                j += 1;
            }
            if j > mod_start && b[j..].starts_with(b" + 0x") {
                let off_start = j + 5;
                let mut k = off_start;
                while k < b.len() && b[k].is_ascii_hexdigit() {
                    k += 1;
                }
                if k > off_start && b.get(k) == Some(&b')') {
                    if let Ok(off) = u64::from_str_radix(&line[off_start..k], 16) {
                        res.push((i, k + 1, line[mod_start..j].to_string(), off));
                        i = k + 1;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    res
}

/// Returns `(stdout, stderr_summary)`.
pub fn format_hang_symbols(
    report: &Path,
    elf: &Path,
    opts: &HangSymbolsOptions,
) -> Result<(String, String), String> {
    let (addrs, names) = load_nm_symbols(elf, &opts.nm)?;
    if addrs.is_empty() {
        return Err(format!(
            "no code symbols in {} (is {} able to read AArch64 ELF files? try --nm aarch64-none-elf-nm)",
            elf.display(),
            opts.nm
        ));
    }
    let end = addrs[addrs.len() - 1].saturating_add(0x10_0000);

    let lookup = |offset: u64| -> Option<(&str, u64)> {
        if offset > end {
            return None;
        }
        let pos = addrs.partition_point(|&a| a <= offset);
        if pos == 0 {
            None
        } else {
            let idx = pos - 1;
            Some((names[idx].as_str(), offset - addrs[idx]))
        }
    };

    let mod_matches = |m: &str| -> bool {
        match &opts.module {
            Some(target) => m == target,
            None => m.contains("sm3dl"),
        }
    };

    let report_bytes = fs::read(report).map_err(|e| format!("read {}: {e}", report.display()))?;
    let report_text = String::from_utf8_lossy(&report_bytes);
    let lines: Vec<&str> = report_text.lines().collect();

    let mut syms_needed: Vec<String> = Vec::new();
    for line in &lines {
        for (_, _, off) in find_port_addrs(line) {
            if let Some((sym, _)) = lookup(off) {
                syms_needed.push(sym.to_string());
            }
        }
        for (_, _, m, off) in find_atmo_addrs(line) {
            if mod_matches(&m) {
                if let Some((sym, _)) = lookup(off) {
                    syms_needed.push(sym.to_string());
                }
            }
        }
    }
    let pretty = demangle_names(&syms_needed, &opts.cxxfilt);

    let label = |offset: u64| -> String {
        let Some((sym, delta)) = lookup(offset) else {
            return "[?]".to_string();
        };
        if let Some(hex) = extract_game_addr(sym) {
            return format!("[game 0x{hex} +0x{delta:x}]");
        }
        let mut display = pretty
            .get(sym)
            .map(|s| s.as_str())
            .unwrap_or(sym)
            .to_string();
        if display.len() > 110 {
            display.truncate(107);
            display.push_str("...");
        }
        format!("[{display}+0x{delta:x}]")
    };

    let mut out = String::new();
    let mut named = 0usize;
    for line in &lines {
        // Apply port_addr replacements first, then atmo_addr replacements.
        let mut s1 = String::with_capacity(line.len() + 32);
        let mut cursor = 0usize;
        for (start, stop, off) in find_port_addrs(line) {
            s1.push_str(&line[cursor..stop]);
            s1.push_str(&label(off));
            cursor = stop;
            let _ = start;
        }
        s1.push_str(&line[cursor..]);

        let mut s2 = String::with_capacity(s1.len() + 32);
        cursor = 0;
        for (_, stop, m, off) in find_atmo_addrs(&s1) {
            s2.push_str(&s1[cursor..stop]);
            if mod_matches(&m) {
                s2.push_str(&label(off));
            }
            cursor = stop;
        }
        s2.push_str(&s1[cursor..]);

        let changed = s2 != *line;
        if changed {
            named += 1;
        }
        if changed || !opts.only_named {
            let _ = writeln!(out, "{s2}");
        }
    }
    let err_line = format!(
        "# {named} lines with addresses named from {} ({} code symbols)\n",
        elf.display(),
        addrs.len()
    );
    Ok((out, err_line))
}

// ---------------------------------------------------------------------------
// 4. Console multi-run summary table (runs-table)
// ---------------------------------------------------------------------------

pub fn format_runs_table(dir: &Path) -> Result<String, String> {
    let rd = fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    let mut runs: Vec<(u64, String)> = Vec::new();
    for entry in rd.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if let Some(num_s) = name.strip_prefix("run") {
            if !num_s.is_empty() && num_s.bytes().all(|b| b.is_ascii_digit()) {
                if let Ok(n) = num_s.parse::<u64>() {
                    runs.push((n, name));
                }
            }
        }
    }
    runs.sort_by_key(|(n, _)| *n);

    let mut out = String::new();
    let _ = writeln!(
        out,
        "{:>6} {:<16} {:<9} {:>7} {:>6} {:>6} {:>6} {:>6}",
        "run", "program", "mode", "windows", "guest", "pair", "gpu", "at 60"
    );
    for (_, r) in runs {
        let rdir = dir.join(&r);
        let mut program = "?".to_string();
        if let Ok(bytes) = fs::read(rdir.join("hitches.txt")) {
            let text = String::from_utf8_lossy(&bytes);
            for line in text.lines() {
                if line.starts_with("session_start") {
                    let kv = parse_kv_map(line);
                    if let Some(p) = kv.get("program") {
                        let base = p
                            .rsplit(['/', '\\'])
                            .next()
                            .unwrap_or(p.as_str());
                        program = base.to_string();
                    } else {
                        program = "not logged".to_string();
                    }
                    break;
                }
            }
        }

        let mut rows: Vec<BTreeMap<String, String>> = Vec::new();
        if let Ok(bytes) = fs::read(rdir.join("perf.txt")) {
            let text = String::from_utf8_lossy(&bytes);
            for line in text.lines() {
                if line.starts_with("host_frames=") {
                    rows.push(parse_kv_map(line));
                }
            }
        }

        let mut mode_counts: BTreeMap<String, usize> = BTreeMap::new();
        for x in &rows {
            if let Some(m) = x.get("op_mode").filter(|s| !s.is_empty()) {
                *mode_counts.entry(m.clone()).or_insert(0) += 1;
            }
        }
        let mode = mode_counts
            .into_iter()
            .max_by_key(|(_, c)| *c)
            .map(|(m, _)| m)
            .unwrap_or_else(|| "?".to_string());

        let late = if rows.len() > 10 { &rows[10..] } else { &[] };
        let nums = |key: &str| -> Vec<f64> {
            late.iter()
                .filter_map(|x| x.get(key)?.parse::<f64>().ok())
                .collect()
        };
        let med_s = |vals: &[f64]| -> String {
            median_opt(vals)
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "-".to_string())
        };
        let pf = nums("pictures_fps");
        let at60 = if !pf.is_empty() {
            let hi = pf.iter().filter(|&&v| v >= 59.5).count() as f64;
            format!("{:.0}%", 100.0 * hi / (pf.len() as f64))
        } else {
            "-".to_string()
        };
        let _ = writeln!(
            out,
            "{r:>6} {program:<16} {mode:<9} {:>7} {:>6} {:>6} {:>6} {at60:>6}",
            rows.len(),
            med_s(&nums("guest")),
            med_s(&nums("game_pair_ms")),
            med_s(&nums("gpu_ms_step")),
        );
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 5. Flicker sweep comparator (sweep-compare)
// ---------------------------------------------------------------------------

struct SweepFlag {
    frame: String,
    pixels: i64,
    largest: i64,
    bbox: (i64, i64, i64, i64),
    mean: f64,
}

struct SweepFile {
    pictures: i64,
    flagged: i64,
    rows: Vec<SweepFlag>,
}

fn parse_sweep_file(path: &Path) -> Option<SweepFile> {
    let bytes = fs::read(path).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    let mut lines = text.lines();
    let first = lines.next()?.trim();
    // "pictures N, flagged ... M"
    let rest = first.strip_prefix("pictures ")?;
    let comma = rest.find(", flagged ")?;
    let pictures = rest[..comma].parse::<i64>().ok()?;
    let after_flag = &rest[comma + ", flagged ".len()..];
    let flagged = after_flag.split_whitespace().last()?.parse::<i64>().ok()?;

    let mut rows = Vec::new();
    for l in lines {
        // s_0010.png pixels=500 largest=400 box=(100, 100, 140, 140) neighbours_differ_mean=18.2
        let Some((frame_png, rest)) = l.split_once(' ') else { continue };
        let Some(frame) = frame_png.strip_suffix(".png") else { continue };
        if !frame.starts_with("s_") || !frame[2..].bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Some(px_pos) = rest.find("pixels=") else { continue };
        let Some(lg_pos) = rest.find(" largest=") else { continue };
        let Some(bx_pos) = rest.find(" box=(") else { continue };
        let Some(bx_end_rel) = rest[bx_pos + 6..].find(") neighbours_differ_mean=") else {
            continue;
        };
        let bx_end = bx_pos + 6 + bx_end_rel;
        let mean_start = bx_end + ") neighbours_differ_mean=".len();

        let pixels = rest[px_pos + 7..lg_pos].parse::<i64>().ok()?;
        let largest = rest[lg_pos + 9..bx_pos].parse::<i64>().ok()?;
        let coords: Vec<i64> = rest[bx_pos + 6..bx_end]
            .split(',')
            .filter_map(|s| s.trim().parse::<i64>().ok())
            .collect();
        if coords.len() != 4 {
            continue;
        }
        let mean_tok = rest[mean_start..].split_whitespace().next().unwrap_or("");
        let mean = mean_tok.parse::<f64>().ok()?;
        rows.push(SweepFlag {
            frame: frame.to_string(),
            pixels,
            largest,
            bbox: (coords[0], coords[1], coords[2], coords[3]),
            mean,
        });
    }
    Some(SweepFile {
        pictures,
        flagged,
        rows,
    })
}

fn fmt_py_str_list(items: &[String]) -> String {
    let inner: Vec<String> = items.iter().map(|s| format!("'{s}'")).collect();
    format!("[{}]", inner.join(", "))
}

pub fn format_sweep_compare(
    flicker_dir: &Path,
    new_tag: &str,
    old_tags: &[String],
) -> Result<String, String> {
    let prefix = format!("{new_tag}c");
    let mut matches: Vec<(String, PathBuf)> = Vec::new();
    if let Ok(rd) = fs::read_dir(flicker_dir) {
        for entry in rd.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Some(rest) = name.strip_prefix(&prefix) {
                if let Some(course) = rest.strip_suffix(".txt") {
                    if !course.is_empty()
                        && course.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                    {
                        matches.push((name, entry.path()));
                    }
                }
            }
        }
    }
    matches.sort_by(|a, b| a.0.cmp(&b.0));

    let mut out = String::new();
    let mut done = 0usize;
    let mut same = 0usize;
    let mut missing: Vec<String> = Vec::new();
    let mut short: Vec<String> = Vec::new();

    for (fname, path) in matches {
        let course = fname
            .strip_prefix(&prefix)
            .and_then(|s| s.strip_suffix(".txt"))
            .unwrap()
            .to_string();
        let Some(n) = parse_sweep_file(&path) else {
            missing.push(course);
            continue;
        };
        done += 1;
        let mut old_sweeps = Vec::new();
        for t in old_tags {
            let op = flicker_dir.join(format!("{t}c{course}.txt"));
            if let Some(o) = parse_sweep_file(&op) {
                old_sweeps.push(o);
            }
        }
        if old_sweeps.is_empty() {
            let largest = n.rows.first().map(|r| r.largest).unwrap_or(0);
            let _ = writeln!(
                out,
                "{course}: no earlier sweep; {} of {} flagged, largest {largest}",
                n.flagged, n.pictures
            );
            continue;
        }
        let old = old_sweeps.last().unwrap();
        let all_old_rows: Vec<&SweepFlag> =
            old_sweeps.iter().flat_map(|o| o.rows.iter()).collect();
        let is_short = old.pictures >= 20 && (n.pictures as f64) < (old.pictures as f64) * 0.7;
        if is_short {
            short.push(format!("{course}({}/{})", n.pictures, old.pictures));
        }
        let mut fresh: Vec<&SweepFlag> = Vec::new();
        for r in n.rows.iter().take(12) {
            if r.largest < 250 {
                continue;
            }
            let cx = (r.bbox.0 + r.bbox.2) as f64 / 2.0;
            let cy = (r.bbox.1 + r.bbox.3) as f64 / 2.0;
            let known = all_old_rows.iter().any(|o| {
                let ocx = (o.bbox.0 + o.bbox.2) as f64 / 2.0;
                let ocy = (o.bbox.1 + o.bbox.3) as f64 / 2.0;
                let ratio = (r.largest as f64) / (o.largest.max(1) as f64);
                (cx - ocx).abs() < 45.0
                    && (cy - ocy).abs() < 45.0
                    && ratio > 0.5
                    && ratio < 2.0
            });
            if !known {
                fresh.push(r);
            }
        }
        let rate_new = (n.flagged as f64) / (n.pictures.max(1) as f64);
        let rate_old = old_sweeps
            .iter()
            .map(|o| (o.flagged as f64) / (o.pictures.max(1) as f64))
            .fold(0.0f64, f64::max);
        if is_short || !fresh.is_empty() || rate_new > rate_old * 1.3 + 0.01 {
            let tag = if is_short { " [short]" } else { "" };
            let _ = write!(
                out,
                "{course}: flagged {}/{} -> {}/{}{tag}",
                old.flagged, old.pictures, n.flagged, n.pictures
            );
            for r in fresh.iter().take(4) {
                let _ = write!(
                    out,
                    "\n     new: {} pixels={} largest={} box=({}, {}, {}, {}) m={}",
                    r.frame, r.pixels, r.largest, r.bbox.0, r.bbox.1, r.bbox.2, r.bbox.3, r.mean
                );
            }
            let _ = writeln!(out);
        } else {
            same += 1;
        }
    }

    let mut summary = format!("courses read {done}, unchanged {same}");
    if !short.is_empty() {
        let _ = write!(summary, ", short {}", fmt_py_str_list(&short));
    }
    let _ = write!(summary, ", without result {}", fmt_py_str_list(&missing));
    let _ = writeln!(out, "{summary}");
    Ok(out)
}

// ---------------------------------------------------------------------------
// 6. Console appended-log splitter (perf-split)
// ---------------------------------------------------------------------------

pub fn run_perf_split(dir: &Path) -> Result<String, String> {
    let split_file = |name: &str, mut is_new: Box<dyn FnMut(&str) -> bool>| -> Result<Vec<Vec<String>>, String> {
        let Some(text) = read_log_with_rotation(&dir.join(name))? else {
            return Ok(Vec::new());
        };
        let mut runs: Vec<Vec<String>> = vec![Vec::new()];
        for line in text.split_inclusive('\n') {
            if is_new(line) && !runs.last().unwrap().is_empty() {
                runs.push(Vec::new());
            }
            runs.last_mut().unwrap().push(line.to_string());
        }
        Ok(runs)
    };

    let mut last_hf: Option<u64> = None;
    let perf = split_file(
        "perf.txt",
        Box::new(move |line: &str| {
            let Some(rest) = line.strip_prefix("host_frames=") else {
                return false;
            };
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            let Ok(n) = digits.parse::<u64>() else {
                return false;
            };
            let is_reset = last_hf.is_some_and(|prev| n < prev);
            last_hf = Some(n);
            is_reset
        }),
    )?;
    let hitch = split_file(
        "hitches.txt",
        Box::new(|line: &str| line.starts_with("session_start")),
    )?;

    let count = perf.len().max(hitch.len());
    let mut out = String::new();
    for i in 0..count {
        let run_dir = dir.join(format!("run{}", i + 1));
        fs::create_dir_all(&run_dir)
            .map_err(|e| format!("mkdir {}: {e}", run_dir.display()))?;
        let p_lines = if i < perf.len() {
            let joined = perf[i].concat();
            fs::write(run_dir.join("perf.txt"), joined.as_bytes())
                .map_err(|e| format!("write perf.txt: {e}"))?;
            perf[i].len()
        } else {
            0
        };
        let h_lines = if i < hitch.len() {
            let joined = hitch[i].concat();
            fs::write(run_dir.join("hitches.txt"), joined.as_bytes())
                .map_err(|e| format!("write hitches.txt: {e}"))?;
            hitch[i].len()
        } else {
            0
        };
        let _ = writeln!(
            out,
            "run{}: perf lines {p_lines}, hitch lines {h_lines}",
            i + 1
        );
    }
    if count > 0 {
        let last_run = dir.join(format!("run{count}"));
        for name in ["deko3d.txt", "stderr.log"] {
            let src = dir.join(name);
            if src.is_file() {
                fs::copy(&src, last_run.join(name))
                    .map_err(|e| format!("copy {}: {e}", src.display()))?;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("starboard_logtools_{tag}_{nanos}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn abcycle_table_and_right_eye() {
        let d = tmp_dir("abcycle");
        fs::write(
            d.join("perf.txt"),
            concat!(
                "host_frames=150 guest_fps=60.0 pictures_fps=60.0 guest=10.0 gx_work_ms=10.4 gx_wait_ms=2.2 ",
                "gx_jobs=900 game_pair_ms=26.9 plan_worker_ms=5.0 rt_ms_step=9.0 gpu_ms_step=7.5 ",
                "pica_capture_draws=120 right_eye_skip=0\n",
                "abcycle host_frames=150 variant=0 name=base window=1\n",
                "host_frames=300 guest_fps=60.0 pictures_fps=60.0 guest=8.2 gx_work_ms=6.7 gx_wait_ms=0.4 ",
                "gx_jobs=620 game_pair_ms=21.5 plan_worker_ms=5.0 rt_ms_step=9.0 gpu_ms_step=7.5 ",
                "pica_capture_draws=120 right_eye_skip=1\n",
                "abcycle host_frames=300 variant=1 name=righteye window=1\n",
                "host_frames=450 guest_fps=60.0 pictures_fps=60.0 guest=10.0 gx_work_ms=10.4 gx_wait_ms=2.2 ",
                "gx_jobs=900 game_pair_ms=26.9 plan_worker_ms=5.0 rt_ms_step=9.0 gpu_ms_step=7.5 ",
                "pica_capture_draws=120 right_eye_skip=0\n",
                "abcycle host_frames=450 variant=0 name=base window=1\n",
                "host_frames=600 guest_fps=60.0 pictures_fps=60.0 guest=10.0 gx_work_ms=10.2 gx_wait_ms=1.1 ",
                "gx_jobs=900 game_pair_ms=24.9 plan_worker_ms=4.2 rt_ms_step=8.9 gpu_ms_step=7.5 ",
                "pica_capture_draws=120 right_eye_skip=0\n",
                "abcycle host_frames=600 variant=2 name=plan0 window=1\n",
                "host_frames=750 guest_fps=60.0 pictures_fps=60.0 guest=10.0 gx_work_ms=10.4 gx_wait_ms=2.2 ",
                "gx_jobs=900 game_pair_ms=26.9 plan_worker_ms=5.0 rt_ms_step=9.0 gpu_ms_step=7.5 ",
                "pica_capture_draws=120 right_eye_skip=0\n",
                "abcycle host_frames=750 variant=0 name=base window=1\n",
            ),
        )
        .unwrap();
        let out_default = format_abcycle_summary(&d, &[]).unwrap();
        assert!(
            out_default.contains("right_eye_skip per interval")
                && out_default.contains("base:0")
                && out_default.contains("righteye:1"),
            "{out_default}"
        );
        assert!(
            out_default.contains("righteye")
                && out_default.contains("-3.70")
                && out_default.contains("-5.40"),
            "{out_default}"
        );
        let out_b11 = format_abcycle_summary(
            &d,
            &[
                "game_pair_ms".into(),
                "gx_wait_ms".into(),
                "plan_worker_ms".into(),
            ],
        )
        .unwrap();
        assert!(
            out_b11.contains("plan0")
                && out_b11.contains("-2.00")
                && out_b11.contains("-1.10")
                && out_b11.contains("-0.80"),
            "{out_b11}"
        );
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn sweep_compare_multi_baseline_and_short() {
        let d = tmp_dir("sweep");
        fs::write(
            d.join("sw54c01.txt"),
            "pictures 100, flagged in-between 2\ns_0010.png pixels=500 largest=400 box=(100, 100, 140, 140) neighbours_differ_mean=18.2\n",
        )
        .unwrap();
        fs::write(
            d.join("sw56c01.txt"),
            "pictures 100, flagged in-between 1\ns_0050.png pixels=200 largest=180 box=(10, 10, 30, 30) neighbours_differ_mean=12.0\n",
        )
        .unwrap();
        fs::write(
            d.join("sw58c01.txt"),
            "pictures 100, flagged in-between 2\ns_0012.png pixels=510 largest=410 box=(105, 105, 145, 145) neighbours_differ_mean=19.0\n",
        )
        .unwrap();
        fs::write(d.join("sw54c02.txt"), "pictures 100, flagged in-between 0\n").unwrap();
        fs::write(d.join("sw56c02.txt"), "pictures 100, flagged in-between 0\n").unwrap();
        fs::write(
            d.join("sw58c02.txt"),
            "pictures 100, flagged in-between 1\ns_0030.png pixels=600 largest=500 box=(300, 200, 350, 250) neighbours_differ_mean=25.0\n",
        )
        .unwrap();
        fs::write(d.join("sw56c2c.txt"), "pictures 100, flagged in-between 2\n").unwrap();
        fs::write(d.join("sw58c2c.txt"), "pictures 15, flagged in-between 0\n").unwrap();

        let out = format_sweep_compare(&d, "sw58", &["sw54".into(), "sw56".into()]).unwrap();
        assert!(!out.contains("01:"), "{out}");
        assert!(out.contains("02: flagged 0/100 -> 1/100") && out.contains("s_0030"), "{out}");
        assert!(
            out.contains("2c: flagged 2/100 -> 0/15 [short]")
                && out.contains("short ['2c(15/100)']"),
            "{out}"
        );
        assert!(out.contains("courses read 3, unchanged 1,"), "{out}");
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn held_split_running_totals_and_explicit_split() {
        let d = tmp_dir("held");
        let plain = d.join("perf.txt");
        let mut legacy = String::new();
        for (host, gip, boosted, fps, submit, wait) in [
            (150, 0.00, 0, 60.0, 5.0, 0.0),
            (300, 0.15, 0, 60.0, 5.0, 0.0),
            (450, 0.30, 0, 60.0, 5.0, 0.0),
            (600, 0.45, 0, 60.0, 2.0, 0.0),
            (750, 1.95, 40, 50.0, 14.0, 3.0),
            (900, 2.10, 40, 60.0, 2.0, 0.0),
        ] {
            let _ = writeln!(
                legacy,
                "host_frames={host} fps=60 ms/frame: guest=9 pica_submit={submit} guest_in_pica={gip} pictures_fps={fps} load_boosted={boosted} gx_wait_ms={wait}"
            );
        }
        fs::write(&plain, legacy).unwrap();
        let out = format_held_split(std::slice::from_ref(&plain)).unwrap();
        assert!(out.contains("held 1, even 2"), "{out}");
        assert!(
            out.contains("held: pica_submit 14.00  resumed game code 10.00  rest 4.00  gx_wait 3.00  boosted refreshes 40"),
            "{out}"
        );
        assert!(
            out.contains("even: pica_submit 2.00  resumed game code 1.00  rest 1.00"),
            "{out}"
        );

        let mut explicit = String::new();
        for (host, gip, boosted, fps, submit, gm, bm, wait) in [
            (150, 0.00, 0, 60.0, 5.0, 4.0, 0.0, 0.0),
            (300, 0.60, 0, 60.0, 5.0, 4.0, 0.0, 0.0),
            (450, 1.20, 0, 60.0, 5.0, 4.0, 0.0, 0.0),
            (600, 1.35, 0, 60.0, 2.0, 1.0, 0.0, 0.0),
            (750, 3.00, 40, 50.0, 15.0, 6.0, 5.0, 3.5),
            (900, 3.15, 40, 60.0, 2.0, 1.0, 0.0, 0.0),
        ] {
            let _ = writeln!(
                explicit,
                "host_frames={host} fps=60 ms/frame: guest=12 pica_submit={submit} guest_in_pica={gip} pica_submit_guest_ms={gm} pica_submit_boost_ms={bm} pictures_fps={fps} load_boosted={boosted} gx_wait_ms={wait}"
            );
        }
        fs::write(&plain, explicit).unwrap();
        let out2 = format_held_split(&[plain]).unwrap();
        assert!(
            out2.contains("held: pica_submit 15.00  resumed game code 6.00  boost 5.00  rest 4.00  gx_wait 3.50  boosted refreshes 40"),
            "{out2}"
        );
        assert!(
            out2.contains("even: pica_submit 2.00  resumed game code 1.00  boost 0.00  rest 1.00"),
            "{out2}"
        );
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn hang_symbols_names_port_and_game_code() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let d = tmp_dir("hang");
            let nm = d.join("nm");
            fs::write(
                &nm,
                "#!/bin/sh\ncat <<EOS\n\
0000000000000800 T _ZN15Sm3dlNativeGame3RunEv\n\
0000000000000900 t $x\n\
0000000000001000 t sm3dl_afast_00123456\n\
0000000000002000 T _ZN15Sm3dlNativeGame17GeneratedWholeAot39Execute_direct_target_00abcdefEv\n\
0000000000002800 T _ZN15Sm3dlNativeGame17GeneratedWholeAot35Execute_pc_relative_0010CA78Ev\n\
0000000000003000 D gSomeData\n\
EOS\n",
            )
            .unwrap();
            let mut perms = fs::metadata(&nm).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&nm, perms).unwrap();
            let elf = d.join("game.elf");
            fs::write(&elf, b"").unwrap();
            let report = d.join("hang.txt");
            fs::write(
                &report,
                "thread=game stage=guest_refresh\n\
  pc=0x9001010(+0x1010) lr=0x9000804(+0x804) sp=0x80c2a50\n\
  fp_chain: 0x9002020(+0x2020) 0x9000010(+0x10) 0x9002804(+0x2804)\n\
PC: 0x0000000009001010 (sm3dl_native_game + 0x1010)\n\
LR: 0x0000000001234567 (hbloader + 0x4567)\n\
guest pc=0x003A0D38 stays as it is\n",
            )
            .unwrap();
            let (out, _err) = format_hang_symbols(
                &report,
                &elf,
                &HangSymbolsOptions {
                    nm: nm.to_string_lossy().into_owned(),
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(out.contains("pc=0x9001010(+0x1010)[game 0x00123456 +0x10]"), "{out}");
            assert!(
                out.contains("lr=0x9000804(+0x804)[Sm3dlNativeGame::Run()+0x4]")
                    || out.contains("lr=0x9000804(+0x804)[_ZN15Sm3dlNativeGame3RunEv+0x4]"),
                "{out}"
            );
            assert!(out.contains("0x9002020(+0x2020)[game 0x00abcdef +0x20]"), "{out}");
            assert!(out.contains("0x9000010(+0x10)[?]"), "{out}");
            assert!(out.contains("0x9002804(+0x2804)[game 0x0010ca78 +0x4]"), "{out}");
            assert!(
                out.contains("(sm3dl_native_game + 0x1010)[game 0x00123456 +0x10]"),
                "{out}"
            );
            assert!(
                out.contains("(hbloader + 0x4567)\n") && !out.contains("(hbloader + 0x4567)["),
                "{out}"
            );
            assert!(out.contains("guest pc=0x003A0D38 stays as it is"), "{out}");
            let _ = fs::remove_dir_all(&d);
        }
    }

    #[test]
    fn runs_table_and_perf_split_roundtrip() {
        let d = tmp_dir("runs_table");
        let mut perf_all = String::new();
        let mut hitch_all = String::new();
        for (prog, mode, guest) in [
            ("sdmc:/switch/sm3dl/sm3dl.nro", "docked", 12.0),
            ("sdmc:/switch/sm3dl/sm3dl-asm.nro", "handheld", 9.0),
        ] {
            let _ = writeln!(hitch_all, "session_start program={prog}\nframe=3 t=1 dt_ms=32");
            for w in 0..30 {
                let fps = if w % 2 == 1 { 60 } else { 55 };
                let _ = writeln!(
                    perf_all,
                    "host_frames={} guest={guest} game_pair_ms=20 gpu_ms_step=8 pictures_fps={fps} op_mode={mode}",
                    150 * (w + 1)
                );
            }
        }
        fs::write(d.join("perf.txt"), perf_all).unwrap();
        fs::write(d.join("hitches.txt"), hitch_all).unwrap();
        let split_out = run_perf_split(&d).unwrap();
        assert!(split_out.contains("run1: perf lines 30, hitch lines 2"), "{split_out}");
        assert!(split_out.contains("run2: perf lines 30, hitch lines 2"), "{split_out}");

        let table = format_runs_table(&d).unwrap();
        let lines: Vec<&str> = table.lines().collect();
        assert_eq!(lines.len(), 3, "{table}");
        assert!(
            lines[1].contains("sm3dl.nro")
                && lines[1].contains("docked")
                && lines[1].contains(" 12.0 ")
                && lines[1].contains("50%"),
            "{}",
            lines[1]
        );
        assert!(
            lines[2].contains("sm3dl-asm.nro")
                && lines[2].contains("handheld")
                && lines[2].contains(" 9.0 "),
            "{}",
            lines[2]
        );
        let _ = fs::remove_dir_all(&d);
    }
    #[test]
    fn rotated_logs_read_oldest_first_and_split_by_run() {
        assert_eq!(rotated_log_path(Path::new("logs/perf.txt")), Path::new("logs/perf.old.txt"));
        assert_eq!(rotated_log_path(Path::new("hitches.txt")), Path::new("hitches.old.txt"));
        assert_eq!(rotated_log_path(Path::new("stderr.log")), Path::new("stderr.log.old"));

        let d = tmp_dir("rotated");
        assert_eq!(read_log_with_rotation(&d.join("perf.txt")).unwrap(), None);
        // The first run passes the rotation limit (its start is in perf.old.txt,
        // without a final newline), then a second run starts after it.
        fs::write(d.join("perf.old.txt"), "host_frames=150 guest=9\nhost_frames=300 guest=9").unwrap();
        assert_eq!(
            read_log_with_rotation(&d.join("perf.txt")).unwrap().as_deref(),
            Some("host_frames=150 guest=9\nhost_frames=300 guest=9")
        );
        fs::write(d.join("perf.txt"), "host_frames=450 guest=9\nhost_frames=150 guest=8\n").unwrap();
        let text = read_log_with_rotation(&d.join("perf.txt")).unwrap().unwrap();
        assert_eq!(text.lines().count(), 4, "{text}");
        assert!(text.starts_with("host_frames=150 guest=9\nhost_frames=300"), "{text}");
        fs::write(d.join("hitches.old.txt"), "session_start program=a\n").unwrap();
        fs::write(d.join("hitches.txt"), "frame=3 t=1 dt_ms=40\nsession_start program=b\n").unwrap();
        let split_out = run_perf_split(&d).unwrap();
        assert!(split_out.contains("run1: perf lines 3, hitch lines 2"), "{split_out}");
        assert!(split_out.contains("run2: perf lines 1, hitch lines 1"), "{split_out}");
        let _ = fs::remove_dir_all(&d);
    }
}
