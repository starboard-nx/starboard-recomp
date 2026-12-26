//! Zero-dependency Rust port diagnostic, verification, and log-summary tools.
//!
//! Replaces:
//! - `port/check-menu-defaults.py` (`check-menu-defaults`)
//! - `port/check-pica-shader-inventories.py` (`check-pica-shaders`)
//! - `port/console-log-summary.py` (`console-log-summary`)
//! - `port/soak-summary.py` (`soak-summary`)
//! - `port/b41_rename_map.py --check` (`check-legacy-names`)

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

// ---------------------------------------------------------------------------
// 1. Settings menu default-on static checker (check-menu-defaults)
// ---------------------------------------------------------------------------

fn has_missing_means_on_pattern(slice: &str) -> bool {
    let bytes = slice.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'!' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            const NEEDLE: &[u8] = b"text.has_value()";
            if bytes[j..].starts_with(NEEDLE) {
                j += NEEDLE.len();
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if bytes[j..].starts_with(b"||") {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

/// Return names of default-on rows whose `OnOff(...)` call lacks `std::string("0")`.
pub fn check_menu_defaults_text(text: &str) -> Vec<String> {
    const PREFIX: &str = "rows.push_back(OnOff(\"";
    let mut bad = Vec::new();
    let mut search_from = 0usize;
    while let Some(rel) = text[search_from..].find(PREFIX) {
        let m_start = search_from + rel;
        let name_start = m_start + PREFIX.len();
        let rest = &text[name_start..];
        let mut name_len = 0usize;
        for b in rest.bytes() {
            if b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' {
                name_len += 1;
            } else {
                break;
            }
        }
        search_from = name_start;
        if name_len == 0 || rest.as_bytes().get(name_len) != Some(&b'"') {
            continue;
        }
        let name = &rest[..name_len];
        let prev_brace = text[..m_start].rfind('{').unwrap_or(0);
        let prev_push = text[..m_start].rfind("rows.push_back").unwrap_or(0);
        let block_start = prev_brace.max(prev_push);
        let block_before = &text[block_start..m_start];
        if !has_missing_means_on_pattern(block_before) {
            continue;
        }
        let open_paren = m_start + "rows.push_back".len();
        let mut depth = 0i32;
        let mut end = open_paren;
        for (off, ch) in text[open_paren..].char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => depth -= 1,
                _ => {}
            }
            end = open_paren + off + ch.len_utf8();
            if depth == 0 {
                break;
            }
        }
        let call = &text[m_start..end];
        if !call.contains("std::string(\"0\")") {
            bad.push(name.to_string());
        }
    }
    bad
}

// ---------------------------------------------------------------------------
// 2. PICA shader inventory verifier (check-pica-shaders)
// ---------------------------------------------------------------------------

const FNV_OFFSET: u64 = 1469598103934665603;
const FNV_PRIME: u64 = 1099511628211;

pub fn fnv1a_64_pica(data: &[u8], seed: u64) -> u64 {
    let mut value = seed;
    for &b in data {
        value = (value ^ (b as u64)).wrapping_mul(FNV_PRIME);
    }
    if value == 0 { 1 } else { value }
}

pub fn identify_pica_shader_source(source: &str) -> (String, String, usize) {
    let raw = source.as_bytes();
    let size = raw.len();
    let primary = fnv1a_64_pica(raw, FNV_OFFSET);
    let secondary = fnv1a_64_pica(raw, FNV_PRIME ^ (size as u64));
    (format!("0x{primary:016x}"), format!("0x{secondary:016x}"), size)
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(crate) enum JVal {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(BTreeMap<String, JVal>),
}

pub(crate) fn parse_json_str(text: &str) -> Result<JVal, String> {
    let mut parser = JsonParser::new(text);
    let val = parser.parse_value()?;
    parser.skip_ws();
    if parser.i != parser.bytes.len() {
        return Err(format!("trailing bytes at offset {}", parser.i));
    }
    Ok(val)
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self { bytes: s.as_bytes(), i: 0 }
    }

    fn skip_ws(&mut self) {
        while self.i < self.bytes.len()
            && matches!(self.bytes[self.i], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.i += 1;
        }
    }

    fn parse_value(&mut self) -> Result<JVal, String> {
        self.skip_ws();
        if self.i >= self.bytes.len() {
            return Err("unexpected end of JSON".into());
        }
        match self.bytes[self.i] {
            b'"' => self.parse_string().map(JVal::Str),
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b't' if self.bytes[self.i..].starts_with(b"true") => {
                self.i += 4;
                Ok(JVal::Bool(true))
            }
            b'f' if self.bytes[self.i..].starts_with(b"false") => {
                self.i += 5;
                Ok(JVal::Bool(false))
            }
            b'n' if self.bytes[self.i..].starts_with(b"null") => {
                self.i += 4;
                Ok(JVal::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            c => Err(format!("unexpected JSON byte 0x{c:02x} at {}", self.i)),
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.bytes.get(self.i) != Some(&b'"') {
            return Err("expected '\"'".into());
        }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.bytes.len() {
            let b = self.bytes[self.i];
            if b == b'"' {
                self.i += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.i += 1;
                let esc = *self.bytes.get(self.i).ok_or("unterminated escape")?;
                self.i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'u' => {
                        if self.i + 4 > self.bytes.len() {
                            return Err("truncated \\u escape".into());
                        }
                        let hex = std::str::from_utf8(&self.bytes[self.i..self.i + 4])
                            .map_err(|_| "invalid \\u")?;
                        let code = u32::from_str_radix(hex, 16).map_err(|_| "bad \\u hex")?;
                        self.i += 4;
                        if (0xD800..=0xDBFF).contains(&code)
                            && self.bytes[self.i..].starts_with(b"\\u")
                            && self.i + 6 <= self.bytes.len()
                        {
                            let lo_hex = std::str::from_utf8(&self.bytes[self.i + 2..self.i + 6])
                                .map_err(|_| "invalid surrogate")?;
                            let lo = u32::from_str_radix(lo_hex, 16)
                                .map_err(|_| "bad surrogate hex")?;
                            if (0xDC00..=0xDFFF).contains(&lo) {
                                self.i += 6;
                                let cp = 0x10000 + (((code - 0xD800) << 10) | (lo - 0xDC00));
                                if let Some(ch) = char::from_u32(cp) {
                                    out.push(ch);
                                }
                                continue;
                            }
                        }
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    _ => return Err(format!("invalid escape \\{}", esc as char)),
                }
            } else {
                // Fast-path ASCII span copy
                let start = self.i;
                while self.i < self.bytes.len()
                    && self.bytes[self.i] != b'"'
                    && self.bytes[self.i] != b'\\'
                {
                    self.i += 1;
                }
                let s = std::str::from_utf8(&self.bytes[start..self.i])
                    .map_err(|_| "invalid UTF-8 in JSON string")?;
                out.push_str(s);
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_number(&mut self) -> Result<JVal, String> {
        let start = self.i;
        let mut is_float = false;
        if self.bytes.get(self.i) == Some(&b'-') {
            self.i += 1;
        }
        while self.i < self.bytes.len() && self.bytes[self.i].is_ascii_digit() {
            self.i += 1;
        }
        if self.bytes.get(self.i) == Some(&b'.') {
            is_float = true;
            self.i += 1;
            while self.i < self.bytes.len() && self.bytes[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        if matches!(self.bytes.get(self.i), Some(b'e' | b'E')) {
            is_float = true;
            self.i += 1;
            if matches!(self.bytes.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            while self.i < self.bytes.len() && self.bytes[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.i]).map_err(|_| "bad number")?;
        if is_float {
            let v = s.parse::<f64>().map_err(|_| format!("invalid float {s}"))?;
            Ok(JVal::Float(v))
        } else {
            let v = s.parse::<i64>().map_err(|_| format!("invalid int {s}"))?;
            Ok(JVal::Int(v))
        }
    }

    fn parse_array(&mut self) -> Result<JVal, String> {
        self.i += 1; // '['
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.bytes.get(self.i) == Some(&b']') {
                self.i += 1;
                return Ok(JVal::Arr(items));
            }
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.bytes.get(self.i) {
                Some(&b',') => self.i += 1,
                Some(&b']') => {
                    self.i += 1;
                    return Ok(JVal::Arr(items));
                }
                _ => return Err("expected ',' or ']' in JSON array".into()),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JVal, String> {
        self.i += 1; // '{'
        let mut map = BTreeMap::new();
        loop {
            self.skip_ws();
            if self.bytes.get(self.i) == Some(&b'}') {
                self.i += 1;
                return Ok(JVal::Obj(map));
            }
            let k = self.parse_string()?;
            self.skip_ws();
            if self.bytes.get(self.i) != Some(&b':') {
                return Err("expected ':' in JSON object".into());
            }
            self.i += 1;
            let v = self.parse_value()?;
            map.insert(k, v);
            self.skip_ws();
            match self.bytes.get(self.i) {
                Some(&b',') => self.i += 1,
                Some(&b'}') => {
                    self.i += 1;
                    return Ok(JVal::Obj(map));
                }
                _ => return Err("expected ',' or '}' in JSON object".into()),
            }
        }
    }
}

pub fn check_pica_inventory_json(text: &str, label: &str) -> (usize, Vec<String>) {
    let mut parser = JsonParser::new(text);
    let doc = match parser.parse_value() {
        Ok(v) => v,
        Err(e) => return (0, vec![format!("{label}: JSON parse error: {e}")]),
    };
    let JVal::Obj(root) = doc else {
        return (0, vec![format!("{label}: root is not a JSON object")]);
    };
    let Some(JVal::Arr(shaders)) = root.get("shaders") else {
        return (0, vec![format!("{label}: missing 'shaders' array")]);
    };
    let mut errors = Vec::new();
    if let Some(sc) = root.get("shader_count") {
        let ok = matches!(sc, JVal::Int(n) if *n == shaders.len() as i64);
        if !ok {
            errors.push(format!(
                "{label}: shader_count={sc:?} != len(shaders)={}",
                shaders.len()
            ));
        }
    }
    for (index, entry) in shaders.iter().enumerate() {
        let JVal::Obj(map) = entry else {
            errors.push(format!("{label}[{index}]: entry is not an object"));
            continue;
        };
        let stage_ok = matches!(
            map.get("stage"),
            Some(JVal::Str(s)) if matches!(s.as_str(), "vertex" | "fragment" | "nri_fragment")
        );
        if !stage_ok {
            errors.push(format!("{label}[{index}]: invalid stage {:?}", map.get("stage")));
        }
        let Some(JVal::Str(source)) = map.get("source") else {
            errors.push(format!("{label}[{index}]: missing string 'source'"));
            continue;
        };
        let (exp_id, exp_sec, exp_size) = identify_pica_shader_source(source);
        let got_id = match map.get("source_id") {
            Some(JVal::Str(s)) => Some(s.as_str()),
            _ => None,
        };
        let got_sec = match map.get("secondary_hash") {
            Some(JVal::Str(s)) => Some(s.as_str()),
            _ => None,
        };
        let got_size = match map.get("source_size") {
            Some(JVal::Int(n)) if *n >= 0 => Some(*n as usize),
            _ => None,
        };
        if got_id != Some(exp_id.as_str()) {
            errors.push(format!(
                "{label}[{index}]: source_id={got_id:?} != expected '{exp_id}'"
            ));
        }
        if got_sec != Some(exp_sec.as_str()) {
            errors.push(format!(
                "{label}[{index}]: secondary_hash={got_sec:?} != expected '{exp_sec}'"
            ));
        }
        if got_size != Some(exp_size) {
            errors.push(format!(
                "{label}[{index}]: source_size={got_size:?} != expected {exp_size}"
            ));
        }
    }
    (shaders.len(), errors)
}

pub fn check_pica_shader_inventories(targets: &[PathBuf]) -> Result<(usize, usize), Vec<String>> {
    let mut json_files = Vec::new();
    for t in targets {
        if t.is_dir() {
            let mut dir_files: Vec<PathBuf> = fs::read_dir(t)
                .map_err(|e| vec![format!("read_dir {}: {e}", t.display())])?
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
                .collect();
            dir_files.sort();
            json_files.extend(dir_files);
        } else if t.is_file() {
            json_files.push(t.clone());
        } else {
            return Err(vec![format!("path not found: {}", t.display())]);
        }
    }
    if json_files.is_empty() {
        return Err(vec![format!("no shader inventory JSON files found in {targets:?}")]);
    }
    let mut total_shaders = 0usize;
    let mut all_errors = Vec::new();
    for path in &json_files {
        let text = match fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => {
                all_errors.push(format!("read {}: {e}", path.display()));
                continue;
            }
        };
        let (cnt, errs) = check_pica_inventory_json(&text, &path.display().to_string());
        total_shaders += cnt;
        all_errors.extend(errs);
    }
    if all_errors.is_empty() {
        Ok((json_files.len(), total_shaders))
    } else {
        Err(all_errors)
    }
}

// ---------------------------------------------------------------------------
// 3. Console log summary & soak summary (console-log-summary / soak-summary)
// ---------------------------------------------------------------------------

type RowMap = BTreeMap<String, String>;

fn parse_kv_line(line: &str) -> RowMap {
    let mut map = RowMap::new();
    for tok in line.split_whitespace() {
        if let Some(eq) = tok.find('=') {
            let k = &tok[..eq];
            let v = &tok[eq + 1..];
            if !k.is_empty()
                && !v.is_empty()
                && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            {
                map.insert(k.to_string(), v.to_string());
            }
        }
    }
    map
}

fn read_perf_text(dir: &Path) -> Result<String, String> {
    // perf.old.txt (rotated by the runtime at its size limit) comes first.
    if let Some(text) = crate::log_tools::read_log_with_rotation(&dir.join("perf.txt"))? {
        return Ok(text);
    }
    let xz = dir.join("perf.txt.xz");
    if xz.is_file() {
        let out = Command::new("xz")
            .args(["-dc"])
            .arg(&xz)
            .output()
            .map_err(|e| format!("failed to run xz -dc {}: {e}", xz.display()))?;
        if !out.status.success() {
            return Err(format!("xz -dc {} failed", xz.display()));
        }
        return Ok(String::from_utf8_lossy(&out.stdout).into_owned());
    }
    Err(format!("neither perf.txt nor perf.txt.xz found in {}", dir.display()))
}

fn num(row: &RowMap, k: &str) -> Option<f64> {
    row.get(k)?.parse::<f64>().ok()
}

fn col(rows: &[RowMap], k: &str) -> Vec<f64> {
    rows.iter().filter_map(|r| num(r, k)).collect()
}

fn median(values: &[f64]) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn med_or(rows: &[RowMap], k: &str, default: f64) -> f64 {
    let vals = col(rows, k);
    if vals.is_empty() { default } else { median(&vals) }
}

fn show_stat(out: &mut String, name: &str, values: &[f64], unit: &str) {
    if values.is_empty() {
        let _ = writeln!(out, "{name:<28} no data");
        return;
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let med = median(&v);
    let p10 = v[v.len() / 10];
    let p90 = v[(v.len() * 9) / 10];
    let _ = writeln!(
        out,
        "{name:<28} median {med:6.1}  10% {p10:6.1}  90% {p90:6.1}{unit}  ({} intervals)",
        v.len()
    );
}

fn held_count(row: &RowMap) -> f64 {
    num(row, "hold_2").unwrap_or(0.0)
        + num(row, "hold_3").unwrap_or(0.0)
        + num(row, "hold_4p").unwrap_or(0.0)
}

fn print_uneven_group(out: &mut String, label: &str, src: &[RowMap], lvl_len: usize) {
    let draws_raw = med_or(src, "pica_capture_draws", 0.0);
    let per_step: Vec<f64> = src
        .iter()
        .filter_map(|f| {
            let d = num(f, "pica_capture_draws")?;
            let sf = num(f, "step_frames").unwrap_or(150.0).max(1.0);
            Some(d * 150.0 / sf)
        })
        .collect();
    let draws_step = if per_step.is_empty() { draws_raw } else { median(&per_step) };
    let held_vals: Vec<f64> = src.iter().map(held_count).collect();
    let _ = writeln!(
        out,
        "  {label} ({} of {lvl_len} level windows, median {:.0} held pictures):",
        src.len(),
        median(&held_vals)
    );
    let gpu_s = med_or(src, "gpu_ms_step", 0.0);
    let gpu_f = med_or(src, "gpu_ms_full", gpu_s);
    let pair = med_or(src, "game_pair_ms", 0.0);
    let pair_p90 = med_or(src, "game_pair_p90_ms", pair);
    let _ = writeln!(
        out,
        "    gpu_ms_step {gpu_s:.2} ms (in-between {gpu_f:.2} ms), game_pair_ms {pair:.2} ms (p90 {pair_p90:.2} ms), draws {draws_raw:.1}/pass ({draws_step:.1}/step)"
    );
    let _ = writeln!(
        out,
        "    workers: gx_work_ms {:.2} ms (gx_wait_ms {:.2} ms), plan_worker_ms {:.2} ms, rt_ms_step {:.2} ms (guest {:.2} ms)",
        med_or(src, "gx_work_ms", 0.0),
        med_or(src, "gx_wait_ms", 0.0),
        med_or(src, "plan_worker_ms", 0.0),
        med_or(src, "rt_ms_step", 0.0),
        med_or(src, "guest", 0.0),
    );
    if !col(src, "pica_submit").is_empty() {
        let ps = med_or(src, "pica_submit", 0.0);
        let ps_host = med_or(src, "pica_submit_host_ms", 0.0);
        let ps_plan = med_or(src, "pica_plan", 0.0);
        if !col(src, "pica_submit_boost_ms").is_empty() {
            let ps_guest = med_or(src, "pica_submit_guest_ms", 0.0);
            let ps_boost = med_or(src, "pica_submit_boost_ms", 0.0);
            let ps_wait = med_or(src, "pica_submit_wait_ms", med_or(src, "gx_wait_ms", 0.0));
            let ps_deliver = med_or(src, "pica_submit_deliver_ms", 0.0);
            let other_vals: Vec<f64> = src
                .iter()
                .filter_map(|f| {
                    let h = num(f, "pica_submit_host_ms")?;
                    Some(
                        h - num(f, "pica_submit_wait_ms").unwrap_or(0.0)
                            - num(f, "pica_plan").unwrap_or(0.0)
                            - num(f, "pica_submit_deliver_ms").unwrap_or(0.0),
                    )
                })
                .collect();
            let ps_other = if other_vals.is_empty() { 0.0 } else { median(&other_vals) };
            let _ = writeln!(
                out,
                "    pica_submit {ps:.2} ms: guest_resume {ps_guest:.2} ms, load_boost {ps_boost:.2} ms, wait {ps_wait:.2} ms, pica_plan {ps_plan:.2} ms, deliver {ps_deliver:.2} ms, other {ps_other:.2} ms (host {ps_host:.2} ms)"
            );
        } else {
            let ps_guest = med_or(src, "_guest_in_pica_ms", (ps - ps_host).max(0.0));
            let gx_wait = med_or(src, "gx_wait_ms", 0.0);
            let mut rem_all = Vec::new();
            let mut rem_nb = Vec::new();
            let mut rem_lb = Vec::new();
            for f in src {
                let Some(h) = num(f, "pica_submit_host_ms") else { continue };
                let rem = h - num(f, "gx_wait_ms").unwrap_or(0.0) - num(f, "pica_plan").unwrap_or(0.0);
                rem_all.push(rem);
                if let Some(dlb) = num(f, "_d_load_boosted") {
                    if dlb > 0.0 {
                        rem_lb.push(rem);
                    } else {
                        rem_nb.push(rem);
                    }
                }
            }
            let rem_med = if rem_all.is_empty() { 0.0 } else { median(&rem_all) };
            let extra = if !rem_nb.is_empty() || !rem_lb.is_empty() {
                let nb_s = if !rem_nb.is_empty() {
                    format!("{:.2} ms [{}]", median(&rem_nb), rem_nb.len())
                } else {
                    "n/a [0]".to_string()
                };
                let lb_s = if !rem_lb.is_empty() {
                    format!("{:.2} ms [{}]", median(&rem_lb), rem_lb.len())
                } else {
                    "n/a [0]".to_string()
                };
                format!("; no_boost {nb_s}, load_boost {lb_s}")
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "    pica_submit {ps:.2} ms: guest_resume {ps_guest:.2} ms, host_field {ps_host:.2} ms (gx_wait {gx_wait:.2} ms, pica_plan {ps_plan:.2} ms, rem {rem_med:.2} ms{extra})"
            );
        }
    }
}

pub fn format_console_log_summary(dir: &Path) -> Result<String, String> {
    let perf_text = read_perf_text(dir)?;
    let mut rows: Vec<RowMap> = Vec::new();
    let mut dk: Vec<RowMap> = Vec::new();
    for line in perf_text.lines() {
        if line.starts_with("dkperf") {
            dk.push(parse_kv_line(line));
        } else if line.starts_with("host_frames=") {
            rows.push(parse_kv_line(line));
        }
    }
    let mut prev_hf: Option<f64> = None;
    let mut prev_gip: Option<f64> = None;
    let mut prev_lb: Option<f64> = None;
    for f in &mut rows {
        let hf = num(f, "host_frames");
        let gip = num(f, "guest_in_pica");
        let lb = num(f, "load_boosted");
        let d_hf = match (hf, prev_hf) {
            (Some(h), Some(p)) if h > p => Some(h - p),
            _ => hf,
        };
        let base_gip = prev_gip.or_else(|| if hf.is_some_and(|h| h <= 200.0) { Some(0.0) } else { None });
        let base_lb = prev_lb.or_else(|| if hf.is_some_and(|h| h <= 200.0) { Some(0.0) } else { None });
        if let (Some(g), Some(bg), Some(dh)) = (gip, base_gip, d_hf) {
            if dh != 0.0 {
                f.insert("_guest_in_pica_ms".into(), format!("{}", (g - bg) * 1000.0 / dh));
            }
        }
        if let (Some(l), Some(bl)) = (lb, base_lb) {
            f.insert("_d_load_boosted".into(), format!("{}", l - bl));
        }
        prev_hf = hf;
        prev_gip = gip;
        prev_lb = lb;
    }

    let mut out = String::new();
    let op_mode = rows.last().and_then(|r| r.get("op_mode").map(|s| s.as_str())).unwrap_or("?");
    let cpu_mhz = rows.last().and_then(|r| r.get("cpu_mhz").map(|s| s.as_str())).unwrap_or("?");
    let gpu_mhz = rows.last().and_then(|r| r.get("gpu_mhz").map(|s| s.as_str())).unwrap_or("?");
    let _ = writeln!(
        out,
        "intervals of about 2.5 s: {}  mode: {op_mode}  cpu/gpu MHz: {cpu_mhz} {gpu_mhz}",
        rows.len()
    );
    show_stat(&mut out, "guest_fps (60 = full speed)", &col(&rows, "guest_fps"), "");
    show_stat(&mut out, "pictures_fps", &col(&rows, "pictures_fps"), "");
    show_stat(&mut out, "guest ms per pass", &col(&rows, "guest"), "");
    show_stat(&mut out, "gpu_ms_step", &col(&rows, "gpu_ms_step"), " ms");
    show_stat(&mut out, "gpu_ms_full (in-between)", &col(&rows, "gpu_ms_full"), " ms");
    show_stat(&mut out, "rt_ms_step (render thread)", &col(&rows, "rt_ms_step"), " ms");

    let levels: Vec<&str> = rows
        .iter()
        .filter_map(|r| r.get("level").map(|s| s.as_str()).filter(|s| !s.is_empty()))
        .collect();
    let level_denom = levels.len().max(1) as f64;
    for name in ["full", "reduced", "dropped"] {
        let cnt = levels.iter().filter(|&&l| l == name).count() as f64;
        let _ = writeln!(out, "in-between level {name:<8} {:5.1}% of the intervals", 100.0 * cnt / level_denom);
    }
    let full = rows
        .iter()
        .filter(|r| {
            num(r, "guest_fps").unwrap_or(0.0) >= 59.0
                && num(r, "pictures_fps").unwrap_or(0.0) >= 59.0
                && r.get("level").map(|s| s.as_str()) == Some("full")
        })
        .count() as f64;
    let _ = writeln!(
        out,
        "intervals at 60 pictures and full speed with every in-between picture: {:.1}%",
        100.0 * full / (rows.len().max(1) as f64)
    );

    let lvl: Vec<RowMap> = {
        let filtered: Vec<RowMap> = rows
            .iter()
            .filter(|r| num(r, "step_frames").unwrap_or(0.0) >= 60.0)
            .cloned()
            .collect();
        if filtered.is_empty() { rows.clone() } else { filtered }
    };
    if !lvl.is_empty() {
        let uneven: Vec<RowMap> = lvl
            .iter()
            .filter(|r| held_count(r) > 0.0 || num(r, "repeats").unwrap_or(0.0) > 0.0)
            .cloned()
            .collect();
        let uneven30: Vec<RowMap> = lvl
            .iter()
            .filter(|r| held_count(r) >= 30.0)
            .cloned()
            .collect();
        let slow_pic: Vec<RowMap> = lvl
            .iter()
            .filter(|r| num(r, "pictures_fps").unwrap_or(60.0) < 58.0)
            .cloned()
            .collect();
        let _ = writeln!(
            out,
            "held-picture windows: {} of {} level windows held or repeated pictures ({} with 30+ held pictures)",
            uneven.len(),
            lvl.len(),
            uneven30.len()
        );
        if !uneven.is_empty() {
            print_uneven_group(&mut out, "all held/repeated windows", &uneven, lvl.len());
            if !uneven30.is_empty() {
                print_uneven_group(&mut out, "30+ held-picture windows", &uneven30, lvl.len());
            }
            if !slow_pic.is_empty() {
                print_uneven_group(&mut out, "pictures_fps < 58 windows", &slow_pic, lvl.len());
            }
            let focus = if !uneven30.is_empty() { &uneven30 } else { &uneven };
            let gpu_s = med_or(focus, "gpu_ms_step", 0.0);
            let gpu_f = med_or(focus, "gpu_ms_full", gpu_s);
            let gpu_pair = gpu_s + gpu_f;
            let pair_med = med_or(focus, "game_pair_ms", 0.0);
            let pair_p90 = med_or(focus, "game_pair_p90_ms", pair_med);
            let rt_s = med_or(focus, "rt_ms_step", 0.0);
            let gx_s = med_or(focus, "gx_work_ms", 0.0);
            let plan_s = med_or(focus, "plan_worker_ms", 0.0);
            let gpu_heavy = gpu_s.max(gpu_f) >= 14.5 || gpu_pair >= 29.0;
            let cpu_heavy = pair_p90 >= 28.0 || pair_med >= 25.0 || rt_s >= 13.5 || (gx_s + plan_s) >= 18.0;
            let verdict = if cpu_heavy && !gpu_heavy {
                "CPU-limited"
            } else if gpu_heavy && !cpu_heavy {
                "GPU-limited"
            } else if gpu_heavy && cpu_heavy {
                "CPU+GPU-limited"
            } else if pair_p90.max(2.0 * rt_s) >= gpu_pair {
                "CPU-limited"
            } else {
                "GPU-limited"
            };
            let _ = writeln!(
                out,
                "  uneven-window limit: {verdict} (GPU {gpu_s:.2} ms/step, {gpu_pair:.2} ms/pair vs 33.3 ms pair budget; CPU game_pair {pair_med:.2} ms median / {pair_p90:.2} ms p90, workers gx {gx_s:.2} / plan {plan_s:.2} / render {rt_s:.2} ms)"
            );
        } else {
            let _ = writeln!(
                out,
                "  uneven-window limit: none (0 windows held or repeated pictures)"
            );
        }
    }

    for k in [
        "scene_ms",
        "tail_ms",
        "gpu_draw_ms",
        "gpu_fill_ms",
        "gpu_barrier_ms",
        "gpu_stencil_ms",
        "fence_cpu_ms",
    ] {
        show_stat(&mut out, k, &col(&dk, k), " ms");
    }

    let heavy: Vec<RowMap> = dk
        .iter()
        .filter(|r| num(r, "scene_ms").unwrap_or(0.0) >= 8.0)
        .cloned()
        .collect();
    for (name, src) in [("all windows", &dk), ("heavy windows", &heavy)] {
        let _ = writeln!(out, "pictures finished before their swap, {name} ({}):", src.len());
        show_stat(&mut out, "  acquire_wait_ms", &col(src, "acquire_wait_ms"), " ms");
        for k in ["step_swap_gap_ms", "inbetween_swap_gap_ms"] {
            let vals = col(src, k);
            if !vals.is_empty() {
                show_stat(&mut out, &format!("  {k}"), &vals, " ms");
            }
        }
        for (late, frames, label) in [
            ("late_scene_frames", "frames", "all pictures"),
            ("step_late", "step_frames", "step pictures"),
            ("inbetween_late", "inbetween_frames", "in-between pictures"),
        ] {
            let late_vals = col(src, late);
            let b: f64 = col(src, frames).iter().sum();
            if !late_vals.is_empty() && b > 0.0 {
                let a: f64 = late_vals.iter().sum();
                let _ = writeln!(out, "  {label:<26} {:5.1}% not finished at their swap", 100.0 * a / b);
            }
        }
        let slow = col(src, "present_slow");
        if !slow.is_empty() {
            let sum_slow: f64 = slow.iter().sum();
            let max_ms = col(src, "present_cpu_max_ms")
                .into_iter()
                .fold(0.0f64, f64::max);
            let _ = writeln!(
                out,
                "  presents over 4 ms: {:.0} in {} windows; longest {max_ms:.1} ms",
                sum_slow,
                src.len()
            );
        }
    }

    if dk.iter().any(|r| num(r, "part_submits_per_frame").unwrap_or(0.0) > 0.0) {
        let parts: Vec<RowMap> = dk
            .iter()
            .filter(|r| num(r, "part_submits_per_frame").unwrap_or(0.0) > 0.0)
            .cloned()
            .collect();
        let _ = writeln!(
            out,
            "early submit (config/deko3d_early_submit) was on in {} of {} windows:",
            parts.len(),
            dk.len()
        );
        for k in [
            "part_submits_per_frame",
            "part_submit_cpu_ms",
            "gpu_idle_ms",
            "acquire_wait_ms",
        ] {
            show_stat(
                &mut out,
                &format!("  {k}"),
                &col(&parts, k),
                if k.ends_with("_ms") { " ms" } else { "" },
            );
        }
    }

    if let Ok(bytes) = fs::read(dir.join("deko3d.txt")) {
        let text = String::from_utf8_lossy(&bytes);
        let mut last_prog: Option<(String, String, String, String)> = None;
        let mut last_pica: Option<(String, Option<String>)> = None;
        let mut warn_lines: Vec<String> = Vec::new();
        for line in text.lines() {
            if line.contains("programs (frame): draws specialized=") {
                let kv = parse_kv_line(line);
                let digits = |k: &str| -> Option<String> {
                    let s = kv.get(k)?.trim_end_matches(';');
                    (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())).then(|| s.to_string())
                };
                if let (Some(sp), Some(ub), Some(nf), Some(mi)) = (
                    digits("specialized"),
                    digits("uber"),
                    digits("no_fragment"),
                    digits("missing"),
                ) {
                    last_prog = Some((sp, ub, nf, mi));
                }
            }
            if line.contains("transfers=") && line.contains("repeated=") {
                let kv = parse_kv_line(line);
                let digits = |k: &str| -> Option<String> {
                    let s = kv.get(k)?.trim_end_matches(';');
                    (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())).then(|| s.to_string())
                };
                if let Some(tr) = digits("transfers") {
                    last_pica = Some((tr, digits("direct")));
                }
            }
            let lower = line.to_ascii_lowercase();
            if line.contains("refused") || line.contains("not finished") || lower.contains("failed") {
                warn_lines.push(line.chars().take(160).collect());
            }
        }
        if let Some((sp, ub, nf, mi)) = last_prog {
            let _ = writeln!(
                out,
                "draws: specialized {sp}, general-purpose {ub}, skipped (no fragment shader) {nf}; shaders missing from the pack {mi}"
            );
        }
        if let Some((tr, dir_sc)) = last_pica {
            let _ = writeln!(
                out,
                "copies to a display image {tr}, direct scanouts {}",
                dir_sc.as_deref().unwrap_or("n/a (old build)")
            );
        }
        for wl in warn_lines {
            let _ = writeln!(out, "   {wl}");
        }
    }

    for missing in [dir.join("deko3d_shaders"), dir.join("..").join("shadercache").join("failed")] {
        if missing.is_dir() {
            if let Ok(rd) = fs::read_dir(&missing) {
                let _ = writeln!(out, "shader texts not compiled ({}): {}", missing.display(), rd.count());
            }
        }
    }

    Ok(out)
}

pub fn format_soak_summary(log_dir: &Path, label: &str) -> Result<String, String> {
    let perf_text = read_perf_text(log_dir)?;
    let rows: Vec<RowMap> = perf_text
        .lines()
        .filter(|l| l.starts_with("host_frames="))
        .map(parse_kv_line)
        .collect();
    if rows.is_empty() {
        return Err(format!("no host_frames= rows in {}", log_dir.display()));
    }
    let late = &rows[rows.len() / 10..];
    let fps: Vec<f64> = col(late, "pictures_fps");
    let slow: Vec<&RowMap> = late
        .iter()
        .filter(|r| num(r, "pictures_fps").unwrap_or(60.0) < 55.0)
        .collect();
    let slow_quiet = slow
        .iter()
        .filter(|r| num(r, "dsp_mix").unwrap_or(0.0) < 1.0)
        .count();
    let mut dsp = col(late, "dsp_mix");
    dsp.sort_by(|a, b| a.total_cmp(b));
    let dsp_med = if dsp.is_empty() { 0.0 } else { dsp[dsp.len() / 2] };
    let heap: Vec<f64> = col(&rows, "heap_arena_mb");
    let heap_samples: Vec<i64> = heap.iter().step_by(30).map(|v| v.round() as i64).collect();

    let mut out = String::new();
    let _ = writeln!(
        out,
        "{label} windows {} pictures median {:.1} min {:.1}",
        rows.len(),
        median(&fps),
        fps.iter().copied().fold(f64::INFINITY, f64::min)
    );
    let _ = writeln!(
        out,
        "   slow windows {} of {}; with dsp_mix under 1.0: {}; median dsp_mix {dsp_med:.3}",
        slow.len(),
        late.len(),
        slow_quiet
    );
    let _ = writeln!(out, "   heap MB every 30 windows: {heap_samples:?}");
    let re_vals = col(&rows, "right_eye_skip");
    if !re_vals.is_empty() {
        let _ = writeln!(
            out,
            "   right_eye_skip first {} last {}",
            re_vals[re_vals.len() / 10],
            re_vals[re_vals.len() - 1]
        );
    }
    if let Ok(bytes) = fs::read(log_dir.join("deko3d.txt")) {
        let text = String::from_utf8_lossy(&bytes);
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for tok in text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '=') {
            if tok.starts_with("failures=")
                || tok.starts_with("missing=")
                || tok.starts_with("no_fragment=")
                || tok.starts_with("rejected=")
                || tok.starts_with("stream_failures=")
            {
                *counts.entry(tok.to_string()).or_insert(0) += 1;
            }
        }
        let parts: Vec<String> = counts.iter().map(|(k, v)| format!("{v} {k}")).collect();
        let _ = writeln!(out, "   deko3d: {}", parts.join("  "));
    }
    if let Ok(bytes) = fs::read(log_dir.join("hang.txt")) {
        let text = String::from_utf8_lossy(&bytes);
        let hangs = text.matches("uptime_ms=").count();
        let _ = writeln!(out, "   hang reports: {hangs}");
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 4. Repository legacy-name hygiene check (check-legacy-names)
// ---------------------------------------------------------------------------

const LEGACY_SKIP_PREFIXES: &[&str] = &["LICENSES/", ".git/", "SOURCE_OFFER.md"];

fn is_legacy_skipped(rel: &str) -> bool {
    LEGACY_SKIP_PREFIXES.iter().any(|p| rel.starts_with(p))
}

fn contains_legacy_token(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    let tok_a = concat!("oo", "t3d");
    let tok_b = concat!("tri", "aevum");
    lower.contains(tok_a) || lower.contains(tok_b)
}

/// Check tracked git paths and contents outside `LICENSES/` and `SOURCE_OFFER.md`
/// for any legacy pre-B41 tokens. Returns `(bad_paths, bad_files)`.
pub fn check_legacy_names(repo: &Path) -> Result<(Vec<String>, Vec<String>), String> {
    let ls = Command::new("git")
        .args(["ls-files"])
        .current_dir(repo)
        .output()
        .map_err(|e| format!("git ls-files: {e}"))?;
    if !ls.status.success() {
        return Err("git ls-files failed".into());
    }
    let bad_paths: Vec<String> = String::from_utf8_lossy(&ls.stdout)
        .lines()
        .filter(|p| !is_legacy_skipped(p) && contains_legacy_token(p))
        .map(|s| s.to_string())
        .collect();

    let pat = format!("{}|{}", concat!("oo", "t3d"), concat!("tri", "aevum"));
    let grep = Command::new("git")
        .args(["grep", "-ilE", &pat])
        .current_dir(repo)
        .output()
        .map_err(|e| format!("git grep: {e}"))?;
    let bad_files: Vec<String> = String::from_utf8_lossy(&grep.stdout)
        .lines()
        .filter(|p| !is_legacy_skipped(p))
        .map(|s| s.to_string())
        .collect();
    Ok((bad_paths, bad_files))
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
        let dir = std::env::temp_dir().join(format!("starboard_devchk_{tag}_{nanos}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn soak_summary_reads_the_rotated_perf_log_first() {
        let d = tmp_dir("soak_rotated");
        let row = |hf: u32, fps: f64| format!("host_frames={hf} pictures_fps={fps} dsp_mix=1.2 heap_arena_mb=900\n");
        let old: String = (1..=6).map(|i| row(150 * i, 60.0)).collect();
        let cur: String = (7..=10).map(|i| row(150 * i, 50.0)).collect();
        fs::write(d.join("perf.old.txt"), old).unwrap();
        fs::write(d.join("perf.txt"), cur).unwrap();
        let out = format_soak_summary(&d, "soak").unwrap();
        assert!(out.starts_with("soak windows 10 "), "{out}");
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn menu_defaults_catches_missing_off_text_and_passes_repo() {
        let good = r#"{ const auto text = ReadSetting("a", nullptr);
            const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
            rows.push_back(OnOff("a", "A", Applies::Now, on, 0U, std::string("0"))); }"#;
        let broken = r#"{ const auto text = ReadSetting("b", nullptr);
            const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
            rows.push_back(OnOff("b", "B", Applies::Now, on, Ab::kB)); }
            rows.push_back(OnOff("c", "C", Applies::Now, OnUnlessZero(ReadSetting("c", nullptr)), 0U));"#;
        assert!(check_menu_defaults_text(good).is_empty());
        assert_eq!(check_menu_defaults_text(broken), vec!["b"]);

        let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(6)
            .unwrap()
            .to_path_buf();
        let menu_cpp = repo_root
            .join("tools/sm3dl/native_game_runtime/sm3dl_native_settings_menu_runtime.cpp");
        if menu_cpp.is_file() {
            let text = fs::read_to_string(&menu_cpp).unwrap();
            assert!(
                check_menu_defaults_text(&text).is_empty(),
                "repo settings menu has default-on row without off text"
            );
        }
    }

    #[test]
    fn pica_shader_inventory_checks_hashes_and_repo_profiles() {
        let sample_src = "#version 450\nvoid main() {}\n";
        let (src_id, sec_hash, src_size) = identify_pica_shader_source(sample_src);
        let valid = format!(
            r##"{{"shader_count":1,"shaders":[{{"stage":"fragment","source":"#version 450\nvoid main() {{}}\n","source_id":"{src_id}","secondary_hash":"{sec_hash}","source_size":{src_size}}}]}}"##
        );
        assert!(check_pica_inventory_json(&valid, "valid").1.is_empty());

        let stale = format!(
            r##"{{"shader_count":1,"shaders":[{{"stage":"fragment","source":"#version 450\nvoid main() {{}}\n// changed\n","source_id":"{src_id}","secondary_hash":"{sec_hash}","source_size":{src_size}}}]}}"##
        );
        assert_eq!(check_pica_inventory_json(&stale, "stale").1.len(), 3);

        let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(6)
            .unwrap()
            .to_path_buf();
        let profiles = repo_root.join("tools/sm3dl/native_pica_frontend/profiles");
        if profiles.is_dir() {
            let (files, shaders) = check_pica_shader_inventories(&[profiles]).unwrap();
            assert!(files >= 1 && shaders >= 1);
        }
    }

    #[test]
    fn console_log_summary_cpu_gpu_smooth_and_pica_breakdown() {
        let d = tmp_dir("cls_cpu");
        fs::write(
            d.join("perf.txt"),
            concat!(
                "host_frames=150 guest_fps=60.0 pictures_fps=60.0 guest=8.5 step_frames=75 level=full ",
                "gpu_ms_step=7.8 gpu_ms_full=8.0 rt_ms_step=8.9 gx_work_ms=5.5 gx_wait_ms=0.0 ",
                "plan_worker_ms=3.2 game_pair_ms=21.5 game_pair_p90_ms=22.8 pica_capture_draws=90.0 ",
                "hold_2=0 hold_3=0 hold_4p=0 repeats=0 op_mode=docked cpu_mhz=1033 gpu_mhz=768\n",
                "dkperf host_frames=150 frames=150 scene_ms=7.2 acquire_wait_ms=4.0 tail_ms=0.6 ",
                "gpu_draw_ms=6.1 gpu_fill_ms=0.6 gpu_barrier_ms=0.02 gpu_stencil_ms=0.3 fence_cpu_ms=0.02\n",
                "abcycle host_frames=150 variant=0 name=base window=1\n",
                "host_frames=300 guest_fps=57.2 pictures_fps=57.2 guest=16.4 step_frames=148 level=full ",
                "gpu_ms_step=7.4 gpu_ms_full=7.6 rt_ms_step=14.8 gx_work_ms=16.5 gx_wait_ms=4.8 ",
                "plan_worker_ms=12.4 game_pair_ms=34.6 game_pair_p90_ms=39.2 pica_capture_draws=180.0 ",
                "hold_2=42 hold_3=2 hold_4p=0 repeats=0 op_mode=docked cpu_mhz=1033 gpu_mhz=768\n",
                "abcycle host_frames=300 variant=0 name=base window=2\n",
            ),
        )
        .unwrap();
        let out = format_console_log_summary(&d).unwrap();
        assert!(out.contains("intervals of about 2.5 s: 2  mode: docked  cpu/gpu MHz: 1033 768"), "{out}");
        assert!(out.contains("held-picture windows: 1 of 2 level windows held or repeated pictures (1 with 30+ held pictures)"), "{out}");
        assert!(out.contains("uneven-window limit: CPU-limited"), "{out}");
        assert!(out.contains("gx_work_ms 16.50 ms") && out.contains("plan_worker_ms 12.40 ms"), "{out}");

        // GPU-limited classification
        fs::write(
            d.join("perf.txt"),
            concat!(
                "host_frames=150 guest_fps=55.0 pictures_fps=55.0 guest=8.0 step_frames=90 level=full ",
                "gpu_ms_step=17.8 gpu_ms_full=18.2 rt_ms_step=6.4 gx_work_ms=4.2 gx_wait_ms=0.0 ",
                "plan_worker_ms=2.9 game_pair_ms=17.5 game_pair_p90_ms=19.0 pica_capture_draws=95.0 ",
                "hold_2=35 hold_3=4 hold_4p=0 repeats=0 op_mode=handheld cpu_mhz=1033 gpu_mhz=307\n",
            ),
        )
        .unwrap();
        let out_gpu = format_console_log_summary(&d).unwrap();
        assert!(out_gpu.contains("uneven-window limit: GPU-limited"), "{out_gpu}");

        // Explicit pica_submit split
        fs::write(
            d.join("perf.txt"),
            concat!(
                "host_frames=150 guest_fps=56.0 pictures_fps=56.0 guest=14.0 pica_submit=16.0 pica_plan=0.30 ",
                "guest_in_pica=1.800 step_frames=100 level=full gpu_ms_step=7.0 gpu_ms_full=7.2 ",
                "rt_ms_step=9.5 gx_work_ms=10.0 gx_wait_ms=3.50 load_boosted=40 ",
                "pica_submit_host_ms=4.00 pica_submit_guest_ms=7.00 pica_submit_boost_ms=5.00 ",
                "pica_submit_wait_ms=3.40 pica_submit_deliver_ms=0.22 ",
                "game_pair_ms=30.0 game_pair_p90_ms=35.0 pica_capture_draws=120.0 ",
                "hold_2=32 hold_3=0 hold_4p=0 repeats=0 op_mode=docked cpu_mhz=1035 gpu_mhz=768\n",
            ),
        )
        .unwrap();
        let out_ps = format_console_log_summary(&d).unwrap();
        assert!(
            out_ps.contains(
                "pica_submit 16.00 ms: guest_resume 7.00 ms, load_boost 5.00 ms, wait 3.40 ms, pica_plan 0.30 ms, deliver 0.22 ms, other 0.08 ms (host 4.00 ms)"
            ),
            "{out_ps}"
        );

        // Smooth classification
        fs::write(
            d.join("perf.txt"),
            "host_frames=150 guest_fps=60.0 pictures_fps=60.0 guest=7.5 step_frames=75 level=full \
             gpu_ms_step=6.2 gpu_ms_full=6.4 rt_ms_step=6.8 gx_work_ms=4.0 gx_wait_ms=0.0 \
             plan_worker_ms=2.5 game_pair_ms=18.0 game_pair_p90_ms=19.2 pica_capture_draws=80.0 \
             hold_2=0 hold_3=0 hold_4p=0 repeats=0 op_mode=docked cpu_mhz=1033 gpu_mhz=768\n",
        )
        .unwrap();
        let out_smooth = format_console_log_summary(&d).unwrap();
        assert!(
            out_smooth.contains("held-picture windows: 0 of 1 level windows held or repeated pictures")
                && out_smooth.contains("uneven-window limit: none"),
            "{out_smooth}"
        );

        // Legacy derived guest_in_pica + no_boost vs load_boost split
        fs::write(
            d.join("perf.txt"),
            concat!(
                "host_frames=150 guest_fps=60.0 pictures_fps=60.0 guest=8.0 pica_submit=7.5 pica_plan=0.25 ",
                "guest_in_pica=1.050 step_frames=75 level=full gpu_ms_step=7.0 gpu_ms_full=7.2 ",
                "rt_ms_step=8.0 gx_work_ms=4.5 gx_wait_ms=0.0 load_boosted=0 pica_submit_host_ms=0.50 ",
                "game_pair_ms=20.0 game_pair_p90_ms=21.0 pica_capture_draws=90.0 ",
                "hold_2=0 hold_3=0 hold_4p=0 repeats=0 op_mode=docked cpu_mhz=1035 gpu_mhz=768\n",
                "host_frames=300 guest_fps=56.0 pictures_fps=56.0 guest=11.0 pica_submit=11.5 pica_plan=0.30 ",
                "guest_in_pica=2.100 step_frames=100 level=full gpu_ms_step=7.0 gpu_ms_full=7.2 ",
                "rt_ms_step=9.5 gx_work_ms=10.0 gx_wait_ms=4.00 load_boosted=0 pica_submit_host_ms=4.50 ",
                "game_pair_ms=28.0 game_pair_p90_ms=34.0 pica_capture_draws=120.0 ",
                "hold_2=20 hold_3=0 hold_4p=0 repeats=0 op_mode=docked cpu_mhz=1035 gpu_mhz=768\n",
                "host_frames=450 guest_fps=55.0 pictures_fps=55.0 guest=15.0 pica_submit=18.5 pica_plan=0.30 ",
                "guest_in_pica=3.300 step_frames=110 level=full gpu_ms_step=7.0 gpu_ms_full=7.2 ",
                "rt_ms_step=9.5 gx_work_ms=9.5 gx_wait_ms=3.50 load_boosted=50 pica_submit_host_ms=10.50 ",
                "game_pair_ms=31.0 game_pair_p90_ms=38.0 pica_capture_draws=125.0 ",
                "hold_2=35 hold_3=0 hold_4p=0 repeats=0 op_mode=docked cpu_mhz=1035 gpu_mhz=768\n",
            ),
        )
        .unwrap();
        let out_leg = format_console_log_summary(&d).unwrap();
        assert!(out_leg.contains("pictures_fps < 58 windows (2 of 3 level windows"), "{out_leg}");
        assert!(out_leg.contains("no_boost 0.20 ms [1], load_boost 6.70 ms [1]"), "{out_leg}");
        assert!(out_leg.contains("guest_resume 7.50 ms"), "{out_leg}");

        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn legacy_token_detector_and_skip_prefixes() {
        assert!(is_legacy_skipped("LICENSES/README.md"));
        assert!(is_legacy_skipped("SOURCE_OFFER.md"));
        assert!(!is_legacy_skipped("README.md"));
        assert!(!contains_legacy_token("sm3dl_native_game.cpp"));
        let sample = format!("legacy_{}_name", concat!("oo", "t3d"));
        assert!(contains_legacy_token(&sample));
    }
}
