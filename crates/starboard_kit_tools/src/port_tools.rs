//! Zero-dependency Rust replacements for the remaining pure-stdlib dev/shader/perf
//! Python scripts (`save-craft`, `deko3d-shader-pack`, `pack-check`, `fast-shader-texts`,
//! `perf-threads`, `save-window-summary`, `pm-callers`, `pm-inclusive`, `flick-steps`).

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::zip_store::crc32_ieee;

pub const PACK_MAGIC: u32 = 0x3150_4B44; // "DKP1"
pub const PACK_VERSION: u32 = 1;
pub const DKSH_MAGIC: u32 = 0x4853_4B44; // "DKSH"
pub const PGS1_MAGIC: u32 = 0x3153_4750; // "PGS1"
pub const STAGE_VERTEX: u32 = 0;
pub const STAGE_FRAGMENT: u32 = 1;

/// FNV-1a 64-bit shader text key matching `gfx_deko3d_shader_pack.h` (`TestShaderPack`).
pub fn shader_text_key(stage: u32, text: &[u8]) -> u64 {
    let mut value: u64 = 1_469_598_103_934_665_603;
    value ^= (stage & 0xFF) as u64;
    value = value.wrapping_mul(1_099_511_628_211);
    for &b in text {
        value ^= b as u64;
        value = value.wrapping_mul(1_099_511_628_211);
    }
    value
}

pub type Pgs1Sources = (Vec<u8>, Vec<u8>);

pub fn read_pgs1(path: &Path) -> Result<Option<Pgs1Sources>, String> {
    let data = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if data.len() < 12 {
        return Ok(None);
    }
    let magic = u32::from_le_bytes(data[0..4].try_into().unwrap());
    let vsize = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let fsize = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    if magic != PGS1_MAGIC || 12usize.saturating_add(vsize).saturating_add(fsize) > data.len() {
        return Ok(None);
    }
    Ok(Some((
        data[12..12 + vsize].to_vec(),
        data[12 + vsize..12 + vsize + fsize].to_vec(),
    )))
}

pub fn read_dkp1_pack(path: &Path) -> Result<BTreeMap<u64, (u32, Vec<u8>)>, String> {
    let data = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if data.len() < 16 {
        return Err(format!("{}: truncated DKP1 header", path.display()));
    }
    let magic = u32::from_le_bytes(data[0..4].try_into().unwrap());
    let version = u32::from_le_bytes(data[4..8].try_into().unwrap());
    let count = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    if magic != PACK_MAGIC || version != PACK_VERSION {
        return Err(format!("{}: not a DKP1 v1 shader pack", path.display()));
    }
    let table_end = 16usize
        .checked_add(count.saturating_mul(24))
        .ok_or_else(|| format!("{}: invalid DKP1 entry count", path.display()))?;
    if table_end > data.len() {
        return Err(format!("{}: truncated DKP1 table", path.display()));
    }
    let mut entries = BTreeMap::new();
    for i in 0..count {
        let base = 16 + i * 24;
        let key = u64::from_le_bytes(data[base..base + 8].try_into().unwrap());
        let off = u32::from_le_bytes(data[base + 8..base + 12].try_into().unwrap()) as usize;
        let sz = u32::from_le_bytes(data[base + 12..base + 16].try_into().unwrap()) as usize;
        let stage = u32::from_le_bytes(data[base + 16..base + 20].try_into().unwrap());
        if off.saturating_add(sz) > data.len() {
            return Err(format!("{}: entry {i} out of bounds", path.display()));
        }
        entries.insert(key, (stage, data[off..off + sz].to_vec()));
    }
    Ok(entries)
}

pub fn write_dkp1_pack(path: &Path, entries: &BTreeMap<u64, (u32, Vec<u8>)>) -> Result<(), String> {
    let mut out = Vec::new();
    out.extend_from_slice(&PACK_MAGIC.to_le_bytes());
    out.extend_from_slice(&PACK_VERSION.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    let table_off = out.len();
    let blobs_base = table_off + entries.len() * 24;
    let mut table = Vec::with_capacity(entries.len() * 24);
    let mut blobs = Vec::new();
    for (&key, (stage, blob)) in entries {
        let cur = blobs_base + blobs.len();
        let pad = (256 - (cur % 256)) % 256;
        blobs.resize(blobs.len() + pad, 0);
        let entry_off = (blobs_base + blobs.len()) as u32;
        table.extend_from_slice(&key.to_le_bytes());
        table.extend_from_slice(&entry_off.to_le_bytes());
        table.extend_from_slice(&(blob.len() as u32).to_le_bytes());
        table.extend_from_slice(&stage.to_le_bytes());
        table.extend_from_slice(&0u32.to_le_bytes());
        blobs.extend_from_slice(blob);
    }
    out.extend_from_slice(&table);
    out.extend_from_slice(&blobs);

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    fs::write(&tmp, &out).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))?;
    Ok(())
}

fn compile_uam_stage(uam: &str, stage: u32, text: &[u8], tag: u64) -> Result<Vec<u8>, String> {
    let stage_name = if stage == STAGE_VERTEX { "vert" } else { "frag" };
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let work = env::temp_dir().join(format!(
        "sm3dl_uam_{}_{}_{}_{tag:016x}",
        std::process::id(),
        stage_name,
        nanos
    ));
    fs::create_dir_all(&work).map_err(|e| format!("mkdir {}: {e}", work.display()))?;
    let src = work.join(format!("s.{stage_name}.glsl"));
    let out = work.join("s.dksh");
    let res = (|| -> Result<Vec<u8>, String> {
        fs::write(&src, text).map_err(|e| format!("write {}: {e}", src.display()))?;
        let status = Command::new(uam)
            .args(["-s", stage_name, "-o"])
            .arg(&out)
            .arg(&src)
            .output()
            .map_err(|e| format!("spawn {uam}: {e}"))?;
        if !status.status.success() || !out.is_file() {
            let mut msg = String::from_utf8_lossy(&status.stdout).into_owned();
            msg.push_str(&String::from_utf8_lossy(&status.stderr));
            return Err(msg.trim().chars().take(400).collect());
        }
        let blob = fs::read(&out).map_err(|e| format!("read {}: {e}", out.display()))?;
        if blob.len() < 4 || u32::from_le_bytes(blob[0..4].try_into().unwrap()) != DKSH_MAGIC {
            return Err("uam did not produce a DKSH binary".into());
        }
        Ok(blob)
    })();
    let _ = fs::remove_dir_all(&work);
    res
}

#[derive(Debug, Clone)]
pub struct ShaderPackOptions {
    pub src_dirs: Vec<PathBuf>,
    pub glsl_dirs: Vec<PathBuf>,
    pub in_packs: Vec<PathBuf>,
    pub output: Option<PathBuf>,
    pub uam: String,
    pub jobs: usize,
    pub selftest: bool,
}

impl Default for ShaderPackOptions {
    fn default() -> Self {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Self {
            src_dirs: Vec::new(),
            glsl_dirs: Vec::new(),
            in_packs: Vec::new(),
            output: None,
            uam: "/opt/devkitpro/tools/bin/uam".into(),
            jobs: cpus.clamp(1, 8),
            selftest: false,
        }
    }
}

pub fn run_deko3d_shader_pack(opts: &ShaderPackOptions) -> Result<(i32, String), String> {
    if opts.selftest {
        let got = shader_text_key(STAGE_FRAGMENT, b"abc");
        let want = 0x5935_2296_5D44_E8B2u64;
        if got != want {
            return Err(format!("shader_text_key selftest mismatch: got 0x{got:016x} != 0x{want:016x}"));
        }
        return Ok((0, "deko3d_shader_pack: selftest ok\n".into()));
    }
    let out_path = opts.output.as_ref().ok_or("-o / --output is required")?;

    let mut entries: BTreeMap<u64, (u32, Vec<u8>)> = BTreeMap::new();
    for p in &opts.in_packs {
        if p.exists() {
            entries.extend(read_dkp1_pack(p)?);
        }
    }
    let mut texts: BTreeMap<u64, (u32, Vec<u8>)> = BTreeMap::new();
    for dir in &opts.src_dirs {
        let mut files: Vec<PathBuf> = fs::read_dir(dir)
            .map_err(|e| format!("read_dir {}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("src"))
            .collect();
        files.sort();
        for path in files {
            match read_pgs1(&path)? {
                Some((v, f)) => {
                    texts.insert(shader_text_key(STAGE_VERTEX, &v), (STAGE_VERTEX, v));
                    texts.insert(shader_text_key(STAGE_FRAGMENT, &f), (STAGE_FRAGMENT, f));
                }
                None => eprintln!("warning: {} is not PGS1", path.display()),
            }
        }
    }
    for dir in &opts.glsl_dirs {
        let mut files: Vec<PathBuf> = fs::read_dir(dir)
            .map_err(|e| format!("read_dir {}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("glsl"))
            .collect();
        files.sort();
        for path in files {
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            let stage = if stem.starts_with("vert_") {
                STAGE_VERTEX
            } else if stem.starts_with("frag_") {
                STAGE_FRAGMENT
            } else {
                continue;
            };
            let text = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
            let key = shader_text_key(stage, &text);
            let hex_key = format!("{key:016x}");
            if !stem.ends_with(&hex_key) {
                eprintln!("warning: {}: filename key differs from text ({hex_key})", path.display());
            }
            texts.insert(key, (stage, text));
        }
    }

    let pending: Vec<(u64, u32, Vec<u8>)> = texts
        .into_iter()
        .filter(|(k, _)| !entries.contains_key(k))
        .map(|(k, (s, t))| (k, s, t))
        .collect();
    let pending_len = pending.len();
    let queue = Arc::new(Mutex::new(pending));
    let compiled = Arc::new(Mutex::new(Vec::<(u64, u32, Vec<u8>)>::new()));
    let failures = Arc::new(Mutex::new(0usize));
    let workers = opts.jobs.max(1).min(pending_len.max(1));

    std::thread::scope(|s| {
        for _ in 0..workers {
            let q = Arc::clone(&queue);
            let out_v = Arc::clone(&compiled);
            let fail = Arc::clone(&failures);
            let uam = opts.uam.as_str();
            s.spawn(move || loop {
                let item = {
                    let mut g = q.lock().unwrap();
                    g.pop()
                };
                let Some((key, stage, text)) = item else { break };
                match compile_uam_stage(uam, stage, &text, key) {
                    Ok(blob) => out_v.lock().unwrap().push((key, stage, blob)),
                    Err(err) => {
                        let sname = if stage == STAGE_VERTEX { "vert" } else { "frag" };
                        eprintln!("FAIL {sname} {key:016x}: {err}");
                        *fail.lock().unwrap() += 1;
                    }
                }
            });
        }
    });

    for (key, stage, blob) in Arc::try_unwrap(compiled).unwrap().into_inner().unwrap() {
        entries.insert(key, (stage, blob));
    }
    let failed = *failures.lock().unwrap();
    write_dkp1_pack(out_path, &entries)?;
    let vertex = entries.values().filter(|(s, _)| *s == STAGE_VERTEX).count();
    let kib = fs::metadata(out_path).map(|m| m.len() / 1024).unwrap_or(0);
    let summary = format!(
        "{}: {} shaders ({vertex} vertex, {} fragment), {} compiled now, {failed} failed, {kib} KiB\n",
        out_path.display(),
        entries.len(),
        entries.len() - vertex,
        pending_len - failed
    );
    Ok((if failed > 0 { 1 } else { 0 }, summary))
}

/// Port of `port/pack-check.py`: verify every PGS1 `.src` vertex+fragment shader key is in `pack`.
pub fn run_pack_check(pack_path: &Path, src_dirs: &[PathBuf]) -> Result<String, String> {
    let pack = read_dkp1_pack(pack_path)?;
    let mut out = String::new();
    let mut tot_missing = 0usize;
    for dir in src_dirs {
        let mut files: Vec<PathBuf> = fs::read_dir(dir)
            .map_err(|e| format!("read_dir {}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("src"))
            .collect();
        files.sort();
        let n_progs = files.len();
        let mut keys: BTreeMap<u64, (u32, String)> = BTreeMap::new();
        for f in files {
            if let Some((v, fr)) = read_pgs1(&f)? {
                let fname = f.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
                keys.insert(shader_text_key(STAGE_VERTEX, &v), (STAGE_VERTEX, fname.clone()));
                keys.insert(shader_text_key(STAGE_FRAGMENT, &fr), (STAGE_FRAGMENT, fname));
            }
        }
        let missing: Vec<(u64, u32, &str)> = keys
            .iter()
            .filter(|(k, _)| !pack.contains_key(k))
            .map(|(&k, (s, n))| (k, *s, n.as_str()))
            .collect();
        tot_missing += missing.len();
        let nv = keys.values().filter(|(s, _)| *s == STAGE_VERTEX).count();
        let _ = writeln!(
            out,
            "{}: programs {n_progs}, texts {} (vertex {nv}), missing {}",
            dir.display(),
            keys.len(),
            missing.len()
        );
        for (k, st, name) in missing.iter().take(10) {
            let _ = writeln!(out, "   missing {k:016x} stage {st} from {name}");
        }
    }
    let _ = writeln!(out, "TOTAL missing {tot_missing}");
    Ok(out)
}

const ROUND3_EXACT: &str = "vec3 byteround3(vec3 value) { precise vec3 scaled=value*255.0; precise vec3 biased=scaled+0.5; return floor(biased)/255.0; }\n";
const ROUND3_FAST: &str = "vec3 byteround3(vec3 value) { return value; }\n";

pub fn fast_fragment_text(exact: &str) -> String {
    let mut text = exact.replace(ROUND3_EXACT, ROUND3_FAST);
    for unit in 0..3 {
        let old = format!(
            "vec4 pica_sample_texture{unit}(vec2 coord) {{\n    float lod = pica_texture_lod(coord, vec2(textureSize(pica_texture{unit}, 0)));\n    return textureLod(pica_texture{unit}, coord, lod + fragment_uniforms.texture_lod_bias[{unit}]);\n}}\n"
        );
        let fast = format!(
            "vec4 pica_sample_texture{unit}(vec2 coord) {{\n    return texture(pica_texture{unit}, coord, fragment_uniforms.texture_lod_bias[{unit}]);\n}}\n"
        );
        text = text.replace(&old, &fast);
    }
    text
}

/// Port of `port/fast-shader-texts.py`.
pub fn run_fast_shader_texts(src_dir: &Path, out_dir: &Path) -> Result<String, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let mut files: Vec<PathBuf> = fs::read_dir(src_dir)
        .map_err(|e| format!("read_dir {}: {e}", src_dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("glsl"))
        .collect();
    files.sort();
    let (mut changed, mut same, mut vertex) = (0usize, 0usize, 0usize);
    for path in files {
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let data = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        if name.starts_with("vert_") {
            fs::write(out_dir.join(name), &data)
                .map_err(|e| format!("write {}: {e}", out_dir.join(name).display()))?;
            vertex += 1;
            continue;
        }
        let s = String::from_utf8(data.clone())
            .map_err(|e| format!("utf8 {}: {e}", path.display()))?;
        let fast = fast_fragment_text(&s);
        if fast.as_bytes() == data.as_slice() {
            same += 1;
        } else {
            changed += 1;
        }
        let key = shader_text_key(STAGE_FRAGMENT, fast.as_bytes());
        let dst = out_dir.join(format!("frag_{key:016x}.glsl"));
        fs::write(&dst, fast.as_bytes()).map_err(|e| format!("write {}: {e}", dst.display()))?;
    }
    Ok(format!("vertex {vertex} copied, fragment {changed} changed, {same} unchanged\n"))
}

/// Port of `port/save-craft.py`: patch a base `GameData.bin` with hex `off=val` edits and update CRC32.
pub fn run_save_craft(
    out_dir: &Path,
    patch_specs: &[String],
    src_override: Option<&Path>,
    records_override: Option<usize>,
) -> Result<String, String> {
    let mut patches: Vec<(usize, u8)> = Vec::new();
    let mut cursor_val: Option<u8> = None;
    for spec in patch_specs {
        let (o_s, v_s) = spec
            .split_once('=')
            .ok_or_else(|| format!("invalid patch '{spec}' (expected hex_off=hex_val)"))?;
        let off = usize::from_str_radix(o_s.trim_start_matches("0x"), 16)
            .map_err(|_| format!("invalid hex offset '{o_s}'"))?;
        let val = u8::from_str_radix(v_s.trim_start_matches("0x"), 16)
            .map_err(|_| format!("invalid hex byte '{v_s}'"))?;
        patches.push((off, val));
        if off == 0x2b7b {
            cursor_val = Some(val);
        }
    }

    let src_path: PathBuf = if let Some(p) = src_override {
        p.to_path_buf()
    } else if let Ok(s) = env::var("SRC") {
        PathBuf::from(s)
    } else {
        let primary = PathBuf::from("work/console-logs/2026-11-28-0148/savedata/GameData.bin");
        let save100 = PathBuf::from("work/save-100/GameData.bin");
        if (cursor_val.is_some_and(|v| v >= 0x49) || !primary.exists()) && save100.exists() {
            save100
        } else {
            primary
        }
    };

    let mut d = fs::read(&src_path).map_err(|e| format!("read {}: {e}", src_path.display()))?;
    if d.len() < 4 {
        return Err(format!("{}: save file too small", src_path.display()));
    }
    let src_str = src_path.to_string_lossy();
    let default_records = if src_str.contains("save-100") || cursor_val.is_some_and(|v| v >= 0x49) {
        0usize
    } else {
        136usize
    };
    let n_records = if let Some(n) = records_override {
        n
    } else if let Ok(r) = env::var("RECORDS") {
        r.parse::<usize>()
            .map_err(|_| format!("invalid RECORDS env '{r}'"))?
    } else {
        default_records
    };
    for i in 0..n_records {
        let o = 0x2bf8 + 12 * i;
        if o < d.len() && d[o] != 2 {
            d[o] = 2;
        }
    }
    for (o, v) in patches {
        if o >= d.len() {
            return Err(format!("patch offset 0x{o:x} past end of save ({} bytes)", d.len()));
        }
        d[o] = v;
    }
    let crc = crc32_ieee(&d[4..]);
    d[0..4].copy_from_slice(&crc.to_le_bytes());
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let dst = out_dir.join("GameData.bin");
    fs::write(&dst, &d).map_err(|e| format!("write {}: {e}", dst.display()))?;
    Ok(format!("wrote {} crc {crc:08x}\n", out_dir.display()))
}

/// Port of `port/perf-threads.py`: summarise `perf script -F tid,ip,sym` per thread (>2%).
pub fn format_perf_threads(path: &Path, top_n: usize, sample_ms: f64) -> Result<String, String> {
    let raw = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let text = String::from_utf8_lossy(&raw);
    let mut per: HashMap<String, HashMap<String, usize>> = HashMap::new();
    let mut total = 0usize;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let Some(tid) = it.next() else { continue };
        let Some(_ip) = it.next() else { continue };
        let rest_start = line
            .find(tid)
            .and_then(|i| {
                let s1 = &line[i + tid.len()..];
                let trimmed = s1.trim_start();
                trimmed.find(char::is_whitespace).map(|j| trimmed[j..].trim())
            })
            .unwrap_or("");
        let sym_raw = if rest_start.is_empty() { "[unknown]" } else { rest_start };
        let cleaned = sym_raw
            .replace("(anonymous namespace)::", "")
            .replace("Sm3dlNativeGame::", "")
            .replace("std::__cxx11::", "std::");
        let base = cleaned.split('(').next().unwrap_or(&cleaned);
        let trunc: String = base.chars().take(110).collect();
        *per.entry(tid.to_string()).or_default().entry(trunc).or_insert(0) += 1;
        total += 1;
    }
    let mut threads: Vec<(String, usize, &HashMap<String, usize>)> = per
        .iter()
        .map(|(tid, m)| (tid.clone(), m.values().sum::<usize>(), m))
        .collect();
    threads.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut out = String::new();
    for (tid, t, counts) in threads {
        if (t as f64) < (total as f64) * 0.02 {
            continue;
        }
        let _ = writeln!(
            out,
            "== thread {tid}: {:.0} ms ({:.1}% of all samples)",
            t as f64 * sample_ms,
            100.0 * t as f64 / total.max(1) as f64
        );
        let mut syms: Vec<(&str, usize)> = counts.iter().map(|(s, &n)| (s.as_str(), n)).collect();
        syms.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        for (s, n) in syms.into_iter().take(top_n) {
            let _ = writeln!(
                out,
                "{:8.0} ms {:5.1}%  {s}",
                n as f64 * sample_ms,
                100.0 * n as f64 / t as f64
            );
        }
    }
    Ok(out)
}

/// Port of `port/save-window-summary.py`: late pictures in host frames 2420..=2700.
pub fn format_save_window_summary(labels: &[String], ab_root: &Path) -> Result<String, String> {
    let mut out = String::new();
    for label in labels {
        let p = ab_root.join(label).join("hitches.txt");
        let text = fs::read_to_string(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
        let mut n = 0usize;
        let mut late = 0.0f64;
        let mut mx = 0.0f64;
        let mut causes: BTreeMap<String, usize> = BTreeMap::new();
        for line in text.lines() {
            let mut kv: HashMap<&str, &str> = HashMap::new();
            for tok in line.split_whitespace() {
                if let Some((k, v)) = tok.split_once('=') {
                    kv.insert(k, v.trim_end_matches(|c: char| !c.is_alphanumeric() && c != '.' && c != '_'));
                }
            }
            let Some(f) = kv.get("frame").and_then(|s| s.parse::<u64>().ok()) else {
                continue;
            };
            if (2420..=2700).contains(&f) {
                n += 1;
                late += kv.get("late_ms").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
                let dt = kv.get("dt_ms").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
                if dt > mx {
                    mx = dt;
                }
                let cause = kv.get("cause").copied().unwrap_or("?").to_string();
                *causes.entry(cause).or_insert(0) += 1;
            }
        }
        let causes_s = causes
            .iter()
            .map(|(k, v)| format!("'{k}': {v}"))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(
            out,
            "{label:<6} late pictures {n:3}  late_ms sum {late:7.1}  longest {mx:6.1} ms  causes {{{causes_s}}}"
        );
    }
    Ok(out)
}

fn strip_perf_sym(sym: &str) -> String {
    if sym.starts_with('[') {
        sym.split('(').next().unwrap_or(sym).trim_end().to_string()
    } else if let Some(idx) = sym.rfind("+0x") {
        if sym[idx + 3..].chars().all(|c| c.is_ascii_hexdigit()) && idx + 3 < sym.len() {
            sym[..idx].to_string()
        } else {
            sym.to_string()
        }
    } else {
        sym.to_string()
    }
}

fn is_libc_like_frame(f: &str) -> bool {
    f.starts_with("__")
        || f.starts_with("_int_")
        || f.starts_with("memcmp")
        || f.starts_with("memmove")
        || f.starts_with("memcpy")
        || f.starts_with("std::")
}

/// Port of `port/pm-callers.py` on any `perf script` stream.
pub fn analyze_pm_callers<R: BufRead>(reader: R, leaf: &str, top_n: usize) -> String {
    let mut per: HashMap<String, HashMap<String, usize>> = HashMap::new();
    let mut tot: HashMap<String, usize> = HashMap::new();
    let mut cur_tid: Option<String> = None;
    let mut frames: Vec<String> = Vec::new();
    let flush = |tid_opt: &mut Option<String>,
                 frames: &mut Vec<String>,
                 per: &mut HashMap<String, HashMap<String, usize>>,
                 tot: &mut HashMap<String, usize>| {
        if let Some(tid) = tid_opt.take() {
            if !frames.is_empty() {
                *tot.entry(tid.clone()).or_insert(0) += 1;
                if frames[0].contains(leaf) {
                    let caller = frames[1..]
                        .iter()
                        .find(|f| !is_libc_like_frame(f))
                        .map(|s| s.chars().take(110).collect::<String>())
                        .unwrap_or_else(|| "?".into());
                    *per.entry(tid).or_default().entry(caller).or_insert(0) += 1;
                }
            }
        }
        frames.clear();
    };
    for line in reader.lines().map_while(Result::ok) {
        if line.trim().is_empty() {
            flush(&mut cur_tid, &mut frames, &mut per, &mut tot);
            continue;
        }
        if !line.starts_with(' ') && !line.starts_with('\t') {
            flush(&mut cur_tid, &mut frames, &mut per, &mut tot);
            cur_tid = line.split_whitespace().next().map(|s| s.to_string());
            continue;
        }
        let trimmed = line.trim();
        let sym = trimmed
            .split_once(char::is_whitespace)
            .map(|(_, r)| r.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or("?");
        frames.push(strip_perf_sym(sym));
    }
    flush(&mut cur_tid, &mut frames, &mut per, &mut tot);

    let mut threads: Vec<(String, usize, &HashMap<String, usize>)> = per
        .iter()
        .map(|(t, c)| (t.clone(), c.values().sum::<usize>(), c))
        .collect();
    threads.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut out = String::new();
    for (t, leaf_n, c) in threads.into_iter().take(3) {
        let t_tot = tot.get(&t).copied().unwrap_or(0);
        let _ = writeln!(out, "thread {t} ({} ms total, {} ms in {leaf})", t_tot * 2, leaf_n * 2);
        let mut callers: Vec<(&str, usize)> = c.iter().map(|(f, &k)| (f.as_str(), k)).collect();
        callers.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        for (f, k) in callers.into_iter().take(top_n) {
            let _ = writeln!(out, "   {:6} ms  {f}", k * 2);
        }
    }
    out
}

pub fn run_pm_callers(tag: &str, leaf: &str, top_n: usize) -> Result<String, String> {
    let data = format!("work/perf-cg-{tag}.data");
    let mut child = Command::new("perf")
        .args(["script", "--no-inline", "-i", &data, "-F", "tid,ip,sym"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("spawn perf script: {e}"))?;
    let stdout = child.stdout.take().ok_or("failed to capture perf stdout")?;
    let res = analyze_pm_callers(BufReader::new(stdout), leaf, top_n);
    let _ = child.wait();
    Ok(res)
}

/// Port of `port/pm-inclusive.py` on any `perf script` stream.
pub fn analyze_pm_inclusive<R: BufRead>(
    reader: R,
    tag: &str,
    rolekey: &str,
    pats: &[String],
) -> Result<String, String> {
    let mut tot: HashMap<String, usize> = HashMap::new();
    let mut rk: HashMap<String, usize> = HashMap::new();
    let mut hit: HashMap<String, HashMap<String, usize>> = HashMap::new();
    let mut cur_tid: Option<String> = None;
    let mut frames: Vec<String> = Vec::new();
    let flush = |tid_opt: &mut Option<String>,
                 frames: &mut Vec<String>,
                 tot: &mut HashMap<String, usize>,
                 rk: &mut HashMap<String, usize>,
                 hit: &mut HashMap<String, HashMap<String, usize>>| {
        if let Some(tid) = tid_opt.take() {
            if !frames.is_empty() {
                let joined = frames.join("\n");
                *tot.entry(tid.clone()).or_insert(0) += 1;
                if joined.contains(rolekey) {
                    *rk.entry(tid.clone()).or_insert(0) += 1;
                }
                for q in pats {
                    if joined.contains(q.as_str()) {
                        *hit.entry(tid.clone()).or_default().entry(q.clone()).or_insert(0) += 1;
                    }
                }
            }
        }
        frames.clear();
    };
    for line in reader.lines().map_while(Result::ok) {
        if line.trim().is_empty() {
            flush(&mut cur_tid, &mut frames, &mut tot, &mut rk, &mut hit);
            continue;
        }
        if !line.starts_with(' ') && !line.starts_with('\t') {
            flush(&mut cur_tid, &mut frames, &mut tot, &mut rk, &mut hit);
            cur_tid = line.split_whitespace().next().map(|s| s.to_string());
            continue;
        }
        let trimmed = line.trim();
        let sym = trimmed
            .split_once(char::is_whitespace)
            .map(|(_, r)| r.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or("?");
        frames.push(sym.to_string());
    }
    flush(&mut cur_tid, &mut frames, &mut tot, &mut rk, &mut hit);

    let (best_tid, _) = rk
        .iter()
        .max_by_key(|(_, &v)| v)
        .ok_or_else(|| format!("no thread matched rolekey '{rolekey}'"))?;
    let t_tot = tot.get(best_tid).copied().unwrap_or(1).max(1);
    let mut out = String::new();
    let _ = writeln!(out, "{tag} thread {best_tid}: {} ms", t_tot * 2);
    for q in pats {
        let k = hit
            .get(best_tid)
            .and_then(|m| m.get(q))
            .copied()
            .unwrap_or(0);
        let _ = writeln!(out, "  {:6} ms {:5.1}%  {q}", k * 2, k as f64 / t_tot as f64 * 100.0);
    }
    Ok(out)
}

pub fn run_pm_inclusive(tag: &str, rolekey: &str, pats: &[String]) -> Result<String, String> {
    let data = format!("work/perf-cg-{tag}.data");
    let mut child = Command::new("perf")
        .args(["script", "--no-inline", "-i", &data, "-F", "tid,ip,sym"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("spawn perf script: {e}"))?;
    let stdout = child.stdout.take().ok_or("failed to capture perf stdout")?;
    let res = analyze_pm_inclusive(BufReader::new(stdout), tag, rolekey, pats)?;
    let _ = child.wait();
    Ok(res)
}

fn extract_json_field<'a>(obj: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let pos = obj.find(&needle)?;
    let after = &obj[pos + needle.len()..];
    let colon = after.find(':')?;
    let val = after[colon + 1..].trim_start();
    if let Some(rest) = val.strip_prefix('"') {
        let end = rest.find('"')?;
        Some(&rest[..end])
    } else {
        let end = val
            .find(|c: char| c == ',' || c == '}' || c.is_whitespace())
            .unwrap_or(val.len());
        Some(&val[..end])
    }
}

/// Port of `port/flick-steps.py`: join a flicker list with `<shots_dir>/<shot>.json`'s `temporal_sample`.
pub fn format_flick_steps(list_path: &Path, shots_dir: &Path) -> Result<String, String> {
    let text = fs::read_to_string(list_path)
        .map_err(|e| format!("read {}: {e}", list_path.display()))?;
    let mut out = String::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 7 {
            continue;
        }
        let jpath = shots_dir.join(format!("{}.json", f[0]));
        let jtext = fs::read_to_string(&jpath)
            .map_err(|e| format!("read {}: {e}", jpath.display()))?;
        let ts_pos = jtext
            .find("\"temporal_sample\"")
            .ok_or_else(|| format!("{}: missing temporal_sample", jpath.display()))?;
        let ts_slice = &jtext[ts_pos..];
        let prev = extract_json_field(ts_slice, "previous_source").unwrap_or("?");
        let cur = extract_json_field(ts_slice, "current_source").unwrap_or("?");
        let alpha = extract_json_field(ts_slice, "alpha").unwrap_or("?");
        let _ = writeln!(out, "{prev} {cur} {alpha} {} {} {}", f[1], f[2], f[3..7].join(","));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn tmp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!("starboard_port_tools_{tag}_{nanos}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn shader_pack_key_roundtrip_pack_check_and_fast_texts() {
        assert_eq!(shader_text_key(STAGE_FRAGMENT, b"abc"), 0x5935_2296_5D44_E8B2);
        let dir = tmp_dir("shader_pack");
        let v_src = b"void main(){}\n";
        let f_src = format!(
            "{ROUND3_EXACT}vec4 pica_sample_texture0(vec2 coord) {{\n    float lod = pica_texture_lod(coord, vec2(textureSize(pica_texture0, 0)));\n    return textureLod(pica_texture0, coord, lod + fragment_uniforms.texture_lod_bias[0]);\n}}\nvoid main(){{}}\n"
        );
        // Write PGS1 .src file
        let src_dir = dir.join("src");
        fs::create_dir_all(&src_dir).unwrap();
        let mut pgs = Vec::new();
        pgs.extend_from_slice(&PGS1_MAGIC.to_le_bytes());
        pgs.extend_from_slice(&(v_src.len() as u32).to_le_bytes());
        pgs.extend_from_slice(&(f_src.len() as u32).to_le_bytes());
        pgs.extend_from_slice(v_src);
        pgs.extend_from_slice(f_src.as_bytes());
        fs::write(src_dir.join("p0.src"), &pgs).unwrap();

        // Write DKP1 pack containing only the vertex shader -> pack-check reports 1 missing
        let mut entries = BTreeMap::new();
        entries.insert(shader_text_key(STAGE_VERTEX, v_src), (STAGE_VERTEX, b"DKSHvert".to_vec()));
        let pack_path = dir.join("test.pack");
        write_dkp1_pack(&pack_path, &entries).unwrap();
        let back = read_dkp1_pack(&pack_path).unwrap();
        assert_eq!(back, entries);

        let chk = run_pack_check(&pack_path, &[src_dir]).unwrap();
        assert!(chk.contains("programs 1, texts 2 (vertex 1), missing 1"), "chk={chk}");
        assert!(chk.contains("TOTAL missing 1"), "chk={chk}");

        // fast-shader-texts transforms exact fragment and copies vertex unchanged
        let glsl_in = dir.join("glsl_in");
        let glsl_out = dir.join("glsl_out");
        fs::create_dir_all(&glsl_in).unwrap();
        fs::write(glsl_in.join("vert_0001.glsl"), v_src).unwrap();
        fs::write(glsl_in.join("frag_0001.glsl"), f_src.as_bytes()).unwrap();
        let fast_msg = run_fast_shader_texts(&glsl_in, &glsl_out).unwrap();
        assert!(fast_msg.contains("vertex 1 copied, fragment 1 changed, 0 unchanged"), "msg={fast_msg}");
        let fast_f = fast_fragment_text(&f_src);
        assert!(fast_f.contains(ROUND3_FAST));
        assert!(fast_f.contains("texture(pica_texture0, coord, fragment_uniforms.texture_lod_bias[0])"));
        let fast_key = shader_text_key(STAGE_FRAGMENT, fast_f.as_bytes());
        assert!(glsl_out.join(format!("frag_{fast_key:016x}.glsl")).is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_craft_perf_threads_save_window_pm_and_flick_steps() {
        let dir = tmp_dir("misc_port_tools");
        // 1. save-craft
        let base_save = dir.join("base.bin");
        let buf = vec![0u8; 0x3500];
        fs::write(&base_save, &buf).unwrap();
        let out_save = dir.join("crafted");
        let msg = run_save_craft(&out_save, &["2b7b=49".into()], Some(&base_save), None).unwrap();
        assert!(msg.contains("wrote"));
        let crafted = fs::read(out_save.join("GameData.bin")).unwrap();
        assert_eq!(crafted[0x2b7b], 0x49);
        assert_eq!(u32::from_le_bytes(crafted[0..4].try_into().unwrap()), crc32_ieee(&crafted[4..]));

        // 2. perf-threads
        let flat = dir.join("flat.txt");
        fs::write(
            &flat,
            "101 0x1000 Sm3dlNativeGame::Step(int)\n101 0x1004 Sm3dlNativeGame::Step(int)\n102 0x2000 AudioMix\n",
        )
        .unwrap();
        let pt = format_perf_threads(&flat, 5, 0.5).unwrap();
        assert!(pt.contains("== thread 101: 1 ms (66.7% of all samples)"), "pt={pt}");
        assert!(pt.contains("Step"), "pt={pt}");

        // 3. save-window-summary
        let ab = dir.join("ab");
        fs::create_dir_all(ab.join("runA")).unwrap();
        fs::write(
            ab.join("runA/hitches.txt"),
            "frame=2400 dt_ms=50.0 late_ms=33.3 cause=logica\nframe=2500 dt_ms=42.5 late_ms=25.8 cause=render\n",
        )
        .unwrap();
        let sws = format_save_window_summary(&["runA".into()], &ab).unwrap();
        assert!(sws.contains("late pictures   1") && sws.contains("25.8") && sws.contains("'render': 1"), "sws={sws}");

        // 4. pm-callers + pm-inclusive
        let cg = "101 123:\n\t7ff000 memcpy+0x10\n\t7ff100 __libc_wrap+0x4\n\t401000 BuildDrawPlan+0x20\n\n";
        let callers = analyze_pm_callers(Cursor::new(cg), "memcpy", 5);
        assert!(callers.contains("thread 101 (2 ms total, 2 ms in memcpy)") && callers.contains("BuildDrawPlan"), "callers={callers}");
        let incl = analyze_pm_inclusive(Cursor::new(cg), "t1", "BuildDrawPlan", &["memcpy".into()]).unwrap();
        assert!(incl.contains("t1 thread 101: 2 ms") && incl.contains("100.0%  memcpy"), "incl={incl}");

        // 5. flick-steps
        let shots = dir.join("shots");
        fs::create_dir_all(&shots).unwrap();
        fs::write(
            shots.join("s001.png.json"),
            r#"{"temporal_sample":{"previous_source":10,"current_source":11,"alpha":0.5}}"#,
        )
        .unwrap();
        let flist = dir.join("f.list");
        fs::write(&flist, "s001.png 42 12 1 2 3 4\n").unwrap();
        let fsteps = format_flick_steps(&flist, &shots).unwrap();
        assert_eq!(fsteps, "10 11 0.5 42 12 1,2,3,4\n");

        let _ = fs::remove_dir_all(&dir);
    }
}
