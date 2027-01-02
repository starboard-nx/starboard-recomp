//! Minimal zero-dependency JSON parser for loading `aot_program.json` and
//! `functions.json` (`whole_aot_program_v1` / `whole_aot_selection_v1`),
//! allowing `sm3dl-aot-gen` to serve as a drop-in replacement for
//! `generate_whole_aot_cpp.py` in differential & benchmark harnesses.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::ir::{EdgeKind, IrBlock, IrEdge, IrFunction, IrInsn, sanitize_symbol};

#[derive(Debug)]
pub(crate) enum JVal {
    Null,
    Bool(bool),
    Int(i64),
    Float,
    Str(String),
    Arr(Vec<JVal>),
    Obj(Vec<(String, JVal)>),
}

impl JVal {
    pub(crate) fn as_obj(&self) -> Option<&[(String, JVal)]> {
        match self {
            JVal::Obj(v) => Some(v),
            _ => None,
        }
    }

    pub(crate) fn get(&self, key: &str) -> Option<&JVal> {
        self.as_obj()?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub(crate) fn as_arr(&self) -> Option<&[JVal]> {
        match self {
            JVal::Arr(v) => Some(v),
            _ => None,
        }
    }

    pub(crate) fn as_u32(&self) -> Option<u32> {
        match self {
            JVal::Int(n) => u32::try_from(*n).ok(),
            _ => None,
        }
    }

    pub(crate) fn as_usize(&self) -> Option<usize> {
        match self {
            JVal::Int(n) => usize::try_from(*n).ok(),
            _ => None,
        }
    }

    pub(crate) fn as_bool(&self) -> Option<bool> {
        match self {
            JVal::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            JVal::Str(s) => Some(s),
            _ => None,
        }
    }
}

pub(crate) fn parse_json(bytes: &[u8]) -> Result<JVal, String> {
    let mut p = Parser::new(bytes);
    let v = p.parse_val()?;
    p.skip_ws();
    if p.i != p.b.len() {
        return Err(format!("trailing bytes at offset {}", p.i));
    }
    Ok(v)
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, i: 0 }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.i < self.b.len() {
            match self.b[self.i] {
                b' ' | b'\t' | b'\r' | b'\n' => self.i += 1,
                _ => break,
            }
        }
    }

    fn parse_val(&mut self) -> Result<JVal, String> {
        self.skip_ws();
        if self.i >= self.b.len() {
            return Err("unexpected EOF".into());
        }
        match self.b[self.i] {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(JVal::Str),
            b't' => {
                self.expect(b"true")?;
                Ok(JVal::Bool(true))
            }
            b'f' => {
                self.expect(b"false")?;
                Ok(JVal::Bool(false))
            }
            b'n' => {
                self.expect(b"null")?;
                Ok(JVal::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            c => Err(format!("unexpected byte '{}' at {}", c as char, self.i)),
        }
    }

    fn expect(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.b[self.i..].starts_with(lit) {
            self.i += lit.len();
            Ok(())
        } else {
            Err(format!("expected {:?} at {}", std::str::from_utf8(lit), self.i))
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.b.get(self.i) != Some(&b'"') {
            return Err(format!("expected '\"' at {}", self.i));
        }
        self.i += 1;
        let start = self.i;
        let mut out: Option<String> = None;
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c == b'"' {
                let s = match out {
                    Some(buf) => buf,
                    None => std::str::from_utf8(&self.b[start..self.i])
                        .map_err(|e| e.to_string())?
                        .to_string(),
                };
                self.i += 1;
                return Ok(s);
            }
            if c == b'\\' {
                let buf = out.get_or_insert_with(|| {
                    std::str::from_utf8(&self.b[start..self.i])
                        .unwrap_or("")
                        .to_string()
                });
                self.i += 1;
                if self.i >= self.b.len() {
                    return Err("unterminated escape".into());
                }
                match self.b[self.i] {
                    b'"' => buf.push('"'),
                    b'\\' => buf.push('\\'),
                    b'/' => buf.push('/'),
                    b'b' => buf.push('\u{08}'),
                    b'f' => buf.push('\u{0C}'),
                    b'n' => buf.push('\n'),
                    b'r' => buf.push('\r'),
                    b't' => buf.push('\t'),
                    b'u' => {
                        if self.i + 4 >= self.b.len() {
                            return Err("truncated \\u escape".into());
                        }
                        let hex = std::str::from_utf8(&self.b[self.i + 1..self.i + 5])
                            .map_err(|e| e.to_string())?;
                        let cp = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                        if let Some(ch) = char::from_u32(cp) {
                            buf.push(ch);
                        }
                        self.i += 4;
                    }
                    other => buf.push(other as char),
                }
                self.i += 1;
            } else {
                if let Some(buf) = out.as_mut() {
                    buf.push(c as char);
                }
                self.i += 1;
            }
        }
        Err("unterminated string".into())
    }

    fn parse_num(&mut self) -> Result<JVal, String> {
        let start = self.i;
        if self.b[self.i] == b'-' {
            self.i += 1;
        }
        let mut is_float = false;
        while self.i < self.b.len() {
            match self.b[self.i] {
                b'0'..=b'9' => self.i += 1,
                b'.' | b'e' | b'E' | b'+' | b'-' => {
                    is_float = true;
                    self.i += 1;
                }
                _ => break,
            }
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?;
        if is_float {
            let _ = s.parse::<f64>().map_err(|e| e.to_string())?;
            Ok(JVal::Float)
        } else {
            s.parse::<i64>().map(JVal::Int).map_err(|e| e.to_string())
        }
    }

    fn parse_arr(&mut self) -> Result<JVal, String> {
        self.i += 1; // '['
        let mut out = Vec::new();
        self.skip_ws();
        if self.b.get(self.i) == Some(&b']') {
            self.i += 1;
            return Ok(JVal::Arr(out));
        }
        loop {
            out.push(self.parse_val()?);
            self.skip_ws();
            match self.b.get(self.i) {
                Some(&b',') => self.i += 1,
                Some(&b']') => {
                    self.i += 1;
                    return Ok(JVal::Arr(out));
                }
                _ => return Err(format!("expected ',' or ']' at {}", self.i)),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JVal, String> {
        self.i += 1; // '{'
        let mut out = Vec::new();
        self.skip_ws();
        if self.b.get(self.i) == Some(&b'}') {
            self.i += 1;
            return Ok(JVal::Obj(out));
        }
        loop {
            self.skip_ws();
            let k = self.parse_str()?;
            self.skip_ws();
            if self.b.get(self.i) != Some(&b':') {
                return Err(format!("expected ':' at {}", self.i));
            }
            self.i += 1;
            let v = self.parse_val()?;
            out.push((k, v));
            self.skip_ws();
            match self.b.get(self.i) {
                Some(&b',') => self.i += 1,
                Some(&b'}') => {
                    self.i += 1;
                    return Ok(JVal::Obj(out));
                }
                _ => return Err(format!("expected ',' or '}}' at {}", self.i)),
            }
        }
    }
}

pub struct LoadedProgramJson {
    pub base: u32,
    pub executable_size: Option<usize>,
    pub functions: Vec<IrFunction>,
    pub external_entries: HashSet<u32>,
    pub program_sha256: String,
    pub selection_sha256: String,
}

/// Load `aot_program.json` + `functions.json` + `code.bin` with identical
/// semantics to `whole_aot_cpp.py::_load_functions`.
pub fn load_program_and_selection(
    program_path: &Path,
    selection_path: &Path,
    code_bytes: &[u8],
) -> Result<LoadedProgramJson, String> {
    let prog_raw = std::fs::read(program_path).map_err(|e| format!("read program: {e}"))?;
    let sel_raw = std::fs::read(selection_path).map_err(|e| format!("read selection: {e}"))?;
    let program_sha256 = starboard_arm32::sha256::sha256_hex(&prog_raw);
    let selection_sha256 = starboard_arm32::sha256::sha256_hex(&sel_raw);

    let prog = Parser::new(&prog_raw).parse_val()?;
    let sel = Parser::new(&sel_raw).parse_val()?;

    if prog.get("format").and_then(|v| v.as_str()) != Some("sm3dl_whole_aot_program_v1") {
        return Err("invalid whole-AOT program format".into());
    }
    if sel.get("format").and_then(|v| v.as_str()) != Some("sm3dl_whole_aot_function_selection_v1") {
        return Err("invalid whole-AOT selection format".into());
    }

    let base = prog.get("base").and_then(|v| v.as_u32()).ok_or("missing base")?;
    let executable_size = prog.get("executable_size").and_then(|v| v.as_usize());

    let blocks_arr = prog.get("blocks").and_then(|v| v.as_arr()).ok_or("missing blocks")?;
    let mut blocks_by_id: HashMap<usize, &JVal> = HashMap::with_capacity(blocks_arr.len());
    for b in blocks_arr {
        if let Some(id) = b.get("id").and_then(|v| v.as_usize()) {
            blocks_by_id.insert(id, b);
        }
    }

    let fns_arr = prog.get("functions").and_then(|v| v.as_arr()).ok_or("missing functions")?;
    let mut fns_by_entry: HashMap<u32, &JVal> = HashMap::with_capacity(fns_arr.len());
    for f in fns_arr {
        if let Some(entry) = f.get("entry").and_then(|v| v.as_u32()) {
            fns_by_entry.insert(entry, f);
        }
    }

    let sel_fns = sel.get("functions").and_then(|v| v.as_arr()).unwrap_or(&[]);
    let mut selected_entries: HashSet<u32> = HashSet::with_capacity(sel_fns.len());
    for item in sel_fns {
        if let Some(e) = item.get("entry").and_then(|v| v.as_u32()) {
            selected_entries.insert(e);
        }
    }
    let ext_fns = sel.get("external_functions").and_then(|v| v.as_arr()).unwrap_or(&[]);
    let mut external_entries: HashSet<u32> = HashSet::with_capacity(ext_fns.len());
    for item in ext_fns {
        if let Some(e) = item.get("entry").and_then(|v| v.as_u32()) {
            external_entries.insert(e);
        }
    }

    let mut block_cache: HashMap<usize, IrBlock> = HashMap::new();
    let mut functions: Vec<IrFunction> = Vec::with_capacity(sel_fns.len());

    for item in sel_fns {
        let entry = item.get("entry").and_then(|v| v.as_u32()).ok_or("selection item missing entry")?;
        let record = fns_by_entry
            .get(&entry)
            .copied()
            .ok_or_else(|| format!("selected function 0x{entry:08X} absent from program"))?;
        if record.get("closed_static_cfg").and_then(|v| v.as_bool()) != Some(true) {
            return Err(format!("selected function 0x{entry:08X} has open CFG"));
        }
        let name = record.get("name").and_then(|v| v.as_str()).unwrap_or("fn").to_string();

        let mut direct_calls = Vec::new();
        if let Some(dc) = record.get("direct_calls").and_then(|v| v.as_arr()) {
            for call in dc {
                let site = call.get("site").and_then(|v| v.as_u32()).unwrap_or(0);
                let target = call.get("target").and_then(|v| v.as_u32()).unwrap_or(0);
                direct_calls.push((site, target));
            }
        }

        let block_ids = record.get("blocks").and_then(|v| v.as_arr()).unwrap_or(&[]);
        let mut blocks = Vec::with_capacity(block_ids.len());
        let mut block_pcs: HashSet<u32> = HashSet::with_capacity(block_ids.len());

        for bid_v in block_ids {
            let bid = bid_v.as_usize().ok_or("invalid block id")?;
            let blk = if let Some(cached) = block_cache.get(&bid) {
                cached.clone()
            } else {
                let brec = blocks_by_id
                    .get(&bid)
                    .copied()
                    .ok_or_else(|| format!("missing block id {bid}"))?;
                let pc = brec.get("pc").and_then(|v| v.as_u32()).ok_or("block missing pc")?;
                let end_pc = brec.get("end_pc").and_then(|v| v.as_u32()).ok_or("block missing end_pc")?;
                if pc < base || end_pc < pc || ((end_pc - pc) & 3) != 0 {
                    return Err(format!("block 0x{pc:08X}..0x{end_pc:08X} invalid"));
                }
                let start = (pc - base) as usize;
                let end = (end_pc - base) as usize;
                if end > code_bytes.len() {
                    return Err(format!("block 0x{pc:08X} outside code.bin"));
                }
                let mut insns = Vec::with_capacity((end - start) / 4);
                let mut cur_pc = pc;
                let mut off = start;
                while off < end {
                    let raw = u32::from_le_bytes(code_bytes[off..off + 4].try_into().unwrap());
                    insns.push(IrInsn { pc: cur_pc, raw });
                    cur_pc = cur_pc.wrapping_add(4);
                    off += 4;
                }
                let mut successors = Vec::new();
                if let Some(sarr) = brec.get("successors").and_then(|v| v.as_arr()) {
                    for s in sarr {
                        let kind = EdgeKind::from_str(
                            s.get("kind").and_then(|v| v.as_str()).unwrap_or(""),
                        );
                        let site = s.get("site").and_then(|v| v.as_u32()).unwrap_or(0);
                        let target = s.get("target").and_then(|v| v.as_u32());
                        let has_cond = s.get("condition").map_or(false, |v| !matches!(v, JVal::Null));
                        successors.push(IrEdge { kind, site, target, has_cond });
                    }
                }
                let built = IrBlock { pc, end_pc, insns, successors };
                block_cache.insert(bid, built.clone());
                built
            };
            block_pcs.insert(blk.pc);
            blocks.push(blk);
        }

        let mut resumes: HashSet<u32> = HashSet::new();
        for &(site, _) in &direct_calls {
            let r = site.wrapping_add(4);
            if r != entry && block_pcs.contains(&r) {
                resumes.insert(r);
            }
        }
        if let Some(ind) = record.get("indirect_sites").and_then(|v| v.as_arr()) {
            for s in ind {
                if s.get("kind").and_then(|v| v.as_str()) == Some("indirect_call") {
                    if let Some(site) = s.get("site").and_then(|v| v.as_u32()) {
                        let r = site.wrapping_add(4);
                        if r != entry && block_pcs.contains(&r) {
                            resumes.insert(r);
                        }
                    }
                }
            }
        }
        for b in &blocks {
            for e in &b.successors {
                if e.kind == EdgeKind::Resume {
                    if let Some(t) = e.target {
                        if t != entry && block_pcs.contains(&t) {
                            resumes.insert(t);
                        }
                    }
                }
            }
        }
        block_pcs.remove(&entry);
        let mut resume_entries: Vec<u32> = resumes.into_iter().collect();
        resume_entries.sort_unstable();
        let mut dispatch_entries: Vec<u32> = block_pcs.into_iter().collect();
        dispatch_entries.sort_unstable();

        let can_be_indirect_target = record
            .get("origin")
            .and_then(|v| v.as_str())
            .map_or(true, |o| !matches!(o, "direct_target" | "shared_tail"));
        let symbol = sanitize_symbol(entry, &name);
        functions.push(IrFunction {
            entry,
            name,
            symbol,
            blocks,
            resume_entries,
            dispatch_entries,
            direct_calls,
            can_be_indirect_target,
        });
    }

    functions.sort_by_key(|f| f.entry);
    Ok(LoadedProgramJson {
        base,
        executable_size,
        functions,
        external_entries,
        program_sha256,
        selection_sha256,
    })
}

/// Load only a `whole_aot_selection_v1` JSON file (used when combining ROM discovery
/// with an explicit selection/external-override manifest).
pub fn load_selection_only(
    selection_path: &Path,
) -> Result<(HashSet<u32>, HashSet<u32>, String), String> {
    let sel_raw = std::fs::read(selection_path).map_err(|e| format!("read selection: {e}"))?;
    let selection_sha256 = starboard_arm32::sha256::sha256_hex(&sel_raw);
    let sel = Parser::new(&sel_raw).parse_val()?;
    if sel.get("format").and_then(|v| v.as_str()) != Some("sm3dl_whole_aot_function_selection_v1") {
        return Err("invalid whole-AOT selection format".into());
    }
    let mut selected = HashSet::new();
    for item in sel.get("functions").and_then(|v| v.as_arr()).unwrap_or(&[]) {
        if let Some(e) = item.get("entry").and_then(|v| v.as_u32()) {
            selected.insert(e);
        }
    }
    let mut external = HashSet::new();
    for item in sel.get("external_functions").and_then(|v| v.as_arr()).unwrap_or(&[]) {
        if let Some(e) = item.get("entry").and_then(|v| v.as_u32()) {
            external.insert(e);
        }
    }
    Ok((selected, external, selection_sha256))
}
