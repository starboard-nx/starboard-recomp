//! Compact backend-neutral IR for ARM32 whole-function AOT compilation.
//!
//! Can be constructed directly in-memory from `starboard_ctr_discover::AotProgram`
//! (zero JSON roundtrip!) or loaded from `aot_program.json` + `functions.json`.

use std::collections::HashSet;

use starboard_a64_elf::fxhash::{fx_set, fx_set_cap, FxHashSet};

use starboard_ctr_discover::{AotEdge, AotProgram};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeKind {
    Branch,
    Fallthrough,
    DirectCall,
    Call,
    IndirectCall,
    IndirectBranch,
    Resume,
    Return,
    Svc,
    SwitchCase,
    Unknown,
}

impl EdgeKind {
    pub fn from_str(s: &str) -> Self {
        match s {
            "branch" => Self::Branch,
            "fallthrough" => Self::Fallthrough,
            "direct_call" => Self::DirectCall,
            "call" => Self::Call,
            "indirect_call" => Self::IndirectCall,
            "indirect_branch" => Self::IndirectBranch,
            "resume" => Self::Resume,
            "return" => Self::Return,
            "svc" => Self::Svc,
            "switch_case" => Self::SwitchCase,
            _ => Self::Unknown,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IrEdge {
    pub kind: EdgeKind,
    pub site: u32,
    pub target: Option<u32>,
    pub has_cond: bool,
}

impl IrEdge {
    pub fn from_aot(e: &AotEdge) -> Self {
        Self {
            kind: EdgeKind::from_str(e.kind),
            site: e.site,
            target: e.target,
            has_cond: e.condition.is_some(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct IrInsn {
    pub pc: u32,
    pub raw: u32,
}

#[derive(Debug, Clone)]
pub struct IrBlock {
    pub pc: u32,
    pub end_pc: u32,
    pub insns: Vec<IrInsn>,
    pub successors: Vec<IrEdge>,
}

#[derive(Debug, Clone)]
pub struct IrFunction {
    pub entry: u32,
    pub name: String,
    pub symbol: String,
    pub blocks: Vec<IrBlock>,
    /// Resume entries (post-call / post-SVC continuations, excluding `entry`).
    pub resume_entries: Vec<u32>,
    /// All non-entry dispatchable block PCs within this function (excluding `entry`),
    /// matching `whole_aot_cpp.py`'s `Function.dispatch_entries`.
    pub dispatch_entries: Vec<u32>,
    /// Direct `(site, target)` call edges recorded by discovery.
    pub direct_calls: Vec<(u32, u32)>,
    /// True if this function's entry address may be targeted via an indirect call/branch
    /// or external entry point (`origin != "direct_target"` in CTR discovery).
    pub can_be_indirect_target: bool,
}

impl IrFunction {
    #[inline]
    pub fn effective_dispatch_entries(&self) -> &[u32] {
        if !self.dispatch_entries.is_empty() {
            &self.dispatch_entries
        } else {
            &self.resume_entries
        }
    }

    pub fn insn_count(&self) -> usize {
        self.blocks.iter().map(|b| b.insns.len()).sum()
    }
}

/// Read-only view of the guest executable bytes for folding PC-relative literals.
pub struct LiteralImage<'a> {
    pub base: u32,
    pub bytes: &'a [u8],
    pub excluded: Vec<(u32, u32)>,
}

impl<'a> LiteralImage<'a> {
    pub fn new(base: u32, bytes: &'a [u8]) -> Self {
        Self {
            base,
            bytes,
            excluded: Vec::new(),
        }
    }

    pub fn with_excluded(base: u32, bytes: &'a [u8], excluded: Vec<(u32, u32)>) -> Self {
        Self {
            base,
            bytes,
            excluded,
        }
    }

    #[inline]
    pub fn word(&self, addr: u32, size: u32) -> Option<u64> {
        let end = addr.checked_add(size)?;
        let img_end = self.base.checked_add(self.bytes.len() as u32)?;
        if addr < self.base || end > img_end {
            return None;
        }
        for &(start, len) in &self.excluded {
            if addr < start.saturating_add(len) && start < end {
                return None;
            }
        }
        let off = (addr - self.base) as usize;
        match size {
            1 => Some(self.bytes[off] as u64),
            2 => Some(u16::from_le_bytes(self.bytes[off..off + 2].try_into().unwrap()) as u64),
            4 => Some(u32::from_le_bytes(self.bytes[off..off + 4].try_into().unwrap()) as u64),
            8 => Some(u64::from_le_bytes(self.bytes[off..off + 8].try_into().unwrap())),
            _ => None,
        }
    }

    #[inline]
    pub fn read_u32(&self, addr: u32) -> Option<u32> {
        self.word(addr, 4).map(|v| v as u32)
    }

    #[inline]
    pub fn read_u64(&self, addr: u32) -> Option<u64> {
        self.word(addr, 8)
    }
}

/// Sanitize a discovered function name + entry into a unique C++ symbol suffix
/// matching `whole_aot_cpp.py`'s `_symbol(name, entry)`.
pub fn sanitize_symbol(entry: u32, name: &str) -> String {
    let mut s = String::with_capacity(name.len() + 18);
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            s.push(ch);
        } else {
            s.push('_');
        }
    }
    if s.is_empty() || s.as_bytes()[0].is_ascii_digit() {
        s.insert_str(0, "Function_");
    }
    s.push_str(&format!("_{entry:08X}"));
    s
}

/// Convert a Crate 2 `AotProgram` + code bytes directly into `Vec<IrFunction>`
/// (zero JSON serialisation/parsing overhead!).
pub fn build_ir_from_program(
    prog: &AotProgram,
    code_bytes: &[u8],
    selected_entries: Option<&HashSet<u32>>,
    excluded_entries: &HashSet<u32>,
) -> Vec<IrFunction> {
    let img = LiteralImage::new(prog.base, code_bytes);

    let mut fns_raw: Vec<&starboard_ctr_discover::AotFunction> = prog
        .functions
        .iter()
        .filter(|f| {
            f.closed_static_cfg
                && !excluded_entries.contains(&f.entry)
                && selected_entries.map_or(true, |sel| sel.contains(&f.entry))
        })
        .collect();
    fns_raw.sort_by_key(|f| f.entry);

    let convert_one = |f: &starboard_ctr_discover::AotFunction| -> IrFunction {
        let mut blocks = Vec::with_capacity(f.block_ids.len());
        let mut block_pcs: FxHashSet<u32> = fx_set_cap(f.block_ids.len());
        for &bid in &f.block_ids {
            let b = &prog.blocks[bid];
            block_pcs.insert(b.pc);
        }

        let mut resumes: FxHashSet<u32> = fx_set();
        for &(site, _) in &f.direct_calls {
            let r = site.wrapping_add(4);
            if r != f.entry && block_pcs.contains(&r) {
                resumes.insert(r);
            }
        }
        for &(site, kind) in &f.indirect_sites {
            if kind == "indirect_call" {
                let r = site.wrapping_add(4);
                if r != f.entry && block_pcs.contains(&r) {
                    resumes.insert(r);
                }
            }
        }

        for &bid in &f.block_ids {
            let b = &prog.blocks[bid];
            let mut insns = Vec::with_capacity(b.instruction_count);
            let mut pc = b.pc;
            while pc < b.end_pc {
                let raw = img.read_u32(pc).unwrap_or(0);
                insns.push(IrInsn { pc, raw });
                pc = pc.wrapping_add(4);
            }
            let successors: Vec<IrEdge> = b.successors.iter().map(IrEdge::from_aot).collect();
            for e in &successors {
                if e.kind == EdgeKind::Resume {
                    if let Some(t) = e.target {
                        if t != f.entry && block_pcs.contains(&t) {
                            resumes.insert(t);
                        }
                    }
                }
            }
            blocks.push(IrBlock {
                pc: b.pc,
                end_pc: b.end_pc,
                insns,
                successors,
            });
        }

        // Preserve block order (sorted by pc for determinism if needed, wait: keep program order like Python!)
        block_pcs.remove(&f.entry);
        let mut resume_entries: Vec<u32> = resumes.into_iter().collect();
        resume_entries.sort_unstable();
        let mut dispatch_entries: Vec<u32> = block_pcs.into_iter().collect();
        dispatch_entries.sort_unstable();

        IrFunction {
            entry: f.entry,
            name: f.name.clone(),
            symbol: sanitize_symbol(f.entry, &f.name),
            blocks,
            resume_entries,
            dispatch_entries,
            direct_calls: f.direct_calls.clone(),
            can_be_indirect_target: !matches!(f.origin, "direct_target" | "shared_tail"),
        }
    };

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8);
    if workers <= 1 || fns_raw.len() < 256 {
        return fns_raw.iter().map(|f| convert_one(f)).collect();
    }

    let chunk_size = (fns_raw.len() + workers - 1) / workers;
    let chunks: Vec<Vec<IrFunction>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for slice in fns_raw.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                let mut part = Vec::with_capacity(slice.len());
                for f in slice {
                    part.push(convert_one(f));
                }
                part
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("ir build thread"))
            .collect()
    });
    let mut out = Vec::with_capacity(fns_raw.len());
    for part in chunks {
        out.extend(part);
    }
    out
}
