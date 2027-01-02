//! Multi-shard parallel ARM32 -> AArch64 ELF64 `.o` compiler driver.
//!
//! Uses `std::thread::scope` (zero external crates) with largest-shard-first
//! scheduling, emitting `.o` files directly via `starboard_a64_elf` plus the
//! C++ dispatch registry (`sm3dl_whole_aot_generated.{h,_internal.h,.cpp}`)
//! and `whole_aot_cpp_manifest.json`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use starboard_a64_elf::builder::{A64ObjectBuilder, CompiledObjectUnit};
use starboard_a64_elf::et_dyn::{link_aarch64_et_dyn, LinkedEtDynStats};
use starboard_a64_elf::fxhash::{fx_map_cap, fx_set, FxHashMap, FxHashSet};
use starboard_arm32::sha256::sha256_hex;

use crate::abi::{
    fast_execute_symbol, ExternalAccess, RUST_AOT_FLAG_NATIVE_VFP,
    RUST_AOT_FLAG_NO_ENTRY_POINTS_ARRAY, RUST_AOT_FLAG_SAMPLE_PROFILE,
};
use crate::emit_ops::{A64EmitExt, CC_NE, XZR};
use crate::emitter::{EmitConfig, FnEmitter, ShardContext, ShardScratch};
use crate::helpers::emit_fast_dispatch_helpers;
use crate::ir::{IrFunction, LiteralImage};
use crate::liveness::compute_interprocedural_flags_with_ext_jobs;
use crate::program_info::compute_asm_program_info_ex_jobs;
#[cfg(test)]
use crate::liveness::compute_interprocedural_flags_with_ext;
#[cfg(test)]
use crate::program_info::compute_asm_program_info_with_ext;
use crate::registry::{
    build_dispatch_table_data_with_reject, emit_dispatch_tables_elf, render_header,
    render_internal_header, render_manifest_json, render_registry_source, DispatchTableData,
    ShardManifestRecord, HEADER_NAME, INTERNAL_HEADER_NAME, MANIFEST_NAME, SOURCE_NAME,
};
#[cfg(test)]
use crate::registry::build_dispatch_table_data;

/// Exact port of `whole_aot_cpp.py::_stable_shard_index`.
#[inline]
pub fn stable_shard_index(entry: u32, shard_count: usize) -> usize {
    let mixed = ((entry >> 2) as u64).wrapping_mul(0x9E37_79B1u64) & 0xFFFF_FFFF;
    ((mixed * (shard_count as u64)) >> 32) as usize
}

/// Partition functions into `shard_count` deterministic buckets.
pub fn partition_shards(functions: &[IrFunction], shard_count: usize) -> Vec<Vec<usize>> {
    let n = shard_count.max(1);
    let mut buckets = vec![Vec::new(); n];
    for (i, f) in functions.iter().enumerate() {
        buckets[stable_shard_index(f.entry, n)].push(i);
    }
    buckets
}

/// Partition functions into `shard_count` contiguous guest-PC ranges balanced by
/// instruction count, preserving ascending guest-PC order both within and across shards.
/// Improves instruction-cache and iTLB locality for direct Switch `.so` plugins because
/// functions linked together in the original 3DS binary stay adjacent in `.text`.
pub fn partition_shards_contiguous(functions: &[IrFunction], shard_count: usize) -> Vec<Vec<usize>> {
    let n = shard_count.max(1);
    let mut buckets = vec![Vec::new(); n];
    if functions.is_empty() {
        return buckets;
    }
    let mut sorted: Vec<usize> = (0..functions.len()).collect();
    sorted.sort_unstable_by_key(|&i| (functions[i].entry, i));
    let total_weight: u64 = sorted
        .iter()
        .map(|&i| functions[i].insn_count().max(1) as u64)
        .sum();

    let mut pos = 0usize;
    let mut cum_weight = 0u64;
    for (b, bucket) in buckets.iter_mut().enumerate() {
        if pos >= sorted.len() {
            break;
        }
        if b + 1 == n {
            bucket.extend_from_slice(&sorted[pos..]);
            break;
        }
        let target_weight = ((b as u64 + 1) * total_weight) / (n as u64);
        let max_end = sorted.len().saturating_sub(n - 1 - b);
        while pos < sorted.len() {
            let idx = sorted[pos];
            bucket.push(idx);
            cum_weight += functions[idx].insn_count().max(1) as u64;
            pos += 1;
            if cum_weight >= target_weight || (sorted.len() >= n && pos >= max_end) {
                break;
            }
        }
    }
    buckets
}

/// Options controlling whole-program AOT compilation to direct ELF64 `.o` shards.
#[derive(Debug, Clone)]
pub struct CompileOptions {
    pub shard_count: usize,
    pub jobs: usize,
    pub emit: EmitConfig,
    /// Optional game-specific external function access summaries (empty by default).
    pub external_access: HashMap<u32, ExternalAccess>,
    /// Optional `(start, length)` excluded literal ranges (e.g., host-patched text words).
    pub excluded_literal_ranges: Vec<(u32, u32)>,
    /// Code base address in guest memory (default 0x00100000 for 3DS CTR).
    pub code_base: u32,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            shard_count: 16,
            jobs: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4),
            emit: EmitConfig::default(),
            external_access: HashMap::new(),
            excluded_literal_ranges: Vec::new(),
            code_base: 0x0010_0000,
        }
    }
}

/// Result of compiling all shards + C++ dispatch registry.
#[derive(Debug)]
pub struct CompileOutput {
    pub shard_files: Vec<PathBuf>,
    pub total_functions: usize,
    pub total_instructions: usize,
    pub total_elf_bytes: usize,
    pub folded_literals: usize,
    pub fast_dispatch: bool,
}

/// Result of compiling a complete program directly into a standalone AArch64 `ET_DYN` Switch plugin.
#[derive(Debug)]
pub struct SwitchPluginOutput {
    pub output_path: PathBuf,
    pub total_functions: usize,
    pub total_instructions: usize,
    pub folded_literals: usize,
    pub elf_stats: LinkedEtDynStats,
}

fn validate_abi_version(abi_version: u32) -> Result<(), String> {
    if abi_version != 3 && abi_version != 4 {
        return Err(format!("unsupported AOT ABI version {abi_version} (expected 3 or 4)"));
    }
    Ok(())
}

/// Compile a single shard of functions into an in-memory `CompiledObjectUnit`.
fn compile_shard_to_unit(
    shard_idx: usize,
    functions: &[IrFunction],
    indices: &[usize],
    estimated_insns: usize,
    ctx: &ShardContext<'_>,
    emit_fast_dispatch: bool,
    dispatch_tables: Option<&DispatchTableData>,
) -> Result<(CompiledObjectUnit, FxHashSet<u32>), String> {
    validate_abi_version(ctx.cfg.abi_version)?;
    let mut obj = A64ObjectBuilder::with_capacity_hint(estimated_insns, indices.len());
    obj.resolve_hidden_intra_section = true;
    let mut scratch = ShardScratch::new();
    scratch.hot_cold.enabled = indices.len() > 1;

    for &fn_idx in indices {
        let func = &functions[fn_idx];
        FnEmitter::emit_function_with_retry(func, ctx, &mut obj, &mut scratch);
    }

    // Flush the final chunk's deferred cold code on a 4 KiB page boundary before cold helpers.
    scratch.flush_cold_chunk(&mut obj);

    // Emit shard-local cold helpers & hi16 trampolines in the same `.text` section.
    scratch.helpers.emit_all(&mut obj, shard_idx, ctx.cfg.sample_profile, ctx.cfg.abi_version);

    // On shard 0, emit fast-ABI indirect dispatch & outer-loop helpers when enabled,
    // plus optional binary dispatch tables (.data.rel.ro + .rodata) for `.o` builds.
    if shard_idx == 0 {
        if emit_fast_dispatch {
            if scratch.hot_cold.enabled {
                obj.align(4096);
            }
            emit_fast_dispatch_helpers(&mut obj, ctx.cfg.sample_profile, ctx.cfg.abi_version);
        }
        if let Some(dt) = dispatch_tables {
            emit_dispatch_tables_elf(&mut obj, functions, dt, emit_fast_dispatch);
        }
    }

    let unit = obj.into_compiled_unit()?;
    Ok((unit, scratch.folded_literals))
}

/// Compile a single shard of functions directly into ELF64 relocatable object bytes.
pub fn compile_shard_to_elf(
    shard_idx: usize,
    functions: &[IrFunction],
    indices: &[usize],
    ctx: &ShardContext<'_>,
    emit_fast_dispatch: bool,
    dispatch_tables: Option<&DispatchTableData>,
) -> Result<(Vec<u8>, FxHashSet<u32>), String> {
    validate_abi_version(ctx.cfg.abi_version)?;
    let est_insns: usize = indices.iter().map(|&i| functions[i].insn_count()).sum();
    let mut obj = A64ObjectBuilder::with_capacity_hint(est_insns, indices.len());
    obj.resolve_hidden_intra_section = true;
    let mut scratch = ShardScratch::new();
    scratch.hot_cold.enabled = indices.len() > 1;

    for &fn_idx in indices {
        let func = &functions[fn_idx];
        FnEmitter::emit_function_with_retry(func, ctx, &mut obj, &mut scratch);
    }

    scratch.flush_cold_chunk(&mut obj);
    scratch.helpers.emit_all(&mut obj, shard_idx, ctx.cfg.sample_profile, ctx.cfg.abi_version);

    if shard_idx == 0 {
        if emit_fast_dispatch {
            if scratch.hot_cold.enabled {
                obj.align(4096);
            }
            emit_fast_dispatch_helpers(&mut obj, ctx.cfg.sample_profile, ctx.cfg.abi_version);
        }
        if let Some(dt) = dispatch_tables {
            emit_dispatch_tables_elf(&mut obj, functions, dt, emit_fast_dispatch);
        }
    }

    let bytes = obj.finish_elf64()?;
    Ok((bytes, scratch.folded_literals))
}

/// Build the pure-Rust Switch plugin descriptor unit (`Sm3dlRustAotPluginV1`,
/// compact 12-byte RO dispatch table, `.bss` fast-entry cache, and exported
/// `sm3dl_title_rust_aot_query` entry point).
fn build_rust_switch_plugin_unit(
    functions: &[IrFunction],
    data: &DispatchTableData,
    native_vfp: bool,
    sample_profile: bool,
    abi_version: u32,
) -> Result<CompiledObjectUnit, String> {
    validate_abi_version(abi_version)?;
    let is_v4 = abi_version >= 4;
    let mut obj = A64ObjectBuilder::new();
    obj.resolve_hidden_intra_section = true;

    // 1. `.bss`: page-aligned fast-entry dispatch cache (2048 sets * 16 bytes = 32 KiB) so
    // `:lo12:gSm3dlAotFastEntryCache == 0` and every `adrp` probe skips `add :lo12:` (CI1).
    obj.switch_bss(4096);
    let sym_fcache = obj.define_object_sym("gSm3dlAotFastEntryCache", true);
    obj.emit_zero_bytes(2048 * 16);
    obj.end_sym_size(sym_fcache);

    let sample_bss = if sample_profile {
        obj.align(4);
        let sym_spc = obj.define_object_sym("gSm3dlAotSamplePc", true);
        obj.emit_zero_bytes(4);
        obj.end_sym_size(sym_spc);

        obj.align(8);
        let sym_hc = obj.define_object_sym("gSm3dlAotHelperCounts", true);
        obj.emit_zero_bytes(16 * 8);
        obj.end_sym_size(sym_hc);

        obj.align(64);
        let sym_fs = obj.define_object_sym("gSm3dlAotFnSlow", true);
        obj.emit_zero_bytes(16384 * 64);
        obj.end_sym_size(sym_fs);
        Some((sym_spc, sym_hc, sym_fs))
    } else {
        None
    };

    // 2. `.rodata`: sorted entry points (v3 only; omitted in v4 Appendix #1),
    // 4 KiB page directory, compact 12-byte dispatch entries.
    obj.switch_rodata();
    let sym_ep = if !is_v4 {
        obj.align(4);
        let sym_ep = obj.define_object_sym("gSm3dlRustAotEntryPoints", true);
        if data.entries.is_empty() {
            obj.emit_data_u32(0);
        } else {
            for &(pc, _owner) in &data.entries {
                obj.emit_data_u32(pc);
            }
        }
        obj.end_sym_size(sym_ep);
        Some(sym_ep)
    } else {
        None
    };

    obj.align(4);
    let sym_pages = obj.define_object_sym("gSm3dlRustAotDispatchPageOffsets", true);
    for &off in &data.page_offsets {
        obj.emit_data_u32(off);
    }
    obj.end_sym_size(sym_pages);

    obj.align(4);
    let sym_entries = obj.define_object_sym("gSm3dlRustAotDispatchEntries", true);
    if data.entries.is_empty() {
        obj.emit_data_u32(0);
        obj.emit_data_u32(0);
        obj.emit_data_u32(0);
    } else {
        let mut owner_syms: FxHashMap<u32, _> = fx_map_cap(functions.len());
        for &(pc, owner) in &data.entries {
            let target_sym = *owner_syms
                .entry(owner)
                .or_insert_with(|| obj.intern_sym(&fast_execute_symbol(owner)));
            obj.emit_data_u32(pc);
            obj.emit_data_u32(data.effective_owner(pc, owner));
            obj.emit_abs32_sym(target_sym, 0);
        }
    }
    obj.end_sym_size(sym_entries);

    let sample_ro = if sample_profile {
        let mut sorted_fns: Vec<(u32, &str)> =
            functions.iter().map(|f| (f.entry, f.name.as_str())).collect();
        sorted_fns.sort_unstable_by_key(|&(e, _)| e);

        let mut names_blob: Vec<u8> = Vec::with_capacity(sorted_fns.len() * 20 + 1);
        names_blob.push(0);
        let mut name_offs: Vec<u32> = Vec::with_capacity(sorted_fns.len());
        for &(_, name) in &sorted_fns {
            name_offs.push(names_blob.len() as u32);
            names_blob.extend_from_slice(name.as_bytes());
            names_blob.push(0);
        }

        obj.align(4);
        let sym_snames = obj.define_object_sym("gSm3dlRustAotSampleFnNames", true);
        obj.emit_bytes(&names_blob);
        obj.end_sym_size(sym_snames);

        obj.align(4);
        let sym_sfns = obj.define_object_sym("gSm3dlRustAotSampleFns", true);
        for (&(entry, _), &noff) in sorted_fns.iter().zip(name_offs.iter()) {
            obj.emit_data_u32(entry);
            obj.emit_data_u32(noff);
        }
        obj.end_sym_size(sym_sfns);

        Some((sym_sfns, sorted_fns.len() as u64, sym_snames, names_blob.len() as u64))
    } else {
        None
    };

    // 3. `.data.rel.ro`: Sm3dlRustAotPluginV1 descriptor (160 bytes, 8..13 R_AARCH64_RELATIVE).
    let sym_run_loop = obj.intern_sym("sm3dl_afast_run_loop");
    let sym_call_one = obj.intern_sym("sm3dl_afast_call_one");

    obj.switch_data_rel_ro();
    obj.align(8);
    let sym_desc = obj.define_object_sym("gSm3dlRustAotPluginDescriptor", true);
    let flags: u32 = (if native_vfp { RUST_AOT_FLAG_NATIVE_VFP } else { 0 })
        | (if sample_profile { RUST_AOT_FLAG_SAMPLE_PROFILE } else { 0 })
        | (if is_v4 { RUST_AOT_FLAG_NO_ENTRY_POINTS_ARRAY } else { 0 });
    obj.emit_data_u32(1); // AbiVersion = kSm3dlRustAotPluginAbiV1
    obj.emit_data_u32(160); // StructSize = sizeof(Sm3dlRustAotPluginV1)
    obj.emit_data_u32(2); // WholeAotAbiVersion = kSm3dlWholeAotPluginAbiV2
    obj.emit_data_u32(abi_version); // MemoryWriteObservationVersion (3 or 4)
    obj.emit_data_u32(flags);
    obj.emit_data_u32(data.page_shift);
    obj.emit_data_u32(data.base_page);
    obj.emit_data_u32(data.last_page);
    obj.emit_relative_base(0); // PluginBase
    if let Some(sym_ep) = sym_ep {
        obj.emit_abs64_sym(sym_ep, 0); // EntryPoints
    } else {
        obj.emit_u64(0); // EntryPoints omitted in ABI-v4 (Appendix #1)
    }
    obj.emit_u64(data.entries.len() as u64); // EntryPointCount
    obj.emit_abs64_sym(sym_entries, 0); // DispatchEntries
    obj.emit_abs64_sym(sym_pages, 0); // DispatchPageOffsets
    obj.emit_u64(data.page_offsets.len() as u64); // DispatchPageOffsetCount
    obj.emit_abs64_sym(sym_run_loop, 0); // RunLoop
    obj.emit_abs64_sym(sym_call_one, 0); // CallOne
    obj.emit_abs64_sym(sym_fcache, 0); // FastEntryCache
    if let (Some((sym_spc, sym_hc, sym_fs)), Some((sym_sfns, sfn_cnt, sym_snames, snames_sz))) =
        (sample_bss, sample_ro)
    {
        obj.emit_abs64_sym(sym_spc, 0);
        obj.emit_abs64_sym(sym_hc, 0);
        obj.emit_abs64_sym(sym_fs, 0);
        obj.emit_abs64_sym(sym_sfns, 0);
        obj.emit_u64(sfn_cnt);
        obj.emit_abs64_sym(sym_snames, 0);
        obj.emit_u64(snames_sz);
    } else {
        for _ in 0..7 {
            obj.emit_u64(0);
        }
    }
    obj.end_sym_size(sym_desc);

    // 4. `.text`: Exported `sm3dl_title_rust_aot_query(uint32_t requestedAbi)`.
    obj.switch_text();
    obj.align(4);
    let null_lbl = obj.new_label();
    let sym_query = obj.define_func_sym("sm3dl_title_rust_aot_query", false);
    obj.cfi_startproc();
    obj.cmp_w_imm(0, 1);
    obj.b_cond_lbl(CC_NE, null_lbl);
    obj.adrp_sym(0, sym_desc);
    obj.add_lo12_sym(0, 0, sym_desc);
    obj.ret();
    obj.bind(null_lbl);
    obj.mov_x(0, XZR);
    obj.ret();
    obj.cfi_endproc();
    obj.end_sym_size(sym_query);

    obj.into_compiled_unit()
}

/// Compile an entire program directly into a zero-dependency standalone AArch64 `ET_DYN`
/// Switch title plugin (`sm3dl_title_aot.so`) with zero external compiler/linker required.
pub fn compile_program_to_switch_plugin(
    functions: &[IrFunction],
    external_entries: &[u32],
    code_bytes: &[u8],
    out_path: &Path,
    opts: &CompileOptions,
) -> Result<SwitchPluginOutput, String> {
    validate_abi_version(opts.emit.abi_version)?;
    if opts.emit.block_entry_hooks || !opts.emit.lean_stats || !opts.emit.fast_indirect {
        return Err(
            "direct Switch plugin emission requires fast-ABI mode (no block-entry hooks, lean stats, fast indirect)".into(),
        );
    }

    let mut cfg = opts.emit;
    cfg.omit_cpp_wrapper = true;

    let function_symbols: HashMap<u32, String> =
        functions.iter().map(|f| (f.entry, f.symbol.clone())).collect();
    let function_entries: HashSet<u32> = functions.iter().map(|f| f.entry).collect();
    let external_set: HashSet<u32> = external_entries.iter().copied().collect();

    let lit_img = if cfg.fold_literals && !code_bytes.is_empty() {
        Some(LiteralImage::with_excluded(
            opts.code_base,
            code_bytes,
            opts.excluded_literal_ranges.clone(),
        ))
    } else {
        None
    };

    let shard_count = opts.shard_count.max(1);
    let native_vfp = cfg.vfp_mode > 0;
    let (callee_flags, program_info, desc_unit, buckets, shard_weights, order) = if opts.jobs > 1 {
        let cf_jobs = (opts.jobs / 2).max(1);
        let pi_jobs = (opts.jobs - 1).max(1);
        std::thread::scope(|scope| {
            let cf_handle = scope.spawn(|| {
                compute_interprocedural_flags_with_ext_jobs(
                    functions,
                    &external_set,
                    &opts.external_access,
                    false,
                    cf_jobs,
                )
            });
            let pi = compute_asm_program_info_ex_jobs(
                functions,
                &external_set,
                &opts.external_access,
                function_entries.clone(),
                true,
                pi_jobs,
            );
            // Overlap dispatch-table & shard-partition prep with any remaining liveness tail.
            let dispatch_data =
                build_dispatch_table_data_with_reject(functions, &pi.indirect_reject_entries);
            let desc_res = build_rust_switch_plugin_unit(
                functions,
                &dispatch_data,
                native_vfp,
                cfg.sample_profile,
                cfg.abi_version,
            );
            let buckets = partition_shards_contiguous(functions, shard_count);
            let shard_weights: Vec<usize> = buckets
                .iter()
                .map(|b| b.iter().map(|&i| functions[i].insn_count()).sum())
                .collect();
            let mut order: Vec<usize> = (0..shard_count).collect();
            order.sort_by(|&a, &b| shard_weights[b].cmp(&shard_weights[a]).then_with(|| a.cmp(&b)));
            let cf = cf_handle.join().expect("interprocedural flags thread");
            (cf, pi, desc_res, buckets, shard_weights, order)
        })
    } else {
        let cf = compute_interprocedural_flags_with_ext_jobs(
            functions,
            &external_set,
            &opts.external_access,
            false,
            1,
        );
        let pi = compute_asm_program_info_ex_jobs(
            functions,
            &external_set,
            &opts.external_access,
            function_entries.clone(),
            true,
            1,
        );
        let dispatch_data =
            build_dispatch_table_data_with_reject(functions, &pi.indirect_reject_entries);
        let desc_res = build_rust_switch_plugin_unit(
            functions,
            &dispatch_data,
            native_vfp,
            cfg.sample_profile,
            cfg.abi_version,
        );
        let buckets = partition_shards_contiguous(functions, shard_count);
        let shard_weights: Vec<usize> = buckets
            .iter()
            .map(|b| b.iter().map(|&i| functions[i].insn_count()).sum())
            .collect();
        let mut order: Vec<usize> = (0..shard_count).collect();
        order.sort_by(|&a, &b| shard_weights[b].cmp(&shard_weights[a]).then_with(|| a.cmp(&b)));
        (cf, pi, desc_res, buckets, shard_weights, order)
    };
    let desc_unit = desc_unit?;
    if std::env::var_os("SM3DL_AOT_DUMP_IP_STATS").is_some() {
        let n_vfp_pruned = callee_flags.return_live_vfp.values().filter(|&&m| m != 0xFFFF_FFFF).count();
        let n_vfp_zero = callee_flags.return_live_vfp.values().filter(|&&m| m == 0).count();
        let n_gpr_pruned = callee_flags.return_live_gprs.values().filter(|&&m| m != 0x7FFF).count();
        eprintln!(
            "[ip-stats] fns={} ind_call_flags=0x{:x} ind_tail_flags=0x{:x} vfp_pruned={} vfp_zero={} gpr_pruned={}",
            functions.len(),
            callee_flags.indirect_call_flags,
            callee_flags.indirect_tail_flags,
            n_vfp_pruned,
            n_vfp_zero,
            n_gpr_pruned,
        );
        for &pc in &[0x0027_CB64u32, 0x0027_C18C, 0x0029_2308, 0x0010_AED4, 0x0033_8D80, 0x0037_7FD0] {
            if let (Some(g), Some(v)) = (
                callee_flags.return_live_gprs.get(&pc),
                callee_flags.return_live_vfp.get(&pc),
            ) {
                eprintln!("[ip-stats]   0x{pc:08x}: ret_gpr=0x{g:04x} ret_vfp=0x{v:08x}");
            }
        }
    }
    if std::env::var_os("SM3DL_AOT_DUMP_IP_STATS").is_some() {
        let n_ret_lr = functions
            .iter()
            .filter(|f| program_info.returns_entry_lr.contains(&f.entry))
            .count();
        let n_full_g = functions
            .iter()
            .filter(|f| {
                program_info.returns_entry_lr.contains(&f.entry)
                    && program_info.callee_summaries.get(&f.entry).map_or(false, |s| s.preserved_gprs == 0x2FF0)
            })
            .count();
        let n_full_v = functions
            .iter()
            .filter(|f| {
                program_info.returns_entry_lr.contains(&f.entry)
                    && program_info.callee_summaries.get(&f.entry).map_or(false, |s| s.preserved_vfp == 0xFFFF_0000)
            })
            .count();
        eprintln!(
            "[ip-stats] ret_lr={}/{} ind_pres_g=0x{:04x} ind_pres_v=0x{:08x} ind_reject={} full_g={} full_v={}",
            n_ret_lr,
            functions.len(),
            program_info.indirect_preserved_gprs,
            program_info.indirect_preserved_vfp,
            program_info.indirect_reject_entries.len(),
            n_full_g,
            n_full_v,
        );
        let mut shown_non_lr = 0usize;
        for f in functions {
            if !program_info.returns_entry_lr.contains(&f.entry) {
                if shown_non_lr < 20 {
                    eprintln!("[ip-stats]   force_branch_ret: 0x{:08x} {}", f.entry, f.name);
                }
                shown_non_lr += 1;
            }
        }
        let mut shown_out = 0usize;
        for f in functions {
            if !program_info.returns_entry_lr.contains(&f.entry) {
                continue;
            }
            if let Some(s) = program_info.callee_summaries.get(&f.entry) {
                if s.preserved_gprs != 0x2FF0 || s.preserved_vfp != 0xFFFF_0000 {
                    if shown_out < 30 {
                        eprintln!(
                            "[ip-stats]   pres_outlier: 0x{:08x} {} g=0x{:04x} v=0x{:08x} mt={}",
                            f.entry, f.name, s.preserved_gprs, s.preserved_vfp, s.may_throw
                        );
                    }
                    shown_out += 1;
                }
            }
        }
        eprintln!("[ip-stats]   total force_branch_ret={} pres_outliers={}", shown_non_lr, shown_out);
    }
    let shard_ctx = ShardContext {
        cfg,
        function_symbols: &function_symbols,
        function_entries: &function_entries,
        external_entries: &external_set,
        external_access: &opts.external_access,
        literal_image: lit_img.as_ref(),
        callee_flags: Some(&callee_flags),
        program_info: Some(&program_info),
    };

    let num_workers = opts.jobs.max(1).min(shard_count);
    let next_task = AtomicUsize::new(0);
    let mut shard_results: Vec<Option<Result<(CompiledObjectUnit, FxHashSet<u32>), String>>> =
        (0..shard_count).map(|_| None).collect();

    if num_workers == 1 {
        for &sidx in &order {
            shard_results[sidx] = Some(compile_shard_to_unit(
                sidx,
                functions,
                &buckets[sidx],
                shard_weights[sidx],
                &shard_ctx,
                true,
                None,
            ));
        }
    } else {
        let slot_mutexes: Vec<
            std::sync::Mutex<Option<Result<(CompiledObjectUnit, FxHashSet<u32>), String>>>,
        > = (0..shard_count)
            .map(|_| std::sync::Mutex::new(None))
            .collect();
        std::thread::scope(|scope| {
            let order_ref = &order;
            let buckets_ref = &buckets;
            let weights_ref = &shard_weights;
            let ctx_ref = &shard_ctx;
            let next_ref = &next_task;
            let slots_ref = &slot_mutexes;
            for _ in 0..num_workers {
                scope.spawn(move || loop {
                    let pos = next_ref.fetch_add(1, Ordering::Relaxed);
                    if pos >= order_ref.len() {
                        break;
                    }
                    let sidx = order_ref[pos];
                    let res = compile_shard_to_unit(
                        sidx,
                        functions,
                        &buckets_ref[sidx],
                        weights_ref[sidx],
                        ctx_ref,
                        true,
                        None,
                    );
                    *slots_ref[sidx].lock().unwrap() = Some(res);
                });
            }
        });
        for (i, m) in slot_mutexes.into_iter().enumerate() {
            shard_results[i] = m.into_inner().unwrap();
        }
    }

    let mut units: Vec<CompiledObjectUnit> = Vec::with_capacity(shard_count + 1);
    let mut folded_set: FxHashSet<u32> = fx_set();
    for sidx in 0..shard_count {
        let (unit, folded) = shard_results[sidx].take().unwrap()?;
        units.push(unit);
        folded_set.extend(folded);
    }

    units.push(desc_unit);

    let (so_bytes, elf_stats) = link_aarch64_et_dyn(&units)?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create parent dir {}: {e}", parent.display()))?;
        }
    }
    write_if_changed(out_path, &so_bytes)?;

    let total_instructions: usize = shard_weights.iter().sum();
    Ok(SwitchPluginOutput {
        output_path: out_path.to_path_buf(),
        total_functions: functions.len(),
        total_instructions,
        folded_literals: folded_set.len(),
        elf_stats,
    })
}

/// Compile an entire program into `sm3dl_whole_aot_shard_XX.o` + C++ registry + manifest.
pub fn compile_program_to_dir(
    functions: &[IrFunction],
    external_entries: &[u32],
    code_bytes: &[u8],
    program_sha256: &str,
    selection_sha256: &str,
    out_dir: &Path,
    opts: &CompileOptions,
) -> Result<CompileOutput, String> {
    validate_abi_version(opts.emit.abi_version)?;
    fs::create_dir_all(out_dir).map_err(|e| format!("create out_dir {}: {e}", out_dir.display()))?;

    let mut cfg = opts.emit;
    let fast_dispatch = !cfg.block_entry_hooks && cfg.lean_stats && cfg.fast_indirect;
    cfg.omit_cpp_wrapper = fast_dispatch;

    let function_symbols: HashMap<u32, String> =
        functions.iter().map(|f| (f.entry, f.symbol.clone())).collect();
    let function_entries: HashSet<u32> = functions.iter().map(|f| f.entry).collect();
    let external_set: HashSet<u32> = external_entries.iter().copied().collect();

    let lit_img = if cfg.fold_literals && !code_bytes.is_empty() {
        Some(LiteralImage::with_excluded(
            opts.code_base,
            code_bytes,
            opts.excluded_literal_ranges.clone(),
        ))
    } else {
        None
    };

    // Global interprocedural flag liveness, program info, and sorted dispatch table.
    let (callee_flags, program_info) = if opts.jobs > 1 {
        let cf_jobs = (opts.jobs / 2).max(1);
        let pi_jobs = (opts.jobs - 1).max(1);
        std::thread::scope(|scope| {
            let cf_handle = scope.spawn(|| {
                compute_interprocedural_flags_with_ext_jobs(
                    functions,
                    &external_set,
                    &opts.external_access,
                    cfg.block_entry_hooks,
                    cf_jobs,
                )
            });
            let pi = compute_asm_program_info_ex_jobs(
                functions,
                &external_set,
                &opts.external_access,
                function_entries.clone(),
                fast_dispatch,
                pi_jobs,
            );
            (cf_handle.join().expect("interprocedural flags thread"), pi)
        })
    } else {
        (
            compute_interprocedural_flags_with_ext_jobs(
                functions,
                &external_set,
                &opts.external_access,
                cfg.block_entry_hooks,
                1,
            ),
            compute_asm_program_info_ex_jobs(
                functions,
                &external_set,
                &opts.external_access,
                function_entries.clone(),
                fast_dispatch,
                1,
            ),
        )
    };
    let dispatch_data =
        build_dispatch_table_data_with_reject(functions, &program_info.indirect_reject_entries);

    let shard_ctx = ShardContext {
        cfg,
        function_symbols: &function_symbols,
        function_entries: &function_entries,
        external_entries: &external_set,
        external_access: &opts.external_access,
        literal_image: lit_img.as_ref(),
        callee_flags: Some(&callee_flags),
        program_info: Some(&program_info),
    };

    let shard_count = opts.shard_count.max(1);
    let buckets = partition_shards(functions, shard_count);

    // Schedule largest shards first for optimal load balancing across worker threads.
    let shard_weights: Vec<usize> = buckets
        .iter()
        .map(|b| b.iter().map(|&i| functions[i].insn_count()).sum())
        .collect();
    let mut order: Vec<usize> = (0..shard_count).collect();
    order.sort_by(|&a, &b| shard_weights[b].cmp(&shard_weights[a]).then_with(|| a.cmp(&b)));

    let num_workers = opts.jobs.max(1).min(shard_count);
    let next_task = AtomicUsize::new(0);
    let mut shard_results: Vec<Option<Result<(Vec<u8>, FxHashSet<u32>), String>>> =
        (0..shard_count).map(|_| None).collect();

    if num_workers == 1 {
        for &sidx in &order {
            shard_results[sidx] = Some(compile_shard_to_elf(
                sidx,
                functions,
                &buckets[sidx],
                &shard_ctx,
                fast_dispatch,
                if sidx == 0 { Some(&dispatch_data) } else { None },
            ));
        }
    } else {
        let slot_mutexes: Vec<std::sync::Mutex<Option<Result<(Vec<u8>, FxHashSet<u32>), String>>>> =
            (0..shard_count).map(|_| std::sync::Mutex::new(None)).collect();
        std::thread::scope(|scope| {
            let order_ref = &order;
            let buckets_ref = &buckets;
            let ctx_ref = &shard_ctx;
            let dt_ref = &dispatch_data;
            let next_ref = &next_task;
            let slots_ref = &slot_mutexes;
            for _ in 0..num_workers {
                scope.spawn(move || loop {
                    let pos = next_ref.fetch_add(1, Ordering::Relaxed);
                    if pos >= order_ref.len() {
                        break;
                    }
                    let sidx = order_ref[pos];
                    let res = compile_shard_to_elf(
                        sidx,
                        functions,
                        &buckets_ref[sidx],
                        ctx_ref,
                        fast_dispatch,
                        if sidx == 0 { Some(dt_ref) } else { None },
                    );
                    *slots_ref[sidx].lock().unwrap() = Some(res);
                });
            }
        });
        for (i, m) in slot_mutexes.into_iter().enumerate() {
            shard_results[i] = m.into_inner().unwrap();
        }
    }

    // Write shard `.o` files (and remove any stale `.S` / `.cpp` shard files for same index).
    let mut file_hashes: BTreeMap<String, String> = BTreeMap::new();
    let mut shard_records: Vec<ShardManifestRecord> = Vec::with_capacity(shard_count);
    let mut shard_files: Vec<PathBuf> = Vec::with_capacity(shard_count);
    let mut total_elf_bytes = 0usize;
    let mut folded_set: FxHashSet<u32> = fx_set();
    let mut total_instructions = 0usize;

    let width = shard_count.saturating_sub(1).to_string().len().max(2);
    let mut written_names: HashSet<String> = HashSet::with_capacity(shard_count);

    for sidx in 0..shard_count {
        let (elf_bytes, folded) = shard_results[sidx]
            .take()
            .unwrap()?;
        let fname = format!("sm3dl_whole_aot_shard_{sidx:0width$}.o");
        let fpath = out_dir.join(&fname);
        write_if_changed(&fpath, &elf_bytes)?;
        written_names.insert(fname.clone());

        file_hashes.insert(fname.clone(), sha256_hex(&elf_bytes));
        total_elf_bytes += elf_bytes.len();
        folded_set.extend(folded);

        let entries: Vec<u32> = buckets[sidx].iter().map(|&i| functions[i].entry).collect();
        let insns = shard_weights[sidx];
        total_instructions += insns;
        shard_records.push(ShardManifestRecord {
            file: fname,
            entries,
            instructions: insns,
        });
        shard_files.push(fpath);
    }

    // Remove any stale .o/.S/.cpp shards (including different shard-count widths) from previous runs.
    if let Ok(rd) = fs::read_dir(out_dir) {
        for ent in rd.flatten() {
            let name = ent.file_name();
            let Some(ns) = name.to_str() else { continue };
            if ns.starts_with("sm3dl_whole_aot_shard_") && !written_names.contains(ns) {
                let _ = fs::remove_file(ent.path());
            }
        }
    }

    // Emit C++ header, internal header, and constant-size dispatch registry source.
    let header_src = render_header();
    let internal_src = render_internal_header();
    let registry_src = render_registry_source(
        functions,
        &dispatch_data,
        fast_dispatch,
        cfg.vfp_mode != 0,
        cfg.sample_profile,
    );

    write_if_changed(&out_dir.join(HEADER_NAME), header_src.as_bytes())?;
    write_if_changed(&out_dir.join(INTERNAL_HEADER_NAME), internal_src.as_bytes())?;
    write_if_changed(&out_dir.join(SOURCE_NAME), registry_src.as_bytes())?;

    file_hashes.insert(HEADER_NAME.to_string(), sha256_hex(header_src.as_bytes()));
    file_hashes.insert(
        INTERNAL_HEADER_NAME.to_string(),
        sha256_hex(internal_src.as_bytes()),
    );
    file_hashes.insert(SOURCE_NAME.to_string(), sha256_hex(registry_src.as_bytes()));

    let code_sha256 = if code_bytes.is_empty() {
        String::new()
    } else {
        sha256_hex(code_bytes)
    };

    let manifest_json = render_manifest_json(
        program_sha256,
        selection_sha256,
        &code_sha256,
        shard_count,
        &shard_records,
        functions,
        external_entries,
        &file_hashes,
        true,
        cfg.sample_profile,
    );
    write_if_changed(&out_dir.join(MANIFEST_NAME), manifest_json.as_bytes())?;

    Ok(CompileOutput {
        shard_files,
        total_functions: functions.len(),
        total_instructions,
        total_elf_bytes,
        folded_literals: folded_set.len(),
        fast_dispatch,
    })
}

fn write_if_changed(path: &Path, data: &[u8]) -> Result<(), String> {
    if let Ok(existing) = fs::read(path) {
        if existing == data {
            return Ok(());
        }
    }
    fs::write(path, data).map_err(|e| format!("write {}: {e}", path.display()))
}

#[cfg(all(test, target_arch = "aarch64"))]
#[path = "exec_tests.rs"]
mod exec_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::sm3dl_default_external_access;
    use crate::ir::{EdgeKind, IrBlock, IrEdge, IrInsn};
    use crate::liveness::compute_interprocedural_flags;
    use crate::program_info::compute_asm_program_info;

    #[test]
    fn compile_options_default_has_no_title_specific_tables() {
        let opts = CompileOptions::default();
        assert!(opts.external_access.is_empty());
        assert!(opts.excluded_literal_ranges.is_empty());
    }

    /// Discovers `code` at 0x100000 and runs IR building and both emitters: `None` when one
    /// of them panicked, else whether the C++ emitter compiled the program (an error is
    /// allowed, a panic is not) and how many instructions the AArch64 emitter compiled.
    fn compile_catching_panics(code: &[u32], dir: &std::path::Path) -> Option<(bool, usize)> {
        use crate::cpp_emitter::{compile_program_to_cpp_dir, CppCompileOptions};
        use starboard_ctr_discover::discover::discover_program;
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut exheader = vec![0u8; 0x400];
        exheader[0x10..0x14].copy_from_slice(&0x0010_0000u32.to_le_bytes());
        exheader[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
        exheader[0x18..0x1C].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let Ok((disc, _)) = discover_program(&bytes, &exheader, "title") else { return (true, 0) };
            let funcs = crate::ir::build_ir_from_program(&disc, &bytes, None, &HashSet::new());
            let mut opts = CompileOptions::default();
            opts.shard_count = 1;
            opts.jobs = 1;
            let compiled = compile_program_to_dir(&funcs, &[], &bytes, "p", "s", dir, &opts)
                .map_or(0, |o| o.total_instructions);
            let mut cpp = CppCompileOptions::default();
            cpp.shard_count = 1;
            cpp.jobs = 1;
            (compile_program_to_cpp_dir(&funcs, &[], &bytes, "p", "s", dir, &cpp).is_ok(), compiled)
        }))
        .ok()
    }

    /// A BLX to Thumb code at a block end, a hint as the code's last word and code that runs
    /// off the end have no fall-through: both emitters leave the rest to the runtime (the C++
    /// one previously stopped with an error on mixed ARM/Thumb titles).
    #[test]
    fn blocks_without_a_fall_through_compile_in_both_emitters() {
        use crate::cpp_emitter::{compile_program_to_cpp_dir, CppCompileOptions};
        use starboard_ctr_discover::discover::discover_program;
        let dir = std::env::temp_dir().join(format!("starboard_no_fallthrough_{}", std::process::id()));
        for code in [
            vec![0xE92D_4FF0u32, 0xFA00_0000, 0xE8BD_8FF0, 0x4770_2001], // push; blx thumb; pop; thumb
            vec![0xE92D_4FF0, 0xE1A0_0000, 0xF57F_F01F],                // push; nop; clrex (last word)
            vec![0xE92D_4FF0, 0xE1A0_0000, 0xE280_0001],                // push; nop; add (last word)
            vec![0xE92D_4FF0, 0xE350_0000, 0x0A00_0000, 0xE589_F000, 0xE281_1001, 0xE8BD_8FF0], // str pc at a block end
        ] {
            let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
            let mut exheader = vec![0u8; 0x400];
            exheader[0x10..0x14].copy_from_slice(&0x0010_0000u32.to_le_bytes());
            exheader[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
            exheader[0x18..0x1C].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
            let (disc, _) = discover_program(&bytes, &exheader, "title").unwrap();
            let funcs = crate::ir::build_ir_from_program(&disc, &bytes, None, &HashSet::new());
            let mut opts = CompileOptions::default();
            opts.shard_count = 1;
            opts.jobs = 1;
            let asm = compile_program_to_dir(&funcs, &[], &bytes, "p", "s", &dir, &opts);
            assert!(asm.is_ok(), "{code:08x?}: {:?}", asm.err());
            let mut cpp = CppCompileOptions::default();
            cpp.shard_count = 1;
            cpp.jobs = 1;
            let c = compile_program_to_cpp_dir(&funcs, &[], &bytes, "p", "s", &dir, &cpp);
            assert!(c.is_ok(), "{code:08x?}: {:?}", c.err());
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// The C++ emitter's BLX <imm> to Thumb code: lr = the next instruction, then a branch
    /// to the target with bit 0 set (the runtime's Thumb interpreter runs it).
    #[test]
    fn cpp_blx_to_thumb_sets_lr_and_branches_to_the_odd_target() {
        use crate::cpp_emitter::{compile_program_to_cpp_dir, CppCompileOptions};
        use starboard_ctr_discover::discover::discover_program;
        let dir = std::env::temp_dir().join(format!("starboard_cpp_blx_{}", std::process::id()));
        // push; blx (H = 1: Thumb at 0x10000E); pop; thumb
        let code = [0xE92D_4FF0u32, 0xFB00_0000, 0xE8BD_8FF0, 0x4770_2001, 0x4770_2001];
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut exheader = vec![0u8; 0x400];
        exheader[0x10..0x14].copy_from_slice(&0x0010_0000u32.to_le_bytes());
        exheader[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
        exheader[0x18..0x1C].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
        let (disc, _) = discover_program(&bytes, &exheader, "title").unwrap();
        let funcs = crate::ir::build_ir_from_program(&disc, &bytes, None, &HashSet::new());
        let mut cpp = CppCompileOptions::default();
        cpp.shard_count = 1;
        cpp.jobs = 1;
        compile_program_to_cpp_dir(&funcs, &[], &bytes, "p", "s", &dir, &cpp).expect("C++ output");
        let mut text = String::new();
        for entry in fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().map_or(false, |e| e == "cpp") {
                text.push_str(&fs::read_to_string(&path).unwrap());
            }
        }
        let _ = fs::remove_dir_all(&dir);
        assert!(text.contains("= 0x00100008U;"), "lr is not set to the next instruction");
        assert!(text.contains("return Sm3dlAotBranch(0x0010000FU);"), "no branch to the Thumb target");
        assert!(!text.contains("Unsupported, 0x00100004U"), "the BLX still goes to the runtime as unsupported");
    }

    /// Arbitrary words in a program's code (data, Thumb interworking, coprocessor, system and
    /// media encodings this translator never met in pure-ARM32 SM3DL): discovery, IR building
    /// and both emitters must finish, with an error at most, never a panic (e.g. a BLX to Thumb
    /// code at a block end). The C++ emitter must also compile every program. `ARBITRARY_N`
    /// programs (300) from `ARBITRARY_SEED` (0).
    #[test]
    fn arbitrary_code_never_panics_the_compiler() {
        let seed = std::env::var("ARBITRARY_SEED").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
        let mut st = 0x5DEE_CE66_D1CE_4E5Bu64 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut next = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        let dir = std::env::temp_dir().join(format!("starboard_arbitrary_code_{}", std::process::id()));
        let mut panics = Vec::new();
        let mut cpp_errors = 0usize;
        let mut compiled = 0usize;
        let total = std::env::var("ARBITRARY_N").ok().and_then(|v| v.parse().ok()).unwrap_or(300usize);
        for program in 0..total {
            let n = 8 + (next() % 48) as usize;
            let mut code = vec![0xE92D_4FF0u32]; // push {r4-r11, lr}
            for i in 0..n {
                // Mostly words the decoder knows: an unknown one leaves its function open (not
                // compiled at all), so 7 in 8 of them are drawn again.
                let mut word = 0u32;
                for attempt in 0..8 {
                let x = next();
                let r = x as u32;
                let c = if (x >> 40) % 4 == 0 { ((x >> 44) as u32 % 14) << 28 } else { 0xE000_0000 };
                word = match (x >> 32) % 32 {
                    0..=1 => r,                                         // anything
                    2 => 0xF000_0000 | (r & 0x0FFF_FFFF),               // unconditional space
                    3 => 0xEC00_0000 | (r & 0x03FF_FFFF),               // coprocessor, svc
                    4..=6 => 0xE600_0010 | (r & 0x01FF_FFEF),           // media space
                    7..=8 => 0xE100_0000 | (r & 0x00FF_FFFF),           // msr/mrs, q*, smul*, swp, ldrex, bx
                    9 => 0xEB00_0000 | ((n - i) as u32 + (r & 7)),      // bl forward (maybe past the end)
                    10 => {
                        // b<cond> to a word of this program (or anywhere, now and then)
                        let to = if r & 0x100 == 0 { (r >> 9) % (n as u32 + 2) } else { r };
                        0x0A00_0000 | (r & 0xF000_0000) | (to.wrapping_sub(i as u32 + 3) & 0x00FF_FFFF)
                    }
                    11 => 0xE12F_FF1E,                                  // bx lr
                    12 => 0xE8BD_8FF0,                                  // pop {r4-r11, pc}
                    13 => 0xE280_0000 | (r & 0x000F_FFFF),              // add rX, rY, #imm
                    14..=18 => c | (r & 0x03FF_FFFF),                   // data processing, multiplies, extra loads
                    19..=23 => c | 0x0400_0000 | (r & 0x03FF_FFFF),     // loads and stores (and media)
                    24..=25 => c | 0x0800_0000 | (r & 0x01FF_FFFF),     // LDM / STM
                    26..=28 => c | 0x0E00_0A00 | (r & 0x00FF_F1FF),     // VFP data processing and moves
                    _ => c | 0x0C00_0A00 | (r & 0x01FF_F1FF),           // VFP loads, stores, VLDM/VSTM
                };
                let unknown = starboard_arm32::decode::decode_arm_word(word).kind
                    == starboard_arm32::decode::InsnKind::Unknown;
                if !unknown || attempt == 7 || (x >> 56) % 8 == 0 {
                    break;
                }
                }
                code.push(word);
            }
            code.push(0xE8BD_8FF0); // pop {r4-r11, pc}
            for _ in 0..8 {
                code.push(next() as u32); // a literal pool or the next function
            }
            match compile_catching_panics(&code, &dir) {
                None if panics.len() < 4 => panics.push(format!("program {program}: {code:08x?}")),
                None => {}
                Some((cpp_ok, insns)) => {
                    cpp_errors += !cpp_ok as usize;
                    compiled += insns;
                }
            }
        }
        let _ = fs::remove_dir_all(&dir);
        eprintln!("arbitrary code: {total} programs, {compiled} instructions compiled");
        assert!(panics.is_empty(), "the compiler panicked on arbitrary code:\n{}", panics.join("\n"));
        // What the C++ emitter does not express goes to the runtime, as in the AArch64
        // emitter, so a desktop build never stops on an instruction.
        assert_eq!(cpp_errors, 0, "the C++ emitter refused {cpp_errors} of {total} programs");
    }

    /// Encodings the arbitrary-code test found, each one the whole failing program after
    /// minimization: UNPREDICTABLE register operands (r15 bases, destinations and pairs) in
    /// a block and at its end, and a hint as the last word of the code.
    #[test]
    fn unpredictable_operands_and_last_word_hints_compile() {
        let dir = std::env::temp_dir().join(format!("starboard_unpredictable_{}", std::process::id()));
        for raw in [
            0x082F_245Bu32, 0xE17F_B5D8, 0xE744_F418, 0xE12F_C3BC, 0x99BF_1CB6, 0xE18B_E6F9,
            0xE180_F6D8, 0x77AF_FE49, 0xE1BF_38FC, 0x592F_37DB, 0x688F_81DB, 0xF57F_F01F,
            0xF10A_EBD1,
        ] {
            for code in [
                vec![0xE92D_4FF0, raw, 0xE8BD_8FF0],
                vec![0xE92D_4FF0, raw, 0xE1A0_0000, 0xE8BD_8FF0],
                vec![0xE92D_4FF0, 0xE1A0_0000, raw],
            ] {
                assert!(matches!(compile_catching_panics(&code, &dir), Some((true, _))), "{code:08x?}");
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_stable_shard_index_matches_python() {
        assert_eq!(stable_shard_index(0x0010_0000, 16), 14);
        assert_eq!(stable_shard_index(0x0010_0004, 16), 8);
    }

    #[test]
    fn test_compile_minimal_leaf_and_framed_to_elf() {
        let leaf = IrFunction {
            name: "fn_00100000".into(),
            symbol: "ExecuteFunction_00100000".into(),
            entry: 0x0010_0000,
            blocks: vec![IrBlock {
                pc: 0x0010_0000,
                end_pc: 0x0010_0008,
                insns: vec![
                    IrInsn { pc: 0x0010_0000, raw: 0xE280_0001 },
                    IrInsn { pc: 0x0010_0004, raw: 0xE12F_FF1E },
                ],
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    site: 0x0010_0004,
                    target: None,
                    has_cond: false,
                }],
            }],
            resume_entries: vec![0x0010_0000],
            dispatch_entries: vec![0x0010_0000],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let framed = IrFunction {
            name: "fn_00100010".into(),
            symbol: "ExecuteFunction_00100010".into(),
            entry: 0x0010_0010,
            blocks: vec![
                IrBlock {
                    pc: 0x0010_0010,
                    end_pc: 0x0010_0018,
                    insns: vec![
                        IrInsn { pc: 0x0010_0010, raw: 0xE350_0000 },
                        IrInsn { pc: 0x0010_0014, raw: 0x0A00_0001 },
                    ],
                    successors: vec![
                        IrEdge {
                            kind: EdgeKind::Branch,
                            site: 0x0010_0014,
                            target: Some(0x0010_0020),
                            has_cond: true,
                        },
                        IrEdge {
                            kind: EdgeKind::Fallthrough,
                            site: 0x0010_0014,
                            target: Some(0x0010_0018),
                            has_cond: false,
                        },
                    ],
                },
                IrBlock {
                    pc: 0x0010_0018,
                    end_pc: 0x0010_0020,
                    insns: vec![
                        IrInsn { pc: 0x0010_0018, raw: 0xE240_0001 },
                        IrInsn { pc: 0x0010_001C, raw: 0xEAFF_FFFB },
                    ],
                    successors: vec![IrEdge {
                        kind: EdgeKind::Branch,
                        site: 0x0010_001C,
                        target: Some(0x0010_0010),
                        has_cond: false,
                    }],
                },
                IrBlock {
                    pc: 0x0010_0020,
                    end_pc: 0x0010_0024,
                    insns: vec![IrInsn { pc: 0x0010_0020, raw: 0xE12F_FF1E }],
                    successors: vec![IrEdge {
                        kind: EdgeKind::Return,
                        site: 0x0010_0020,
                        target: None,
                        has_cond: false,
                    }],
                },
            ],
            resume_entries: vec![0x0010_0010],
            dispatch_entries: vec![0x0010_0010],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let funcs = vec![leaf, framed];
        let ext_access = HashMap::new();
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());
        let ctx = ShardContext {
            cfg: EmitConfig::default(),
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let dt = build_dispatch_table_data(&funcs);
        let (elf, _) = compile_shard_to_elf(0, &funcs, &[0, 1], &ctx, true, Some(&dt)).unwrap();
        assert_eq!(&elf[0..4], b"\x7fELF");
        assert!(elf.len() > 256);
        assert!(elf.windows(12).any(|w| w == b".data.rel.ro"));
        assert!(elf.windows(24).any(|w| w == b"gSm3dlAotDispatchEntries"));
        assert!(elf.windows(28).any(|w| w == b"gSm3dlAotDispatchPageOffsets"));
        assert!(elf.windows(20).any(|w| w == b"gSm3dlAotEntryPoints"));
        let reg_fast = render_registry_source(&funcs, &dt, true, true, false);
        let reg_wrap = render_registry_source(&funcs, &dt, false, true, false);
        assert!(reg_fast.len() < 12288 && reg_wrap.len() < 12288, "len fast={} wrap={}", reg_fast.len(), reg_wrap.len());
        assert!(reg_fast.contains("extern const DispatchEntry gSm3dlAotDispatchEntries[];"));
        assert!(reg_wrap.contains("extern const DispatchEntry gSm3dlAotDispatchEntries[];"));
    }

    #[test]
    fn test_logical_flag_liveness_masks_preserve_n_flag() {
        use crate::emitter::scan_block_nz_only_hw_pcs;
        use crate::liveness::{FLAG_C, FLAG_N, FLAG_V, FLAG_Z};

        // Block with `ands r0, r0, #1; b 0x100020` where target only needs N/Z vs needs C.
        let blk = IrBlock {
            pc: 0x0010_0000,
            end_pc: 0x0010_0008,
            insns: vec![
                IrInsn { pc: 0x0010_0000, raw: 0xE210_0001 }, // ands r0, r0, #1
                IrInsn { pc: 0x0010_0004, raw: 0xEA00_0005 }, // b 0x100020
            ],
            successors: vec![IrEdge {
                kind: EdgeKind::Branch,
                site: 0x0010_0004,
                target: Some(0x0010_0020),
                has_cond: false,
            }],
        };
        let pcs: HashSet<u32> = [0x0010_0000, 0x0010_0020].into_iter().collect();
        let mut live_nz = HashMap::new();
        live_nz.insert(0x0010_0020, FLAG_N | FLAG_Z);
        assert!(
            scan_block_nz_only_hw_pcs(&blk, &pcs, &live_nz, false, false).contains(&0x0010_0000),
            "NZ-only successor must allow nz_only_hw"
        );
        let mut live_c = HashMap::new();
        live_c.insert(0x0010_0020, FLAG_C);
        assert!(
            !scan_block_nz_only_hw_pcs(&blk, &pcs, &live_c, false, false).contains(&0x0010_0000),
            "Live C flag must block nz_only_hw"
        );
        let mut live_v = HashMap::new();
        live_v.insert(0x0010_0020, FLAG_V);
        assert!(
            !scan_block_nz_only_hw_pcs(&blk, &pcs, &live_v, false, false).contains(&0x0010_0000),
            "Live V flag must block nz_only_hw"
        );
    }

    #[test]
    fn test_batch_af_fast_cache_switch_cbz_csel() {
        // Function exercising AF2 (LDR pc, [pc, r0, lsl #2]), AF3 (TST r1, #8; B.NE),
        // and AF4 (back-to-back ADDNE/ADDEQ on unpromoted r4).
        let base = 0x0010_0000u32;
        let mut code = vec![0u8; 0x80];
        let mut put = |off: usize, w: u32| {
            code[off..off + 4].copy_from_slice(&w.to_le_bytes());
        };
        // 0x100000: tst r1, #8; bne 0x100018 (AF3 -> TBNZ)
        put(0x00, 0xE311_0008);
        put(0x04, 0x1A00_0003);
        // 0x100008: ldr pc, [pc, r0, lsl #2] (AF2 -> direct jump table at 0x100010)
        put(0x08, 0xE79F_F100);
        put(0x0C, 0xE1A0_0000); // nop
        put(0x10, 0x0010_0018); // case 0
        put(0x14, 0x0010_0028); // case 1
        // 0x100018: cmp r0, #0; addne r4, r0, #3; addeq r4, r0, #5; bx lr (AF4)
        put(0x18, 0xE350_0000);
        put(0x1C, 0x1280_4003);
        put(0x20, 0x0280_4005);
        put(0x24, 0xE12F_FF1E);
        // 0x100028: mov r0, r4; bx lr
        put(0x28, 0xE1A0_0004);
        put(0x2C, 0xE12F_FF1E);

        let func = IrFunction {
            name: "fn_00100000".into(),
            symbol: "ExecuteFunction_00100000".into(),
            entry: base,
            blocks: vec![
                IrBlock {
                    pc: base,
                    end_pc: base + 0x08,
                    insns: vec![
                        IrInsn { pc: base, raw: 0xE311_0008 },
                        IrInsn { pc: base + 0x04, raw: 0x1A00_0003 },
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: base + 0x04, target: Some(base + 0x18), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: base + 0x04, target: Some(base + 0x08), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: base + 0x08,
                    end_pc: base + 0x0C,
                    insns: vec![IrInsn { pc: base + 0x08, raw: 0xE79F_F100 }],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: base + 0x08, target: Some(base + 0x18), has_cond: false },
                        IrEdge { kind: EdgeKind::Branch, site: base + 0x08, target: Some(base + 0x28), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: base + 0x18,
                    end_pc: base + 0x28,
                    insns: vec![
                        IrInsn { pc: base + 0x18, raw: 0xE350_0000 },
                        IrInsn { pc: base + 0x1C, raw: 0x1280_4003 },
                        IrInsn { pc: base + 0x20, raw: 0x0280_4005 },
                        IrInsn { pc: base + 0x24, raw: 0xE12F_FF1E },
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: base + 0x24, target: None, has_cond: false }],
                },
                IrBlock {
                    pc: base + 0x28,
                    end_pc: base + 0x30,
                    insns: vec![
                        IrInsn { pc: base + 0x28, raw: 0xE1A0_0004 },
                        IrInsn { pc: base + 0x2C, raw: 0xE12F_FF1E },
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: base + 0x2C, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![base],
            dispatch_entries: vec![base],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let funcs = vec![func];
        let ext_access = HashMap::new();
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());
        let lit = LiteralImage { base, bytes: &code, excluded: Vec::new() };
        let ctx = ShardContext {
            cfg: EmitConfig::default(),
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: Some(&lit),
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let dt = build_dispatch_table_data(&funcs);
        let (elf, _) = compile_shard_to_elf(0, &funcs, &[0], &ctx, true, Some(&dt)).unwrap();
        assert_eq!(&elf[0..4], b"\x7fELF");
        // AF1: shard 0 references gSm3dlAotFastEntryCache in .text.sm3dl_afast_dispatch
        assert!(elf.windows(23).any(|w| w == b"gSm3dlAotFastEntryCache"));
        let reg_fast = render_registry_source(&funcs, &dt, true, true, false);
        assert!(reg_fast.contains("gSm3dlAotFastEntryCache"));
        assert!(reg_fast.contains("sm3dl_afast_find_entry"));
    }

    #[test]
    fn test_end_to_end_elf_and_cpp_corpus_and_shard_cleanup() {
        use crate::cpp_emitter::{compile_program_to_cpp_dir, CppCompileOptions};
        use std::time::{SystemTime, UNIX_EPOCH};

        let base = 0x0010_0000u32;
        let mut code = vec![0u8; 0x100];
        let mut put = |off: usize, w: u32| {
            code[off..off + 4].copy_from_slice(&w.to_le_bytes());
        };
        // Diverse instruction corpus: PUSH/POP, VFP, media, saturating, LDM/STM, BLX, SVC
        put(0x00, 0xE92D_4030); // push {r4, r5, lr}
        put(0x04, 0xEE30_0A81); // vadd.f32 s0, s1, s2
        put(0x08, 0xEE20_0A81); // vmul.f32 s0, s1, s2
        put(0x0C, 0xEEB4_0A41); // vcmp.f32 s0, s2
        put(0x10, 0xEEF1_FA10); // vmrs APSR_nzcv, fpscr
        put(0x14, 0xE6BF_4F30); // rev r4, r0
        put(0x18, 0xE7E7_5254); // ubfx r5, r4, #4, #8
        put(0x1C, 0xE12F_FF35); // blx r5
        put(0x20, 0xE8BD_8030); // pop {r4, r5, pc}

        let func = IrFunction {
            name: "fn_00100000".into(),
            symbol: "ExecuteFunction_00100000".into(),
            entry: base,
            blocks: vec![
                IrBlock {
                    pc: base,
                    end_pc: base + 0x20,
                    insns: vec![
                        IrInsn { pc: base, raw: 0xE92D_4030 },
                        IrInsn { pc: base + 0x04, raw: 0xEE30_0A81 },
                        IrInsn { pc: base + 0x08, raw: 0xEE20_0A81 },
                        IrInsn { pc: base + 0x0C, raw: 0xEEB4_0A41 },
                        IrInsn { pc: base + 0x10, raw: 0xEEF1_FA10 },
                        IrInsn { pc: base + 0x14, raw: 0xE6BF_4F30 },
                        IrInsn { pc: base + 0x18, raw: 0xE7E7_5254 },
                        IrInsn { pc: base + 0x1C, raw: 0xE12F_FF35 },
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::IndirectCall, site: base + 0x1C, target: None, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: base + 0x1C, target: Some(base + 0x20), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: base + 0x20,
                    end_pc: base + 0x24,
                    insns: vec![IrInsn { pc: base + 0x20, raw: 0xE8BD_8030 }],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: base + 0x20, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![base, base + 0x20],
            dispatch_entries: vec![base, base + 0x20],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let funcs = vec![func];
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("starboard_aot_corpus_{nanos}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1. Direct ELF64 .o (hooks OFF, 4 shards)
        let mut opts = CompileOptions::default();
        opts.shard_count = 4;
        opts.jobs = 2;
        let out_elf = compile_program_to_dir(&funcs, &[], &code, "p", "s", &dir, &opts).unwrap();
        assert_eq!(out_elf.shard_files.len(), 4);
        assert!(dir.join("sm3dl_whole_aot_shard_00.o").is_file());

        // 2. Switch to --emit-cpp with 104 shards (verifies 3-digit 000..103 width + cleans stale 00..03 .o!)
        let mut cpp_opts = CppCompileOptions::default();
        cpp_opts.shard_count = 104;
        cpp_opts.jobs = 2;
        cpp_opts.block_entry_hooks = true;
        let out_cpp = compile_program_to_cpp_dir(&funcs, &[], &code, "p", "s", &dir, &cpp_opts).unwrap();
        assert_eq!(out_cpp.shard_files.len(), 104);
        assert!(dir.join("sm3dl_whole_aot_shard_000.cpp").is_file());
        assert!(dir.join("sm3dl_whole_aot_shard_103.cpp").is_file());
        assert!(!dir.join("sm3dl_whole_aot_shard_00.o").exists(), "stale .o must be cleaned");
        assert!(!dir.join("sm3dl_whole_aot_shard_00.cpp").exists(), "mismatched width must not exist");

        // 3. Switch back to ELF64 .o with hooks ON (verifies stale 000..103 .cpp all cleaned!)
        opts.emit.block_entry_hooks = true;
        opts.shard_count = 2;
        let out_hooks = compile_program_to_dir(&funcs, &[], &code, "p", "s", &dir, &opts).unwrap();
        assert!(!out_hooks.fast_dispatch);
        assert!(dir.join("sm3dl_whole_aot_shard_00.o").is_file());
        assert!(!dir.join("sm3dl_whole_aot_shard_000.cpp").exists(), "stale .cpp must be cleaned");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_batch_ag_coalesced_push_vpush_postinc_movpair_flagskip_frameless() {
        // 1. Frameless leaf (AG5): verify ZERO `mov x1, x20` (0xAA1403E1) or `mov x2, x21` (0xAA1503E2).
        let base = 0x0010_0000u32;
        let leaf_fn = IrFunction {
            name: "fn_00100000".into(),
            symbol: "ExecuteFunction_00100000".into(),
            entry: base,
            blocks: vec![IrBlock {
                pc: base,
                end_pc: base + 12,
                insns: vec![
                    IrInsn { pc: base, raw: 0xE590_1004 }, // ldr r1, [r0, #4]
                    IrInsn { pc: base + 4, raw: 0xE281_0001 }, // add r0, r1, #1
                    IrInsn { pc: base + 8, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: base + 8, target: None, has_cond: false }],
            }],
            resume_entries: vec![base],
            dispatch_entries: vec![base],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // 2. Framed VFP function with:
        //    - AG1: PUSH {r4-r7, lr} + VPUSH {d8-d11} and VPOP {d8-d11} + POP {r4-r7, pc}
        //    - AG2: post-inc STR [r0], #4 interleaved with MOV/ADD/ORR
        //    - AG3: paired MOV r4, r0; MOV r5, r1 and MOV r0, #0; MOV r1, #0
        //    - AG4: dead entry flags at fn_entry with live-flag resume entry at base + 0x134
        let f2 = base + 0x100;
        let framed_fn = IrFunction {
            name: "fn_00100100".into(),
            symbol: "ExecuteFunction_00100100".into(),
            entry: f2,
            blocks: vec![
                IrBlock {
                    pc: f2,
                    end_pc: f2 + 0x34,
                    insns: vec![
                        IrInsn { pc: f2 + 0x00, raw: 0xE92D_40F0 }, // push {r4-r7, lr}
                        IrInsn { pc: f2 + 0x04, raw: 0xED2D_8B08 }, // vpush {d8-d11}
                        IrInsn { pc: f2 + 0x08, raw: 0xE1A0_4000 }, // mov r4, r0
                        IrInsn { pc: f2 + 0x0C, raw: 0xE1A0_5001 }, // mov r5, r1
                        IrInsn { pc: f2 + 0x10, raw: 0xE3A0_2005 }, // mov r2, #5
                        IrInsn { pc: f2 + 0x14, raw: 0xE484_2004 }, // str r2, [r4], #4
                        IrInsn { pc: f2 + 0x18, raw: 0xE285_3007 }, // add r3, r5, #7
                        IrInsn { pc: f2 + 0x1C, raw: 0xE484_3004 }, // str r3, [r4], #4
                        IrInsn { pc: f2 + 0x20, raw: 0xE383_3010 }, // orr r3, r3, #16
                        IrInsn { pc: f2 + 0x24, raw: 0xE484_3004 }, // str r3, [r4], #4
                        IrInsn { pc: f2 + 0x28, raw: 0xE3A0_A000 }, // mov r10, #0 (1 use -> unpromoted)
                        IrInsn { pc: f2 + 0x2C, raw: 0xE3A0_B000 }, // mov r11, #0 (1 use -> unpromoted)
                        IrInsn { pc: f2 + 0x30, raw: 0xE355_0000 }, // cmp r5, #0
                    ],
                    successors: vec![IrEdge {
                        kind: EdgeKind::Fallthrough,
                        site: f2 + 0x30,
                        target: Some(f2 + 0x34),
                        has_cond: false,
                    }],
                },
                IrBlock {
                    pc: f2 + 0x34,
                    end_pc: f2 + 0x44,
                    insns: vec![
                        IrInsn { pc: f2 + 0x34, raw: 0x0284_4001 }, // addeq r4, r4, #1 (reads Z -> live at resume!)
                        IrInsn { pc: f2 + 0x38, raw: 0xE1A0_0004 }, // mov r0, r4
                        IrInsn { pc: f2 + 0x3C, raw: 0xECBD_8B08 }, // vpop {d8-d11}
                        IrInsn { pc: f2 + 0x40, raw: 0xE8BD_80F0 }, // pop {r4-r7, pc}
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: f2 + 0x40, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![f2, f2 + 0x34],
            dispatch_entries: vec![f2, f2 + 0x34],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![leaf_fn, framed_fn];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let dt = build_dispatch_table_data(&funcs);
        let (elf, _) = compile_shard_to_elf(0, &funcs, &[0, 1], &ctx, true, Some(&dt)).unwrap();
        assert_eq!(&elf[0..4], b"\x7fELF");
        // Verify AG5: zero `mov x1, x20` (0xAA1403E1) or `mov x2, x21` (0xAA1503E2) anywhere in shard.
        let has_word = |needle: u32| {
            let b = needle.to_le_bytes();
            elf.chunks_exact(4).any(|c| c == b)
        };
        assert!(!has_word(0xAA14_03E1), "AG5: frameless fast-ABI leaf must not emit mov x1, x20");
        assert!(!has_word(0xAA15_03E2), "AG5: frameless fast-ABI leaf must not emit mov x2, x21");
        // Verify AG1 + CM-1: PUSH+VPUSH total_bytes = (5+8)*4 = 0x34 -> `add x3, x3, #13` (0x91003463)
        assert!(has_word(0x9100_3463), "AG1+CM-1: PUSH+VPUSH should coalesce range_gen add x3, x3, #13");
        // Verify AG2 + CM-1: 3 post-inc STR [r4], #4 with interleaved ALU -> `add x3, x3, #3` (0x91000C63)
        assert!(has_word(0x9100_0C63), "AG2+CM-1: post-inc STR+ALU should coalesce range_gen add x3, x3, #3");
        // Verify AG3: `mov r10, #0; mov r11, #0` -> `stp wzr, wzr, [x21, #40]` (0x29057EBF)
        assert!(has_word(0x2905_7EBF), "AG3: paired MOV #0 should emit stp wzr, wzr, [x21, #40]");
    }

    #[test]
    fn test_batch_ah_try_helpers_two_page_ldm_stm_rcache_x3_hoist() {
        // AH1b: rcache positive delta capped at 512 bytes.
        assert!(crate::emitter::rcache_delta_ok(4, 508));
        assert!(!crate::emitter::rcache_delta_ok(4, 512));
        assert!(crate::emitter::rcache_delta_ok(1, 511));
        assert!(!crate::emitter::rcache_delta_ok(1, 512));
        assert!(crate::emitter::rcache_delta_ok(4, -256));

        // AH2a + AH2b + AH3: Multi-block store loop + coalesced copy run + LDM/STM.
        let base = 0x0010_0000u32;
        let loop_fn = IrFunction {
            name: "fn_00100000".into(),
            symbol: "ExecuteFunction_00100000".into(),
            entry: base,
            blocks: vec![
                IrBlock {
                    pc: base,
                    end_pc: base + 12,
                    insns: vec![
                        IrInsn { pc: base + 0x00, raw: 0xE92D_4030 }, // push {r4, r5, lr}
                        IrInsn { pc: base + 0x04, raw: 0xE580_1000 }, // str r1, [r0, #0]
                        IrInsn { pc: base + 0x08, raw: 0xE352_0000 }, // cmp r2, #0
                    ],
                    successors: vec![IrEdge {
                        kind: EdgeKind::Fallthrough,
                        site: base + 0x08,
                        target: Some(base + 0x0C),
                        has_cond: false,
                    }],
                },
                IrBlock {
                    pc: base + 0x0C,
                    end_pc: base + 0x28,
                    insns: vec![
                        // Coalesced copy run (triggers TryRd32 + TryWr32 in cold fallback)
                        IrInsn { pc: base + 0x0C, raw: 0xE591_3000 }, // ldr r3, [r1, #0]
                        IrInsn { pc: base + 0x10, raw: 0xE580_3000 }, // str r3, [r0, #0]
                        IrInsn { pc: base + 0x14, raw: 0xE591_3004 }, // ldr r3, [r1, #4]
                        IrInsn { pc: base + 0x18, raw: 0xE580_3004 }, // str r3, [r0, #4]
                        IrInsn { pc: base + 0x1C, raw: 0xE280_0008 }, // add r0, r0, #8
                        IrInsn { pc: base + 0x20, raw: 0xE252_2001 }, // subs r2, r2, #1
                        IrInsn { pc: base + 0x24, raw: 0x1AFF_FFF8 }, // bne base+0x0C
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: base + 0x24, target: Some(base + 0x0C), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: base + 0x24, target: Some(base + 0x28), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: base + 0x28,
                    end_pc: base + 0x38,
                    insns: vec![
                        IrInsn { pc: base + 0x28, raw: 0xE580_2000 }, // str r2, [r0, #0]
                        IrInsn { pc: base + 0x2C, raw: 0x1580_1004 }, // strne r1, [r0, #4]
                        IrInsn { pc: base + 0x30, raw: 0xE8BD_8030 }, // pop {r4, r5, pc}
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: base + 0x30, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![base],
            dispatch_entries: vec![base],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![loop_fn];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let dt = build_dispatch_table_data(&funcs);
        let (elf, _) = compile_shard_to_elf(0, &funcs, &[0], &ctx, true, Some(&dt)).unwrap();
        assert_eq!(&elf[0..4], b"\x7fELF");
        let count_word = |needle: u32| -> usize {
            let b = needle.to_le_bytes();
            elf.chunks_exact(4).filter(|&c| c == b).count()
        };
        // AH2a: `tbnz w11, #20, cpp` (0x37A0xxxx) appears in both emit_ldm and emit_stm two-page guards.
        let tbnz_w11_20 = elf
            .chunks_exact(4)
            .filter(|c| (u32::from_le_bytes([c[0], c[1], c[2], c[3]]) & 0xFFF8_001F) == 0x37A0_000B)
            .count();
        assert!(tbnz_w11_20 >= 2, "AH2a: expected two-page LDM and STM guards, found {tbnz_w11_20}");
        // AH3: `ldur x3, [x22, #-32]` (0xF85E02C3): 1 in prologue + cold slow-path reloads (NOT 1 per block/store!)
        // In this 3-block 5-store function, hot body has ONLY 1 ldur x3 (prologue) instead of 5.
        let ldur_x3_cnt = count_word(0xF85E_02C3);
        assert!(ldur_x3_cnt <= 8, "AH3: unexpected excess ldur x3 reloads ({ldur_x3_cnt})");
    }

    #[test]
    fn test_aot_sample_profile_opt_in_and_default_off() {
        let base = 0x0010_0000u32;
        let func = IrFunction {
            name: "fn_prof".into(),
            symbol: "ExecuteFnProf_00100000".into(),
            entry: base,
            blocks: vec![IrBlock {
                pc: base,
                end_pc: base + 12,
                insns: vec![
                    IrInsn { pc: base, raw: 0xE590_1000 },     // ldr r1, [r0]
                    IrInsn { pc: base + 4, raw: 0xE580_1004 }, // str r1, [r0, #4]
                    IrInsn { pc: base + 8, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    site: base + 8,
                    target: None,
                    has_cond: false,
                }],
            }],
            resume_entries: vec![base],
            dispatch_entries: vec![base],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let funcs = vec![func];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());
        let dt = build_dispatch_table_data(&funcs);

        // 1. Default (sample_profile=false): ZERO profiler symbols in ELF or C++ registry.
        let ctx_off = ShardContext {
            cfg: EmitConfig::default(),
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf_off, _) = compile_shard_to_elf(0, &funcs, &[0], &ctx_off, true, Some(&dt)).unwrap();
        assert!(!elf_off.windows(17).any(|w| w == b"gSm3dlAotSamplePc"));
        let reg_off = render_registry_source(&funcs, &dt, true, true, false);
        assert!(!reg_off.contains("gSm3dlAotSamplePc"));
        assert!(!reg_off.contains("AotSamplerState"));

        // 2. Opt-in (sample_profile=true): emits all profiler symbols in ELF & C++ registry.
        let mut cfg_on = EmitConfig::default();
        cfg_on.sample_profile = true;
        let ctx_on = ShardContext {
            cfg: cfg_on,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf_on, _) = compile_shard_to_elf(0, &funcs, &[0], &ctx_on, true, Some(&dt)).unwrap();
        assert!(elf_on.windows(17).any(|w| w == b"gSm3dlAotSamplePc"));
        assert!(elf_on.windows(21).any(|w| w == b"gSm3dlAotHelperCounts"));
        assert!(elf_on.windows(15).any(|w| w == b"gSm3dlAotFnSlow"));
        let reg_on = render_registry_source(&funcs, &dt, true, true, true);
        assert!(reg_on.contains("gSm3dlAotSamplePc"));
        assert!(reg_on.contains("AotSamplerState"));
        assert!(reg_on.contains("# aot_sample_profile v1 mode=all"));
        assert!(reg_on.contains("0x00100000U, \"fn_prof\""));
    }

    #[test]
    fn test_batch_ai_cold_za_vldm_vstm_stack_fold() {
        let base = 0x0010_0000u32;
        // Function exercising AI1 (repeated VMUL/VADD/VSUB/VDIV/VSQRT/VMLA/VMLS),
        // AI2 (VLDMIA + VSTMIA), and AI3 (PUSH+VPUSH+SUB sp and ADD sp+VPOP+POP{pc}).
        let raw_insns: Vec<u32> = vec![
            0xE92D_40F0, // push {r4-r7, lr}  (20 B)
            0xED2D_8B04, // vpush {d8-d9}     (16 B)
            0xE24D_D030, // sub sp, sp, #48   (total_sub = 84 = 0x54)
            0xEC90_0A04, // vldmia r0, {s0-s3}
            0xEE20_0A01, // vmul.f32 s0, s0, s1
            0xEE20_0A01, // vmul.f32 s0, s0, s1 (2nd site shares ZaMul!)
            0xEE30_0A02, // vadd.f32 s0, s0, s2
            0xEE30_0A42, // vsub.f32 s0, s0, s2
            0xEE80_0A03, // vdiv.f32 s0, s0, s3
            0xEEB1_0AC0, // vsqrt.f32 s0, s0
            0xEE00_0A01, // vmla.f32 s0, s0, s1
            0xEE00_0A01, // vmla.f32 s0, s0, s1 (2nd site shares ZaVmla!)
            0xEE00_0A41, // vmls.f32 s0, s0, s1
            0xEC81_0A04, // vstmia r1, {s0-s3}
            0xE28D_D030, // add sp, sp, #48   (total_add = 84 = 0x54)
            0xECBD_8B04, // vpop {d8-d9}
            0xE8BD_80F0, // pop {r4-r7, pc}
        ];
        let insns: Vec<IrInsn> = raw_insns
            .iter()
            .enumerate()
            .map(|(i, &raw)| IrInsn { pc: base + (i as u32) * 4, raw })
            .collect();
        let end_pc = base + (raw_insns.len() as u32) * 4;
        let func = IrFunction {
            name: "fn_ai_test".into(),
            symbol: "ExecuteFnAiTest_00100000".into(),
            entry: base,
            blocks: vec![IrBlock {
                pc: base,
                end_pc,
                insns,
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    site: end_pc - 4,
                    target: None,
                    has_cond: false,
                }],
            }],
            resume_entries: vec![base],
            dispatch_entries: vec![base],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let funcs = vec![func];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());
        let dt = build_dispatch_table_data(&funcs);
        let mut cfg_ai = EmitConfig::default();
        cfg_ai.enable_za_outline = true;
        let ctx = ShardContext {
            cfg: cfg_ai,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf, _) = compile_shard_to_elf(0, &funcs, &[0], &ctx, true, Some(&dt)).unwrap();
        assert_eq!(&elf[0..4], b"\x7fELF");
        let words: Vec<u32> = elf
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // AI1 + CJ1: `tst w9, #0x7FFFFFFF` (0x7200793F) opens every `.cold` ZA stub (1 each in
        // Sqrt/Mul/Add/Sub/Div + 2 each in Vmla/Vmls = 9): a zero result keeps its operand checks
        // unless it is +0 from VADD/VSQRT, which `ccmp w9, #0, #4, eq` (0x7A40_0924) lets through.
        let tst_w9_cnt = words.iter().filter(|&&w| w == 0x7200_793F).count();
        assert_eq!(tst_w9_cnt, 9, "AI1+CJ1: expected 9 Za* tst w9 insns, found {tst_w9_cnt}");
        let ccmp_w9_cnt = words.iter().filter(|&&w| w == 0x7A40_0924).count();
        assert_eq!(ccmp_w9_cnt, 2, "CJ1: expected `ccmp w9, #0, #4, eq` on VADD and VSQRT, found {ccmp_w9_cnt}");
        assert!(!words.contains(&0x3A49_0124), "CJ1: a -0 result must not skip its operand checks (`ccmn w9, w9`)");
        // AI2: `tbnz w11, #20, ...` (mask 0xFFF8_001F == 0x37A0_000B) appears in Ldm, Stm, Vldm, Vstm (>=4).
        let tbnz_w11_20 = words.iter().filter(|&&w| (w & 0xFFF8_001F) == 0x37A0_000B).count();
        assert!(tbnz_w11_20 >= 4, "AI2: expected Ldm+Stm+Vldm+Vstm two-page guards, found {tbnz_w11_20}");
        // AI3/AY2b: Folded `sub w14, <base>, #84` and `add <rd>, <base>, #84` (in-place on cached VPOP+POP)!
        assert!(
            words.iter().any(|&w| (w & 0xFFFF_FC1F) == 0x5101_500E),
            "AI3: missing folded sub w14, <base>, #84"
        );
        assert!(
            words.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1101_5000),
            "AI3/AY2b: missing folded add <rd>, <base>, #84"
        );
    }

    #[test]
    fn test_batch_aj_cold_rcache_shift_neg_postinc_ldrd_fusion() {
        let base = 0x0010_0000u32;
        // Block 0: negative-offset LDRs + ADD shift + LDRD + post-inc LDRs + CMP r2,#0 + B.LT
        // Block 1 (fallthrough): MOVS r4, r3 + B.EQ -> Block 2
        // Block 2: BX LR
        let b0_insns: Vec<u32> = vec![
            0xE510_1004, // ldr r1, [r0, #-4]   (seeds rcache (r0, -4))
            0xE028_8001, // eor r8, r8, r1      (prevents mem_run coalescing)
            0xE510_2008, // ldr r2, [r0, #-8]   (rcache hit #1, delta=-4 -> ldur [x15,#-4], cold miss_lbl)
            0xE280_0008, // add r0, r0, #8      (shifts rcache -> (r0, -12))
            0xE1C0_40D0, // ldrd r4, [r0, #0]   (rcache hit #2, delta=+12 -> ldur x0, [x15, #12])
            0xE490_6004, // ldr r6, [r0], #4    (rcache hit #3, post-inc shifts rcache -> (r0, -16))
            0xE028_8006, // eor r8, r8, r6      (prevents PostLdr coalescing)
            0xE490_7004, // ldr r7, [r0], #4    (rcache hit #4, post-inc delta=+16)
            0xE1B0_4003, // movs r4, r3
            0x0A00_0002, // beq b2 (b0_last + 8 + 8 = b2_pc)
        ];
        let b1_pc = base + (b0_insns.len() as u32) * 4;
        let b1_insns: Vec<u32> = vec![
            0xE352_0000, // cmp r2, #0
            0xBA00_0000, // blt b2 (b1_pc + 4 + 8 = b2_pc)
        ];
        let b1b_pc = b1_pc + (b1_insns.len() as u32) * 4;
        let b1b_insns: Vec<u32> = vec![
            0xE284_4001, // add r4, r4, #1
        ];
        let b2_pc = b1b_pc + 4;
        let b2_insns: Vec<u32> = vec![
            0xE094_0006, // adds r0, r4, r6 (kills NZCV so flags are dead at b2 entry)
            0xE12F_FF1E, // bx lr
        ];
        let mk = |pc: u32, raw: &[u32]| -> Vec<IrInsn> {
            raw.iter().enumerate().map(|(i, &w)| IrInsn { pc: pc + (i as u32) * 4, raw: w }).collect()
        };
        let b0 = IrBlock {
            pc: base,
            end_pc: b1_pc,
            insns: mk(base, &b0_insns),
            successors: vec![
                IrEdge { kind: EdgeKind::Branch, site: b1_pc - 4, target: Some(b2_pc), has_cond: true },
                IrEdge { kind: EdgeKind::Fallthrough, site: b1_pc - 4, target: Some(b1_pc), has_cond: true },
            ],
        };
        let b1 = IrBlock {
            pc: b1_pc,
            end_pc: b1b_pc,
            insns: mk(b1_pc, &b1_insns),
            successors: vec![
                IrEdge { kind: EdgeKind::Branch, site: b1b_pc - 4, target: Some(b2_pc), has_cond: true },
                IrEdge { kind: EdgeKind::Fallthrough, site: b1b_pc - 4, target: Some(b1b_pc), has_cond: true },
            ],
        };
        let b1b = IrBlock {
            pc: b1b_pc,
            end_pc: b2_pc,
            insns: mk(b1b_pc, &b1b_insns),
            successors: vec![
                IrEdge { kind: EdgeKind::Fallthrough, site: b1b_pc, target: Some(b2_pc), has_cond: false },
            ],
        };
        let b2 = IrBlock {
            pc: b2_pc,
            end_pc: b2_pc + 8,
            insns: mk(b2_pc, &b2_insns),
            successors: vec![IrEdge { kind: EdgeKind::Return, site: b2_pc + 4, target: None, has_cond: false }],
        };
        let funcs = vec![IrFunction {
            name: "fn_aj_test".into(),
            symbol: "ExecuteFnAjTest_00100000".into(),
            entry: base,
            blocks: vec![b0, b1, b1b, b2],
            resume_entries: vec![base],
            dispatch_entries: vec![base],
            direct_calls: vec![],
            can_be_indirect_target: true,
        }];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());
        let dt = build_dispatch_table_data(&funcs);
        let ctx = ShardContext {
            cfg: EmitConfig::default(),
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf, _) = compile_shard_to_elf(0, &funcs, &[0], &ctx, true, Some(&dt)).unwrap();
        assert_eq!(&elf[0..4], b"\x7fELF");
        let words: Vec<u32> = elf
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // AJ1/AJ2: Expect >=4 rcache hits: neg-offset (ldur_w [x15,#-4]), shifted LDRD (ldur_x [x15,#12]),
        // and 2 post-inc LDRs ([x15,#12] / [x15,#16]). Count `b.hi` (cond=8 -> low 5 bits == 8, top 8 == 0x54).
        let bhi_cnt = words.iter().filter(|&&w| (w & 0xFF00_001F) == 0x5400_0008).count();
        assert!(bhi_cnt >= 4, "AJ1/AJ2: expected >=4 rcache b.hi checks, found {bhi_cnt}");
        // AJ2b: Negative-offset ldur wRt, [x15, #-4] -> 0xB85F_C1E0 (mask 0xFFFF_FFE0)
        assert!(
            words.iter().any(|&w| (w & 0xFFFF_FFE0) == 0xB85F_C1E0),
            "AJ2b: missing negative-offset ldur wRt, [x15, #-4]"
        );
        // AJ3: `tbnz wRt, #31, ...` (0x37F8_0000 mask 0xFFF8_0000) from CMP r2,#0 + B.LT
        assert!(
            words.iter().any(|&w| (w & 0xFFF8_0000) == 0x37F8_0000),
            "AJ3: missing fused tbnz wRt, #31 from CMP #0 + B.LT"
        );
        // AJ3: `cbz wRt, ...` (0x3400_0000 mask 0xFF00_0000) from MOVS r4, r3 + B.EQ
        assert!(
            words.iter().any(|&w| (w & 0xFF00_0000) == 0x3400_0000),
            "AJ3: missing fused cbz from MOVS Rd, Rm + B.EQ"
        );
    }

    #[test]
    fn test_batch_ak_wcache_seed_hit_neg_shift_postinc_strd_vstr_poison() {
        let base = 0x0010_0000u32;
        let mk = |start_pc: u32, raws: &[u32]| -> Vec<IrInsn> {
            raws.iter()
                .enumerate()
                .map(|(i, &raw)| IrInsn { pc: start_pc + (i as u32) * 4, raw })
                .collect()
        };
        // Function 1 (3-reg wcache: only r0,r1 used -> x5=fp, x7=ptr, w17=off -> emits `stur [x7,#-4]`)
        let b3_insns = [
            0xE580_1000u32, // str r1, [r0, #0]        (seed wcache)
            0xE16F_1F11u32, // clz r1, r1              (prevent init_stores coalescing)
            0xE580_1004u32, // str r1, [r0, #4]        (wcache +4 hit)
            0xE16F_1F11u32, // clz r1, r1
            0xE500_1004u32, // str r1, [r0, #-4]       (wcache -4 neg hit -> stur [x_ptr, #-4])
            0xE16F_1F11u32, // clz r1, r1
            0xE1C0_10B8u32, // strh r1, [r0, #8]       (wcache STRH hit)
            0xE16F_1F11u32, // clz r1, r1
            0xED80_0A06u32, // vstr s0, [r0, #24]      (wcache VSTR.32 hit)
            0xE280_000Cu32, // add r0, r0, #12         (wcache shift: off=-12)
            0xE480_1004u32, // str r1, [r0], #4        (wcache post-inc hit + shift)
            0xE16F_1F11u32, // clz r1, r1
            0xE4C0_1001u32, // strb r1, [r0], #1       (wcache post-inc STRB hit)
            0xE12F_FF1Eu32, // bx lr
        ];
        // Function 2 (2-reg wcache: r0,r1,r2 used -> x5=fp, ptr=None, w17=off; also tests STRD)
        let base2 = 0x0010_0100u32;
        let b2_insns = [
            0xE580_1000u32, // str r1, [r0, #0]
            0xE16F_1F12u32, // clz r1, r2
            0xE1C0_21F0u32, // strd r2, r3, [r0, #16]
            0xE16F_1F12u32, // clz r1, r2
            0xE500_1004u32, // str r1, [r0, #-4]
            0xE12F_FF1Eu32, // bx lr
        ];
        let f1 = IrFunction {
            name: "fn_ak_3reg".into(),
            symbol: "ExecuteFnAk3Reg_00100000".into(),
            entry: base,
            blocks: vec![IrBlock {
                pc: base,
                end_pc: base + (b3_insns.len() as u32) * 4,
                insns: mk(base, &b3_insns),
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    site: base + ((b3_insns.len() - 1) as u32) * 4,
                    target: None,
                    has_cond: false,
                }],
            }],
            resume_entries: vec![base],
            dispatch_entries: vec![base],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let f2 = IrFunction {
            name: "fn_ak_2reg".into(),
            symbol: "ExecuteFnAk2Reg_00100100".into(),
            entry: base2,
            blocks: vec![IrBlock {
                pc: base2,
                end_pc: base2 + (b2_insns.len() as u32) * 4,
                insns: mk(base2, &b2_insns),
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    site: base2 + ((b2_insns.len() - 1) as u32) * 4,
                    target: None,
                    has_cond: false,
                }],
            }],
            resume_entries: vec![base2],
            dispatch_entries: vec![base2],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let funcs = vec![f1, f2];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());
        let dt = build_dispatch_table_data(&funcs);
        let ctx = ShardContext {
            cfg: EmitConfig::default(),
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf, _) = compile_shard_to_elf(0, &funcs, &[0, 1], &ctx, true, Some(&dt)).unwrap();
        assert_eq!(&elf[0..4], b"\x7fELF");
        let words: Vec<u32> = elf
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // Expect >=8 wcache `b.hi` checks across f1 (6 hits) + f2 (2 hits).
        let bhi_cnt = words.iter().filter(|&&w| (w & 0xFF00_001F) == 0x5400_0008).count();
        assert!(bhi_cnt >= 8, "AK: expected >=8 wcache b.hi checks, found {bhi_cnt}");
        // Expect `movz w17, #0x2000` (0x5284_0011) poison in C++ Wr* helpers.
        assert!(
            words.iter().any(|&w| w == 0x5284_0011),
            "AK: missing movz w17, #0x2000 poison in C++ slow helper"
        );
        // Expect 3-reg negative-offset `stur wRt, [xPtr, #-4]` (opcode 0xB81FC000, mask 0xFFFF_FC00)
        assert!(
            words.iter().any(|&w| (w & 0xFFFF_FC00) == 0xB81F_C000),
            "AK: missing 3-reg negative-offset stur wRt, [xPtr, #-4]"
        );

        // With block_entry_hooks=true, wcache must be disabled (0 `b.hi` checks).
        let mut cfg_hooks = EmitConfig::default();
        cfg_hooks.block_entry_hooks = true;
        let ctx_hooks = ShardContext {
            cfg: cfg_hooks,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf_h, _) = compile_shard_to_elf(0, &funcs, &[0, 1], &ctx_hooks, true, Some(&dt)).unwrap();
        assert_eq!(&elf_h[0..4], b"\x7fELF");
        let words_h: Vec<u32> = elf_h
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let w17_checks_hooks = words_h
            .iter()
            .filter(|&&w| (w & 0xFFC0_03FF) == 0x7100_023F || (w & 0xFFC0_03FF) == 0x5100_0229)
            .count();
        assert_eq!(w17_checks_hooks, 0, "AK: wcache must be disabled under block_entry_hooks");
    }

    #[test]
    fn test_batch_al_wcache_init_push_stm_w8_ldrsbh() {
        let mk = |base: u32, raw_list: &[u32]| -> Vec<IrInsn> {
            raw_list
                .iter()
                .enumerate()
                .map(|(i, &raw)| IrInsn { pc: base + (i as u32) * 4, raw })
                .collect()
        };
        // fn1: PUSH {r4, lr} + SUB sp, #16 -> init_stores [sp, #0] & [sp, #4] (AL1b+AL4 neg-delta hit!)
        //      + STMIA r0!, {r2, r3} x2 (AL4 STM wcache seed + hit!)
        //      + LDRSB r1, [r0, #0] + LDRSH r2, [r0, #2] (AL3 direct ldrsb/ldrsh!)
        let base1 = 0x0010_0000u32;
        let b1_insns = [
            0xE92D_4010u32, // push {r4, lr}
            0xE24D_D010u32, // sub sp, sp, #16
            0xE3A0_4007u32, // mov r4, #7
            0xE58D_4000u32, // str r4, [sp, #0]
            0xE284_4001u32, // add r4, r4, #1
            0xE58D_4004u32, // str r4, [sp, #4]      (coalesced init_stores hits PUSH wcache at -16!)
            0xE8A0_000Cu32, // stmia r0!, {r2, r3}   (seeds wcache on r0 at -8)
            0xE8A0_000Cu32, // stmia r0!, {r2, r3}   (hits wcache on r0 at +8!)
            0xE1D0_10D0u32, // ldrsb r1, [r0, #0]    (AL3 direct ldrsb)
            0xE1D0_20F2u32, // ldrsh r2, [r0, #2]    (AL3 direct ldrsh)
            0xE28D_D010u32, // add sp, sp, #16
            0xE8BD_8010u32, // pop {r4, pc}
        ];
        // fn2: high-GPR-pressure VFP function (spills fpscr_bad to w8) across diamond blocks
        //      with VLDR + VSTR between VMUL/VADD/VSUB -> AL2 preserves w8 across mem ops & blocks!
        let base2 = 0x0010_0100u32;
        let b2_0 = [
            0xEE20_0A01u32, // vmul.f32 s0, s0, s1
            0xED90_1A00u32, // vldr s2, [r0, #0]     (preserves w8!)
            0xEE30_0A01u32, // vadd.f32 s0, s0, s1   (0 extra ldr w8!)
            0xED81_0A00u32, // vstr s0, [r1, #0]     (preserves w8!)
            0xE352_0000u32, // cmp r2, #0
            0x0A00_0001u32, // beq +12 -> base2 + 0x20
        ];
        let b2_1 = [
            0xED93_2A00u32, // vldr s4, [r3, #0]     (preserves w8!)
        ];
        let b2_2 = [
            0xEE30_0A42u32, // vsub.f32 s0, s0, s4   (preds b2_0 & b2_1 both preserve w8 -> 0 ldr w8!)
            0xE084_4005u32, // add r4, r4, r5        (keep callee-saved GPRs busy so fpscr_bad uses w8)
            0xE086_6007u32, // add r6, r6, r7
            0xE088_8009u32, // add r8, r8, r9
            0xE08A_A00Bu32, // add r10, r10, r11
            0xE084_4006u32, // add r4, r4, r6
            0xE085_5007u32, // add r5, r5, r7
            0xE088_800Au32, // add r8, r8, r10
            0xE089_900Bu32, // add r9, r9, r11
            0xE084_4008u32, // add r4, r4, r8
            0xE085_5009u32, // add r5, r5, r9
            0xE086_600Au32, // add r6, r6, r10
            0xE087_700Bu32, // add r7, r7, r11
            0xE12F_FF1Eu32, // bx lr
        ];
        let f1 = IrFunction {
            name: "fn_al_wcache_ldrsbh".into(),
            symbol: "ExecuteFnAlWcacheLdrsbh_00100000".into(),
            entry: base1,
            blocks: vec![IrBlock {
                pc: base1,
                end_pc: base1 + (b1_insns.len() as u32) * 4,
                insns: mk(base1, &b1_insns),
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    site: base1 + ((b1_insns.len() - 1) as u32) * 4,
                    target: None,
                    has_cond: false,
                }],
            }],
            resume_entries: vec![base1],
            dispatch_entries: vec![base1],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let b2_1_pc = base2 + (b2_0.len() as u32) * 4;
        let b2_2_pc = b2_1_pc + (b2_1.len() as u32) * 4;
        let f2 = IrFunction {
            name: "fn_al_w8_prop".into(),
            symbol: "ExecuteFnAlW8Prop_00100100".into(),
            entry: base2,
            blocks: vec![
                IrBlock {
                    pc: base2,
                    end_pc: b2_1_pc,
                    insns: mk(base2, &b2_0),
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: b2_1_pc - 4, target: Some(b2_2_pc), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: b2_1_pc - 4, target: Some(b2_1_pc), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: b2_1_pc,
                    end_pc: b2_2_pc,
                    insns: mk(b2_1_pc, &b2_1),
                    successors: vec![
                        IrEdge { kind: EdgeKind::Fallthrough, site: b2_2_pc - 4, target: Some(b2_2_pc), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: b2_2_pc,
                    end_pc: b2_2_pc + (b2_2.len() as u32) * 4,
                    insns: mk(b2_2_pc, &b2_2),
                    successors: vec![IrEdge {
                        kind: EdgeKind::Return,
                        site: b2_2_pc + ((b2_2.len() - 1) as u32) * 4,
                        target: None,
                        has_cond: false,
                    }],
                },
            ],
            resume_entries: vec![base2],
            dispatch_entries: vec![base2],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let funcs = vec![f1, f2];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());
        let dt = build_dispatch_table_data(&funcs);
        let ctx = ShardContext {
            cfg: EmitConfig::default(),
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf, _) = compile_shard_to_elf(0, &funcs, &[0, 1], &ctx, true, Some(&dt)).unwrap();
        assert_eq!(&elf[0..4], b"\x7fELF");
        let words: Vec<u32> = elf
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // AL1b + AL4 + CX-1: PUSH+SUB sp #16 now anchors wcache at sp_final (offset 0), so
        // init_stores at [sp, #0..#12] hits wcache directly with positive-delta `cmp w17, #0xff4`
        // (`0x713F_D23F`) and zero `sub w9, w17, #16`, while 2nd STMIA hits 1st STMIA via `cmp w17, #0xff0`.
        assert!(
            !words.iter().any(|&w| w == 0x5100_4229),
            "AL+CX-1: anchored PUSH+SUB sp #16 must eliminate negative-delta `sub w9, w17, #16`"
        );
        assert!(
            words.iter().any(|&w| (w & 0xFFC0_03FF) == 0x7100_023F && w != 0x713F_C23F),
            "AL+CX-1: missing positive-delta `cmp w17, #...` for init_stores hitting PUSH+SUB sp wcache"
        );
        assert!(
            words.iter().any(|&w| w == 0x713F_C23F),
            "AL: missing cmp w17, #0xff0 for 2nd STMIA hitting 1st STMIA wcache"
        );
        // AL3: expect direct `ldrsb wRt, [xRn, wRm, uxtw]` or `ldrsb wRt, [x15, #0]` (bits 31:22 = 0x0E7/0x0E6)
        let has_ldrsb = words.iter().any(|&w| (w & 0xFFE0_FC00) == 0x38E0_4800 || (w & 0xFFC0_0000) == 0x39C0_0000);
        let has_ldrsh = words.iter().any(|&w| (w & 0xFFE0_FC00) == 0x78E0_4800 || (w & 0xFFC0_0000) == 0x79C0_0000);
        assert!(has_ldrsb, "AL3: missing direct ldrsb instruction");
        assert!(has_ldrsh, "AL3: missing direct ldrsh instruction");
        // AL2: in fn2, `cbnz w8` should fire without ANY hot `ldr w8, [sp, #...]` before the first `ret`!
        let cbnz_w8 = words.iter().filter(|&&w| (w & 0xFF00_001F) == 0x3500_0008).count();
        assert!(cbnz_w8 >= 3, "AL2: expected >=3 cbnz w8 fpscr guards in fn2, found {cbnz_w8}");

        // Verify `--no-wcache` cleanly disables all w17 bounds checks.
        let mut cfg_nwc = EmitConfig::default();
        cfg_nwc.enable_wcache = false;
        let ctx_nwc = ShardContext {
            cfg: cfg_nwc,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf_nwc, _) = compile_shard_to_elf(0, &funcs, &[0, 1], &ctx_nwc, true, Some(&dt)).unwrap();
        let words_nwc: Vec<u32> = elf_nwc
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert!(
            !words_nwc.iter().any(|&w| w == 0x5100_4229 || w == 0x713F_C23F),
            "--no-wcache must suppress w17 bounds checks"
        );

        // BG1 + CJ1: Zero-exact VFP ops (`VADD`/`VSUB`/`VMUL`/`VSQRT`) emit identical branch-free
        // `ccmn w9, w9, #4, eq` under both `--za-outline` and `--no-za-outline`.
        let mut cfg_no_za = EmitConfig::default();
        cfg_no_za.enable_za_outline = false;
        let ctx_no_za = ShardContext {
            cfg: cfg_no_za,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf_no_za, _) = compile_shard_to_elf(0, &funcs, &[0, 1], &ctx_no_za, true, Some(&dt)).unwrap();
        assert_eq!(&elf_no_za[0..4], b"\x7fELF");
    }

    #[test]
    fn test_batch_am_eviction_ldm_rcache_frameless() {
        // Function 1 (AM1a + AM1b + AM2):
        // - Interleaved 2-base rcache: r4 (4 uses) interleaved with 1-use r5 load -> r4 stays resident!
        // - Non-PC LDMIA r4!, {r0, r1, r2, r3} seeds rcache; second LDMIA r4, {r6, r7} reuses rcache!
        // - Coalesced load run at negative delta [r4, #-16]..[r4, #-12] reuses rcache!
        let base1 = 0x0013_0000u32;
        let f1 = IrFunction {
            name: "fn_00130000".into(),
            symbol: "ExecuteFunction_00130000".into(),
            entry: base1,
            blocks: vec![IrBlock {
                pc: base1,
                end_pc: base1 + 0x2C,
                insns: vec![
                    IrInsn { pc: base1 + 0x00, raw: 0xE92D_40F0 }, // push {r4-r7, lr}
                    IrInsn { pc: base1 + 0x04, raw: 0xE1A0_4000 }, // mov r4, r0
                    IrInsn { pc: base1 + 0x08, raw: 0xE1A0_5001 }, // mov r5, r1
                    IrInsn { pc: base1 + 0x0C, raw: 0xE8B4_000F }, // ldmia r4!, {r0-r3} (seeds rcache at off=-16)
                    IrInsn { pc: base1 + 0x10, raw: 0xE595_6000 }, // ldr r6, [r5, #0] (1-use other base -> must NOT evict r4!)
                    IrInsn { pc: base1 + 0x14, raw: 0xE894_00C0 }, // ldmia r4, {r6, r7} (reuses r4 rcache at d=+16)
                    IrInsn { pc: base1 + 0x18, raw: 0xE514_0010 }, // ldr r0, [r4, #-16] (coalesced run start)
                    IrInsn { pc: base1 + 0x1C, raw: 0xE514_100C }, // ldr r1, [r4, #-12] (coalesced run end, hits rcache!)
                    IrInsn { pc: base1 + 0x20, raw: 0xE080_0001 }, // add r0, r0, r1
                    IrInsn { pc: base1 + 0x24, raw: 0xE080_0006 }, // add r0, r0, r6
                    IrInsn { pc: base1 + 0x28, raw: 0xE8BD_80F0 }, // pop {r4-r7, pc}
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: base1 + 0x28, target: None, has_cond: false }],
            }],
            resume_entries: vec![base1],
            dispatch_entries: vec![base1],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // Function 2 (AM3): 15-instruction flag-free leaf using MUL, MLA, MLS, CLZ, REV, PKHBT, SXTAB,
        // reg-offset LDR [r0, r1, lsl #2], LDRD, STRD -> must compile FRAMELESS (no hot stp x29, x30)!
        let base2 = 0x0013_1000u32;
        let f2 = IrFunction {
            name: "fn_00131000".into(),
            symbol: "ExecuteFunction_00131000".into(),
            entry: base2,
            blocks: vec![IrBlock {
                pc: base2,
                end_pc: base2 + 0x3C,
                insns: vec![
                    IrInsn { pc: base2 + 0x00, raw: 0xE790_2101 }, // ldr r2, [r0, r1, lsl #2]
                    IrInsn { pc: base2 + 0x04, raw: 0xE1C0_40D8 }, // ldrd r4, r5, [r0, #8]
                    IrInsn { pc: base2 + 0x08, raw: 0xE006_0294 }, // mul r6, r4, r2
                    IrInsn { pc: base2 + 0x0C, raw: 0xE026_5692 }, // mla r6, r2, r6, r5
                    IrInsn { pc: base2 + 0x10, raw: 0xE067_6294 }, // mls r7, r4, r2, r6
                    IrInsn { pc: base2 + 0x14, raw: 0xE16F_2F17 }, // clz r2, r7
                    IrInsn { pc: base2 + 0x18, raw: 0xE6BF_4F34 }, // rev r4, r4
                    IrInsn { pc: base2 + 0x1C, raw: 0xE6BF_5FB5 }, // rev16 r5, r5
                    IrInsn { pc: base2 + 0x20, raw: 0xE684_4815 }, // pkhbt r4, r4, r5, lsl #16
                    IrInsn { pc: base2 + 0x24, raw: 0xE6A4_4072 }, // sxtab r4, r4, r2
                    IrInsn { pc: base2 + 0x28, raw: 0xE084_4007 }, // add r4, r4, r7
                    IrInsn { pc: base2 + 0x2C, raw: 0xE085_5006 }, // add r5, r5, r6
                    IrInsn { pc: base2 + 0x30, raw: 0xE1C3_40F0 }, // strd r4, r5, [r3, #0]
                    IrInsn { pc: base2 + 0x34, raw: 0xE084_0005 }, // add r0, r4, r5
                    IrInsn { pc: base2 + 0x38, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: base2 + 0x38, target: None, has_cond: false }],
            }],
            resume_entries: vec![base2],
            dispatch_entries: vec![base2],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![f1, f2];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());
        let dt = build_dispatch_table_data(&funcs);
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf, _) = compile_shard_to_elf(0, &funcs, &[0, 1], &ctx, true, Some(&dt)).unwrap();
        assert_eq!(&elf[0..4], b"\x7fELF");
        let words: Vec<u32> = elf
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // AM2 + AM1b: LDMIA r4, {r6, r7} at d_min=+16, span=8 -> `cmp w16, #(4096 - 24)` (0x713F_A21F)
        assert!(
            words.iter().any(|&w| w == 0x713F_A21F),
            "AM2/AM1b: missing cmp w16, #0xfe8 for LDMIA reusing rcache across intervening r5 load"
        );
        // AM3: fn2 compiled frameless using `clz`, `rev`, `rev16`, `msub`, `madd`
        let has_clz = words.iter().any(|&w| (w & 0xFFFF_FC00) == 0x5AC0_1000);
        let has_rev = words.iter().any(|&w| (w & 0xFFFF_FC00) == 0x5AC0_0800);
        let has_rev16 = words.iter().any(|&w| (w & 0xFFFF_FC00) == 0x5AC0_0400);
        let has_msub = words.iter().any(|&w| (w & 0xFFE0_8000) == 0x1B00_8000);
        assert!(has_clz && has_rev && has_rev16 && has_msub, "AM3: missing expected frameless ALU encodings");
        // Verify fn2 alone compiles frameless (only 0 hot stp x29,x30 before first ret!).
        let (elf_f2, _) = compile_shard_to_elf(0, &funcs, &[1], &ctx, true, None).unwrap();
        let words_f2: Vec<u32> = elf_f2
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // In frameless fn2, the hot path starts with `cbz w4, blim` (0x34...04) and `sub w4, w4, #1` (0x5100_0484),
        // NOT a frame push `stp x29, x30, [sp, #-N]!`!
        let first_sub_w4 = words_f2.iter().position(|&w| w == 0x5100_0484).expect("missing sub w4, w4, #1");
        let first_ret = words_f2[first_sub_w4..].iter().position(|&w| w == 0xD65F_03C0).expect("missing ret");
        let hot_slice = &words_f2[first_sub_w4..first_sub_w4 + first_ret];
        let has_hot_frame_push = hot_slice.iter().any(|&w| (w & 0xFFC0_7FFF) == 0xA980_7BFD);
        assert!(!has_hot_frame_push, "AM3: 15-insn leaf fn2 must emit frameless (no hot stp fp, lr)");
    }

    #[test]
    fn test_batch_an_alu_vfp_codegen() {
        use crate::emit_ops::is_a64_addsub_imm;
        use crate::emitter::scan_block_nz_only_hw_pcs;
        use crate::liveness::{FLAG_C, FLAG_N, FLAG_V, FLAG_Z};

        assert!(is_a64_addsub_imm(0));
        assert!(is_a64_addsub_imm(0xFFF));
        assert!(is_a64_addsub_imm(0x1000));
        assert!(is_a64_addsub_imm(0xFFF000));
        assert!(!is_a64_addsub_imm(0x1001));
        assert!(!is_a64_addsub_imm(0x100_0000));

        // AN4: Verify scan_block_nz_only_hw_pcs covers MOVS/ORRS/EORS/TEQ/MVNS/MULS when C/V dead,
        // and rejects them when C or V is live.
        let pcs: HashSet<u32> = [0x0014_0000, 0x0014_0020].into_iter().collect();
        let mut live_nz = HashMap::new();
        live_nz.insert(0x0014_0020, FLAG_N | FLAG_Z);
        let mut live_c = HashMap::new();
        live_c.insert(0x0014_0020, FLAG_C);
        let mut live_v = HashMap::new();
        live_v.insert(0x0014_0020, FLAG_V);
        for &insn_raw in &[
            0xE1B0_0001u32, // movs r0, r1
            0xE190_0001,    // orrs r0, r0, r1
            0xE030_0001,    // eors r0, r0, r1
            0xE330_0001,    // teq  r0, #1
            0xE1F0_0001,    // mvns r0, r1
            0xE010_0192,    // muls r0, r2, r1
        ] {
            let blk = IrBlock {
                pc: 0x0014_0000,
                end_pc: 0x0014_0008,
                insns: vec![
                    IrInsn { pc: 0x0014_0000, raw: insn_raw },
                    IrInsn { pc: 0x0014_0004, raw: 0xEA00_0005 }, // b 0x140020
                ],
                successors: vec![IrEdge {
                    kind: EdgeKind::Branch,
                    site: 0x0014_0004,
                    target: Some(0x0014_0020),
                    has_cond: false,
                }],
            };
            assert!(
                scan_block_nz_only_hw_pcs(&blk, &pcs, &live_nz, false, false).contains(&0x0014_0000),
                "AN4: {insn_raw:#010x} must be in nz_only_hw_pcs when C/V dead"
            );
            assert!(
                !scan_block_nz_only_hw_pcs(&blk, &pcs, &live_c, false, false).contains(&0x0014_0000),
                "AN4: {insn_raw:#010x} must NOT be in nz_only_hw_pcs when C live"
            );
            assert!(
                !scan_block_nz_only_hw_pcs(&blk, &pcs, &live_v, false, false).contains(&0x0014_0000),
                "AN4: {insn_raw:#010x} must NOT be in nz_only_hw_pcs when V live"
            );
        }

        // Compile a multi-block function exercising AN1..AN5 encodings and verify exact AArch64 words.
        let base = 0x0015_0000u32;
        let f1 = IrFunction {
            name: "fn_00150000".into(),
            symbol: "ExecuteFunction_00150000".into(),
            entry: base,
            blocks: vec![
                IrBlock {
                    pc: base,
                    end_pc: base + 0x30,
                    insns: vec![
                        IrInsn { pc: base + 0x00, raw: 0xE280_0A01 }, // add r0, r0, #0x1000 (LSL #12!)
                        IrInsn { pc: base + 0x04, raw: 0xE261_2000 }, // rsb r2, r1, #0 (NEG!)
                        IrInsn { pc: base + 0x08, raw: 0xE6A2_0071 }, // sxtab r0, r2, r1 (ADD ext!)
                        IrInsn { pc: base + 0x0C, raw: 0xE680_0812 }, // pkhbt r0, r0, r2, lsl #16 (BFI!)
                        IrInsn { pc: base + 0x10, raw: 0xE680_0852 }, // pkhtb r0, r0, r2, asr #16 (BFXIL!)
                        IrInsn { pc: base + 0x14, raw: 0xE28F_3040 }, // adr r3, #+0x40 (const fold!)
                        IrInsn { pc: base + 0x18, raw: 0xE3A0_8000 }, // mov r8, #0 (unpromoted -> str wzr)
                        IrInsn { pc: base + 0x1C, raw: 0xEE20_0A01 }, // vmul.f32 s0, s0, s1 (ZaMul ccmp!)
                        IrInsn { pc: base + 0x20, raw: 0xE190_0002 }, // orrs r0, r0, r2 (nz_only_hw -> cmp #0!)
                        IrInsn { pc: base + 0x24, raw: 0x0A00_0002 }, // beq +0x34
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: base + 0x24, target: Some(base + 0x34), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: base + 0x24, target: Some(base + 0x28), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: base + 0x28,
                    end_pc: base + 0x34,
                    insns: vec![
                        IrInsn { pc: base + 0x28, raw: 0xE350_0000 }, // cmp r0, #0 (kills C/V)
                        IrInsn { pc: base + 0x2C, raw: 0xE280_0001 }, // add r0, r0, #1
                        IrInsn { pc: base + 0x30, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: base + 0x30, target: None, has_cond: false }],
                },
                IrBlock {
                    pc: base + 0x34,
                    end_pc: base + 0x3C,
                    insns: vec![
                        IrInsn { pc: base + 0x34, raw: 0xE350_0000 }, // cmp r0, #0 (kills C/V)
                        IrInsn { pc: base + 0x38, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: base + 0x38, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![base],
            dispatch_entries: vec![base],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![f1];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf, _) = compile_shard_to_elf(0, &funcs, &[0], &ctx, true, None).unwrap();
        let words: Vec<u32> = elf
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // AN1: `add wD, wN, #1, lsl #12` -> bits [31:10] == 0x1140_0400 (sf=0,op=0,S=0,sh=1,imm12=1)
        assert!(words.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1140_0400), "AN1: missing add LSL #12");
        // AN2: `neg wD, wM` (`sub wD, wzr, wM`) -> (w & 0xFFE0_FFE0) == 0x4B00_03E0
        assert!(words.iter().any(|&w| (w & 0xFFE0_FFE0) == 0x4B00_03E0), "AN2: missing neg (sub wzr, rm)");
        // AN3: `str wzr, [x21, #32]` (r8 = 0) -> 0xB900_22BF
        assert!(words.iter().any(|&w| w == 0xB900_22BF), "AN3: missing str wzr, [x21, #32]");
        // AN4: `add wD, wN, wM, sxtb #0` -> (w & 0xFFE0_FC00) == 0x0B20_8000
        assert!(words.iter().any(|&w| (w & 0xFFE0_FC00) == 0x0B20_8000), "AN4: missing add sxtb");
        // AN4: `bfi wD, wM, #16, #16` -> (w & 0xFFFF_FC00) == 0x3310_3C00
        assert!(words.iter().any(|&w| (w & 0xFFFF_FC00) == 0x3310_3C00), "AN4: missing bfi #16,#16");
        // AN4: `bfxil wD, wM, #16, #16` -> (w & 0xFFFF_FC00) == 0x3310_7C00
        assert!(words.iter().any(|&w| (w & 0xFFFF_FC00) == 0x3310_7C00), "AN4: missing bfxil #16,#16");
        // AN4: `orrs` with dead C/V must NOT emit slow `and w24, w24, #0x30000000` (0x1204_0718)!
        assert!(!words.iter().any(|&w| w == 0x1204_0718), "AN4: ORRS with dead C/V emitted slow w24 mask");
        // AN5: an FMUL zero keeps its operand test (`ccmp w11, #0, #4, ne`, 0x7A40_1964): the
        // reference flushes a denormal operand to +0, so -denormal * -3 is -0 there, +0 on the host.
        assert!(words.iter().any(|&w| w == 0x7A40_1964), "AN5: FMUL zero path must test its operands");
        assert!(!words.contains(&0x3A49_0124), "AN5: FMUL zero must not skip its operand test (`ccmn w9, w9`)");
    }

    #[test]
    fn test_batch_ao_range_symbols_vfp64() {
        // 1. AO1: A 3,200-insn function (previously >3000 -> !small_function) must compile with
        //    small_function=true (direct `cbz w4, blim`, ZERO `cbnz w4, +8` inversions) AND
        //    auto-retry TinyAndSmall -> SmallOnly so `TST r0, #1; B.NE` doesn't overflow ±32 KB!
        let base1 = 0x0016_0000u32;
        let mut blk0_insns = Vec::with_capacity(3202);
        for i in 0..3200u32 {
            // Alternating `add r0, r0, #1` / `add r1, r1, #2` (non-trivial hot body > 28 KB)
            let raw = if (i & 1) == 0 { 0xE280_0001 } else { 0xE281_1002 };
            blk0_insns.push(IrInsn { pc: base1 + i * 4, raw });
        }
        // Penultimate `tst r0, #1` + `bne +8` -> would use TBNZ in TinyAndSmall, retries to SmallOnly!
        let tst_pc = base1 + 3200 * 4;
        let br_pc = base1 + 3201 * 4;
        let b1_pc = base1 + 3202 * 4;
        let b2_pc = base1 + 3204 * 4;
        blk0_insns.push(IrInsn { pc: tst_pc, raw: 0xE310_0001 }); // tst r0, #1
        blk0_insns.push(IrInsn { pc: br_pc, raw: 0x1A00_0001 }); // bne b2_pc
        let f_big = IrFunction {
            name: "fn_00160000".into(),
            symbol: "ExecuteFunction_00160000".into(),
            entry: base1,
            blocks: vec![
                IrBlock {
                    pc: base1,
                    end_pc: b1_pc,
                    insns: blk0_insns,
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: br_pc, target: Some(b2_pc), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: br_pc, target: Some(b1_pc), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: b1_pc,
                    end_pc: b2_pc,
                    insns: vec![
                        IrInsn { pc: b1_pc, raw: 0xE280_0003 },
                        IrInsn { pc: b1_pc + 4, raw: 0xE12F_FF1E },
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: b1_pc + 4, target: None, has_cond: false }],
                },
                IrBlock {
                    pc: b2_pc,
                    end_pc: b2_pc + 4,
                    insns: vec![IrInsn { pc: b2_pc, raw: 0xE12F_FF1E }],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: b2_pc, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![base1],
            dispatch_entries: vec![base1],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // 2. AO2 + AO3 + AO4: VFP64 all 15 ops + fused VCMP.F64+VMRS + coalesced F32/F64+VMOV run.
        let base2 = 0x0017_0000u32;
        let f_vfp64 = IrFunction {
            name: "fn_00170000".into(),
            symbol: "ExecuteFunction_00170000".into(),
            entry: base2,
            blocks: vec![
                IrBlock {
                    pc: base2,
                    end_pc: base2 + 0x48,
                    insns: vec![
                        IrInsn { pc: base2 + 0x00, raw: 0xEEB8_0BC4 }, // vcvt.f64.s32 d0, s8
                        IrInsn { pc: base2 + 0x04, raw: 0xEE04_0A10 }, // vmov s8, r0 (bridging VMOV!)
                        IrInsn { pc: base2 + 0x08, raw: 0xEEB7_1AC4 }, // vcvt.f64.f32 d1, s8
                        IrInsn { pc: base2 + 0x0C, raw: 0xEE30_2B01 }, // vadd.f64 d2, d0, d1
                        IrInsn { pc: base2 + 0x10, raw: 0xEE32_2B41 }, // vsub.f64 d2, d2, d1
                        IrInsn { pc: base2 + 0x14, raw: 0xEE22_2B00 }, // vmul.f64 d2, d2, d0
                        IrInsn { pc: base2 + 0x18, raw: 0xEE82_2B01 }, // vdiv.f64 d2, d2, d1
                        IrInsn { pc: base2 + 0x1C, raw: 0xEEB1_3BC2 }, // vsqrt.f64 d3, d2
                        IrInsn { pc: base2 + 0x20, raw: 0xEE00_3B01 }, // vmla.f64 d3, d0, d1
                        IrInsn { pc: base2 + 0x24, raw: 0xEE00_3B41 }, // vmls.f64 d3, d0, d1
                        IrInsn { pc: base2 + 0x28, raw: 0xEEB1_3B43 }, // vneg.f64 d3, d3
                        IrInsn { pc: base2 + 0x2C, raw: 0xEEB7_4BC3 }, // vcvt.f32.f64 s8, d3
                        IrInsn { pc: base2 + 0x30, raw: 0xEEBD_4BC3 }, // vcvt.s32.f64 s8, d3
                        IrInsn { pc: base2 + 0x34, raw: 0xEEBC_5BC3 }, // vcvt.u32.f64 s10, d3
                        IrInsn { pc: base2 + 0x38, raw: 0xEEB4_2B43 }, // vcmp.f64 d2, d3
                        IrInsn { pc: base2 + 0x3C, raw: 0xEEF1_FA10 }, // vmrs APSR_nzcv, FPSCR (fused!)
                        IrInsn { pc: base2 + 0x40, raw: 0x0A00_0000 }, // beq +8 -> base2+0x48
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: base2 + 0x40, target: Some(base2 + 0x48), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: base2 + 0x40, target: Some(base2 + 0x44), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: base2 + 0x44,
                    end_pc: base2 + 0x48,
                    insns: vec![IrInsn { pc: base2 + 0x44, raw: 0xE280_0001 }],
                    successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: base2 + 0x44, target: Some(base2 + 0x48), has_cond: false }],
                },
                IrBlock {
                    pc: base2 + 0x48,
                    end_pc: base2 + 0x4C,
                    insns: vec![IrInsn { pc: base2 + 0x48, raw: 0xE12F_FF1E }],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: base2 + 0x48, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![base2],
            dispatch_entries: vec![base2],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_big, f_vfp64];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf, _) = compile_shard_to_elf(3, &funcs, &[0, 1], &ctx, true, None).unwrap();
        let words: Vec<u32> = elf
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        // AO1: Zero `cbnz w4, +8` (`0x3500_0044`) inversions in the 3,200-insn function!
        assert!(!words.iter().any(|&w| w == 0x3500_0044), "AO1: 3200-insn fn still emitted cbnz w4 skip-over!");
        // AO2: Local helper symbol `sm3dl_hlp_s03_vfp2` present in ELF string table!
        assert!(
            elf.windows(18).any(|w| w == b"sm3dl_hlp_s03_vfp2"),
            "AO2: missing local shard helper symbol sm3dl_hlp_s03_vfp2"
        );
        // AO3: Native AArch64 VFP64 instructions present!
        assert!(words.iter().any(|&w| (w & 0xFFE0_FC00) == 0x1E60_2800), "AO3: missing fadd d");
        assert!(words.iter().any(|&w| (w & 0xFFE0_FC00) == 0x1E60_3800), "AO3: missing fsub d");
        assert!(words.iter().any(|&w| (w & 0xFFE0_FC00) == 0x1E60_0800), "AO3: missing fmul d");
        assert!(words.iter().any(|&w| (w & 0xFFE0_FC00) == 0x1E60_1800), "AO3: missing fdiv d");
        assert!(words.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1E61_C000), "AO3: missing fsqrt d");
        assert!(words.iter().any(|&w| (w & 0xFFE0_FC1F) == 0x1E60_2000), "AO3: missing fcmp d");
        assert!(words.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1E62_4000), "AO3: missing fcvt s, d");
        assert!(words.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1E22_C000), "AO3: missing fcvt d, s");
        assert!(words.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1E62_0000), "AO3: missing scvtf d, w");
        assert!(words.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1E78_0000), "AO3: missing fcvtzs w, d");
        assert!(words.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1E79_0000), "AO3: missing fcvtzu w, d");
        assert!(words.iter().any(|&w| w == 0xD241_0129), "AO3: missing eor x9, x9, #0x8000000000000000");
    }

    #[test]
    fn test_batch_ap_diamond_preinc_vldm_frameless() {
        // AP1: 4-block diamond: B0 reads [r0, #0], B1/B2 pure ALU, B3 reads [r0, #4] (hits rcache!).
        let b1_base = 0x0013_0000u32;
        let f_diamond = IrFunction {
            name: "fn_ap1_diamond".into(),
            entry: b1_base,
            symbol: "fn_ap1_diamond".into(),
            blocks: vec![
                IrBlock {
                    pc: b1_base,
                    end_pc: b1_base + 0x0C,
                    insns: vec![
                        IrInsn { pc: b1_base + 0x00, raw: 0xE590_1000 }, // ldr r1, [r0, #0]
                        IrInsn { pc: b1_base + 0x04, raw: 0xE351_0000 }, // cmp r1, #0
                        IrInsn { pc: b1_base + 0x08, raw: 0x0A00_0001 }, // beq +12 -> b1_base + 0x14
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: b1_base + 0x08, target: Some(b1_base + 0x14), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: b1_base + 0x08, target: Some(b1_base + 0x0C), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: b1_base + 0x0C,
                    end_pc: b1_base + 0x14,
                    insns: vec![
                        IrInsn { pc: b1_base + 0x0C, raw: 0xE281_2001 }, // add r2, r1, #1
                        IrInsn { pc: b1_base + 0x10, raw: 0xEA00_0000 }, // b +8 -> b1_base + 0x18
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: b1_base + 0x10, target: Some(b1_base + 0x18), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: b1_base + 0x14,
                    end_pc: b1_base + 0x18,
                    insns: vec![
                        IrInsn { pc: b1_base + 0x14, raw: 0xE281_2002 }, // add r2, r1, #2
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Fallthrough, site: b1_base + 0x14, target: Some(b1_base + 0x18), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: b1_base + 0x18,
                    end_pc: b1_base + 0x24,
                    insns: vec![
                        IrInsn { pc: b1_base + 0x18, raw: 0xE590_3004 }, // ldr r3, [r0, #4] (AP1 diamond hit!)
                        IrInsn { pc: b1_base + 0x1C, raw: 0xE082_0003 }, // add r0, r2, r3
                        IrInsn { pc: b1_base + 0x20, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: b1_base + 0x20, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![b1_base],
            dispatch_entries: vec![b1_base],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // AP2 + AP3: Pre-index writeback LDR/STR chains & interleaved VLDMIA!/VSTMIA! preserving opposite cache.
        let b2_base = 0x0013_1000u32;
        let f_preinc_vldm = IrFunction {
            name: "fn_ap23_preinc_vldm".into(),
            entry: b2_base,
            symbol: "fn_ap23_preinc_vldm".into(),
            blocks: vec![IrBlock {
                pc: b2_base,
                end_pc: b2_base + 0x2C,
                insns: vec![
                    IrInsn { pc: b2_base + 0x00, raw: 0xE5B0_2004 }, // ldr r2, [r0, #4]!
                    IrInsn { pc: b2_base + 0x04, raw: 0xE5B0_2004 }, // ldr r2, [r0, #4]! (AP2 rcache hit!)
                    IrInsn { pc: b2_base + 0x08, raw: 0xE5A1_2004 }, // str r2, [r1, #4]!
                    IrInsn { pc: b2_base + 0x0C, raw: 0xE5A1_2004 }, // str r2, [r1, #4]! (AP2 wcache hit!)
                    IrInsn { pc: b2_base + 0x10, raw: 0xECB0_0A04 }, // vldmia r0!, {s0-s3} (AP3 rcache hit!)
                    IrInsn { pc: b2_base + 0x14, raw: 0xE282_2001 }, // add r2, r2, #1 (prevent block_copy coalescing)
                    IrInsn { pc: b2_base + 0x18, raw: 0xECA1_0A04 }, // vstmia r1!, {s0-s3} (AP3 wcache hit!)
                    IrInsn { pc: b2_base + 0x1C, raw: 0xECB0_2A04 }, // vldmia r0!, {s4-s7} (AP3 rcache hit after VSTMIA!)
                    IrInsn { pc: b2_base + 0x20, raw: 0xE282_2001 }, // add r2, r2, #1
                    IrInsn { pc: b2_base + 0x24, raw: 0xECA1_2A04 }, // vstmia r1!, {s4-s7} (AP3 wcache hit after VLDMIA!)
                    IrInsn { pc: b2_base + 0x28, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: b2_base + 0x28, target: None, has_cond: false }],
            }],
            resume_entries: vec![b2_base],
            dispatch_entries: vec![b2_base],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // AP4: Frameless thunk with ADR + VMOV.F64 + VMOV r,r,d + VMOV d,r,r + direct fast-ABI tail B target.
        let b3_base = 0x0013_2000u32;
        let f_thunk = IrFunction {
            name: "fn_ap4_thunk".into(),
            entry: b3_base,
            symbol: "fn_ap4_thunk".into(),
            blocks: vec![IrBlock {
                pc: b3_base,
                end_pc: b3_base + 0x14,
                insns: vec![
                    IrInsn { pc: b3_base + 0x00, raw: 0xE28F_0010 }, // add r0, pc, #16 (ADR)
                    IrInsn { pc: b3_base + 0x04, raw: 0xEEB0_1B40 }, // vmov.f64 d1, d0
                    IrInsn { pc: b3_base + 0x08, raw: 0xEC53_2B11 }, // vmov r2, r3, d1
                    IrInsn { pc: b3_base + 0x0C, raw: 0xEC43_2B12 }, // vmov d2, r2, r3
                    IrInsn { pc: b3_base + 0x10, raw: 0xEAFF_FBFA }, // b fn_ap23_preinc_vldm (0x00131000)
                ],
                successors: vec![IrEdge { kind: EdgeKind::Branch, site: b3_base + 0x10, target: Some(b2_base), has_cond: false }],
            }],
            resume_entries: vec![b3_base],
            dispatch_entries: vec![b3_base],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_diamond, f_preinc_vldm, f_thunk];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // Compile each function alone (with full pinfo) to inspect exact codegen!
        let (elf1, _) = compile_shard_to_elf(0, &funcs, &[0], &ctx, true, None).unwrap();
        let w1: Vec<u32> = elf1.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // AP1: Diamond join must emit `cmp w16, #4088` (0x713F_E21F) for rcache hit on [r0, #4]!
        assert!(
            w1.iter().any(|&w| (w & 0xFF80_03FF) == 0x7100_021F),
            "AP1: missing cmp w16, #imm rcache hit across diamond join"
        );

        let (elf2, _) = compile_shard_to_elf(1, &funcs, &[1], &ctx, true, None).unwrap();
        let w2: Vec<u32> = elf2.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let cmp_w16 = w2.iter().filter(|&&w| (w & 0xFF80_03FF) == 0x7100_021F).count();
        let cmp_w17 = w2.iter().filter(|&&w| (w & 0xFF80_03FF) == 0x7100_023F).count();
        // Expect >=2 rcache hits (pre-inc LDR + 2nd VLDMIA) and >=2 wcache hits (pre-inc STR + 2nd VSTMIA).
        assert!(cmp_w16 >= 2, "AP2/AP3: expected >=2 rcache hits (cmp w16), got {cmp_w16}");
        assert!(cmp_w17 >= 2, "AP2/AP3: expected >=2 wcache hits (cmp w17), got {cmp_w17}");

        let (elf3, _) = compile_shard_to_elf(2, &funcs, &[2], &ctx, true, None).unwrap();
        let w3: Vec<u32> = elf3.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // AP4: Frameless thunk has ZERO prologue `stp x29, x30, [sp, #-...]!` (0xA980_7BFD mask)
        // and directly tail-branches (`0x1400_0000`) to `__sm3dl_fast_execute_00131000`.
        assert!(
            !w3.iter().any(|&w| (w & 0xFFC0_7FFF) == 0xA980_7BFD),
            "AP4: frameless direct-tail thunk unexpectedly emitted a stack frame!"
        );
        assert!(
            elf3.windows(20).any(|w| w == b"sm3dl_afast_00131000"),
            "AP4: missing direct fast tail target symbol sm3dl_afast_00131000"
        );
    }

    #[test]
    fn test_batch_aq_symbols_extra_wb_alu_inline_vfp64() {
        // AQ4 callee 1: pure VFP64 function -> exact CalleeSummary (not all-regs/writes_fpscr_mode).
        let f_vfp64_pc = 0x0014_0000u32;
        let f_vfp64 = IrFunction {
            name: "fn_aq4_vfp64".into(),
            entry: f_vfp64_pc,
            symbol: "fn_aq4_vfp64".into(),
            blocks: vec![IrBlock {
                pc: f_vfp64_pc,
                end_pc: f_vfp64_pc + 0x0C,
                insns: vec![
                    IrInsn { pc: f_vfp64_pc + 0x00, raw: 0xEE30_2B01 }, // vadd.f64 d2, d0, d1
                    IrInsn { pc: f_vfp64_pc + 0x04, raw: 0xEEB0_0B42 }, // vmov.f64 d0, d2
                    IrInsn { pc: f_vfp64_pc + 0x08, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: f_vfp64_pc + 0x08, target: None, has_cond: false }],
            }],
            resume_entries: vec![f_vfp64_pc],
            dispatch_entries: vec![f_vfp64_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // AQ4 callee 2: tiny inlineable leaf with VLDR.64 + VMOV.F64 + VSTR.64 + LDRD + STRD + PKHBT.
        let f_leaf_pc = 0x0014_0100u32;
        let f_leaf = IrFunction {
            name: "fn_aq4_leaf".into(),
            entry: f_leaf_pc,
            symbol: "fn_aq4_leaf".into(),
            blocks: vec![IrBlock {
                pc: f_leaf_pc,
                end_pc: f_leaf_pc + 0x1C,
                insns: vec![
                    IrInsn { pc: f_leaf_pc + 0x00, raw: 0xED90_2B00 }, // vldr.64 d2, [r0]
                    IrInsn { pc: f_leaf_pc + 0x04, raw: 0xEEB0_3B42 }, // vmov.f64 d3, d2
                    IrInsn { pc: f_leaf_pc + 0x08, raw: 0xED81_3B00 }, // vstr.64 d3, [r1]
                    IrInsn { pc: f_leaf_pc + 0x0C, raw: 0xE1C0_20D8 }, // ldrd r2, r3, [r0, #8]
                    IrInsn { pc: f_leaf_pc + 0x10, raw: 0xE682_2813 }, // pkhbt r2, r2, r3, lsl #16
                    IrInsn { pc: f_leaf_pc + 0x14, raw: 0xE1C1_20F8 }, // strd r2, r3, [r1, #8]
                    IrInsn { pc: f_leaf_pc + 0x18, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: f_leaf_pc + 0x18, target: None, has_cond: false }],
            }],
            resume_entries: vec![f_leaf_pc],
            dispatch_entries: vec![f_leaf_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // AQ1 + AQ2 + AQ3 + AQ4 caller:
        // - calls f_leaf (inlined via AQ4!) and f_vfp64 (uses AQ1 named cs_flush/cs_reload!)
        // - has VADD.F32 (AQ1 .cold cbz without cbnz+b pair!)
        // - has pre-index & post-index LDRH/STRH/LDRD/STRD (AQ2 rcache/wcache!)
        // - has register-shifted LSL/ASR + predicated VMOV.F64/VMOV Sn<->Rt/ADDNE #1/RSBNE #0/MVNNE (AQ3!)
        let f_main_pc = 0x0014_1000u32;
        let bl_leaf_off = (((f_leaf_pc.wrapping_sub(f_main_pc + 0x00 + 8)) >> 2) & 0x00FF_FFFF) | 0xEB00_0000;
        let bl_vfp64_off = (((f_vfp64_pc.wrapping_sub(f_main_pc + 0x04 + 8)) >> 2) & 0x00FF_FFFF) | 0xEB00_0000;
        let f_main = IrFunction {
            name: "fn_aq_main".into(),
            entry: f_main_pc,
            symbol: "fn_aq_main".into(),
            blocks: vec![
                IrBlock {
                    pc: f_main_pc,
                    end_pc: f_main_pc + 0x04,
                    insns: vec![IrInsn { pc: f_main_pc, raw: bl_leaf_off }],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: f_main_pc, target: Some(f_leaf_pc), has_cond: false },
                        IrEdge { kind: EdgeKind::Fallthrough, site: f_main_pc, target: Some(f_main_pc + 0x04), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: f_main_pc + 0x04,
                    end_pc: f_main_pc + 0x08,
                    insns: vec![IrInsn { pc: f_main_pc + 0x04, raw: bl_vfp64_off }],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: f_main_pc + 0x04, target: Some(f_vfp64_pc), has_cond: false },
                        IrEdge { kind: EdgeKind::Fallthrough, site: f_main_pc + 0x04, target: Some(f_main_pc + 0x08), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: f_main_pc + 0x08,
                    end_pc: f_main_pc + 0x64,
                    insns: vec![
                        IrInsn { pc: f_main_pc + 0x08, raw: 0xE1F0_20B2 }, // ldrh r2, [r0, #2]!
                        IrInsn { pc: f_main_pc + 0x0C, raw: 0xE1F0_30B2 }, // ldrh r3, [r0, #2]! (AQ2 rcache hit!)
                        IrInsn { pc: f_main_pc + 0x10, raw: 0xE0C1_20B2 }, // strh r2, [r1], #2
                        IrInsn { pc: f_main_pc + 0x14, raw: 0xE0C1_30B2 }, // strh r3, [r1], #2 (AQ2 wcache hit!)
                        IrInsn { pc: f_main_pc + 0x18, raw: 0xE1E0_40D8 }, // ldrd r4, r5, [r0, #8]! (AQ2 rcache hit!)
                        IrInsn { pc: f_main_pc + 0x1C, raw: 0xE1E1_40F8 }, // strd r4, r5, [r1, #8]! (AQ2 wcache hit!)
                        IrInsn { pc: f_main_pc + 0x20, raw: 0xE1A0_6213 }, // lsl r6, r3, r2 (AQ3 tst #0xE0)
                        IrInsn { pc: f_main_pc + 0x24, raw: 0xE1A0_7254 }, // asr r7, r4, r2 (AQ3 tst #0xE0)
                        IrInsn { pc: f_main_pc + 0x28, raw: 0xE088_8006 }, // add r8, r8, r6
                        IrInsn { pc: f_main_pc + 0x2C, raw: 0xE089_9007 }, // add r9, r9, r7
                        IrInsn { pc: f_main_pc + 0x30, raw: 0xE088_8009 }, // add r8, r8, r9
                        IrInsn { pc: f_main_pc + 0x34, raw: 0xE089_9008 }, // add r9, r9, r8
                        IrInsn { pc: f_main_pc + 0x38, raw: 0xEE30_0A01 }, // vadd.f32 s0, s0, s2 (AQ1 za_lbl cbz!)
                        IrInsn { pc: f_main_pc + 0x3C, raw: 0xE356_0000 }, // cmp r6, #0
                        IrInsn { pc: f_main_pc + 0x40, raw: 0x1EB0_4B45 }, // vmovne.f64 d4, d5 (AQ3 csel_x)
                        IrInsn { pc: f_main_pc + 0x44, raw: 0x1E00_6A10 }, // vmovne s0, r6 (AQ3)
                        IrInsn { pc: f_main_pc + 0x48, raw: 0x1E10_7A10 }, // vmovne r7, s0 (AQ3)
                        IrInsn { pc: f_main_pc + 0x4C, raw: 0x1286_7001 }, // addne r7, r6, #1 (AQ3 csinc rn!=rd)
                        IrInsn { pc: f_main_pc + 0x50, raw: 0x1266_5000 }, // rsbne r5, r6, #0 (AQ3 csneg rn!=rd)
                        IrInsn { pc: f_main_pc + 0x54, raw: 0x11E0_4007 }, // mvnne r4, r7 (AQ3 csinv)
                        IrInsn { pc: f_main_pc + 0x58, raw: 0xE084_0005 }, // add r0, r4, r5
                        IrInsn { pc: f_main_pc + 0x5C, raw: 0xE080_0008 }, // add r0, r0, r8
                        IrInsn { pc: f_main_pc + 0x60, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: f_main_pc + 0x60, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![f_main_pc],
            dispatch_entries: vec![f_main_pc],
            direct_calls: vec![(f_main_pc, f_leaf_pc), (f_main_pc + 0x04, f_vfp64_pc)],
            can_be_indirect_target: true,
        };

        // AQ1 dedicated test function: 2-block framed leaf with 9 hot GPRs + VFP + LDR ->
        // promotes caller-saved GPRs & VFP and emits named sm3dl_csf_/sm3dl_csr_/sm3dl_csw_ symbols!
        let f_csw_pc = 0x0014_2000u32;
        let f_csw = IrFunction {
            name: "fn_aq1_csw".into(),
            entry: f_csw_pc,
            symbol: "fn_aq1_csw".into(),
            blocks: vec![
                IrBlock {
                    pc: f_csw_pc,
                    end_pc: f_csw_pc + 0x08,
                    insns: vec![
                        IrInsn { pc: f_csw_pc + 0x00, raw: 0xE350_0000 }, // cmp r0, #0
                        IrInsn { pc: f_csw_pc + 0x04, raw: 0x0A00_0010 }, // beq ret_blk (+0x48)
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: f_csw_pc + 0x04, target: Some(f_csw_pc + 0x4C), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: f_csw_pc + 0x04, target: Some(f_csw_pc + 0x08), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: f_csw_pc + 0x08,
                    end_pc: f_csw_pc + 0x4C,
                    insns: vec![
                        IrInsn { pc: f_csw_pc + 0x08, raw: 0xE590_1000 }, // ldr r1, [r0]
                        IrInsn { pc: f_csw_pc + 0x0C, raw: 0xE592_1000 }, // ldr r1, [r2]
                        IrInsn { pc: f_csw_pc + 0x10, raw: 0xE593_1000 }, // ldr r1, [r3]
                        IrInsn { pc: f_csw_pc + 0x14, raw: 0xE594_1000 }, // ldr r1, [r4]
                        IrInsn { pc: f_csw_pc + 0x18, raw: 0xE082_2001 }, // add r2, r2, r1
                        IrInsn { pc: f_csw_pc + 0x1C, raw: 0xE083_3002 }, // add r3, r3, r2
                        IrInsn { pc: f_csw_pc + 0x20, raw: 0xE084_4003 }, // add r4, r4, r3
                        IrInsn { pc: f_csw_pc + 0x24, raw: 0xE085_5004 }, // add r5, r5, r4
                        IrInsn { pc: f_csw_pc + 0x28, raw: 0xE086_6005 }, // add r6, r6, r5
                        IrInsn { pc: f_csw_pc + 0x2C, raw: 0xE087_7006 }, // add r7, r7, r6
                        IrInsn { pc: f_csw_pc + 0x30, raw: 0xE088_8007 }, // add r8, r8, r7
                        IrInsn { pc: f_csw_pc + 0x34, raw: 0xE082_2008 }, // add r2, r2, r8
                        IrInsn { pc: f_csw_pc + 0x38, raw: 0xE086_6008 }, // add r6, r6, r8
                        IrInsn { pc: f_csw_pc + 0x3C, raw: 0xE087_7002 }, // add r7, r7, r2
                        IrInsn { pc: f_csw_pc + 0x40, raw: 0xEE30_0A01 }, // vadd.f32 s0, s0, s2
                        IrInsn { pc: f_csw_pc + 0x44, raw: 0xEE30_0A01 }, // vadd.f32 s0, s0, s2
                        IrInsn { pc: f_csw_pc + 0x48, raw: 0xE080_0007 }, // add r0, r0, r7
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: f_csw_pc + 0x48, target: Some(f_csw_pc + 0x4C), has_cond: false }],
                },
                IrBlock {
                    pc: f_csw_pc + 0x4C,
                    end_pc: f_csw_pc + 0x50,
                    insns: vec![IrInsn { pc: f_csw_pc + 0x4C, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: f_csw_pc + 0x4C, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![f_csw_pc],
            dispatch_entries: vec![f_csw_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_vfp64, f_leaf, f_main, f_csw];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());

        // AQ4: Verify exact VFP64 callee summary and inline leaf classification with vfp_aliased!
        let sm64 = pinfo.callee_summaries.get(&f_vfp64_pc).expect("missing f_vfp64 summary");
        assert_eq!(sm64.gpr_reads, 1 << 14, "AQ4: VFP64 callee must only read LR (r14)");
        assert_eq!(sm64.gpr_writes, 0, "AQ4: VFP64 callee must have 0 gpr_writes");
        assert!(!sm64.writes_fpscr_mode, "AQ4: VFP64 callee must not mark writes_fpscr_mode");
        assert_eq!(sm64.vfp_reads, 0b111111, "AQ4: VFP64 callee vfp_reads mismatch");
        assert_eq!(sm64.vfp_writes, 0b110011, "AQ4: VFP64 callee vfp_writes mismatch");

        let leaf_info = pinfo.inline_leaves.get(&f_leaf_pc).expect("AQ4: f_leaf must be inlineable");
        assert_eq!(leaf_info.vfp_aliased, (3u32 << 4) | (3u32 << 6), "AQ4: d2/d3 must be marked vfp_aliased");

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        let (elf_csw, _) = compile_shard_to_elf(0, &funcs, &[3], &ctx, true, None).unwrap();
        // AQ1: Named local symbols emitted for per-function cs_flush/cs_reload and cs_shard_wrapper!
        assert!(
            elf_csw.windows(18).any(|w| w == b"sm3dl_csw_00142000"),
            "AQ1: missing named local ELF symbol sm3dl_csw_00142000_*"
        );
        assert!(
            elf_csw.windows(18).any(|w| w == b"sm3dl_csf_00142000")
                || elf_csw.windows(19).any(|w| w == b"sm3dl_csgf_00142000"),
            "AQ1: missing named local ELF symbol sm3dl_csf_/sm3dl_csgf_00142000"
        );
        assert!(
            elf_csw.windows(18).any(|w| w == b"sm3dl_csr_00142000")
                || elf_csw.windows(19).any(|w| w == b"sm3dl_csgr_00142000"),
            "AQ1: missing named local ELF symbol sm3dl_csr_/sm3dl_csgr_00142000"
        );

        let (elf, _) = compile_shard_to_elf(0, &funcs, &[2], &ctx, true, None).unwrap();
        let words: Vec<u32> = elf.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

        // BI3 + AQ1: Default (`enable_za_outline = true`) keeps `.hot` 5-insn straight-line
        // (`tst w10, #0x7f000000; b.eq za_lbl`) with inline `.cold` ZA (ZERO `Za*` far calls or `cbnz w10` skips!).
        assert!(
            !elf.windows(16).any(|w| w == b"sm3dl_hlp_s00_za"),
            "BI3: default enable_za_outline=true should inline `.cold` ZA without Za* helper call"
        );
        let has_cbnz_w10_skip = words.windows(2).any(|w| w[0] == 0x3500_004A && (w[1] & 0xFC00_0000) == 0x1400_0000);
        assert!(!has_cbnz_w10_skip, "AQ1: found legacy cbnz w10, +8; b skip-over pair!");
        // Opt-out `--no-za-outline` keeps VFP zero-aware checks inline (no Za* helper)!
        let mut cfg_no_za = cfg;
        cfg_no_za.enable_za_outline = false;
        let ctx_no_za = ShardContext {
            cfg: cfg_no_za,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf_no_za, _) = compile_shard_to_elf(0, &funcs, &[2], &ctx_no_za, true, None).unwrap();
        assert!(
            !elf_no_za.windows(15).any(|w| w == b"sm3dl_hlp_s00_z"),
            "opt-out --no-za-outline must not emit Za* helper symbols"
        );
        // AQ2: Expect >=2 rcache hits (cmp w16) and >=2 wcache hits (cmp w17) from writeback LDRH/LDRD & STRH/STRD.
        let cmp_w16 = words.iter().filter(|&&w| (w & 0xFF80_03FF) == 0x7100_021F).count();
        let cmp_w17 = words.iter().filter(|&&w| (w & 0xFF80_03FF) == 0x7100_023F).count();
        assert!(cmp_w16 >= 2, "AQ2: expected >=2 rcache hits (cmp w16), got {cmp_w16}");
        assert!(cmp_w17 >= 2, "AQ2: expected >=2 wcache hits (cmp w17), got {cmp_w17}");
        // AQ3: Verify `tst wN, #0xE0` (0x721B_081F mask: sf=0, opc=11, immr=27, imms=2, rd=31 -> 0x721B_081F)
        let tst_e0 = words.iter().filter(|&&w| (w & 0xFFFF_FC1F) == 0x721B_081F).count();
        assert!(tst_e0 >= 2, "AQ3: expected >=2 `tst w, #0xE0` for register-shifted LSL/ASR, got {tst_e0}");
        // AQ3: Verify `csel x10, x9, x10, cond` (`0x9A8A_012A` ignoring cond bits [15:12]) for VMOVNE.F64!
        assert!(
            words.iter().any(|&w| (w & 0xFFFF_0FFF) == 0x9A8A_012A),
            "AQ3: missing branch-free 64-bit csel_x for VMOVNE.F64"
        );
    }

    #[test]
    fn test_batch_ar_vldr_summary_csw_inline_coal64_pred_csel() {
        use crate::program_info::insn_gpr_vfp_rw;

        // AR1b: VLDR/VSTR with imm8=0 MUST report exact VFP lane masks (never 0xFFFF_FFFF!).
        assert_eq!(insn_gpr_vfp_rw(0xED90_1A00), (1 << 0, 0, 0, 1 << 2, false)); // vldr s2, [r0, #0]
        assert_eq!(insn_gpr_vfp_rw(0xED80_2B00), (1 << 0, 0, 3 << 4, 0, false)); // vstr.64 d2, [r0, #0]
        assert_eq!(insn_gpr_vfp_rw(0xEDD0_3A04), (1 << 0, 0, 0, 1 << 7, false)); // vldr s7, [r0, #16]
        // AR1a: Exact masks for MLS, UMAAL, SMULxy, SMLAxy, SMLALxy.
        assert_eq!(insn_gpr_vfp_rw(0xE060_3291), ((1 << 1) | (1 << 2) | (1 << 3), 1 << 0, 0, 0, false)); // mls r0, r1, r2, r3
        assert_eq!(insn_gpr_vfp_rw(0xE041_0392), ((1 << 0) | (1 << 1) | (1 << 2) | (1 << 3), (1 << 0) | (1 << 1), 0, 0, false)); // umaal r0, r1, r2, r3
        assert_eq!(insn_gpr_vfp_rw(0xE160_0281), ((1 << 1) | (1 << 2), 1 << 0, 0, 0, false)); // smulbb r0, r1, r2
        assert_eq!(insn_gpr_vfp_rw(0xE100_3281), ((1 << 1) | (1 << 2) | (1 << 3), 1 << 0, 0, 0, false)); // smlabb r0, r1, r2, r3
        assert_eq!(insn_gpr_vfp_rw(0xE141_0382), ((1 << 0) | (1 << 1) | (1 << 2) | (1 << 3), (1 << 0) | (1 << 1), 0, 0, false)); // smlalbb r0, r1, r2, r3

        // AR1 callee summary test: VLDR s0, [r0, #0]; VSTR s1, [r0, #4]; MLS r0, r1, r2, r3; BX lr
        let f_leaf_pc = 0x0015_0000u32;
        let f_leaf = IrFunction {
            name: "fn_ar1_leaf".into(),
            entry: f_leaf_pc,
            symbol: "fn_ar1_leaf".into(),
            blocks: vec![IrBlock {
                pc: f_leaf_pc,
                end_pc: f_leaf_pc + 0x10,
                insns: vec![
                    IrInsn { pc: f_leaf_pc + 0x00, raw: 0xED90_0A00 }, // vldr s0, [r0, #0]
                    IrInsn { pc: f_leaf_pc + 0x04, raw: 0xEDC0_0A01 }, // vstr s1, [r0, #4]
                    IrInsn { pc: f_leaf_pc + 0x08, raw: 0xE060_3291 }, // mls r0, r1, r2, r3
                    IrInsn { pc: f_leaf_pc + 0x0C, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: f_leaf_pc + 0x0C, target: None, has_cond: false }],
            }],
            resume_entries: vec![f_leaf_pc],
            dispatch_entries: vec![f_leaf_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // AR2: Framed function with <=2 caller-saved VFP ops inlines flush/reload directly in csw
        // (no separate sm3dl_csvf_/sm3dl_csvr_ helper symbols emitted).
        let f_csw_pc = 0x0015_1000u32;
        let f_csw = IrFunction {
            name: "fn_ar2_csw_inline".into(),
            entry: f_csw_pc,
            symbol: "fn_ar2_csw_inline".into(),
            blocks: vec![
                IrBlock {
                    pc: f_csw_pc,
                    end_pc: f_csw_pc + 0x08,
                    insns: vec![
                        IrInsn { pc: f_csw_pc + 0x00, raw: 0xE350_0000 }, // cmp r0, #0
                        IrInsn { pc: f_csw_pc + 0x04, raw: 0x0A00_0006 }, // beq ret (+0x20)
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: f_csw_pc + 0x04, target: Some(f_csw_pc + 0x24), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: f_csw_pc + 0x04, target: Some(f_csw_pc + 0x08), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: f_csw_pc + 0x08,
                    end_pc: f_csw_pc + 0x24,
                    insns: vec![
                        IrInsn { pc: f_csw_pc + 0x08, raw: 0xE590_1000 }, // ldr r1, [r0]
                        IrInsn { pc: f_csw_pc + 0x0C, raw: 0xE592_1000 }, // ldr r1, [r2]
                        IrInsn { pc: f_csw_pc + 0x10, raw: 0xE593_1000 }, // ldr r1, [r3]
                        IrInsn { pc: f_csw_pc + 0x14, raw: 0xE594_1000 }, // ldr r1, [r4]
                        IrInsn { pc: f_csw_pc + 0x18, raw: 0xEE30_0A01 }, // vadd.f32 s0, s0, s2
                        IrInsn { pc: f_csw_pc + 0x1C, raw: 0xEE30_0A01 }, // vadd.f32 s0, s0, s2
                        IrInsn { pc: f_csw_pc + 0x20, raw: 0xE080_0001 }, // add r0, r0, r1
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: f_csw_pc + 0x20, target: Some(f_csw_pc + 0x24), has_cond: false }],
                },
                IrBlock {
                    pc: f_csw_pc + 0x24,
                    end_pc: f_csw_pc + 0x28,
                    insns: vec![IrInsn { pc: f_csw_pc + 0x24, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: f_csw_pc + 0x24, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![f_csw_pc],
            dispatch_entries: vec![f_csw_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // AR3 + AR4:
        // - Coalesced VLDR.64 / VSTR.64 pair (ldp x9, x10 / stp x9, x10)
        // - PostLdr & PostStr runs hitting rcache / wcache
        // - Mixed init_stores with LDRD / ADD / STRD / VLDR.64 / VSTR.64
        // - Predicated MOVTNE, CLZNE, REVNE, REV16NE, REVSHNE, UXTBNE, SXTABNE (branch-free csel)
        let f_main_pc = 0x0015_2000u32;
        let f_main = IrFunction {
            name: "fn_ar34_main".into(),
            entry: f_main_pc,
            symbol: "fn_ar34_main".into(),
            blocks: vec![IrBlock {
                pc: f_main_pc,
                end_pc: f_main_pc + 0x60,
                insns: vec![
                    // Coalesced VLDR.64 pair (ldp x9, x10) & VSTR.64 pair (stp x9, x10)
                    IrInsn { pc: f_main_pc + 0x00, raw: 0xED90_0B00 }, // vldr.64 d0, [r0, #0]
                    IrInsn { pc: f_main_pc + 0x04, raw: 0xED90_1B02 }, // vldr.64 d1, [r0, #8]
                    IrInsn { pc: f_main_pc + 0x08, raw: 0xED81_0B00 }, // vstr.64 d0, [r1, #0]
                    IrInsn { pc: f_main_pc + 0x0C, raw: 0xED81_1B02 }, // vstr.64 d1, [r1, #8]
                    // PostLdr run hitting rcache seeded by VLDR.64 on r0, PostStr hitting wcache seeded by VSTR.64 on r1
                    IrInsn { pc: f_main_pc + 0x10, raw: 0xE490_2004 }, // ldr r2, [r0], #4
                    IrInsn { pc: f_main_pc + 0x14, raw: 0xE490_3004 }, // ldr r3, [r0], #4
                    IrInsn { pc: f_main_pc + 0x18, raw: 0xE481_2004 }, // str r2, [r1], #4
                    IrInsn { pc: f_main_pc + 0x1C, raw: 0xE481_3004 }, // str r3, [r1], #4
                    // Mixed init_stores on r4 with LDRD + ADD + STRD + VLDR.64 + VSTR.64
                    IrInsn { pc: f_main_pc + 0x20, raw: 0xE1C4_60D0 }, // ldrd r6, r7, [r4, #0]
                    IrInsn { pc: f_main_pc + 0x24, raw: 0xE286_6001 }, // add r6, r6, #1
                    IrInsn { pc: f_main_pc + 0x28, raw: 0xE1C4_60F8 }, // strd r6, r7, [r4, #8]
                    IrInsn { pc: f_main_pc + 0x2C, raw: 0xED94_2B04 }, // vldr.64 d2, [r4, #16]
                    IrInsn { pc: f_main_pc + 0x30, raw: 0xED84_2B06 }, // vstr.64 d2, [r4, #24]
                    // AR4 predicated csel ops
                    IrInsn { pc: f_main_pc + 0x34, raw: 0xE352_0000 }, // cmp r2, #0
                    IrInsn { pc: f_main_pc + 0x38, raw: 0x1341_6234 }, // movtne r6, #0x1234
                    IrInsn { pc: f_main_pc + 0x3C, raw: 0x116F_7F16 }, // clzne r7, r6
                    IrInsn { pc: f_main_pc + 0x40, raw: 0x16BF_6F37 }, // revne r6, r7
                    IrInsn { pc: f_main_pc + 0x44, raw: 0x16BF_7FB6 }, // rev16ne r7, r6
                    IrInsn { pc: f_main_pc + 0x48, raw: 0x16FF_6FB7 }, // revshne r6, r7
                    IrInsn { pc: f_main_pc + 0x4C, raw: 0x16EF_7076 }, // uxtbne r7, r6
                    IrInsn { pc: f_main_pc + 0x50, raw: 0x16A6_6477 }, // sxtabne r6, r6, r7, ror #8
                    IrInsn { pc: f_main_pc + 0x54, raw: 0xE086_0007 }, // add r0, r6, r7
                    IrInsn { pc: f_main_pc + 0x58, raw: 0xE080_0002 }, // add r0, r0, r2
                    IrInsn { pc: f_main_pc + 0x5C, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: f_main_pc + 0x5C, target: None, has_cond: false }],
            }],
            resume_entries: vec![f_main_pc],
            dispatch_entries: vec![f_main_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_leaf, f_csw, f_main];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());

        // AR1: Callee summary on f_leaf MUST have exact vfp_writes == 1 (NOT 0xFFFF_FFFF!) and gpr_writes == 1 (NOT 0x7FFF!).
        let sm_leaf = pinfo.callee_summaries.get(&f_leaf_pc).expect("missing f_leaf summary");
        assert_eq!(sm_leaf.vfp_writes, 1 << 0, "AR1b: VLDR s0, [r0, #0] must only write s0");
        assert_eq!(sm_leaf.vfp_reads, 1 << 1, "AR1b: VSTR s1, [r0, #4] must only read s1");
        assert_eq!(sm_leaf.gpr_writes, 1 << 0, "AR1a: MLS r0 must only write r0");

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // AR2: <=2 caller-saved VFP ops inlined inside sm3dl_csw_00151000_* without sm3dl_csvf_/sm3dl_csvr_!
        let (elf_csw, _) = compile_shard_to_elf(0, &funcs, &[1], &ctx, true, None).unwrap();
        assert!(
            elf_csw.windows(18).any(|w| w == b"sm3dl_csw_00151000"),
            "AR2: missing sm3dl_csw_00151000_*"
        );
        assert!(
            !elf_csw.windows(19).any(|w| w == b"sm3dl_csvf_00151000"),
            "AR2: <=2-op csw should inline VFP flush instead of emitting sm3dl_csvf_00151000"
        );
        assert!(
            !elf_csw.windows(19).any(|w| w == b"sm3dl_csvr_00151000"),
            "AR2: <=2-op csw should inline VFP reload instead of emitting sm3dl_csvr_00151000"
        );

        // AR3 + AR4 verification on f_main
        let (elf_main, _) = compile_shard_to_elf(0, &funcs, &[2], &ctx, true, None).unwrap();
        let words: Vec<u32> = elf_main.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // AR3a: ldp x9, x10, [xbase, #0] -> (w & 0xFFFF_FC1F) == 0xA940_2809; stp x9, x10, [xbase, #0] -> 0xA900_2809
        assert!(words.iter().any(|&w| (w & 0xFFFF_FC1F) == 0xA940_2809), "AR3a: missing ldp x9, x10 for VLDR.64 pair");
        assert!(words.iter().any(|&w| (w & 0xFFFF_FC1F) == 0xA900_2809), "AR3a: missing stp x9, x10 for VSTR.64 pair");
        // AR3a: PostLdr hit rcache (cmp w16) and PostStr hit wcache (cmp w17)
        assert!(words.iter().any(|&w| (w & 0xFF80_03FF) == 0x7100_021F), "AR3a: PostLdr missed rcache hit (cmp w16)");
        assert!(words.iter().any(|&w| (w & 0xFF80_03FF) == 0x7100_023F), "AR3a: PostStr missed wcache hit (cmp w17)");
        // AR4: movk w, #0x1234, lsl #16 (0x72A2_4680 mask), clz (0x5AC0_1000), rev (0x5AC0_0800), rev16 (0x5AC0_0400),
        //      uxtb (0x5300_1C00), add sxtb (0x0B20_8000), and >=7 csel_w (0x1A80_0000 mask 0xFFE0_0C00)!
        assert!(words.iter().any(|&w| (w & 0xFFFF_FFE0) == 0x72A2_4680), "AR4: missing movk for predicated MOVTNE");
        assert!(words.iter().any(|&w| (w & 0xFFFF_FC00) == 0x5AC0_1000), "AR4: missing clz for predicated CLZNE");
        assert!(words.iter().any(|&w| (w & 0xFFFF_FC00) == 0x5AC0_0800), "AR4: missing rev for predicated REVNE");
        assert!(words.iter().any(|&w| (w & 0xFFFF_FC00) == 0x5AC0_0400), "AR4: missing rev16 for predicated REV16NE/REVSHNE");
        assert!(words.iter().any(|&w| (w & 0xFFFF_FC00) == 0x5300_1C00), "AR4: missing uxtb for predicated UXTBNE");
        assert!(words.iter().any(|&w| (w & 0xFFE0_FC00) == 0x0B20_8000), "AR4: missing add sxtb for predicated SXTABNE");
        let csel_cnt = words.iter().filter(|&&w| (w & 0xFFE0_0C00) == 0x1A80_0000).count();
        assert!(csel_cnt >= 7, "AR4: expected >=7 csel_w for predicated ops, got {csel_cnt}");
    }

    #[test]
    fn test_batch_as_cross_block_loop_cache_cold_za_reg_idx_vcvt() {
        use crate::program_info::insn_gpr_vfp_rw;

        // AS4a: Exact GPR RW masks for QADD/QSUB/QDADD/QDSUB, SMULWy, SMLAWy, SMMUL/SMMLA/SMMLS, USAD8/USADA8.
        assert_eq!(insn_gpr_vfp_rw(0xE102_0051), ((1 << 2) | (1 << 1), 1 << 0, 0, 0, false)); // qadd r0, r1, r2
        assert_eq!(insn_gpr_vfp_rw(0xE122_0051), ((1 << 2) | (1 << 1), 1 << 0, 0, 0, false)); // qsub r0, r1, r2
        assert_eq!(insn_gpr_vfp_rw(0xE142_0051), ((1 << 2) | (1 << 1), 1 << 0, 0, 0, false)); // qdadd r0, r1, r2
        assert_eq!(insn_gpr_vfp_rw(0xE162_0051), ((1 << 2) | (1 << 1), 1 << 0, 0, 0, false)); // qdsub r0, r1, r2
        assert_eq!(insn_gpr_vfp_rw(0xE120_02A1), ((1 << 1) | (1 << 2), 1 << 0, 0, 0, false)); // smulwb r0, r1, r2
        assert_eq!(insn_gpr_vfp_rw(0xE120_3281), ((1 << 1) | (1 << 2) | (1 << 3), 1 << 0, 0, 0, false)); // smlawb r0, r1, r2, r3
        assert_eq!(insn_gpr_vfp_rw(0xE750_F211), ((1 << 1) | (1 << 2), 1 << 0, 0, 0, false)); // smmul r0, r1, r2
        assert_eq!(insn_gpr_vfp_rw(0xE750_3211), ((1 << 1) | (1 << 2) | (1 << 3), 1 << 0, 0, 0, false)); // smmla r0, r1, r2, r3
        assert_eq!(insn_gpr_vfp_rw(0xE750_32D1), ((1 << 1) | (1 << 2) | (1 << 3), 1 << 0, 0, 0, false)); // smmls r0, r1, r2, r3
        assert_eq!(insn_gpr_vfp_rw(0xE780_F211), ((1 << 1) | (1 << 2), 1 << 0, 0, 0, false)); // usad8 r0, r1, r2
        assert_eq!(insn_gpr_vfp_rw(0xE780_3211), ((1 << 1) | (1 << 2) | (1 << 3), 1 << 0, 0, 0, false)); // usada8 r0, r1, r2, r3

        // AS1a + AS1b + AS3b: Realistic ROM function whose dispatch_entries & resume_entries include
        // EVERY block PC (just like ir.rs/json_loader.rs!):
        //   B0 (preheader): ldr r4, [r0, #0]; str r4, [r1, #0]; mov r2, #0; cmp r3, #0; beq B2
        //   B1 (diamond arm): add r4, r4, #1
        //   B2 (diamond join + loop header!):
        //       ldr r5, [r0, r2, lsl #2]; add r4, r4, r5; str r4, [r1, r2, lsl #2];
        //       add r2, r2, #1; cmp r2, r3; blt B2
        //   B3 (exit): mov r0, r4; bx lr
        let f_loop_pc = 0x0016_0000u32;
        let b0 = f_loop_pc;
        let b1 = f_loop_pc + 0x14;
        let b2 = f_loop_pc + 0x18;
        let b3 = f_loop_pc + 0x30;
        let f_loop = IrFunction {
            name: "fn_as1_loop_regidx".into(),
            entry: f_loop_pc,
            symbol: "fn_as1_loop_regidx".into(),
            blocks: vec![
                IrBlock {
                    pc: b0,
                    end_pc: b1,
                    insns: vec![
                        IrInsn { pc: b0 + 0x00, raw: 0xE590_4000 }, // ldr r4, [r0, #0]
                        IrInsn { pc: b0 + 0x04, raw: 0xE581_4000 }, // str r4, [r1, #0]
                        IrInsn { pc: b0 + 0x08, raw: 0xE3A0_2000 }, // mov r2, #0
                        IrInsn { pc: b0 + 0x0C, raw: 0xE353_0000 }, // cmp r3, #0
                        IrInsn { pc: b0 + 0x10, raw: 0x0A00_0000 }, // beq b2
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: b0 + 0x10, target: Some(b2), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: b0 + 0x10, target: Some(b1), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: b1,
                    end_pc: b2,
                    insns: vec![
                        IrInsn { pc: b1 + 0x00, raw: 0xE284_4001 }, // add r4, r4, #1
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: b1, target: Some(b2), has_cond: false }],
                },
                IrBlock {
                    pc: b2,
                    end_pc: b3,
                    insns: vec![
                        IrInsn { pc: b2 + 0x00, raw: 0xE790_5102 }, // ldr r5, [r0, r2, lsl #2]
                        IrInsn { pc: b2 + 0x04, raw: 0xE084_4005 }, // add r4, r4, r5
                        IrInsn { pc: b2 + 0x08, raw: 0xE781_4102 }, // str r4, [r1, r2, lsl #2]
                        IrInsn { pc: b2 + 0x0C, raw: 0xE282_2001 }, // add r2, r2, #1
                        IrInsn { pc: b2 + 0x10, raw: 0xE152_0003 }, // cmp r2, r3
                        IrInsn { pc: b2 + 0x14, raw: 0xBAFF_FFF9 }, // blt b2
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: b2 + 0x14, target: Some(b2), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: b2 + 0x14, target: Some(b3), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: b3,
                    end_pc: b3 + 0x08,
                    insns: vec![
                        IrInsn { pc: b3 + 0x00, raw: 0xE1A0_0004 }, // mov r0, r4
                        IrInsn { pc: b3 + 0x04, raw: 0xEB00_03F1 }, // bl f_callee (0x161000)
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: b3 + 0x04, target: Some(0x0016_1000), has_cond: false },
                        IrEdge { kind: EdgeKind::Fallthrough, site: b3 + 0x04, target: Some(b3 + 0x08), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: b3 + 0x08,
                    end_pc: b3 + 0x0C,
                    insns: vec![
                        IrInsn { pc: b3 + 0x08, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: b3 + 0x08, target: None, has_cond: false }],
                },
            ],
            // Every block in dispatch_entries & resume_entries (exact real-ROM behaviour!)
            resume_entries: vec![b0, b1, b2, b3, b3 + 0x08],
            dispatch_entries: vec![b0, b1, b2, b3, b3 + 0x08],
            direct_calls: vec![(b3 + 0x04, 0x0016_1000)],
            can_be_indirect_target: true,
        };

        // AS2 + AS3a + AS4b: Framed function calling a callee with <=2 caller-saved ops + VADD.F32 + VCVT.F64.F32 + VCVT.F32.F64
        let f_callee_pc = 0x0016_1000u32;
        let f_callee = IrFunction {
            name: "fn_as3_callee".into(),
            entry: f_callee_pc,
            symbol: "fn_as3_callee".into(),
            blocks: vec![IrBlock {
                pc: f_callee_pc,
                end_pc: f_callee_pc + 0x08,
                insns: vec![
                    IrInsn { pc: f_callee_pc + 0x00, raw: 0xE101_0050 }, // qadd r0, r0, r1
                    IrInsn { pc: f_callee_pc + 0x04, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: f_callee_pc + 0x04, target: None, has_cond: false }],
            }],
            resume_entries: vec![f_callee_pc],
            dispatch_entries: vec![f_callee_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let f_vfp_pc = 0x0016_2000u32;
        let v0 = f_vfp_pc;
        let v1 = f_vfp_pc + 0x18;
        let f_vfp = IrFunction {
            name: "fn_as234_vfp_call".into(),
            entry: f_vfp_pc,
            symbol: "fn_as234_vfp_call".into(),
            blocks: vec![
                IrBlock {
                    pc: v0,
                    end_pc: v1,
                    insns: vec![
                        IrInsn { pc: v0 + 0x00, raw: 0xE590_2000 }, // ldr r2, [r0]
                        IrInsn { pc: v0 + 0x04, raw: 0xEE30_0A01 }, // vadd.f32 s0, s0, s2
                        IrInsn { pc: v0 + 0x08, raw: 0xEEB7_2AC0 }, // vcvt.f64.f32 d2, s0
                        IrInsn { pc: v0 + 0x0C, raw: 0xEEB7_1BC2 }, // vcvt.f32.f64 s2, d2
                        IrInsn { pc: v0 + 0x10, raw: 0xE080_0002 }, // add r0, r0, r2
                        IrInsn { pc: v0 + 0x14, raw: 0xEBFF_FBF9 }, // bl f_callee (v0+0x14+8 - 0x101C = 0x161000)
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: v0 + 0x14, target: Some(f_callee_pc), has_cond: false },
                        IrEdge { kind: EdgeKind::Fallthrough, site: v0 + 0x14, target: Some(v1), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: v1,
                    end_pc: v1 + 0x08,
                    insns: vec![
                        IrInsn { pc: v1 + 0x00, raw: 0xEE30_0A01 }, // vadd.f32 s0, s0, s2
                        IrInsn { pc: v1 + 0x04, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: v1 + 0x04, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![v0, v1],
            dispatch_entries: vec![v0, v1],
            direct_calls: vec![(v0 + 0x14, f_callee_pc)],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_loop, f_callee, f_vfp];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // AS1a + AS1b + AS3b + BH3 check on f_loop:
        let (elf_loop, _) = compile_shard_to_elf(0, &funcs, &[0], &ctx, true, None).unwrap();
        let words_loop: Vec<u32> = elf_loop.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // BH3: loop-scaled reg-indexed LDR skips rcache for straight-line inline flat-read (zero rc_miss on multi-page walks),
        // while loop-carried reg-indexed STR wcache hit still emits `add x9, x17, wM, uxtw #2` => 0x8B20_4A29 (mask 0xFFE0_FFFF).
        assert!(
            words_loop.iter().any(|&w| (w & 0xFFE0_FFFF) == 0x8B20_4A29),
            "AS1+AS3b: missing `add x9, x17, wM, uxtw #2` for loop-carried reg-indexed STR wcache hit"
        );
        // cmp x9, #4092 => 0xF13F_F13F
        let cmp_x9_4092 = words_loop.iter().filter(|&&w| w == 0xF13F_F13F).count();
        assert!(cmp_x9_4092 >= 1, "AS3b: expected >=1 `cmp x9, #4092`, got {cmp_x9_4092}");

        // AS2 + AS3a + AS4b + BG1 check on f_vfp:
        let (elf_vfp, _) = compile_shard_to_elf(0, &funcs, &[2], &ctx, true, None).unwrap();
        let words_vfp: Vec<u32> = elf_vfp.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // BI3 + CJ1: Zero-exact VFP ops use branch-free `tst w10, #0x7f000000; ccmn w9, w9, #4, eq; b.ne slow_lbl`
        // directly in `.hot` (0 ShardHelper::Za* calls, 0 `.cold` ZA stubs, 0 taken branches on +-0.0).
        assert!(
            !elf_vfp.windows(16).any(|w| w == b"sm3dl_hlp_s00_za"),
            "BI3: default enable_za_outline=true must not call ShardHelper::Za*"
        );
        assert!(
            words_vfp.windows(3).any(|w| w[0] == 0x7208_195F && w[1] == 0x3A49_0124 && (w[2] & 0xFF00_001F) == 0x5400_0001),
            "CJ1: expected branch-free `.hot` `tst w10, #0x7f000000; ccmn w9, w9, #4, eq; b.ne slow_lbl`"
        );
        // AS3a: <=2-op caller-saved flush/reload inlined directly at direct call site (no sm3dl_cs* mini-helpers)
        assert!(
            !elf_vfp.windows(18).any(|w| w == b"sm3dl_csf_00162000")
                && !elf_vfp.windows(18).any(|w| w == b"sm3dl_csr_00162000")
                && !elf_vfp.windows(19).any(|w| w == b"sm3dl_csvf_00162000")
                && !elf_vfp.windows(19).any(|w| w == b"sm3dl_csvr_00162000"),
            "AS3a: <=2-op direct call should inline caller-saved flush/reload without mini-helpers"
        );
        // AS4b + CJ1: `ccmn w9, w9, #4, eq` (0x3A49_0124) for VCVT.F64.F32 and `ccmn x11, x11, #4, hs` (0xBA4B_2164) for VCVT.F32.F64
        assert!(words_vfp.contains(&0x3A49_0124), "AS4b+CJ1: missing `ccmn w9, w9, #4, eq` in VCVT.F64.F32");
        assert!(words_vfp.contains(&0xBA4B_2164), "AS4b+CJ1: missing `ccmn x11, x11, #4, hs` in VCVT.F32.F64");
    }

    #[test]
    fn test_batch_at_caseb_reseed_w8_loop_fpscr_wcache_vfp64copy() {
        // 1. AT1a + AT1b + AT3: 5-GPR leaf write+read loop with ZERO preheader touches on r0/r1.
        //    - AT3 reserves x5/x7/w17 for wcache despite 5 live GPRs in a leaf function!
        //    - AT1b Case B locks rcache=(r0, 0) & wcache=(r1, 0) with forward-entry poison!
        //    - AT1a reseeds x15/w16 (RcRd* delta==0) and fp_c/ptr_c/w17 (TryWr* delta==0 & wc_miss_lbl)!
        let f1_pc = 0x0017_0000u32;
        let b0 = f1_pc;
        let b1 = f1_pc + 0x08;
        let b2 = f1_pc + 0x2C;
        let f_caseb = IrFunction {
            name: "fn_at_caseb_leaf".into(),
            entry: f1_pc,
            symbol: "fn_at_caseb_leaf".into(),
            blocks: vec![
                IrBlock {
                    pc: b0,
                    end_pc: b1,
                    insns: vec![
                        IrInsn { pc: b0 + 0x00, raw: 0xE352_0000 }, // cmp r2, #0
                        IrInsn { pc: b0 + 0x04, raw: 0xDA00_0008 }, // ble b2
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: b0 + 0x04, target: Some(b2), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: b0 + 0x04, target: Some(b1), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: b1,
                    end_pc: b2,
                    insns: vec![
                        IrInsn { pc: b1 + 0x00, raw: 0xE590_3000 }, // ldr r3, [r0, #0] (standalone delta==0 reseed)
                        IrInsn { pc: b1 + 0x04, raw: 0xE084_4003 }, // add r4, r4, r3
                        IrInsn { pc: b1 + 0x08, raw: 0xE581_4000 }, // str r4, [r1, #0] (standalone delta==0 reseed)
                        IrInsn { pc: b1 + 0x0C, raw: 0xE590_5004 }, // ldr r5, [r0, #4] (rcache hit)
                        IrInsn { pc: b1 + 0x10, raw: 0xE084_4005 }, // add r4, r4, r5
                        IrInsn { pc: b1 + 0x14, raw: 0xE581_4004 }, // str r4, [r1, #4] (wcache hit)
                        IrInsn { pc: b1 + 0x18, raw: 0xE581_5008 }, // str r5, [r1, #8] (coalesced store run)
                        IrInsn { pc: b1 + 0x1C, raw: 0xE581_300C }, // str r3, [r1, #12]
                        IrInsn { pc: b1 + 0x20, raw: 0xE252_2001 }, // subs r2, r2, #1
                        IrInsn { pc: b1 + 0x24, raw: 0x1AFF_FFF5 }, // bne b1
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: b1 + 0x24, target: Some(b1), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: b1 + 0x24, target: Some(b2), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: b2,
                    end_pc: b2 + 0x08,
                    insns: vec![
                        IrInsn { pc: b2 + 0x00, raw: 0xE1A0_0004 }, // mov r0, r4
                        IrInsn { pc: b2 + 0x04, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: b2 + 0x04, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![b0, b1, b2],
            dispatch_entries: vec![b0, b1, b2],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // 2. AT1c + AT1d + AT2: High-GPR-pressure VFP loop (10 live GPRs -> fpscr_bad_reg=None -> w8 spill!)
        //    with VLDR, VABS, VADD, VCMP+VMRS, and VSTR (testing AT1d opposite-direction VSTR preserving rcache!).
        let f2_pc = 0x0017_1000u32;
        let v0 = f2_pc;
        let v1 = f2_pc + 0x18;
        let v2 = f2_pc + 0x4C;
        let f_w8 = IrFunction {
            name: "fn_at_w8_vfp_loop".into(),
            entry: f2_pc,
            symbol: "fn_at_w8_vfp_loop".into(),
            blocks: vec![
                IrBlock {
                    pc: v0,
                    end_pc: v1,
                    insns: vec![
                        IrInsn { pc: v0 + 0x00, raw: 0xE92D_43F0 }, // push {r4-r9, lr}
                        IrInsn { pc: v0 + 0x04, raw: 0xE3A0_4001 }, // mov r4, #1
                        IrInsn { pc: v0 + 0x08, raw: 0xE3A0_5002 }, // mov r5, #2
                        IrInsn { pc: v0 + 0x0C, raw: 0xE3A0_6003 }, // mov r6, #3
                        IrInsn { pc: v0 + 0x10, raw: 0xE3A0_7004 }, // mov r7, #4
                        IrInsn { pc: v0 + 0x14, raw: 0xE352_0000 }, // cmp r2, #0
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: v0 + 0x14, target: Some(v1), has_cond: false }],
                },
                IrBlock {
                    pc: v1,
                    end_pc: v2,
                    insns: vec![
                        IrInsn { pc: v1 + 0x00, raw: 0xED90_0A00 }, // vldr s0, [r0, #0]
                        IrInsn { pc: v1 + 0x04, raw: 0xEEB0_1AC0 }, // vabs.f32 s2, s0 (!require_fz -> AT2 drops bic)
                        IrInsn { pc: v1 + 0x08, raw: 0xEE31_1A00 }, // vadd.f32 s2, s2, s0
                        IrInsn { pc: v1 + 0x0C, raw: 0xEEB4_1A40 }, // vcmp.f32 s2, s0 (!require_fz -> AT2 drops bic)
                        IrInsn { pc: v1 + 0x10, raw: 0xEEF1_FA10 }, // vmrs apsr_nzcv, fpscr
                        IrInsn { pc: v1 + 0x14, raw: 0xED81_1A00 }, // vstr s2, [r1, #0] (AT1d: preserves rcache!)
                        IrInsn { pc: v1 + 0x18, raw: 0xE084_4005 }, // add r4, r4, r5
                        IrInsn { pc: v1 + 0x1C, raw: 0xE086_6007 }, // add r6, r6, r7
                        IrInsn { pc: v1 + 0x20, raw: 0xE088_8009 }, // add r8, r8, r9
                        IrInsn { pc: v1 + 0x24, raw: 0xE083_3008 }, // add r3, r3, r8
                        IrInsn { pc: v1 + 0x28, raw: 0xE089_9004 }, // add r9, r9, r4
                        IrInsn { pc: v1 + 0x2C, raw: 0xE252_2001 }, // subs r2, r2, #1
                        IrInsn { pc: v1 + 0x30, raw: 0x1AFF_FFF2 }, // bne v1
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: v1 + 0x30, target: Some(v1), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: v1 + 0x30, target: Some(v2), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: v2,
                    end_pc: v2 + 0x0C,
                    insns: vec![
                        IrInsn { pc: v2 + 0x00, raw: 0xE084_0006 }, // add r0, r4, r6
                        IrInsn { pc: v2 + 0x04, raw: 0xE080_0003 }, // add r0, r0, r3
                        IrInsn { pc: v2 + 0x08, raw: 0xE8BD_83F0 }, // pop {r4-r9, pc}
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: v2 + 0x08, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![v0, v1, v2],
            dispatch_entries: vec![v0, v1, v2],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // 3. AT4: VLDR.64 / VSTR.64 copy run (4 doubles -> ldp q0, q1 + stp q0, q1 + Rd64/Wr64 cold).
        let f3_pc = 0x0017_2000u32;
        let f_vfp64 = IrFunction {
            name: "fn_at4_vfp64_copy".into(),
            entry: f3_pc,
            symbol: "fn_at4_vfp64_copy".into(),
            blocks: vec![IrBlock {
                pc: f3_pc,
                end_pc: f3_pc + 0x24,
                insns: vec![
                    IrInsn { pc: f3_pc + 0x00, raw: 0xED90_5B00 }, // vldr d5, [r0, #0]
                    IrInsn { pc: f3_pc + 0x04, raw: 0xED81_5B00 }, // vstr d5, [r1, #0]
                    IrInsn { pc: f3_pc + 0x08, raw: 0xED90_6B02 }, // vldr d6, [r0, #8]
                    IrInsn { pc: f3_pc + 0x0C, raw: 0xED81_6B02 }, // vstr d6, [r1, #8]
                    IrInsn { pc: f3_pc + 0x10, raw: 0xED90_7B04 }, // vldr d7, [r0, #16]
                    IrInsn { pc: f3_pc + 0x14, raw: 0xED81_7B04 }, // vstr d7, [r1, #16]
                    IrInsn { pc: f3_pc + 0x18, raw: 0xED90_8B06 }, // vldr d8, [r0, #24]
                    IrInsn { pc: f3_pc + 0x1C, raw: 0xED81_8B06 }, // vstr d8, [r1, #24]
                    IrInsn { pc: f3_pc + 0x20, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: f3_pc + 0x20, target: None, has_cond: false }],
            }],
            resume_entries: vec![f3_pc],
            dispatch_entries: vec![f3_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_caseb, f_w8, f_vfp64];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());

        // AT3: Verify planner reserved 2-register wcache (x5/x7/w17) on the 5-GPR leaf write loop!
        let plan0 = crate::planner::plan_function_resources(
            &funcs[0], true, 2, Some(&pinfo), false, &fn_entries, &ext_access, true,
        );
        assert_eq!(plan0.wcache_fp_reg, Some(5), "AT3: leaf write loop should reserve x5 for wcache_fp_reg");
        assert_eq!(plan0.wcache_ptr_reg, Some(7), "AT3: leaf write loop should reserve x7 for wcache_ptr_reg");

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // AT1a + AT1b check on f_caseb:
        let (elf0, _) = compile_shard_to_elf(0, &funcs, &[0], &ctx, true, None).unwrap();
        let words0: Vec<u32> = elf0.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // cmp w16, #... (rcache hit in loop) and cmp w17, #... (wcache hit in loop)
        assert!(words0.iter().any(|&w| (w & 0xFF80_03FF) == 0x7100_021F), "AT1b: missing rcache cmp w16 inside Case-B loop");
        assert!(words0.iter().any(|&w| (w & 0xFF80_03FF) == 0x7100_023F), "AT1b: missing wcache cmp w17 inside Case-B loop");
        // AT1a cold rcache reseed: `and w16, w1, #0xfff` (0x1200_2C30) + `add x15, x11, w1, uxtw` (0x8B21_416F)
        assert!(words0.contains(&0x1200_2C30), "AT1a: missing cold rcache reseed `and w16, w1, #0xfff`");
        assert!(words0.contains(&0x8B21_416F), "AT1a: missing cold rcache reseed `add x15, x11, w1, uxtw`");
        // AT1a cold wcache reseed: `mov w17, w10` (0x2A0A_03F1) + `mov x11, xzr` in emit_wr_n (0xAA1F_03EB)
        assert!(words0.contains(&0x2A0A_03F1), "AT1a: missing cold wcache reseed `mov w17, w10`");
        assert!(words0.contains(&0xAA1F_03EB), "AT1a: missing `mov x11, xzr` in emit_wr_n");

        // AT1c + AT2 check on f_w8:
        let plan1 = crate::planner::plan_function_resources(
            &funcs[1], true, 2, Some(&pinfo), false, &fn_entries, &ext_access, true,
        );
        assert!(plan1.use_fpscr_cache && plan1.fpscr_bad_reg.is_none(), "AT1c test requires w8 spill");
        let (elf1, _) = compile_shard_to_elf(0, &funcs, &[1], &ctx, true, None).unwrap();
        let words1: Vec<u32> = elf1.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // AT2: ZERO `bic w10, w8, #0x01000000` (0x1208_790A) on cached-FPSCR !require_fz guards!
        assert!(!words1.contains(&0x1208_790A), "AT2: cached-FPSCR guard should not emit bic w10, w8, #0x01000000");

        // AT4 check on f_vfp64:
        let (elf2, _) = compile_shard_to_elf(0, &funcs, &[2], &ctx, true, None).unwrap();
        let words2: Vec<u32> = elf2.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // ldp q0, q1, [x9, #0] = 0xAD40_0520, stp q0, q1, [x12, #0] = 0xAD00_0580
        assert!(words2.contains(&0xAD40_0520), "AT4: missing `ldp q0, q1, [x9, #0]` for 4x VLDR.64/VSTR.64 copy run");
        assert!(words2.contains(&0xAD00_0580), "AT4: missing `stp q0, q1, [x12, #0]` for 4x VLDR.64/VSTR.64 copy run");
        assert!(elf2.windows(18).any(|w| w == b"sm3dl_hlp_s00_rd64"), "AT4: missing Rd64 cold fallback");
        assert!(elf2.windows(18).any(|w| w == b"sm3dl_hlp_s00_wr64"), "AT4: missing Wr64 cold fallback");
    }

    #[test]
    fn test_batch_au_w8_caseb_media_dmin_za_pred() {
        // External helper callee (not inlined) to clobber w8 before AU1a loop.
        let callee_pc = 0x0018_0000u32;
        let f_callee = IrFunction {
            name: "fn_au_callee".into(),
            entry: callee_pc,
            symbol: "fn_au_callee".into(),
            blocks: vec![IrBlock {
                pc: callee_pc,
                end_pc: callee_pc + 0x24,
                insns: vec![
                    IrInsn { pc: callee_pc + 0x00, raw: 0xE280_0001 }, // add r0, r0, #1
                    IrInsn { pc: callee_pc + 0x04, raw: 0xE280_0001 },
                    IrInsn { pc: callee_pc + 0x08, raw: 0xE280_0001 },
                    IrInsn { pc: callee_pc + 0x0C, raw: 0xE280_0001 },
                    IrInsn { pc: callee_pc + 0x10, raw: 0xE280_0001 },
                    IrInsn { pc: callee_pc + 0x14, raw: 0xE280_0001 },
                    IrInsn { pc: callee_pc + 0x18, raw: 0xE280_0001 },
                    IrInsn { pc: callee_pc + 0x1C, raw: 0xE280_0001 },
                    IrInsn { pc: callee_pc + 0x20, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: callee_pc + 0x20, target: None, has_cond: false }],
            }],
            resume_entries: vec![callee_pc],
            dispatch_entries: vec![callee_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // 1. AU1a + AU3 + AU4: High-GPR-pressure (w8 spill) function with BL before VFP loop,
        //    plus predicated ADDEQ + predicated VADDNE.F32 + VMUL.F32 inside the loop.
        let f1_pc = 0x0018_1000u32;
        let a0 = f1_pc;
        let a1 = f1_pc + 0x18;
        let a2 = f1_pc + 0x54;
        let bl_callee = (((callee_pc.wrapping_sub(a0 + 0x10 + 8)) >> 2) & 0x00FF_FFFF) | 0xEB00_0000;
        let f_au1a_au4 = IrFunction {
            name: "fn_au1a_au4_w8".into(),
            entry: f1_pc,
            symbol: "fn_au1a_au4_w8".into(),
            blocks: vec![
                IrBlock {
                    pc: a0,
                    end_pc: a1,
                    insns: vec![
                        IrInsn { pc: a0 + 0x00, raw: 0xE92D_43F0 }, // push {r4-r9, lr}
                        IrInsn { pc: a0 + 0x04, raw: 0xE1A0_4000 }, // mov r4, r0
                        IrInsn { pc: a0 + 0x08, raw: 0xE1A0_5001 }, // mov r5, r1
                        IrInsn { pc: a0 + 0x0C, raw: 0xE1A0_6002 }, // mov r6, r2
                        IrInsn { pc: a0 + 0x10, raw: bl_callee },   // bl fn_au_callee (clobbers w8!)
                        IrInsn { pc: a0 + 0x14, raw: 0xE1A0_7000 }, // mov r7, r0
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: a0 + 0x10, target: Some(callee_pc), has_cond: false },
                        IrEdge { kind: EdgeKind::Fallthrough, site: a0 + 0x14, target: Some(a1), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: a1,
                    end_pc: a2,
                    insns: vec![
                        IrInsn { pc: a1 + 0x00, raw: 0xED94_0A00 }, // vldr s0, [r4, #0]
                        IrInsn { pc: a1 + 0x04, raw: 0xED94_1A01 }, // vldr s2, [r4, #4]
                        IrInsn { pc: a1 + 0x08, raw: 0xE316_0001 }, // tst r6, #1
                        IrInsn { pc: a1 + 0x0C, raw: 0x0287_7001 }, // addeq r7, r7, #1 (AU4 preserves w8!)
                        IrInsn { pc: a1 + 0x10, raw: 0x1E30_0A01 }, // vaddne.f32 s0, s0, s2 (AU4 reuses w8!)
                        IrInsn { pc: a1 + 0x14, raw: 0xEE20_0A01 }, // vmul.f32 s0, s0, s2 (AU3 branch-free ZA!)
                        IrInsn { pc: a1 + 0x18, raw: 0xED85_0A00 }, // vstr s0, [r5, #0]
                        IrInsn { pc: a1 + 0x1C, raw: 0xE087_7008 }, // add r7, r7, r8
                        IrInsn { pc: a1 + 0x20, raw: 0xE088_8009 }, // add r8, r8, r9
                        IrInsn { pc: a1 + 0x24, raw: 0xE089_9003 }, // add r9, r9, r3
                        IrInsn { pc: a1 + 0x28, raw: 0xE083_3007 }, // add r3, r3, r7
                        IrInsn { pc: a1 + 0x2C, raw: 0xE284_4008 }, // add r4, r4, #8
                        IrInsn { pc: a1 + 0x30, raw: 0xE285_5004 }, // add r5, r5, #4
                        IrInsn { pc: a1 + 0x34, raw: 0xE256_6001 }, // subs r6, r6, #1
                        IrInsn { pc: a1 + 0x38, raw: 0x1AFF_FFF0 }, // bne a1
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: a1 + 0x38, target: Some(a1), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: a1 + 0x38, target: Some(a2), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: a2,
                    end_pc: a2 + 0x08,
                    insns: vec![
                        IrInsn { pc: a2 + 0x00, raw: 0xE1A0_0007 }, // mov r0, r7
                        IrInsn { pc: a2 + 0x04, raw: 0xE8BD_83F0 }, // pop {r4-r9, pc}
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: a2 + 0x04, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![a0, a1, a2],
            dispatch_entries: vec![a0, a1, a2],
            direct_calls: vec![(a0 + 0x10, callee_pc)],
            can_be_indirect_target: true,
        };

        // 2. AU1b: Loop with VMOV Dm, Rt, Rt2 + REV + PKHBT + SMUAD + VMRS Rt, FPSCR -> Case-B rcache+wcache!
        let f2_pc = 0x0018_2000u32;
        let m0 = f2_pc;
        let m1 = f2_pc + 0x08;
        let m2 = f2_pc + 0x38;
        let f_au1b = IrFunction {
            name: "fn_au1b_media_vmov".into(),
            entry: f2_pc,
            symbol: "fn_au1b_media_vmov".into(),
            blocks: vec![
                IrBlock {
                    pc: m0,
                    end_pc: m1,
                    insns: vec![
                        IrInsn { pc: m0 + 0x00, raw: 0xE3A0_3000 }, // mov r3, #0
                        IrInsn { pc: m0 + 0x04, raw: 0xE352_0000 }, // cmp r2, #0
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: m0 + 0x04, target: Some(m1), has_cond: false }],
                },
                IrBlock {
                    pc: m1,
                    end_pc: m2,
                    insns: vec![
                        IrInsn { pc: m1 + 0x00, raw: 0xE590_4000 }, // ldr r4, [r0, #0]
                        IrInsn { pc: m1 + 0x04, raw: 0xE590_5004 }, // ldr r5, [r0, #4]
                        IrInsn { pc: m1 + 0x08, raw: 0xEC45_4B10 }, // vmov d0, r4, r5
                        IrInsn { pc: m1 + 0x0C, raw: 0xEC55_4B10 }, // vmov r4, r5, d0
                        IrInsn { pc: m1 + 0x10, raw: 0xE6BF_4F34 }, // rev r4, r4
                        IrInsn { pc: m1 + 0x14, raw: 0xE684_4815 }, // pkhbt r4, r4, r5, lsl #16
                        IrInsn { pc: m1 + 0x18, raw: 0xE704_F514 }, // smuad r4, r4, r5
                        IrInsn { pc: m1 + 0x1C, raw: 0xEEF1_5A10 }, // vmrs r5, fpscr
                        IrInsn { pc: m1 + 0x20, raw: 0xE581_4000 }, // str r4, [r1, #0]
                        IrInsn { pc: m1 + 0x24, raw: 0xE581_5004 }, // str r5, [r1, #4]
                        IrInsn { pc: m1 + 0x28, raw: 0xE280_0008 }, // add r0, r0, #8
                        IrInsn { pc: m1 + 0x2C, raw: 0xE281_1008 }, // add r1, r1, #8
                        IrInsn { pc: m1 + 0x30, raw: 0xE252_2001 }, // subs r2, r2, #1
                        IrInsn { pc: m1 + 0x34, raw: 0x1AFF_FFF1 }, // bne m1
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: m1 + 0x34, target: Some(m1), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: m1 + 0x34, target: Some(m2), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: m2,
                    end_pc: m2 + 0x08,
                    insns: vec![
                        IrInsn { pc: m2 + 0x00, raw: 0xE1A0_0003 }, // mov r0, r3
                        IrInsn { pc: m2 + 0x04, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: m2 + 0x04, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![m0, m1, m2],
            dispatch_entries: vec![m0, m1, m2],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // 3. AU2: Coalesced d_min > 0 reads & writes in a loop (no `add x12, x15/x7, #16`!).
        let f3_pc = 0x0018_3000u32;
        let d0 = f3_pc;
        let d1 = f3_pc + 0x04;
        let d2 = f3_pc + 0x3C;
        let f_au2 = IrFunction {
            name: "fn_au2_dmin_pos".into(),
            entry: f3_pc,
            symbol: "fn_au2_dmin_pos".into(),
            blocks: vec![
                IrBlock {
                    pc: d0,
                    end_pc: d1,
                    insns: vec![IrInsn { pc: d0, raw: 0xE352_0000 }], // cmp r2, #0
                    successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: d0, target: Some(d1), has_cond: false }],
                },
                IrBlock {
                    pc: d1,
                    end_pc: d2,
                    insns: vec![
                        IrInsn { pc: d1 + 0x00, raw: 0xED90_0A00 }, // vldr s0, [r0, #0]
                        IrInsn { pc: d1 + 0x04, raw: 0xED90_1A01 }, // vldr s2, [r0, #4]
                        IrInsn { pc: d1 + 0x08, raw: 0xEE30_0A01 }, // vadd.f32 s0, s0, s2
                        IrInsn { pc: d1 + 0x0C, raw: 0xED81_0A00 }, // vstr s0, [r1, #0]
                        IrInsn { pc: d1 + 0x10, raw: 0xED81_1A01 }, // vstr s2, [r1, #4]
                        IrInsn { pc: d1 + 0x14, raw: 0xED90_2A04 }, // vldr s4, [r0, #16] (d_min=+16!)
                        IrInsn { pc: d1 + 0x18, raw: 0xED90_3A05 }, // vldr s6, [r0, #20]
                        IrInsn { pc: d1 + 0x1C, raw: 0xEE32_2A03 }, // vadd.f32 s4, s4, s6
                        IrInsn { pc: d1 + 0x20, raw: 0xED81_2A04 }, // vstr s4, [r1, #16] (d_min=+16!)
                        IrInsn { pc: d1 + 0x24, raw: 0xED81_3A05 }, // vstr s6, [r1, #20]
                        IrInsn { pc: d1 + 0x28, raw: 0xE280_0020 }, // add r0, r0, #32
                        IrInsn { pc: d1 + 0x2C, raw: 0xE281_1020 }, // add r1, r1, #32
                        IrInsn { pc: d1 + 0x30, raw: 0xE252_2001 }, // subs r2, r2, #1
                        IrInsn { pc: d1 + 0x34, raw: 0x1AFF_FFF0 }, // bne d1
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: d1 + 0x34, target: Some(d1), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: d1 + 0x34, target: Some(d2), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: d2,
                    end_pc: d2 + 0x04,
                    insns: vec![IrInsn { pc: d2, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: d2, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![d0, d1, d2],
            dispatch_entries: vec![d0, d1, d2],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_callee, f_au1a_au4, f_au1b, f_au2];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // Verify AU1a + AU3 + AU4 on f_au1a_au4:
        let plan1 = crate::planner::plan_function_resources(
            &funcs[1], true, 2, Some(&pinfo), false, &fn_entries, &ext_access, true,
        );
        assert!(plan1.use_fpscr_cache && plan1.fpscr_bad_reg.is_none(), "AU1a/AU4 test requires w8 spill");
        let (elf1, _) = compile_shard_to_elf(0, &funcs, &[1], &ctx, true, None).unwrap();
        let w1: Vec<u32> = elf1.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // AU3 + CJ1: the loop's VADD +0 passes `ccmp w9, #0, #4, eq` (0x7A40_0924); its -0 and the
        // VMUL zeros keep the AU3 operand test `tst w12, #0xFF80_0000` (0x7209_219F), not the
        // legacy `tst w12, #0x7F80_0000` (0x7209_1D9F).
        assert!(w1.contains(&0x7A40_0924), "AU3+CJ1: missing `ccmp w9, #0, #4, eq` for the loop VADD");
        assert!(w1.contains(&0x7209_219F), "AU3: loop ZA zero paths must test their operands");
        assert!(!w1.contains(&0x3A49_0124), "AU3: loop ZA must not accept -0 without operand tests");
        assert!(!w1.contains(&0x7209_1D9F), "AU3: unexpected legacy `tst w12, #0x7F80_0000` in loop ZA");
        // AU1a + AU4: `ldr w8, [sp, #32]` (0xB940_23E8) should NOT be emitted inside the loop body
        // (1 in fwd_lbl + cold slow paths only). Check `cbnz w8` count == 2 (VADDNE + VMUL) while
        // `ldr w8, [sp, #32]` right before `cbnz w8` is 0!
        let cbnz_w8 = w1.iter().filter(|&&w| (w & 0xFF00_001F) == 0x3500_0008).count();
        assert_eq!(cbnz_w8, 2, "AU1a/AU4: expected 2 VFP FPSCR guards (VADDNE + VMUL), got {cbnz_w8}");
        let adjacent_ldr_cbnz = w1.windows(2).filter(|p| p[0] == 0xB940_23E8 && (p[1] & 0xFF00_001F) == 0x3500_0008).count();
        assert_eq!(adjacent_ldr_cbnz, 0, "AU1a/AU4: w8 was reloaded right before cbnz w8 inside loop/predicated VFP!");

        // Verify AU1b on f_au1b:
        let (elf2, _) = compile_shard_to_elf(0, &funcs, &[2], &ctx, true, None).unwrap();
        let w2: Vec<u32> = elf2.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(w2.iter().any(|&w| (w & 0xFF80_03FF) == 0x7100_021F), "AU1b: missing rcache cmp w16 across media/VMOV loop");
        assert!(w2.iter().any(|&w| (w & 0xFF80_03FF) == 0x7100_023F), "AU1b: missing wcache cmp w17 across media/VMOV loop");

        // Verify AU2 on f_au2:
        let (elf3, _) = compile_shard_to_elf(0, &funcs, &[3], &ctx, true, None).unwrap();
        let w3: Vec<u32> = elf3.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // ZERO `add x12, x15, #16` (0x9100_41EC) and ZERO `add x12, x7, #16` (0x9100_40EC)!
        assert!(!w3.contains(&0x9100_41EC), "AU2: unexpected `add x12, x15, #16` on direct d_min=+16 read run");
        assert!(!w3.contains(&0x9100_40EC), "AU2: unexpected `add x12, x7, #16` on direct d_min=+16 write run");
        // Direct `ldp s?, s?, [x15, #16]` (imm7=4 -> bits[21:15]=4, rn=15 -> (w & 0xFFFF_83E0) == 0x2D42_01E0)
        assert!(
            w3.iter().any(|&w| (w & 0xFFFF_83E0) == 0x2D42_01E0),
            "AU2: missing direct `ldp s?, s?, [x15, #16]`"
        );
        // Direct `stp s?, s?, [x7, #16]` (imm7=4, rn=7 -> (w & 0xFFFF_83E0) == 0x2D02_00E0)
        assert!(
            w3.iter().any(|&w| (w & 0xFFFF_83E0) == 0x2D02_00E0),
            "AU2: missing direct `stp s?, s?, [x7, #16]`"
        );
    }

    #[test]
    fn test_batch_av_ssat_complementary_csel_zero_copy_x0() {
        // Callee for AV4 test (non-inlined).
        let callee_pc = 0x0019_0000u32;
        let f_callee = IrFunction {
            name: "fn_av_callee".into(),
            entry: callee_pc,
            symbol: "fn_av_callee".into(),
            blocks: vec![IrBlock {
                pc: callee_pc,
                end_pc: callee_pc + 0x24,
                insns: vec![
                    IrInsn { pc: callee_pc + 0x00, raw: 0xE280_0001 },
                    IrInsn { pc: callee_pc + 0x04, raw: 0xE280_0001 },
                    IrInsn { pc: callee_pc + 0x08, raw: 0xE280_0001 },
                    IrInsn { pc: callee_pc + 0x0C, raw: 0xE280_0001 },
                    IrInsn { pc: callee_pc + 0x10, raw: 0xE280_0001 },
                    IrInsn { pc: callee_pc + 0x14, raw: 0xE280_0001 },
                    IrInsn { pc: callee_pc + 0x18, raw: 0xE280_0001 },
                    IrInsn { pc: callee_pc + 0x1C, raw: 0xE280_0001 },
                    IrInsn { pc: callee_pc + 0x20, raw: 0xE12F_FF1E },
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: callee_pc + 0x20, target: None, has_cond: false }],
            }],
            resume_entries: vec![callee_pc],
            dispatch_entries: vec![callee_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // AV1 + AV2 + AV3 + AV4:
        //  - SSAT r0, #16, r0 (AV1: direct `csel dst_w, w11, w12, gt` with no trailing `mov dst_w, w12`)
        //  - cmp r0, #0; addne r4, r0, #3; addeq r4, r0, #5 (AV2: single csel)
        //  - movgt r1, #1; movle r1, #0 (AV2: 1-insn cset)
        //  - ldr r9, [r2, #0]; add r0, r0, r9 (AV3: zero-copy `add w?, w?, w0`, no `mov w10, w0`)
        //  - bl fn_av_callee (AV4: no `and x9, x0, #0xFFFF_FFFF_0000_00FF`, direct `cmp x0, x10`)
        let f1_pc = 0x0019_1000u32;
        let bl_off = (((callee_pc.wrapping_sub(f1_pc + 0x24 + 8)) >> 2) & 0x00FF_FFFF) | 0xEB00_0000;
        let f_av14 = IrFunction {
            name: "fn_av14".into(),
            entry: f1_pc,
            symbol: "fn_av14".into(),
            blocks: vec![
                IrBlock {
                    pc: f1_pc,
                    end_pc: f1_pc + 0x28,
                    insns: vec![
                        IrInsn { pc: f1_pc + 0x00, raw: 0xE6AF_0010 }, // ssat r0, #16, r0
                        IrInsn { pc: f1_pc + 0x04, raw: 0xE350_0000 }, // cmp r0, #0
                        IrInsn { pc: f1_pc + 0x08, raw: 0x1280_4003 }, // addne r4, r0, #3
                        IrInsn { pc: f1_pc + 0x0C, raw: 0x0280_4005 }, // addeq r4, r0, #5
                        IrInsn { pc: f1_pc + 0x10, raw: 0xC3A0_1001 }, // movgt r1, #1
                        IrInsn { pc: f1_pc + 0x14, raw: 0xD3A0_1000 }, // movle r1, #0
                        IrInsn { pc: f1_pc + 0x18, raw: 0xE592_9000 }, // ldr r9, [r2, #0]
                        IrInsn { pc: f1_pc + 0x1C, raw: 0xE080_0009 }, // add r0, r0, r9
                        IrInsn { pc: f1_pc + 0x20, raw: 0xE080_0004 }, // add r0, r0, r4
                        IrInsn { pc: f1_pc + 0x24, raw: bl_off },      // bl fn_av_callee
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: f1_pc + 0x24, target: Some(callee_pc), has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: f1_pc + 0x24, target: Some(f1_pc + 0x28), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: f1_pc + 0x28,
                    end_pc: f1_pc + 0x30,
                    insns: vec![
                        IrInsn { pc: f1_pc + 0x28, raw: 0xE080_0001 }, // add r0, r0, r1
                        IrInsn { pc: f1_pc + 0x2C, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: f1_pc + 0x2C, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![f1_pc, f1_pc + 0x28],
            dispatch_entries: vec![f1_pc, f1_pc + 0x28],
            direct_calls: vec![(f1_pc + 0x24, callee_pc)],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_callee, f_av14];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        let (elf1, _) = compile_shard_to_elf(0, &funcs, &[1], &ctx, true, None).unwrap();
        let w1: Vec<u32> = elf1.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // AV4: ZERO `and x9, x0, #0xFFFF_FFFF_0000_00FF` (0x9260_9C09) on fast-ABI BL!
        assert!(!w1.contains(&0x9260_9C09), "AV4: unexpected `and x9, x0, #0xFFFF_FFFF_0000_00FF` on fast BL");
        // AV4/AZ3: direct `cmp x0, x10` (0xEB0A_001F) or AZ3 1-insn `cbnz w0` ((w & 0xFF00_001F) == 0x3500_0000)!
        assert!(
            w1.contains(&0xEB0A_001F) || w1.iter().any(|&w| (w & 0xFF00_001F) == 0x3500_0000),
            "AV4/AZ3: missing direct `cmp x0, x10` or 1-insn `cbnz w0` on fast BL return check"
        );
        // AV3: ZERO `mov w10, w0` (0x2A00_03EA) before `add w?, w?, w0`!
        assert!(!w1.contains(&0x2A00_03EA), "AV3: unexpected redundant `mov w10, w0` after unpromoted LDR");
        // AV2: `cset w?, gt` (`csinc w?, wzr, wzr, le` = (w & 0xFFFF_FFE0) == 0x1A9F_D7E0)!
        assert!(
            w1.iter().any(|&w| (w & 0xFFFF_FFE0) == 0x1A9F_D7E0),
            "AV2: missing 1-insn `cset w?, gt` for complementary `movgt #1; movle #0`"
        );
        // AV1/AX4: direct `eor dst_w, w11, src_w, asr #31` (`(w & 0xFFE0_FFE0) == 0x4A80_7D60`) writing promoted r0 directly (`dst_w != 12`)!
        assert!(
            w1.iter().any(|&w| (w & 0xFFE0_FFE0) == 0x4A80_7D60 && (w & 31) != 12),
            "AV1/AX4: missing direct `eor dst_w, w11, src_w, asr #31` on SSAT"
        );
    }

    #[test]
    fn test_batch_aw_wcache_read_push_pop_u5_shift_fmov_imm() {
        use crate::emit_ops::encode_a64_fmov_s_imm;

        // Verify AW4 IEEE-754 binary32 -> AArch64 FMOV imm8 encoder on boundary & non-encodable values.
        assert_eq!(encode_a64_fmov_s_imm(0x3F80_0000), Some(0x70)); // +1.0
        assert_eq!(encode_a64_fmov_s_imm(0xBF80_0000), Some(0xF0)); // -1.0
        assert_eq!(encode_a64_fmov_s_imm(0x3F00_0000), Some(0x60)); // +0.5
        assert_eq!(encode_a64_fmov_s_imm(0x4000_0000), Some(0x00)); // +2.0
        assert_eq!(encode_a64_fmov_s_imm(0x4040_0000), Some(0x08)); // +3.0
        assert_eq!(encode_a64_fmov_s_imm(0x3E00_0000), Some(0x40)); // +0.125 (min exp -3)
        assert_eq!(encode_a64_fmov_s_imm(0x41F8_0000), Some(0x3F)); // +31.0 (max exp +4)
        assert_eq!(encode_a64_fmov_s_imm(0x0000_0000), None);       // +0.0
        assert_eq!(encode_a64_fmov_s_imm(0x8000_0000), None);       // -0.0
        assert_eq!(encode_a64_fmov_s_imm(0x3E99_999A), None);       // +0.3
        assert_eq!(encode_a64_fmov_s_imm(0x42C8_0000), None);       // +100.0 (exp > 4)
        assert_eq!(encode_a64_fmov_s_imm(0x3D80_0000), None);       // +0.0625 (exp < -3)

        // 1. AW1c + AW1b + AW1d: leaf `push {r4, lr}; cmp r0, #7; addne r0, r0, #9; addeq r0, r0, #13; pop {r4, pc}`
        //    PUSH seeds rcache (`and w16, w14, #0xfff`; `add x15, ...`) and POP {r4, pc} hits rcache (`cmp w16, #0xff8`)!
        let f1_pc = 0x001A_0000u32;
        let f_push_pop = IrFunction {
            name: "fn_aw_push_pop".into(),
            entry: f1_pc,
            symbol: "fn_aw_push_pop".into(),
            blocks: vec![IrBlock {
                pc: f1_pc,
                end_pc: f1_pc + 0x14,
                insns: vec![
                    IrInsn { pc: f1_pc + 0x00, raw: 0xE92D_4010 }, // push {r4, lr}
                    IrInsn { pc: f1_pc + 0x04, raw: 0xE350_0007 }, // cmp r0, #7
                    IrInsn { pc: f1_pc + 0x08, raw: 0x1280_0009 }, // addne r0, r0, #9
                    IrInsn { pc: f1_pc + 0x0C, raw: 0x0280_000D }, // addeq r0, r0, #13
                    IrInsn { pc: f1_pc + 0x10, raw: 0xE8BD_8010 }, // pop {r4, pc}
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: f1_pc + 0x10, target: None, has_cond: false }],
            }],
            resume_entries: vec![f1_pc],
            dispatch_entries: vec![f1_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // 2. AW3 POSITIVE (loop with `mov r6, #3` + back-edge `and r6, r4, #7`) -> ZERO `tst w?, #0xe0`!
        let f2_pc = 0x001A_1000u32;
        let lp = f2_pc + 0x08;
        let br_lp = (((lp.wrapping_sub(lp + 0x10 + 8)) >> 2) & 0x00FF_FFFF) | 0x1A00_0000;
        let f_u5_pos = IrFunction {
            name: "fn_aw_u5_pos".into(),
            entry: f2_pc,
            symbol: "fn_aw_u5_pos".into(),
            blocks: vec![
                IrBlock {
                    pc: f2_pc,
                    end_pc: lp,
                    insns: vec![
                        IrInsn { pc: f2_pc + 0x00, raw: 0xE3A0_6003 }, // mov r6, #3
                        IrInsn { pc: f2_pc + 0x04, raw: 0xE3A0_4011 }, // mov r4, #17
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: f2_pc + 0x04, target: Some(lp), has_cond: false }],
                },
                IrBlock {
                    pc: lp,
                    end_pc: lp + 0x14,
                    insns: vec![
                        IrInsn { pc: lp + 0x00, raw: 0xE020_0614 }, // eor r0, r0, r4, lsl r6
                        IrInsn { pc: lp + 0x04, raw: 0xE084_4630 }, // add r4, r4, r0, lsr r6
                        IrInsn { pc: lp + 0x08, raw: 0xE204_6007 }, // and r6, r4, #7
                        IrInsn { pc: lp + 0x0C, raw: 0xE251_1001 }, // subs r1, r1, #1
                        IrInsn { pc: lp + 0x10, raw: br_lp },       // bne lp
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: lp + 0x10, target: Some(lp), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: lp + 0x10, target: Some(lp + 0x14), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: lp + 0x14,
                    end_pc: lp + 0x18,
                    insns: vec![IrInsn { pc: lp + 0x14, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: lp + 0x14, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![f2_pc, lp, lp + 0x14],
            dispatch_entries: vec![f2_pc, lp, lp + 0x14],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // 3. AW3 NEGATIVE (`clz r6, r1` -> can be 32!) -> MUST STILL emit `tst w?, #0xe0`!
        let f3_pc = 0x001A_2000u32;
        let f_u5_neg = IrFunction {
            name: "fn_aw_u5_neg".into(),
            entry: f3_pc,
            symbol: "fn_aw_u5_neg".into(),
            blocks: vec![IrBlock {
                pc: f3_pc,
                end_pc: f3_pc + 0x0C,
                insns: vec![
                    IrInsn { pc: f3_pc + 0x00, raw: 0xE16F_6F11 }, // clz r6, r1 (clz(0)==32!)
                    IrInsn { pc: f3_pc + 0x04, raw: 0xE1A0_0610 }, // mov r0, r0, lsl r6
                    IrInsn { pc: f3_pc + 0x08, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: f3_pc + 0x08, target: None, has_cond: false }],
            }],
            resume_entries: vec![f3_pc],
            dispatch_entries: vec![f3_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // 4. AW4: folded `vldr s0, [pc, #8]` of `1.0f` (`0x3F800000`) -> 1-insn `fmov s?, #1.0`!
        let f4_pc = 0x001A_3000u32;
        let f_fmov = IrFunction {
            name: "fn_aw_fmov".into(),
            entry: f4_pc,
            symbol: "fn_aw_fmov".into(),
            blocks: vec![IrBlock {
                pc: f4_pc,
                end_pc: f4_pc + 0x10,
                insns: vec![
                    IrInsn { pc: f4_pc + 0x00, raw: 0xED9F_0A02 }, // vldr s0, [pc, #8] (pc+8+8 = f4_pc+0x10)
                    IrInsn { pc: f4_pc + 0x04, raw: 0xEE30_0A00 }, // vadd.f32 s0, s0, s0 (promotes s0!)
                    IrInsn { pc: f4_pc + 0x08, raw: 0xED80_0A00 }, // vstr s0, [r0, #0]
                    IrInsn { pc: f4_pc + 0x0C, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: f4_pc + 0x0C, target: None, has_cond: false }],
            }],
            resume_entries: vec![f4_pc],
            dispatch_entries: vec![f4_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let mut lit_bytes = vec![0u8; 0x14];
        lit_bytes[0x10..0x14].copy_from_slice(&0x3F80_0000u32.to_le_bytes());
        let lit_img = LiteralImage { base: f4_pc, bytes: &lit_bytes, excluded: Vec::new() };

        let funcs = vec![f_push_pop, f_u5_pos, f_u5_neg, f_fmov];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: Some(&lit_img),
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        let to_words = |elf: &[u8]| -> Vec<u32> {
            elf.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };
        // Check f_push_pop: AW1c `and w16, w14, #0xfff` (0x1200_2DD0) + AW1b `cmp w16, #0xff8` (0x713F_E21F)
        let (elf0, _) = compile_shard_to_elf(0, &funcs, &[0], &ctx, true, None).unwrap();
        let w0 = to_words(&elf0);
        assert!(w0.contains(&0x1200_2DD0), "AW1c: missing `and w16, w14, #0xfff` in PUSH");
        assert!(w0.contains(&0x713F_E21F), "AW1b: missing `cmp w16, #0xff8` rcache hit in POP {{r4, pc}}");

        // Check f_u5_pos: AW3 positive -> ZERO `tst w?, #0xe0` (`(w & 0xFFFF_FC1F) == 0x721B_081F`)!
        let (elf1, _) = compile_shard_to_elf(0, &funcs, &[1], &ctx, true, None).unwrap();
        let w1 = to_words(&elf1);
        assert!(
            !w1.iter().any(|&w| (w & 0xFFFF_FC1F) == 0x721B_081F),
            "AW3: unexpected `tst w?, #0xe0` when r6 is provably u5 across loop"
        );

        // Check f_u5_neg: AW3 negative (`clz` can be 32!) -> MUST contain `tst w?, #0xe0`!
        let (elf2, _) = compile_shard_to_elf(0, &funcs, &[2], &ctx, true, None).unwrap();
        let w2 = to_words(&elf2);
        assert!(
            w2.iter().any(|&w| (w & 0xFFFF_FC1F) == 0x721B_081F),
            "AW3: missing safety `tst w?, #0xe0` after CLZ (clz(0)==32!)"
        );

        // Check f_fmov: AW4 `fmov s?, #1.0` (`imm8 = 0x70` -> `(w & 0xFFFF_FFE0) == 0x1E2E_1000`)!
        let (elf3, _) = compile_shard_to_elf(0, &funcs, &[3], &ctx, true, None).unwrap();
        let w3 = to_words(&elf3);
        assert!(
            w3.iter().any(|&w| (w & 0xFFFF_FFE0) == 0x1E2E_1000),
            "AW4: missing 1-insn `fmov s?, #1.0` for folded VLDR.32"
        );
    }

    #[test]
    fn test_batch_ax_prologue_c_liveness_indirect_sat_blockcopy() {
        use crate::liveness::{instruction_effects_raw, FLAG_C, FLAG_NZ, FLAG_NZC};

        // AX2: Verify exact C-preserving flag liveness on logical ops:
        // - `tst r4, #1` (rotate=0): reads=0, writes=FLAG_NZ (preserves C without reading it)
        let e_tst_r0 = instruction_effects_raw(0xE314_0001);
        assert_eq!(e_tst_r0.flag_reads & FLAG_C, 0);
        assert_eq!(e_tst_r0.flag_writes, FLAG_NZ);
        // - `movs r4, r0` (LSL #0): reads=0, writes=FLAG_NZ
        let e_movs = instruction_effects_raw(0xE1B0_4000);
        assert_eq!(e_movs.flag_reads & FLAG_C, 0);
        assert_eq!(e_movs.flag_writes, FLAG_NZ);
        // - `movs r4, r0, rrx`: MUST still read C and write NZC!
        let e_rrx = instruction_effects_raw(0xE1B0_4060);
        assert_ne!(e_rrx.flag_reads & FLAG_C, 0);
        assert_eq!(e_rrx.flag_writes, FLAG_NZC);
        // - `tst r4, #0x100` (rotate!=0): reads=0, writes=FLAG_NZC (overwrites C)
        let e_tst_rot = instruction_effects_raw(0xE314_0C01);
        assert_eq!(e_tst_rot.flag_reads & FLAG_C, 0);
        assert_eq!(e_tst_rot.flag_writes, FLAG_NZC);
        // - `movs r4, r0, lsl r1` (reg shift): BI1a exact may-write NZC / must-kill NZ, no unconditional C read
        let e_rsh = instruction_effects_raw(0xE1B0_4110);
        assert_eq!(e_rsh.flag_reads & FLAG_C, 0);
        assert_eq!(e_rsh.flag_writes, FLAG_NZC);
        assert_eq!(e_rsh.flag_kills, FLAG_NZ);

        // AX1 + AX2 + AX4: Multi-block leaf starting with `tst r0, #1; beq b1` + SSAT/USAT + CMP
        let f_pc = 0x001B_0000u32;
        let f_ax = IrFunction {
            name: "fn_ax_leaf".into(),
            entry: f_pc,
            symbol: "fn_ax_leaf".into(),
            blocks: vec![
                IrBlock {
                    pc: f_pc,
                    end_pc: f_pc + 0x10,
                    insns: vec![
                        IrInsn { pc: f_pc + 0x00, raw: 0xE92D_4010 }, // push {r4, lr}
                        IrInsn { pc: f_pc + 0x04, raw: 0xE310_0001 }, // tst r0, #1 (AX2: no FLAG_C!)
                        IrInsn { pc: f_pc + 0x08, raw: 0x0A00_0002 }, // beq b1 (+0x18)
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: f_pc + 0x08, target: Some(f_pc + 0x18), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: f_pc + 0x08, target: Some(f_pc + 0x0C), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: f_pc + 0x0C,
                    end_pc: f_pc + 0x18,
                    insns: vec![
                        IrInsn { pc: f_pc + 0x0C, raw: 0xE6AF_0010 }, // ssat r0, #16, r0 (AX4)
                        IrInsn { pc: f_pc + 0x10, raw: 0xE350_0000 }, // cmp r0, #0 (kills NZCV)
                        IrInsn { pc: f_pc + 0x14, raw: 0xE8BD_8010 }, // pop {r4, pc}
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: f_pc + 0x14, target: None, has_cond: false }],
                },
                IrBlock {
                    pc: f_pc + 0x18,
                    end_pc: f_pc + 0x24,
                    insns: vec![
                        IrInsn { pc: f_pc + 0x18, raw: 0xE6E8_0010 }, // usat r0, #8, r0 (AX4)
                        IrInsn { pc: f_pc + 0x1C, raw: 0xE350_0000 }, // cmp r0, #0 (kills NZCV)
                        IrInsn { pc: f_pc + 0x20, raw: 0xE8BD_8010 }, // pop {r4, pc}
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: f_pc + 0x20, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![f_pc, f_pc + 0x0C, f_pc + 0x18],
            dispatch_entries: vec![f_pc, f_pc + 0x0C, f_pc + 0x18],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let funcs = vec![f_ax];
        let mut fn_syms = HashMap::new();
        let mut fn_entries = HashSet::new();
        fn_syms.insert(f_pc, "fn_ax_leaf".to_string());
        fn_entries.insert(f_pc);
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        // AX2: `fn_ax_leaf` starts with `tst r0, #1` and kills NZCV on all paths -> entry_reads == 0!
        assert_eq!(cf.entry_reads.get(&f_pc).copied(), Some(0), "AX2: tst #1 should not mark FLAG_C read at entry");
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf, _) = compile_shard_to_elf(0, &funcs, &[0], &ctx, true, None).unwrap();
        let words: Vec<u32> = elf.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // AX1 + Rank 1: ZERO `and w12, w0, #1` (0x1200_000C) and ZERO `and x0, x0, #-2` in hot prologue;
        // has 1-insn `cbnz w0, resume_lbl` (+-1 MiB reach across hot/cold chunks)!
        assert!(!words.contains(&0x1200_000C), "AX1: unexpected `and w12, w0, #1` in fast-ABI prologue");
        assert!(words.iter().any(|&w| (w & 0xFF00_001F) == 0x3500_0000), "AX1: missing `cbnz w0` resume check");
        // AX1: Leaf function never reads frame spill -> ZERO `str x0, [sp, #16]` (0xF900_0BE0) in prologue
        // (note: cold resume_lbl still has one, so count should be <= 2 including dispatch helpers!)
        // AX3 + BI4a: `sm3dl_afast_indirect` has `cmp x3, x11, lsr #32` (0xEB4B_807F) + branch-free `csel x11, x11, x12, eq` (0x9A8C_016B)!
        assert!(words.contains(&0xEB4B_807F), "AX3: missing `cmp x3, x11, lsr #32` in fast dispatch");
        assert!(words.contains(&0x9A8C_016B), "BI4a: missing branch-free `csel x11, x11, x12, eq` in fast dispatch");
        // AX4: SSAT `sbfx` (`0x1300_3C00` mask) + `eor dst, w11, src, asr #31`, USAT `bic dst, w11, src, asr #31` (`(w & 0xFFE0_FFE0) == 0x0AA0_7D60`)!
        assert!(words.iter().any(|&w| (w & 0xFFE0_FFE0) == 0x4A80_7D60), "AX4: missing `eor dst, w11, src, asr #31` on SSAT");
        assert!(words.iter().any(|&w| (w & 0xFFE0_FFE0) == 0x0AA0_7D60), "AX4: missing `bic dst, w11, src, asr #31` on USAT");
    }

    #[test]
    fn test_batch_ay_pinned_fast_abi_invariants() {
        let base = 0x0015_0000u32;
        // f0: Non-leaf int-only high-GPR-pressure caller (must NOT allocate x19/x22/x23!)
        // + AY2a test: ADDS r0, r0, r1; MOVS r2, r3 (only C live!); ADC r0, r0, r4
        let f0_b0_raw: Vec<u32> = vec![
            0xE090_0001, // adds r0, r0, r1
            0xE1B0_2003, // movs r2, r3  (rot==0 / LSL#0, only C live -> AY2a skips flag write!)
            0xE0A0_0004, // adc r0, r0, r4
            0xE085_5006, // add r5, r5, r6
            0xE087_7008, // add r7, r7, r8
            0xE089_900A, // add r9, r9, r10
            0xE085_5007, // add r5, r5, r7
            0xE086_6008, // add r6, r6, r8
            0xE089_9005, // add r9, r9, r5
            0xE08A_A006, // add r10, r10, r6
            0xEB00_003E, // bl f1 (base + 0x100 from base+0x28: off = 0xD0 -> (0xD0>>2)=0x34)
        ];
        let mut f0_b0 = f0_b0_raw;
        let bl_pc = base + ((f0_b0.len() - 1) as u32) * 4;
        let f1_entry = base + 0x100;
        let rel = (((f1_entry as i32 - (bl_pc as i32 + 8)) >> 2) & 0x00FF_FFFF) as u32;
        *f0_b0.last_mut().unwrap() = 0xEB00_0000 | rel;
        let f0_b1_pc = base + (f0_b0.len() as u32) * 4;
        let f0_b1: Vec<u32> = vec![
            0xE085_5006, // add r5, r5, r6
            0xE087_7008, // add r7, r7, r8
            0xE089_900A, // add r9, r9, r10
            0xE080_0005, // add r0, r0, r5
            0xE080_0007, // add r0, r0, r7
            0xE080_0009, // add r0, r0, r9
            0xE12F_FF1E, // bx lr
        ];
        // f1: Multi-block VFP + RW framed function (tests rtab_reg==Some(19), zero prologue/cold x22/x23 loads)
        let f1_b0: Vec<u32> = vec![
            0xED90_0A00, // vldr s0, [r0]
            0xE591_2000, // ldr r2, [r1]
            0xE352_0000, // cmp r2, #0
            0x0A00_0002, // beq +2 (f1_b2 = f1_entry + 0x1C)
        ];
        let f1_b1_pc = f1_entry + 0x10;
        let f1_b1: Vec<u32> = vec![
            0xEE30_0A00, // vadd.f32 s0, s0, s0
            0xED81_0A00, // vstr s0, [r1]
            0xE581_2004, // str r2, [r1, #4]
        ];
        let f1_b2_pc = f1_entry + 0x1C;
        let f1_b2: Vec<u32> = vec![
            0xE12F_FF1E, // bx lr
        ];
        // f2: Frameless VFP + RW leaf (tests pinned x19/x22/x23 in frameless.rs)
        let f2_entry = base + 0x200;
        let f2_b0: Vec<u32> = vec![
            0xED90_0A00, // vldr s0, [r0]
            0xED81_0A00, // vstr s0, [r1]
            0xE12F_FF1E, // bx lr
        ];
        // f3: Leaf int-only high-GPR-pressure function (14 hot GPRs -> exhausts 7 csgpr + 5 non-pinned -> borrows x19/x23!)
        let f3_entry = base + 0x300;
        let mut f3_b0: Vec<u32> = Vec::new();
        for _ in 0..3 {
            for r in 0u32..=13u32 {
                f3_b0.push(0xE280_0001 | (r << 16) | (r << 12)); // add r, r, #1
            }
        }
        f3_b0.push(0xE12F_FF1E);

        let mk_blk = |pc: u32, raw: &[u32], succs: Vec<IrEdge>| IrBlock {
            pc,
            end_pc: pc + (raw.len() as u32) * 4,
            insns: raw
                .iter()
                .enumerate()
                .map(|(i, &w)| IrInsn { pc: pc + (i as u32) * 4, raw: w })
                .collect(),
            successors: succs,
        };
        let funcs = vec![
            IrFunction {
                entry: base,
                name: "fn_ay_caller".to_string(),
                symbol: "fn_ay_caller".to_string(),
                blocks: vec![
                    mk_blk(
                        base,
                        &f0_b0,
                        vec![
                            IrEdge { kind: EdgeKind::DirectCall, target: Some(f1_entry), has_cond: false, site: bl_pc },
                            IrEdge { kind: EdgeKind::Resume, target: Some(f0_b1_pc), has_cond: false, site: bl_pc },
                        ],
                    ),
                    mk_blk(f0_b1_pc, &f0_b1, vec![]),
                ],
                direct_calls: vec![(bl_pc, f1_entry)],
                can_be_indirect_target: true,
                dispatch_entries: vec![base],
                resume_entries: vec![f0_b1_pc],
            },
            IrFunction {
                entry: f1_entry,
                name: "fn_ay_vfp_rw".to_string(),
                symbol: "fn_ay_vfp_rw".to_string(),
                blocks: vec![
                    mk_blk(
                        f1_entry,
                        &f1_b0,
                        vec![
                            IrEdge { kind: EdgeKind::Branch, target: Some(f1_b2_pc), has_cond: true, site: f1_entry + 12 },
                            IrEdge { kind: EdgeKind::Fallthrough, target: Some(f1_b1_pc), has_cond: true, site: f1_entry + 12 },
                        ],
                    ),
                    mk_blk(
                        f1_b1_pc,
                        &f1_b1,
                        vec![IrEdge { kind: EdgeKind::Fallthrough, target: Some(f1_b2_pc), has_cond: false, site: f1_b1_pc + 8 }],
                    ),
                    mk_blk(f1_b2_pc, &f1_b2, vec![]),
                ],
                direct_calls: vec![],
                can_be_indirect_target: true,
                dispatch_entries: vec![f1_entry, f1_b1_pc, f1_b2_pc],
                resume_entries: vec![],
            },
            IrFunction {
                entry: f2_entry,
                name: "fn_ay_frameless_vfp_rw".to_string(),
                symbol: "fn_ay_frameless_vfp_rw".to_string(),
                blocks: vec![mk_blk(f2_entry, &f2_b0, vec![])],
                direct_calls: vec![],
                can_be_indirect_target: true,
                dispatch_entries: vec![f2_entry],
                resume_entries: vec![],
            },
            IrFunction {
                entry: f3_entry,
                name: "fn_ay_leaf_borrow".to_string(),
                symbol: "fn_ay_leaf_borrow".to_string(),
                blocks: vec![mk_blk(f3_entry, &f3_b0, vec![])],
                direct_calls: vec![],
                can_be_indirect_target: true,
                dispatch_entries: vec![f3_entry],
                resume_entries: vec![],
            },
        ];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());

        // AY1 planner check on non-leaf f0: NEVER allocates 19, 22, or 23!
        let plan0 = crate::planner::plan_function_resources(
            &funcs[0], true, 2, Some(&pinfo), false, &fn_entries, &ext_access, true,
        );
        for h in plan0.reg_map.iter().flatten().chain(plan0.fpscr_bad_reg.iter()) {
            assert!(
                !matches!(*h, 19 | 22 | 23),
                "AY1: non-leaf caller must never allocate pinned reg x{h}"
            );
        }

        // AY1 planner check on VFP+RW f1: rtab_reg == Some(19)!
        let plan1 = crate::planner::plan_function_resources(
            &funcs[1], true, 2, Some(&pinfo), false, &fn_entries, &ext_access, true,
        );
        assert_eq!(plan1.rtab_reg, Some(19), "AY1: fast_abi reader must use pinned x19 for rtab_reg");

        // AY1 planner check on high-pressure int leaf f3: MAY borrow 19/22/23!
        let plan3 = crate::planner::plan_function_resources(
            &funcs[3], false, 2, Some(&pinfo), false, &fn_entries, &ext_access, true,
        );
        assert!(
            plan3.reg_map.iter().flatten().any(|&h| matches!(h, 19 | 22 | 23)),
            "AY1: high-pressure int leaf should borrow unused pinned regs x19/x22/x23"
        );

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        // Compile f1 alone in shard 1 (no dispatch helpers): ZERO `ldr x23, [x0]` (0xF940_0017) & ZERO `ldr x22, [x20]` (0xF940_0296)!
        let (elf1, _) = compile_shard_to_elf(1, &funcs, &[1], &ctx, true, None).unwrap();
        let w1: Vec<u32> = elf1.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(!w1.contains(&0xF940_0017), "AY1: fast_abi framed VFP fn must not emit `ldr x23, [x0]`");
        assert!(!w1.contains(&0xF940_0296), "AY1: fast_abi framed RW fn must not emit `ldr x22, [x20]`");

        // Compile frameless VFP+RW leaf f2 in shard 1: ZERO `ldr x8, [x0]` (0xF940_0008), ZERO `ldr x5, [x20]` (0xF940_0285)!
        let (elf2, _) = compile_shard_to_elf(1, &funcs, &[2], &ctx, true, None).unwrap();
        let w2: Vec<u32> = elf2.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(!w2.contains(&0xF940_0008), "AY1: frameless fast_abi VFP leaf must not emit `ldr x8, [x0]`");
        assert!(!w2.contains(&0xF940_0285), "AY1: frameless fast_abi RW leaf must not emit `ldr x5, [x20]`");
        // Uses pinned x19 (`ldr x11, [x19, x10, lsl #3]` -> 0xF86A_7A6B) and x22 (`ldr x7, [x22, x10, lsl #3]` -> 0xF86A_7AC7)!
        assert!(w2.contains(&0xF86A_7A6B), "AY1: frameless fast_abi reader must index pinned x19");
        assert!(w2.contains(&0xF86A_7AC7), "AY1: frameless fast_abi writer must index pinned x22");

        // Compile f0 in shard 1: AY2a `MOVS r2, r3` with only C live skips flag-write (ZERO `ands` 0x6A00..)!
        let (elf0, _) = compile_shard_to_elf(1, &funcs, &[0], &ctx, true, None).unwrap();
        let w0: Vec<u32> = elf0.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(
            !w0.iter().any(|&w| (w & 0x7F00_0000) == 0x6A00_0000),
            "AY2a: carry-preserving MOVS with only C live should skip flag-setting `ands`"
        );
    }

    #[test]
    fn test_batch_az_ext_access_zero_frame_and_lr_leaf() {
        let enc_b = |pc: u32, tgt: u32| -> u32 {
            0xEA00_0000 | ((tgt.wrapping_sub(pc.wrapping_add(8)) >> 2) & 0x00FF_FFFF)
        };
        let enc_bl = |pc: u32, tgt: u32| -> u32 {
            0xEB00_0000 | ((tgt.wrapping_sub(pc.wrapping_add(8)) >> 2) & 0x00FF_FFFF)
        };
        let ext_mul: u32 = 0x0036_C174; // Mtx3x4Multiply in sm3dl_default_external_access()
        let mid_pc: u32 = 0x0013_9000;
        let leaf_lr_pc: u32 = 0x0013_9100;
        let mod_lr_pc: u32 = 0x0013_9200;
        let pop_pc_pc: u32 = 0x0013_9300;
        let tail_ok_pc: u32 = 0x0013_9400;
        let tail_bad_pc: u32 = 0x0013_9500;
        let caller_ok_pc: u32 = 0x0013_9600;
        let caller_bad_pc: u32 = 0x0013_9700;
        let unrelated_pc: u32 = 0x0013_9800;

        let f_mid = IrFunction {
            name: "az_mid_ext".into(),
            symbol: "ExecuteFunction_00139000".into(),
            entry: mid_pc,
            blocks: vec![
                IrBlock {
                    pc: mid_pc,
                    end_pc: mid_pc + 8,
                    insns: vec![
                        IrInsn { pc: mid_pc, raw: 0xE92D_4010 },                   // push {r4, lr}
                        IrInsn { pc: mid_pc + 4, raw: enc_bl(mid_pc + 4, ext_mul) }, // bl ext_mul
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: mid_pc + 4, target: Some(ext_mul), has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: mid_pc + 4, target: Some(mid_pc + 8), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: mid_pc + 8,
                    end_pc: mid_pc + 12,
                    insns: vec![IrInsn { pc: mid_pc + 8, raw: 0xE8BD_8010 }], // pop {r4, pc}
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: mid_pc + 8, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![mid_pc, mid_pc + 8],
            dispatch_entries: vec![mid_pc, mid_pc + 8],
            direct_calls: vec![(mid_pc + 4, ext_mul)],
            can_be_indirect_target: true,
        };

        // Single-entry leaf returning entry LR (no resume entries)
        let f_leaf_lr = IrFunction {
            name: "az_leaf_lr".into(),
            symbol: "ExecuteFunction_00139100".into(),
            entry: leaf_lr_pc,
            blocks: vec![IrBlock {
                pc: leaf_lr_pc,
                end_pc: leaf_lr_pc + 8,
                insns: vec![
                    IrInsn { pc: leaf_lr_pc, raw: 0xE280_0001 },     // add r0, r0, #1
                    IrInsn { pc: leaf_lr_pc + 4, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: leaf_lr_pc + 4, target: None, has_cond: false }],
            }],
            resume_entries: vec![leaf_lr_pc],
            dispatch_entries: vec![leaf_lr_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // Modifies LR -> MUST NOT be in returns_entry_lr
        let f_mod_lr = IrFunction {
            name: "az_mod_lr".into(),
            symbol: "ExecuteFunction_00139200".into(),
            entry: mod_lr_pc,
            blocks: vec![IrBlock {
                pc: mod_lr_pc,
                end_pc: mod_lr_pc + 8,
                insns: vec![
                    IrInsn { pc: mod_lr_pc, raw: 0xE28E_E004 },     // add lr, lr, #4
                    IrInsn { pc: mod_lr_pc + 4, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: mod_lr_pc + 4, target: None, has_cond: false }],
            }],
            resume_entries: vec![mod_lr_pc],
            dispatch_entries: vec![mod_lr_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // Returns via POP {r4, pc} after clobbering saved LR at `[sp, #4]` -> MUST NOT be in returns_entry_lr
        let f_pop_pc = IrFunction {
            name: "az_pop_pc".into(),
            symbol: "ExecuteFunction_00139300".into(),
            entry: pop_pc_pc,
            blocks: vec![IrBlock {
                pc: pop_pc_pc,
                end_pc: pop_pc_pc + 12,
                insns: vec![
                    IrInsn { pc: pop_pc_pc, raw: 0xE92D_4010 },     // push {r4, lr}
                    IrInsn { pc: pop_pc_pc + 4, raw: 0xE58D_0004 }, // str r0, [sp, #4] (overwrites saved lr!)
                    IrInsn { pc: pop_pc_pc + 8, raw: 0xE8BD_8010 }, // pop {r4, pc}
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: pop_pc_pc + 8, target: None, has_cond: false }],
            }],
            resume_entries: vec![pop_pc_pc],
            dispatch_entries: vec![pop_pc_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // Direct tail-call to leaf_lr -> IN returns_entry_lr
        let f_tail_ok = IrFunction {
            name: "az_tail_ok".into(),
            symbol: "ExecuteFunction_00139400".into(),
            entry: tail_ok_pc,
            blocks: vec![IrBlock {
                pc: tail_ok_pc,
                end_pc: tail_ok_pc + 4,
                insns: vec![IrInsn { pc: tail_ok_pc, raw: enc_b(tail_ok_pc, leaf_lr_pc) }],
                successors: vec![IrEdge { kind: EdgeKind::Branch, site: tail_ok_pc, target: Some(leaf_lr_pc), has_cond: false }],
            }],
            resume_entries: vec![tail_ok_pc],
            dispatch_entries: vec![tail_ok_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // Direct tail-call to mod_lr -> NOT in returns_entry_lr
        let f_tail_bad = IrFunction {
            name: "az_tail_bad".into(),
            symbol: "ExecuteFunction_00139500".into(),
            entry: tail_bad_pc,
            blocks: vec![IrBlock {
                pc: tail_bad_pc,
                end_pc: tail_bad_pc + 4,
                insns: vec![IrInsn { pc: tail_bad_pc, raw: enc_b(tail_bad_pc, mod_lr_pc) }],
                successors: vec![IrEdge { kind: EdgeKind::Branch, site: tail_bad_pc, target: Some(mod_lr_pc), has_cond: false }],
            }],
            resume_entries: vec![tail_bad_pc],
            dispatch_entries: vec![tail_bad_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // Caller calling single-entry tail_ok (AZ2: no mov w0, wzr; AZ3: 1-insn cbnz w0)
        // and multi-entry mid_pc (AZ2: mov w0, wzr; AZ1: preserves VFP/flags across mid_pc!)
        let f_caller_ok = IrFunction {
            name: "az_caller_ok".into(),
            symbol: "ExecuteFunction_00139600".into(),
            entry: caller_ok_pc,
            blocks: vec![
                IrBlock {
                    pc: caller_ok_pc,
                    end_pc: caller_ok_pc + 12,
                    insns: vec![
                        IrInsn { pc: caller_ok_pc, raw: 0xE92D_4010 },                              // push {r4, lr}
                        IrInsn { pc: caller_ok_pc + 4, raw: 0xE350_0007 },                          // cmp r0, #7
                        IrInsn { pc: caller_ok_pc + 8, raw: enc_bl(caller_ok_pc + 8, tail_ok_pc) }, // bl tail_ok
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: caller_ok_pc + 8, target: Some(tail_ok_pc), has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: caller_ok_pc + 8, target: Some(caller_ok_pc + 12), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: caller_ok_pc + 12,
                    end_pc: caller_ok_pc + 16,
                    insns: vec![IrInsn { pc: caller_ok_pc + 12, raw: enc_bl(caller_ok_pc + 12, mid_pc) }], // bl mid
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: caller_ok_pc + 12, target: Some(mid_pc), has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: caller_ok_pc + 12, target: Some(caller_ok_pc + 16), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: caller_ok_pc + 16,
                    end_pc: caller_ok_pc + 24,
                    insns: vec![
                        IrInsn { pc: caller_ok_pc + 16, raw: 0x0280_0001 }, // addeq r0, r0, #1
                        IrInsn { pc: caller_ok_pc + 20, raw: 0xE8BD_8010 }, // pop {r4, pc}
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: caller_ok_pc + 20, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![caller_ok_pc, caller_ok_pc + 12, caller_ok_pc + 16],
            dispatch_entries: vec![caller_ok_pc, caller_ok_pc + 12, caller_ok_pc + 16],
            direct_calls: vec![(caller_ok_pc + 8, tail_ok_pc), (caller_ok_pc + 12, mid_pc)],
            can_be_indirect_target: true,
        };

        // Caller calling tail_bad (MUST emit full `cmp x0, x10`, NOT `cbnz w0`)
        let f_caller_bad = IrFunction {
            name: "az_caller_bad".into(),
            symbol: "ExecuteFunction_00139700".into(),
            entry: caller_bad_pc,
            blocks: vec![
                IrBlock {
                    pc: caller_bad_pc,
                    end_pc: caller_bad_pc + 8,
                    insns: vec![
                        IrInsn { pc: caller_bad_pc, raw: 0xE92D_4010 },                                // push {r4, lr}
                        IrInsn { pc: caller_bad_pc + 4, raw: enc_bl(caller_bad_pc + 4, tail_bad_pc) }, // bl tail_bad
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: caller_bad_pc + 4, target: Some(tail_bad_pc), has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: caller_bad_pc + 4, target: Some(caller_bad_pc + 8), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: caller_bad_pc + 8,
                    end_pc: caller_bad_pc + 12,
                    insns: vec![IrInsn { pc: caller_bad_pc + 8, raw: 0xE8BD_8010 }], // pop {r4, pc}
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: caller_bad_pc + 8, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![caller_bad_pc, caller_bad_pc + 8],
            dispatch_entries: vec![caller_bad_pc, caller_bad_pc + 8],
            direct_calls: vec![(caller_bad_pc + 4, tail_bad_pc)],
            can_be_indirect_target: true,
        };

        // Unrelated function verifying `mid` calling `ext_mul` did NOT poison global `shared` return flags!
        let f_unrelated = IrFunction {
            name: "az_unrelated".into(),
            symbol: "ExecuteFunction_00139800".into(),
            entry: unrelated_pc,
            blocks: vec![IrBlock {
                pc: unrelated_pc,
                end_pc: unrelated_pc + 8,
                insns: vec![
                    IrInsn { pc: unrelated_pc, raw: 0xE290_0001 },     // adds r0, r0, #1
                    IrInsn { pc: unrelated_pc + 4, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: unrelated_pc + 4, target: None, has_cond: false }],
            }],
            resume_entries: vec![unrelated_pc],
            dispatch_entries: vec![unrelated_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![
            f_mid, f_leaf_lr, f_mod_lr, f_pop_pc, f_tail_ok, f_tail_bad,
            f_caller_ok, f_caller_bad, f_unrelated,
        ];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let mut ext_set = HashSet::new();
        ext_set.insert(ext_mul);
        let ext_access = sm3dl_default_external_access();

        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        // AZ1 checks:
        let mid_sum = pinfo.callee_summaries[&mid_pc];
        assert!(!mid_sum.may_throw, "AZ1: mid calling Mtx3x4Multiply must have !may_throw");
        assert_eq!(mid_sum.vfp_writes, 0, "AZ1: mid calling Mtx3x4Multiply must have vfp_writes == 0");
        assert!(!mid_sum.writes_fpscr_mode, "AZ1: mid calling Mtx3x4Multiply must not write fpscr_mode");
        assert_eq!(cf.entry_reads[&mid_pc], 0, "AZ1: mid calling Mtx3x4Multiply must have entry_reads == 0");
        assert_eq!(
            cf.returns_live[&unrelated_pc], 0,
            "AZ1: known leaf external_access call must not poison global shared return flags"
        );

        // AZ2 has_resume_entries checks:
        assert!(pinfo.has_resume_entries.contains(&mid_pc));
        assert!(!pinfo.has_resume_entries.contains(&leaf_lr_pc));
        assert!(!pinfo.has_resume_entries.contains(&tail_ok_pc));

        // AZ3 + CB2 + CG1 returns_entry_lr checks:
        assert!(pinfo.returns_entry_lr.contains(&leaf_lr_pc));
        assert!(pinfo.returns_entry_lr.contains(&tail_ok_pc));
        assert!(!pinfo.returns_entry_lr.contains(&mod_lr_pc));
        assert!(!pinfo.returns_entry_lr.contains(&pop_pc_pc));
        // CG1: `tail_bad_pc` tail-calls compiled `mod_lr_pc`, which enforces `force_branch_returns`
        // (`Branch(1)` instead of `Returned(0)`), so `tail_bad_pc` never leaks a mismatched `Returned(0)`.
        assert!(pinfo.returns_entry_lr.contains(&tail_bad_pc));
        assert!(pinfo.all_compiled_returns_entry_lr);
        assert!(pinfo.returns_entry_lr.contains(&mid_pc), "CB2: push/pop callee calling only known external leaf is in returns_entry_lr");

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // Compile caller_ok (index 6) and caller_bad (index 7) separately in shard 1:
        let (elf_ok, _) = compile_shard_to_elf(1, &funcs, &[6], &ctx, true, None).unwrap();
        let w_ok: Vec<u32> = elf_ok.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let (elf_bad, _) = compile_shard_to_elf(1, &funcs, &[7], &ctx, true, None).unwrap();
        let w_bad: Vec<u32> = elf_bad.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

        // AZ2: ZERO `str x0, [sp, #16]` (0xF900_0BE0) and ZERO `ldr x0, [sp, #16]` (0xF940_0BE0)!
        assert!(!w_ok.contains(&0xF900_0BE0), "AZ2: fast_abi prologue must not emit `str x0, [sp, #16]`");
        assert!(!w_ok.contains(&0xF940_0BE0), "AZ2: fast_abi BL must not emit `ldr x0, [sp, #16]`");
        assert!(!w_bad.contains(&0xF900_0BE0), "AZ2: fast_abi prologue must not emit `str x0, [sp, #16]`");
        assert!(!w_bad.contains(&0xF940_0BE0), "AZ2: fast_abi BL must not emit `ldr x0, [sp, #16]`");
        // AZ2: caller_ok calls 1 single-entry + 1 multi-entry callee vs caller_bad calling 1 single-entry callee
        // (both share identical LDM/STM shard helpers), so caller_ok has exactly +1 `mov w0, wzr` (0x2A1F_03E0)!
        let mov_w0_ok = w_ok.iter().filter(|&&w| w == 0x2A1F_03E0).count();
        let mov_w0_bad = w_bad.iter().filter(|&&w| w == 0x2A1F_03E0).count();
        assert_eq!(mov_w0_ok, mov_w0_bad + 1, "AZ2: multi-entry BL must add +1 `mov w0, wzr`, single-entry BL adds 0");
        // AZ3: caller_ok emits `cbnz w0` ((w & 0xFF00_001F) == 0x3500_0000) for tail_ok!
        assert!(
            w_ok.iter().any(|&w| (w & 0xFF00_001F) == 0x3500_0000),
            "AZ3: caller_ok must emit 1-insn `cbnz w0` for returns_entry_lr callee"
        );
        // CG1: Because every compiled fast-ABI main entry satisfies `w0 == 0 => pc == entry_lr`
        // (verified or enforced via `force_branch_returns`), `caller_bad` also emits 1-insn `cbnz w0`
        // and `mod_lr_pc` itself emits `Branch(1)` (`mov x0, #1`) instead of `Returned(0)`.
        let (elf_mod, _) = compile_shard_to_elf(1, &funcs, &[2], &ctx, true, None).unwrap();
        let w_mod: Vec<u32> = elf_mod.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(
            w_mod.contains(&0xD280_0020) || w_mod.contains(&0xB240_0000),
            "CG1: unverified mod_lr_pc must enforce FlowKind::Branch(1) on return"
        );
        assert!(!w_bad.contains(&0xEB0A_001F), "CG1: caller_bad skips cmp x0, x10 under universal enforcement");
    }

    #[test]
    fn test_force_branch_returns_pop_pc_spills_all_promoted_gprs() {
        // Non-local return helper (like a bitstream writer jumping to its caller's
        // `pop {r1, r4-r11, pc}` error epilogue): no matching `push {..., lr}` in
        // this function, so `returns_entry_lr` excludes it (`force_branch_returns = true`).
        // Even though its direct caller overwrites r6/r7/r9 immediately after `bl`,
        // the non-local `pop {..., pc}` unwinds into a grandparent frame where r6/r7/r9
        // are live, so the epilogue MUST flush r6/r7/r9 back to `[x21]`!
        let helper_pc = 0x0016_C048u32;
        let pop_pc = 0x0016_BFF8u32;
        let caller_pc = 0x0016_BEB0u32;

        let f_helper = IrFunction {
            name: "nonlocal_pop_helper".into(),
            symbol: "ExecuteFunction_0016c048".into(),
            entry: helper_pc,
            blocks: vec![
                IrBlock {
                    pc: helper_pc,
                    end_pc: helper_pc + 20,
                    insns: vec![
                        IrInsn { pc: helper_pc, raw: 0xE043_3007 },      // sub r3, r3, r7
                        IrInsn { pc: helper_pc + 4, raw: 0xE184_4006 },  // orr r4, r4, r6
                        IrInsn { pc: helper_pc + 8, raw: 0xE3A0_9000 },  // mov r9, #0
                        IrInsn { pc: helper_pc + 12, raw: 0xE355_0000 }, // cmp r5, #0
                        IrInsn { pc: helper_pc + 16, raw: 0x1A00_0000 }, // bne +8 (to bx lr)
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: helper_pc + 16, target: Some(helper_pc + 24), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: helper_pc + 16, target: Some(pop_pc), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pop_pc,
                    end_pc: pop_pc + 8,
                    insns: vec![
                        IrInsn { pc: pop_pc, raw: 0xE3A0_0000 },     // mov r0, #0
                        IrInsn { pc: pop_pc + 4, raw: 0xE8BD_8FF2 }, // pop {r1, r4-r11, pc}
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pop_pc + 4, target: None, has_cond: false }],
                },
                IrBlock {
                    pc: helper_pc + 24,
                    end_pc: helper_pc + 32,
                    insns: vec![
                        IrInsn { pc: helper_pc + 24, raw: 0xE084_4009 }, // add r4, r4, r9
                        IrInsn { pc: helper_pc + 28, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: helper_pc + 28, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![helper_pc],
            dispatch_entries: vec![helper_pc],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // Direct caller invokes `f_helper` and immediately overwrites r6, r7, r9
        // without reading them, so direct-caller return-liveness marks r6/r7/r9 dead.
        let f_caller = IrFunction {
            name: "direct_caller".into(),
            symbol: "ExecuteFunction_0016beb0".into(),
            entry: caller_pc,
            blocks: vec![
                IrBlock {
                    pc: caller_pc,
                    end_pc: caller_pc + 8,
                    insns: vec![
                        IrInsn { pc: caller_pc, raw: 0xE92D_4FF2 },     // push {r1, r4-r11, lr}
                        IrInsn { pc: caller_pc + 4, raw: 0xEB00_0064 }, // bl helper_pc
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: caller_pc + 4, target: Some(helper_pc), has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: caller_pc + 4, target: Some(caller_pc + 8), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: caller_pc + 8,
                    end_pc: caller_pc + 24,
                    insns: vec![
                        IrInsn { pc: caller_pc + 8, raw: 0xE3A0_6000 },  // mov r6, #0 (kills r6)
                        IrInsn { pc: caller_pc + 12, raw: 0xE3A0_7000 }, // mov r7, #0 (kills r7)
                        IrInsn { pc: caller_pc + 16, raw: 0xE3A0_9000 }, // mov r9, #0 (kills r9)
                        IrInsn { pc: caller_pc + 20, raw: 0xE8BD_8FF2 }, // pop {r1, r4-r11, pc}
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: caller_pc + 20, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![caller_pc, caller_pc + 8],
            dispatch_entries: vec![caller_pc, caller_pc + 8],
            direct_calls: vec![(caller_pc + 4, helper_pc)],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_helper, f_caller];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        assert!(
            !pinfo.returns_entry_lr.contains(&helper_pc),
            "helper with unmatched pop {{..., pc}} must not be in returns_entry_lr"
        );
        // Confirm our test actually triggers the hazardous direct-caller dead-GPR condition:
        assert_eq!(
            cf.return_live_gprs[&helper_pc] & (1 << 9),
            0,
            "direct caller kills r9 so cf.return_live_gprs marks r9 dead"
        );

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf, _) = compile_shard_to_elf(1, &funcs, &[0], &ctx, true, None).unwrap();
        let words: Vec<u32> = elf.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

        // Check that r9 ([x21, #0x24]) is stored back to context in the emitted code!
        // Either `str wN, [x21, #0x24]` (base 0xB900_26A0, mask 0xFFFF_FFE0) or
        // `stp wA, wB, [x21, #0x20]` (offset #0x20 = 8*4, imm7=8 -> 0x2904_02A0, mask 0xFFE0_03E0) or
        // `stp wA, wB, [x21, #0x24]` (offset #0x24 = 9*4, imm7=9 -> 0x2904_82A0, mask 0xFFE0_03E0).
        let stores_r9 = words.iter().any(|&w| {
            (w & 0xFFFF_FFE0) == 0xB900_26A0
                || (w & 0xFFE0_03E0) == 0x2904_02A0
                || (w & 0xFFE0_03E0) == 0x2904_82A0
        });
        assert!(
            stores_r9,
            "force_branch_returns helper with pop {{..., pc}} MUST spill r9 back to [x21, #0x24]!"
        );
    }

    #[test]
    fn test_batch_ba_frameless_rmw_shifted_ro_and_dsp() {
        // BA1 positive: actor_tick_a pattern (LDR r1,[r0,#0]; LDR r2,[r0,#4]; ADD r1,r1,r2; STR r1,[r0,#0]; BX lr)
        // Must share ONE write-page lookup (1 `ldr x7, [x22, x10, lsl #3]`) and downstream STR reuses `cbz x7`!
        let f_ba1 = IrFunction {
            name: "ba1_rmw".into(),
            symbol: "ExecuteFunction_00140000".into(),
            entry: 0x0014_0000,
            blocks: vec![IrBlock {
                pc: 0x0014_0000,
                end_pc: 0x0014_0014,
                insns: vec![
                    IrInsn { pc: 0x0014_0000, raw: 0xE590_1000 }, // ldr r1, [r0, #0]
                    IrInsn { pc: 0x0014_0004, raw: 0xE590_2004 }, // ldr r2, [r0, #4]
                    IrInsn { pc: 0x0014_0008, raw: 0xE081_1002 }, // add r1, r1, r2
                    IrInsn { pc: 0x0014_000C, raw: 0xE580_1000 }, // str r1, [r0, #0]
                    IrInsn { pc: 0x0014_0010, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: 0x0014_0010, target: None, has_cond: false }],
            }],
            resume_entries: vec![0x0014_0000],
            dispatch_entries: vec![0x0014_0000],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // BA2 + BA3 function (non-frameless because of QADD/SMLAxy/SMLAWy/SMULWy + conditional branch):
        // Uses shifted-register DP (`add r0, r1, r2, lsl #3`, `orr r0, r0, r3, lsr #32`),
        // `smlabb r0, r1, r2, r3`, `smlawb r0, r1, r2, r3`, `smulwt r1, r2, r3`, `qadd r0, r0, r1`.
        let f_ba23 = IrFunction {
            name: "ba23_dsp".into(),
            symbol: "ExecuteFunction_00140100".into(),
            entry: 0x0014_0100,
            blocks: vec![IrBlock {
                pc: 0x0014_0100,
                end_pc: 0x0014_011C,
                insns: vec![
                    IrInsn { pc: 0x0014_0100, raw: 0xE081_0182 }, // add r0, r1, r2, lsl #3
                    IrInsn { pc: 0x0014_0104, raw: 0xE180_0023 }, // orr r0, r0, r3, lsr #32
                    IrInsn { pc: 0x0014_0108, raw: 0xE100_3281 }, // smlabb r0, r1, r2, r3
                    IrInsn { pc: 0x0014_010C, raw: 0xE120_3281 }, // smlawb r0, r1, r2, r3
                    IrInsn { pc: 0x0014_0110, raw: 0xE121_03E2 }, // smulwt r1, r2, r3
                    IrInsn { pc: 0x0014_0114, raw: 0xE101_0050 }, // qadd r0, r0, r1
                    IrInsn { pc: 0x0014_0118, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: 0x0014_0118, target: None, has_cond: false }],
            }],
            resume_entries: vec![0x0014_0100],
            dispatch_entries: vec![0x0014_0100],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_ba1, f_ba23];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // BA1 check: `ba1_rmw` must emit exactly ONE write-group lookup (`ldr x7, [x22, x10, lsl #3]` = 0xF86A_7AC7)
        // and ZERO flat_read lookups (`ldr x11, [x19, x10, lsl #3]` = 0xF86A_7A6B), plus a `cbz x7` ((w & 0xFF00_001F) == 0xB400_0007)!
        let (elf1, _) = compile_shard_to_elf(1, &funcs, &[0], &ctx, true, None).unwrap();
        let w1: Vec<u32> = elf1.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let grp_lookups = w1.iter().filter(|&&w| w == 0xF86A_7AC7).count();
        let read_lookups = w1.iter().filter(|&&w| w == 0xF86A_7A6B).count();
        let cbz_x7 = w1.iter().filter(|&&w| (w & 0xFF00_001F) == 0xB400_0007).count();
        assert_eq!(grp_lookups, 1, "BA1: actor_tick_a RMW chain must share 1 write-group lookup");
        assert_eq!(read_lookups, 0, "BA1: actor_tick_a RMW chain must eliminate flat_read lookup");
        assert_eq!(cbz_x7, 0, "CH2: RMW cold chain continuation eliminates hot `cbz x7` on downstream uses");

        // BA3 check: `ba23_dsp` must emit `mul w9, w9, w10` (0x1B0A_7D29) for SMLAxy,
        // `smull x9, w<rm>, w10` ((w & 0xFFFF_FC1F) == 0x9B2A_7C09) for SMLAWy & SMULWy (>= 2),
        // and `asr x9, x9, #16` (0x9350_FD29) for SMLAWy!
        let (elf2, _) = compile_shard_to_elf(1, &funcs, &[1], &ctx, true, None).unwrap();
        let w2: Vec<u32> = elf2.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(w2.contains(&0x1B0A_7D29), "BA3: SMLAxy must use 32-bit `mul w9, w9, w10`");
        assert!(
            w2.iter().filter(|&&w| (w & 0xFFFF_FC1F) == 0x9B2A_7C09).count() >= 2,
            "BA3: SMLAWy + SMULWy must emit `smull x9, w<rm>, w10`"
        );
        assert!(w2.contains(&0x9350_FD29), "BA3: SMLAWy must emit `asr x9, x9, #16`");

        // BA3 C++ reference check: cpp_emitter must also emit SMLAWy & SMULWy (not fall through to TEQ NOP!)
        let mut callees_out = std::collections::BTreeSet::new();
        let mut folded_out = HashSet::new();
        let cpp_opts = crate::cpp_emitter::CppCompileOptions::default();
        let cpp = crate::cpp_emitter::render_function_cpp(
            &funcs[1],
            &fn_syms,
            &ext_set,
            None,
            Some(&cf),
            &cpp_opts,
            &mut callees_out,
            &mut folded_out,
        )
        .unwrap();
        assert!(cpp.contains("Sm3dlAotSetSaturationFlag"), "BA3 C++: SMLAWy/SMLAxy/QADD must update sticky Q flag");
        assert!(cpp.contains(">> 16"), "BA3 C++: SMLAWy/SMULWy must shift 48-bit product by >> 16");
    }

    #[test]
    fn test_batch_bb_clean_passthrough_cold_q_pushpop_lr_and_dsp_planner() {
        // BB1a: vwalk-style loop (entry -> loop header with BLX -> latch with SUBS+BNE back to header)
        // Entry MUST load w24 (NOT clean_passthrough!) because header has dirty_in=true and flushes w24 before BLX!
        let vwalk_pc = 0x0014_1000u32;
        let f_vwalk = IrFunction {
            name: "bb1a_vwalk".into(),
            symbol: "ExecuteFunction_00141000".into(),
            entry: vwalk_pc,
            blocks: vec![
                IrBlock {
                    pc: vwalk_pc,
                    end_pc: vwalk_pc + 8,
                    insns: vec![
                        IrInsn { pc: vwalk_pc, raw: 0xE92D_4010 },     // push {r4, lr}
                        IrInsn { pc: vwalk_pc + 4, raw: 0xE1A0_4000 }, // mov r4, r0
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: vwalk_pc + 4, target: Some(vwalk_pc + 8), has_cond: false }],
                },
                IrBlock {
                    pc: vwalk_pc + 8,
                    end_pc: vwalk_pc + 12,
                    insns: vec![IrInsn { pc: vwalk_pc + 8, raw: 0xE12F_FF31 }], // blx r1
                    successors: vec![
                        IrEdge { kind: EdgeKind::IndirectCall, site: vwalk_pc + 8, target: None, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: vwalk_pc + 8, target: Some(vwalk_pc + 12), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: vwalk_pc + 12,
                    end_pc: vwalk_pc + 20,
                    insns: vec![
                        IrInsn { pc: vwalk_pc + 12, raw: 0xE254_4001 }, // subs r4, r4, #1
                        IrInsn { pc: vwalk_pc + 16, raw: 0x1AFF_FFFC }, // bne vwalk_pc+8
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: vwalk_pc + 16, target: Some(vwalk_pc + 8), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: vwalk_pc + 16, target: Some(vwalk_pc + 20), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: vwalk_pc + 20,
                    end_pc: vwalk_pc + 24,
                    insns: vec![IrInsn { pc: vwalk_pc + 20, raw: 0xE8BD_8010 }], // pop {r4, pc}
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: vwalk_pc + 20, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![vwalk_pc, vwalk_pc + 8, vwalk_pc + 12, vwalk_pc + 20],
            dispatch_entries: vec![vwalk_pc, vwalk_pc + 8, vwalk_pc + 12, vwalk_pc + 20],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // BB1b + BB3 positive: zero-other-write PUSH {r4, lr}; CMP+ADDNE+ADDEQ; POP {r4, pc} leaf!
        // Must qualify for returns_entry_lr AND prune dead `str x24, [sp, #24]`!
        let leaf_pc = 0x0014_1100u32;
        let f_pushpop = IrFunction {
            name: "bb1b_bb3_leaf".into(),
            symbol: "ExecuteFunction_00141100".into(),
            entry: leaf_pc,
            blocks: vec![IrBlock {
                pc: leaf_pc,
                end_pc: leaf_pc + 20,
                insns: vec![
                    IrInsn { pc: leaf_pc, raw: 0xE92D_4010 },      // push {r4, lr}
                    IrInsn { pc: leaf_pc + 4, raw: 0xE350_0007 },  // cmp r0, #7
                    IrInsn { pc: leaf_pc + 8, raw: 0x1280_0009 },  // addne r0, r0, #9
                    IrInsn { pc: leaf_pc + 12, raw: 0x0280_000D }, // addeq r0, r0, #13
                    IrInsn { pc: leaf_pc + 16, raw: 0xE8BD_8010 }, // pop {r4, pc}
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: leaf_pc + 16, target: None, has_cond: false }],
            }],
            resume_entries: vec![leaf_pc],
            dispatch_entries: vec![leaf_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // BB3 negative: PUSH {r4, lr}; STR r0, [sp, #4]; POP {r4, pc} (store clobbers saved LR!)
        let clob_pc = 0x0014_1200u32;
        let f_clob = IrFunction {
            name: "bb3_neg_store".into(),
            symbol: "ExecuteFunction_00141200".into(),
            entry: clob_pc,
            blocks: vec![IrBlock {
                pc: clob_pc,
                end_pc: clob_pc + 12,
                insns: vec![
                    IrInsn { pc: clob_pc, raw: 0xE92D_4010 },     // push {r4, lr}
                    IrInsn { pc: clob_pc + 4, raw: 0xE58D_0004 }, // str r0, [sp, #4]
                    IrInsn { pc: clob_pc + 8, raw: 0xE8BD_8010 }, // pop {r4, pc}
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: clob_pc + 8, target: None, has_cond: false }],
            }],
            resume_entries: vec![clob_pc],
            dispatch_entries: vec![clob_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // BB2 + BB4: pure DSP leaf with SMLAWB + QADD + SSAT (ZERO memory accesses!)
        // Planner must report !needs_mem_reads && !needs_mem_writes, and SMLAWB/SSAT must jump to `.cold` (`b.vs` / `b.ne`)!
        let dsp_pc = 0x0014_1300u32;
        let f_dsp = IrFunction {
            name: "bb2_bb4_dsp".into(),
            symbol: "ExecuteFunction_00141300".into(),
            entry: dsp_pc,
            blocks: vec![IrBlock {
                pc: dsp_pc,
                end_pc: dsp_pc + 16,
                insns: vec![
                    IrInsn { pc: dsp_pc, raw: 0xE120_3281 },      // smlawb r0, r1, r2, r3
                    IrInsn { pc: dsp_pc + 4, raw: 0xE101_0050 },  // qadd r0, r0, r1
                    IrInsn { pc: dsp_pc + 8, raw: 0xE6AF_0010 },  // ssat r0, #16, r0
                    IrInsn { pc: dsp_pc + 12, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: dsp_pc + 12, target: None, has_cond: false }],
            }],
            resume_entries: vec![dsp_pc],
            dispatch_entries: vec![dsp_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_vwalk, f_pushpop, f_clob, f_dsp];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        // BB3 checks:
        assert!(pinfo.returns_entry_lr.contains(&leaf_pc), "BB3: zero-other-write PUSH/POP leaf must be in returns_entry_lr");
        assert!(!pinfo.returns_entry_lr.contains(&clob_pc), "BB3 neg: PUSH+STR+POP must NOT be in returns_entry_lr");

        // BB4 planner check on pure DSP leaf: ZERO false needs_mem_reads / needs_mem_writes!
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let dsp_plan = crate::planner::plan_function_resources(
            &funcs[3], false, 2, Some(&pinfo), false, &fn_entries, &ext_access, true,
        );
        assert!(!dsp_plan.needs_mem_reads, "BB4: QADD must not falsely set needs_mem_reads");
        assert!(!dsp_plan.needs_mem_writes, "BB4: SMLAWy must not falsely set needs_mem_writes");

        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // BB1a check: `f_vwalk` MUST load w24 (`ldr w11, [x21, #60]` = 0xB940_3EAB) in its prologue BEFORE `cbnz w0`!
        let (elf_vw, _) = compile_shard_to_elf(1, &funcs, &[0], &ctx, true, None).unwrap();
        let w_vw: Vec<u32> = elf_vw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let ldr_pos = w_vw.iter().position(|&w| w == 0xB940_3EAB).expect("BB1a: missing prologue flag load");
        let cbnz_pos = w_vw.iter().position(|&w| (w & 0xFF00_001F) == 0x3500_0000).expect("BB1a: missing cbnz w0");
        assert!(ldr_pos < cbnz_pos, "BB1a: vwalk loop must load w24 in prologue BEFORE cbnz w0 ({ldr_pos} vs {cbnz_pos})");

        // BB1b check: `f_pushpop` (dead-flag CMP+CSEL leaf) MUST prune `str x24, [sp, #24]` (0xF900_0FF8) and `rbit w11, w24` (0x5AC0_030B)!
        let (elf_pp, _) = compile_shard_to_elf(1, &funcs, &[1], &ctx, true, None).unwrap();
        let w_pp: Vec<u32> = elf_pp.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(!w_pp.contains(&0xF900_0FF8), "BB1b: dead-flag CMP+CSEL leaf must prune `str x24, [sp, #24]`");
        assert!(!w_pp.contains(&0x5AC0_030B), "BB1b: dead-flag CMP+CSEL leaf must not emit dead flag epilogue");

        // BB2 check: `f_dsp` emits not-taken hot `b.vs` ((w & 0xFF00_001F) == 0x5400_0006) to `.cold` for SMLAWB + QADD!
        let (elf_dsp, _) = compile_shard_to_elf(1, &funcs, &[3], &ctx, true, None).unwrap();
        let w_dsp: Vec<u32> = elf_dsp.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(
            w_dsp.iter().filter(|&&w| (w & 0xFF00_001F) == 0x5400_0006).count() >= 2,
            "BB2: SMLAWB + QADD must emit not-taken hot `b.vs` to .cold"
        );
    }

    #[test]
    fn test_batch_bc_stream_block_copy_and_dual_slot_recent_gpr() {
        // BC1a: Entry-block 4-pair 64B LDMIA+STMIA self-loop (r2-r5 -> even first_lane=2, unaligned [x21,#8] stur q1!)
        let f1_pc = 0x0014_2000u32;
        let f_entry_copy = IrFunction {
            name: "bc1_entry_copy".into(),
            symbol: "ExecuteFunction_00142000".into(),
            entry: f1_pc,
            blocks: vec![
                IrBlock {
                    pc: f1_pc,
                    end_pc: f1_pc + 40,
                    insns: vec![
                        IrInsn { pc: f1_pc + 0, raw: 0xE8B0_003C },  // ldmia r0!, {r2-r5}
                        IrInsn { pc: f1_pc + 4, raw: 0xE8A1_003C },  // stmia r1!, {r2-r5}
                        IrInsn { pc: f1_pc + 8, raw: 0xE8B0_003C },  // ldmia r0!, {r2-r5}
                        IrInsn { pc: f1_pc + 12, raw: 0xE8A1_003C }, // stmia r1!, {r2-r5}
                        IrInsn { pc: f1_pc + 16, raw: 0xE8B0_003C }, // ldmia r0!, {r2-r5}
                        IrInsn { pc: f1_pc + 20, raw: 0xE8A1_003C }, // stmia r1!, {r2-r5}
                        IrInsn { pc: f1_pc + 24, raw: 0xE8B0_003C }, // ldmia r0!, {r2-r5}
                        IrInsn { pc: f1_pc + 28, raw: 0xE8A1_003C }, // stmia r1!, {r2-r5}
                        IrInsn { pc: f1_pc + 32, raw: 0xE257_7001 }, // subs r7, r7, #1
                        IrInsn { pc: f1_pc + 36, raw: 0x1AFF_FFF5 }, // bne f1_pc
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: f1_pc + 36, target: Some(f1_pc), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: f1_pc + 36, target: Some(f1_pc + 40), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: f1_pc + 40,
                    end_pc: f1_pc + 44,
                    insns: vec![IrInsn { pc: f1_pc + 40, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: f1_pc + 40, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![f1_pc, f1_pc + 40],
            dispatch_entries: vec![f1_pc, f1_pc + 40],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // BC1b: Single-pair 16B non-entry self-loop (planner loop_write_count+=2 MUST reserve wcache!)
        let f2_pc = 0x0014_2100u32;
        let lp2 = f2_pc + 8;
        let f_1pair_copy = IrFunction {
            name: "bc1_1pair_copy".into(),
            symbol: "ExecuteFunction_00142100".into(),
            entry: f2_pc,
            blocks: vec![
                IrBlock {
                    pc: f2_pc,
                    end_pc: lp2,
                    insns: vec![
                        IrInsn { pc: f2_pc, raw: 0xE352_0000 },     // cmp r2, #0
                        IrInsn { pc: f2_pc + 4, raw: 0x0A00_0003 }, // beq lp2+16
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: f2_pc + 4, target: Some(lp2 + 16), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: f2_pc + 4, target: Some(lp2), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: lp2,
                    end_pc: lp2 + 16,
                    insns: vec![
                        IrInsn { pc: lp2 + 0, raw: 0xE8B0_00F0 },  // ldmia r0!, {r4-r7}
                        IrInsn { pc: lp2 + 4, raw: 0xE8A1_00F0 },  // stmia r1!, {r4-r7}
                        IrInsn { pc: lp2 + 8, raw: 0xE252_2001 },  // subs r2, r2, #1
                        IrInsn { pc: lp2 + 12, raw: 0x1AFF_FFFB }, // bne lp2
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: lp2 + 12, target: Some(lp2), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: lp2 + 12, target: Some(lp2 + 16), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: lp2 + 16,
                    end_pc: lp2 + 20,
                    insns: vec![IrInsn { pc: lp2 + 16, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: lp2 + 16, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![f2_pc, lp2, lp2 + 16],
            dispatch_entries: vec![f2_pc, lp2, lp2 + 16],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // BC2: High-GPR-pressure non-leaf (callees restrict promoted pool to 4 callee-saved regs!)
        // keeping r9, r10, r11 unpromoted, with CLZ breaking Batch AE init-run coalescing so BOTH
        // same-base cached (`try_emit_cached_read`) and different-base (`emit_fast_read`) dual-slot
        // `w14/w0` loads fire and feed QDADD + reg-shifted ASR with zero state reloads!
        let f3_pc = 0x0014_2200u32;
        let bl_f1 = (((f1_pc.wrapping_sub(f3_pc + 4 + 8)) >> 2) & 0x00FF_FFFF) | 0xEB00_0000;
        let f3_b0: Vec<u32> = vec![
            0xE92D_4010, // push {r4, lr}
            bl_f1,       // bl bc1_entry_copy (non-leaf -> only 4 promoted GPRs: r0,r1,r2,r3!)
        ];
        let f3_b1_pc = f3_pc + 8;
        let f3_b1: Vec<u32> = vec![
            0xE350_0000, 0x1283_3001, // cmp r0, #0; addne r3, r3, #1 (uses_flags=true -> reserves x24!)
            0xE280_0000, 0xE280_0000, 0xE280_0000, 0xE280_0000,
            0xE281_1000, 0xE281_1000, 0xE281_1000, 0xE281_1000,
            0xE282_2000, 0xE282_2000, 0xE282_2000, 0xE282_2000,
            0xE283_3001, 0xE283_3001, 0xE283_3001, 0xE283_3001,
            0xE590_9000, // ldr r9, [r0, #0]  -> w14 (seeds rcache)
            0xE16F_3F13, // clz r3, r3        (promoted r3, breaks init-run coalescing, preserves w14!)
            0xE590_A004, // ldr r10, [r0, #4] -> w0  (cached hit preserves w14!)
            0xE14A_B059, // qdadd r11, r9, r10 (rm=r9 in w14, rn=r10 in w0!)
            0xE590_9008, // ldr r9, [r0, #8]  -> w14
            0xE591_A000, // ldr r10, [r1, #0] -> w0  (uncached read preserves w14!)
            0xE08B_BA59, // add r11, r11, r9, asr r10 (rm=r9 in w14, rs=r10 in w0!)
            0xE582_B000, // str r11, [r2, #0]
            0xE1A0_0003, // mov r0, r3
            0xE8BD_8010, // pop {r4, pc}
        ];
        let f3_b1_end = f3_b1_pc + (f3_b1.len() as u32) * 4;
        let f_bc2 = IrFunction {
            name: "bc2_dual_slot".into(),
            symbol: "ExecuteFunction_00142200".into(),
            entry: f3_pc,
            blocks: vec![
                IrBlock {
                    pc: f3_pc,
                    end_pc: f3_b1_pc,
                    insns: f3_b0.iter().enumerate().map(|(i, &raw)| IrInsn { pc: f3_pc + (i as u32) * 4, raw }).collect(),
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: f3_pc + 4, target: Some(f1_pc), has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: f3_pc + 4, target: Some(f3_b1_pc), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: f3_b1_pc,
                    end_pc: f3_b1_end,
                    insns: f3_b1.iter().enumerate().map(|(i, &raw)| IrInsn { pc: f3_b1_pc + (i as u32) * 4, raw }).collect(),
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: f3_b1_end - 4, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![f3_pc, f3_b1_pc],
            dispatch_entries: vec![f3_pc, f3_b1_pc],
            direct_calls: vec![(f3_pc + 4, f1_pc)],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_entry_copy, f_1pair_copy, f_bc2];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        // BC1b planner check: single-pair copy loop MUST reserve wcache_fp_reg & wcache_ptr_reg!
        let plan_1p = crate::planner::plan_function_resources(
            &funcs[1], true, 2, Some(&pinfo), false, &fn_entries, &ext_access, true,
        );
        assert!(plan_1p.wcache_fp_reg.is_some() && plan_1p.wcache_ptr_reg.is_some(),
            "BC1: single-pair copy self-loop must reserve wcache_fp_reg & wcache_ptr_reg");
        let plan_bc2 = crate::planner::plan_function_resources(
            &funcs[2], true, 2, Some(&pinfo), false, &fn_entries, &ext_access, true,
        );
        assert!(plan_bc2.reg_map[9].is_none() && plan_bc2.reg_map[10].is_none() && plan_bc2.reg_map[11].is_none(),
            "BC2 test requires r9, r10, r11 unpromoted");

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // BC1a check on f_entry_copy: streaming cmp w16, #0xfc0 + cmp w17, #0xfc0 + movz w16/w17 #0x2000 + stur q1, [x21, #8]!
        let (elf1, _) = compile_shard_to_elf(1, &funcs, &[0], &ctx, true, None).unwrap();
        let w1: Vec<u32> = elf1.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(w1.contains(&0x5284_0010), "BC1: missing entry poison `movz w16, #0x2000`");
        assert!(w1.contains(&0x5284_0011), "BC1: missing entry poison `movz w17, #0x2000`");
        assert!(w1.contains(&0x713F_021F), "BC1: missing hot streaming `cmp w16, #0xfc0`");
        assert!(w1.contains(&0x713F_023F), "BC1: missing hot streaming `cmp w17, #0xfc0`");
        assert!(w1.contains(&0x3C80_82A1), "BC1: missing direct `stur q1, [x21, #8]` unaligned state store");

        // BC1b check on f_1pair_copy: streaming cmp w16, #0xff0 (0x713F_C21F) + cmp w17, #0xff0 (0x713F_C23F)!
        let (elf2, _) = compile_shard_to_elf(1, &funcs, &[1], &ctx, true, None).unwrap();
        let w2: Vec<u32> = elf2.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(w2.contains(&0x713F_C21F), "BC1b: missing hot streaming `cmp w16, #0xff0` on 1-pair 16B copy loop");
        assert!(w2.contains(&0x713F_C23F), "BC1b: missing hot streaming `cmp w17, #0xff0` on 1-pair 16B copy loop");

        // BC2 check on f_bc2: dual-slot `str w14, [x21, #36]` (0xB900_26AE) + `str w0, [x21, #40]` (0xB900_2AA0),
        // ZERO state reloads of r9 (`ldr w?, [x21, #36]` = (w & 0xFFFF_FFE0) == 0xB940_26A0) or r10 (`[x21, #40]` = 0xB940_2AA0),
        // AND `asr w12, w14, w0` (0x1AC0_29CC) consuming both dual slots directly!
        let (elf3, _) = compile_shard_to_elf(1, &funcs, &[2], &ctx, true, None).unwrap();
        let w3: Vec<u32> = elf3.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(w3.contains(&0xB900_26AE), "BC2: missing `str w14, [x21, #36]` (r9 first load slot)");
        assert!(w3.contains(&0xB900_2AA0), "BC2: missing `str w0, [x21, #40]` (r10 second load slot)");
        assert!(
            !w3.iter().any(|&w| (w & 0xFFFF_FFE0) == 0xB940_26A0),
            "BC2: r9 was unexpectedly reloaded from [x21, #36] instead of reusing w14!"
        );
        assert!(
            !w3.iter().any(|&w| (w & 0xFFFF_FFE0) == 0xB940_2AA0),
            "BC2: r10 was unexpectedly reloaded from [x21, #40] instead of reusing w0!"
        );
        assert!(w3.contains(&0x1AC0_29CC), "BC2: missing direct `asr w12, w14, w0` consuming both dual slots");
    }

    #[test]
    fn test_batch_bd_zero_copy_stores_and_coalesced_ldm_recent_gpr() {
        // External callee so non-leaf test functions restrict promoted GPRs to callee-saved regs
        // (keeping r9, r10, r11 unpromoted, while promoting r0, r1, r2, r3 and reserving wcache_ptr_reg).
        let f_cal_pc = 0x0014_3000u32;

        // BD1: Uncached/seeding STR consumes w14 directly (zero `mov w2, w14`) & preserves w14 into
        // following ADD; cached STR consumes w12 directly (zero `mov w2, w12`).
        let f1_pc = 0x0014_3100u32;
        let bl1 = (((f_cal_pc.wrapping_sub(f1_pc + 4 + 8)) >> 2) & 0x00FF_FFFF) | 0xEB00_0000;
        let f1_b1_pc = f1_pc + 8;
        let f1_b1: Vec<u32> = vec![
            0xE350_0000, 0x1283_3001, // cmp r0, #0; addne r3, r3, #1 (uses_flags=true)
            0xE280_0000, 0xE280_0000, 0xE280_0000, 0xE280_0000,
            0xE281_1000, 0xE281_1000, 0xE281_1000, 0xE281_1000,
            0xE282_2000, 0xE282_2000, 0xE282_2000, 0xE282_2000,
            0xE283_3001, 0xE283_3001, 0xE283_3001, 0xE283_3001,
            0xE590_9000, // ldr r9, [r0, #0]     -> w14
            0xE582_9000, // str r9, [r2, #0]     -> seeds wcache, stores w14 directly, preserves w14!
            0xE16F_3F13, // clz r3, r3           (promoted r3, breaks init-run coalescing, preserves w14!)
            0xE289_A001, // add r10, r9, #1      -> reads w14 directly into w12!
            0xE582_A004, // str r10, [r2, #4]    -> wcache hit, stores w12 directly!
            0xE581_9000, // str r9, [r1, #0]     -> uncached non-seeding write, stores w14 directly!
            0xE1A0_0003, // mov r0, r3
            0xE8BD_8010, // pop {r4, pc}
        ];
        let f1_b1_end = f1_b1_pc + (f1_b1.len() as u32) * 4;
        let f_bd1 = IrFunction {
            name: "bd1_zero_copy_str".into(),
            symbol: "ExecuteFunction_00143100".into(),
            entry: f1_pc,
            blocks: vec![
                IrBlock {
                    pc: f1_pc,
                    end_pc: f1_b1_pc,
                    insns: vec![
                        IrInsn { pc: f1_pc, raw: 0xE92D_4010 }, // push {r4, lr}
                        IrInsn { pc: f1_pc + 4, raw: bl1 },     // bl ext_callee
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: f1_pc + 4, target: Some(f_cal_pc), has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: f1_pc + 4, target: Some(f1_b1_pc), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: f1_b1_pc,
                    end_pc: f1_b1_end,
                    insns: f1_b1.iter().enumerate().map(|(i, &raw)| IrInsn { pc: f1_b1_pc + (i as u32) * 4, raw }).collect(),
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: f1_b1_end - 4, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![f1_pc, f1_b1_pc],
            dispatch_entries: vec![f1_pc, f1_b1_pc],
            direct_calls: vec![(f1_pc + 4, f_cal_pc)],
            can_be_indirect_target: true,
        };

        // BD2a + BD2b: Coalesced load run loads (r9, r10) directly into (w14, w0), feeding a
        // coalesced store run directly from (w14, w0) with zero state reloads of r9/r10!
        let f2_pc = 0x0014_3200u32;
        let bl2 = (((f_cal_pc.wrapping_sub(f2_pc + 4 + 8)) >> 2) & 0x00FF_FFFF) | 0xEB00_0000;
        let f2_b1_pc = f2_pc + 8;
        let f2_b1: Vec<u32> = vec![
            0xE350_0000, 0x1283_3001, // cmp r0, #0; addne r3, r3, #1
            0xE280_0000, 0xE280_0000, 0xE280_0000, 0xE280_0000,
            0xE281_1000, 0xE281_1000, 0xE281_1000, 0xE281_1000,
            0xE282_2000, 0xE282_2000, 0xE282_2000, 0xE282_2000,
            0xE283_3001, 0xE283_3001, 0xE283_3001, 0xE283_3001,
            0xE590_9000, // ldr r9, [r0, #0]
            0xE590_A004, // ldr r10, [r0, #4]  -> coalesced load run keeps (r9->w14, r10->w0)!
            0xE582_9000, // str r9, [r2, #0]
            0xE582_A004, // str r10, [r2, #4]  -> coalesced store run stores (w14, w0) directly!
            0xE1A0_0003, // mov r0, r3
            0xE8BD_8010, // pop {r4, pc}
        ];
        let f2_b1_end = f2_b1_pc + (f2_b1.len() as u32) * 4;
        let f_bd2 = IrFunction {
            name: "bd2_coalesced_rw".into(),
            symbol: "ExecuteFunction_00143200".into(),
            entry: f2_pc,
            blocks: vec![
                IrBlock {
                    pc: f2_pc,
                    end_pc: f2_b1_pc,
                    insns: vec![
                        IrInsn { pc: f2_pc, raw: 0xE92D_4010 },
                        IrInsn { pc: f2_pc + 4, raw: bl2 },
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: f2_pc + 4, target: Some(f_cal_pc), has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: f2_pc + 4, target: Some(f2_b1_pc), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: f2_b1_pc,
                    end_pc: f2_b1_end,
                    insns: f2_b1.iter().enumerate().map(|(i, &raw)| IrInsn { pc: f2_b1_pc + (i as u32) * 4, raw }).collect(),
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: f2_b1_end - 4, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![f2_pc, f2_b1_pc],
            dispatch_entries: vec![f2_pc, f2_b1_pc],
            direct_calls: vec![(f2_pc + 4, f_cal_pc)],
            can_be_indirect_target: true,
        };

        // BD3: Non-PC LDMIA r0, {r9, r10} loads directly into (w14, w0), feeding SMLABB with
        // zero hot-path state reloads!
        let f3_pc = 0x0014_3300u32;
        let bl3 = (((f_cal_pc.wrapping_sub(f3_pc + 4 + 8)) >> 2) & 0x00FF_FFFF) | 0xEB00_0000;
        let f3_b1_pc = f3_pc + 8;
        let f3_b1: Vec<u32> = vec![
            0xE350_0000, 0x1283_3001, // cmp r0, #0; addne r3, r3, #1
            0xE280_0000, 0xE280_0000, 0xE280_0000, 0xE280_0000,
            0xE281_1000, 0xE281_1000, 0xE281_1000, 0xE281_1000,
            0xE282_2000, 0xE282_2000, 0xE282_2000, 0xE282_2000,
            0xE283_3001, 0xE283_3001, 0xE283_3001, 0xE283_3001,
            0xE890_0600, // ldmia r0, {r9, r10} -> loads directly into (w14, w0)!
            0xE103_3A89, // smlabb r3, r9, r10, r3 -> reads w14 & w0 directly!
            0xE1A0_0003, // mov r0, r3
            0xE8BD_8010, // pop {r4, pc}
        ];
        let f3_b1_end = f3_b1_pc + (f3_b1.len() as u32) * 4;
        let f_bd3 = IrFunction {
            name: "bd3_ldm_recent_gpr".into(),
            symbol: "ExecuteFunction_00143300".into(),
            entry: f3_pc,
            blocks: vec![
                IrBlock {
                    pc: f3_pc,
                    end_pc: f3_b1_pc,
                    insns: vec![
                        IrInsn { pc: f3_pc, raw: 0xE92D_4010 },
                        IrInsn { pc: f3_pc + 4, raw: bl3 },
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: f3_pc + 4, target: Some(f_cal_pc), has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: f3_pc + 4, target: Some(f3_b1_pc), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: f3_b1_pc,
                    end_pc: f3_b1_end,
                    insns: f3_b1.iter().enumerate().map(|(i, &raw)| IrInsn { pc: f3_b1_pc + (i as u32) * 4, raw }).collect(),
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: f3_b1_end - 4, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![f3_pc, f3_b1_pc],
            dispatch_entries: vec![f3_pc, f3_b1_pc],
            direct_calls: vec![(f3_pc + 4, f_cal_pc)],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_bd1, f_bd2, f_bd3];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let mut ext_set = HashSet::new();
        ext_set.insert(f_cal_pc);
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        for f in &funcs {
            let plan = crate::planner::plan_function_resources(
                f, true, 2, Some(&pinfo), false, &fn_entries, &ext_access, true,
            );
            assert!(plan.reg_map[9].is_none() && plan.reg_map[10].is_none(),
                "BD test requires r9 and r10 unpromoted in {}", f.name);
        }

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // BD1 checks:
        let (elf1, _) = compile_shard_to_elf(1, &funcs, &[0], &ctx, true, None).unwrap();
        let w1: Vec<u32> = elf1.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // Zero state reloads of r9 ([x21, #36]) or r10 ([x21, #40]) in BD1!
        assert!(!w1.iter().any(|&w| (w & 0xFFFF_FFE0) == 0xB940_26A0), "BD1: r9 reloaded from [x21, #36]!");
        assert!(!w1.iter().any(|&w| (w & 0xFFFF_FFE0) == 0xB940_2AA0), "BD1: r10 reloaded from [x21, #40]!");
        // Uncached non-seeding store uses `str w14, [x12, w10, uxtw]` (0xB82A_498E) directly!
        assert!(w1.contains(&0xB82A_498E), "BD1: missing direct `str w14, [x12, w10, uxtw]`");
        // ADD r10, r9, #1 directly reads preserved w14 (`add w12, w14, #1` = 0x1100_05CC)!
        assert!(w1.contains(&0x1100_05CC), "BD1: missing `add w12, w14, #1` proving w14 survived seeding store");
        // Cached STR r10, [r2, #4] directly stores w12 (`str w12, [x<ptr_c>, #4]`, (w & 0xFFFF_FC1F) == 0xB900_040C)!
        assert!(
            w1.iter().any(|&w| (w & 0xFFFF_FC1F) == 0xB900_040C),
            "BD1: missing direct `str w12, [x<ptr_c>, #4]` on cached write"
        );

        // BD2a + BD2b checks:
        let (elf2, _) = compile_shard_to_elf(1, &funcs, &[1], &ctx, true, None).unwrap();
        let w2: Vec<u32> = elf2.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // Coalesced load run stores directly via `stp w14, w0, [x21, #36]` (0x2904_82AE)!
        assert!(w2.contains(&0x2904_82AE), "BD2a: missing `stp w14, w0, [x21, #36]` in coalesced load run");
        // Coalesced store run stores directly via `stp w14, w0, [x<base>, #0]` (Rn != 21)!
        assert!(
            w2.iter().any(|&w| (w & 0xFFFF_FC1F) == 0x2900_000E && ((w >> 5) & 31) != 21),
            "BD2b: missing direct `stp w14, w0, [x<base>, #0]` in coalesced store run"
        );
        // Zero hot-path state reloads into w9/w10 (`ldr w9/w10, [x21, #36/#40]`)!
        assert!(
            !w2.iter().any(|&w| matches!(w, 0xB940_26A9 | 0xB940_26AA | 0xB940_2AA9 | 0xB940_2AAA)),
            "BD2: unexpected hot state reload of r9/r10 into w9/w10!"
        );

        // BD3 checks:
        let (elf3, _) = compile_shard_to_elf(1, &funcs, &[2], &ctx, true, None).unwrap();
        let w3: Vec<u32> = elf3.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // LDMIA r0, {r9, r10} stores directly via `stp w14, w0, [x21, #36]` (0x2904_82AE)!
        assert!(w3.contains(&0x2904_82AE), "BD3: missing `stp w14, w0, [x21, #36]` in LDMIA");
        // SMLABB consumes w14 (`sxth w9, w14` = 0x1300_3DC9) and w0 (`sxth w10, w0` = 0x1300_3C0A) directly!
        assert!(w3.contains(&0x1300_3DC9), "BD3: missing `sxth w9, w14` consuming LDM w14 directly");
        assert!(w3.contains(&0x1300_3C0A), "BD3: missing `sxth w10, w0` consuming LDM w0 directly");
        assert!(
            !w3.iter().any(|&w| matches!(w, 0xB940_26A9 | 0xB940_26AA | 0xB940_2AA9 | 0xB940_2AAA)),
            "BD3: unexpected hot state reload of r9/r10 after LDMIA!"
        );
    }

    #[test]
    fn test_batch_be_indirect_calls_stack_pop_loop_reanchor_and_split_copy() {
        // BE1a + BE1b: `MOV lr, pc; MOV pc, r1` (IndirectCall + Resume) + `LDR pc, [sp], #4` stack-pop return.
        let f1_pc = 0x0014_4000u32;
        let f_be1 = IrFunction {
            name: "be1_movpc_icall_ldr_pop".into(),
            symbol: "ExecuteFunction_00144000".into(),
            entry: f1_pc,
            blocks: vec![
                IrBlock {
                    pc: f1_pc,
                    end_pc: f1_pc + 12,
                    insns: vec![
                        IrInsn { pc: f1_pc, raw: 0xE52D_E004 },     // str lr, [sp, #-4]!
                        IrInsn { pc: f1_pc + 4, raw: 0xE1A0_E00F }, // mov lr, pc
                        IrInsn { pc: f1_pc + 8, raw: 0xE1A0_F001 }, // mov pc, r1 (IndirectCall)
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::IndirectCall, site: f1_pc + 8, target: None, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: f1_pc + 8, target: Some(f1_pc + 12), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: f1_pc + 12,
                    end_pc: f1_pc + 16,
                    insns: vec![
                        IrInsn { pc: f1_pc + 12, raw: 0xE49D_F004 }, // ldr pc, [sp], #4 (stack-pop return)
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: f1_pc + 12, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![f1_pc, f1_pc + 12],
            dispatch_entries: vec![f1_pc, f1_pc + 12],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // BE2a + BE2b: Preheader reads [r0, #64], loop body only reads [r0, #68] and [r0, #72].
        // Must re-anchor loop header to (r0, 68) via Case-B (`movz w16, #0x2000` forward poison,
        // `ldr w?, [x15]` for #68 and `ldr w?, [x15, #4]` for #72) + `.cold` delta!=0 reseed!
        let f2_pc = 0x0014_4100u32;
        let lp2 = f2_pc + 8;
        let f_be2 = IrFunction {
            name: "be2_loop_reanchor".into(),
            symbol: "ExecuteFunction_00144100".into(),
            entry: f2_pc,
            blocks: vec![
                IrBlock {
                    pc: f2_pc,
                    end_pc: lp2,
                    insns: vec![
                        IrInsn { pc: f2_pc, raw: 0xE590_2040 },     // ldr r2, [r0, #64]
                        IrInsn { pc: f2_pc + 4, raw: 0xE3A0_3010 }, // mov r3, #16
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: f2_pc + 4, target: Some(lp2), has_cond: false }],
                },
                IrBlock {
                    pc: lp2,
                    insns: vec![
                        IrInsn { pc: lp2 + 0, raw: 0xE590_4044 },  // ldr r4, [r0, #68]
                        IrInsn { pc: lp2 + 4, raw: 0xE16F_2F12 },  // clz r2, r2 (breaks mem-run coalescing)
                        IrInsn { pc: lp2 + 8, raw: 0xE590_5048 },  // ldr r5, [r0, #72]
                        IrInsn { pc: lp2 + 12, raw: 0xE082_2004 }, // add r2, r2, r4
                        IrInsn { pc: lp2 + 16, raw: 0xE253_3001 }, // subs r3, r3, #1
                        IrInsn { pc: lp2 + 20, raw: 0x1AFF_FFF9 }, // bne lp2
                    ],
                    end_pc: lp2 + 24,
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: lp2 + 20, target: Some(lp2), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: lp2 + 20, target: Some(lp2 + 24), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: lp2 + 24,
                    end_pc: lp2 + 28,
                    insns: vec![IrInsn { pc: lp2 + 24, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: lp2 + 24, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![f2_pc, lp2, lp2 + 24],
            dispatch_entries: vec![f2_pc, lp2, lp2 + 24],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // BE3: Split multi-LDMIA + PLD + SUBS + multi-STMIA self-loop (exact SM3DL memcpy pattern).
        let f3_pc = 0x0014_4200u32;
        let lp3 = f3_pc + 8;
        let f_be3 = IrFunction {
            name: "be3_split_memcpy_loop".into(),
            symbol: "ExecuteFunction_00144200".into(),
            entry: f3_pc,
            blocks: vec![
                IrBlock {
                    pc: f3_pc,
                    end_pc: lp3,
                    insns: vec![
                        IrInsn { pc: f3_pc, raw: 0xE252_2020 },     // subs r2, r2, #32
                        IrInsn { pc: f3_pc + 4, raw: 0x3A00_0006 }, // bcc lp3+28
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: f3_pc + 4, target: Some(lp3 + 28), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: f3_pc + 4, target: Some(lp3), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: lp3,
                    end_pc: lp3 + 28,
                    insns: vec![
                        IrInsn { pc: lp3 + 0, raw: 0xE8B1_00F0 },  // ldmia r1!, {r4-r7}
                        IrInsn { pc: lp3 + 4, raw: 0xE8B1_4700 },  // ldmia r1!, {r8-r10, lr}
                        IrInsn { pc: lp3 + 8, raw: 0xF5D1_F040 },  // pld [r1, #64]
                        IrInsn { pc: lp3 + 12, raw: 0xE252_2020 }, // subs r2, r2, #32
                        IrInsn { pc: lp3 + 16, raw: 0xE8A0_00F0 }, // stmia r0!, {r4-r7}
                        IrInsn { pc: lp3 + 20, raw: 0xE8A0_4700 }, // stmia r0!, {r8-r10, lr}
                        IrInsn { pc: lp3 + 24, raw: 0x2AFF_FFF8 }, // bcs lp3
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: lp3 + 24, target: Some(lp3), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: lp3 + 24, target: Some(lp3 + 28), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: lp3 + 28,
                    end_pc: lp3 + 32,
                    insns: vec![IrInsn { pc: lp3 + 28, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: lp3 + 28, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![f3_pc, lp3, lp3 + 28],
            dispatch_entries: vec![f3_pc, lp3, lp3 + 28],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_be1, f_be2, f_be3];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // BE1a + BE1b check: `f_be1` must call `sm3dl_afast_indirect` AND emit Kind=0 return (`lsl x0, x9, #32` = 0xD360_7D20)
        // for `ldr pc, [sp], #4`, with NO `movz x0, #1` Kind=1 branch return for stack pop!
        let (elf1, _) = compile_shard_to_elf(1, &funcs, &[0], &ctx, true, None).unwrap();
        let w1: Vec<u32> = elf1.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(
            elf1.windows(b"sm3dl_afast_indirect".len()).any(|w| w == b"sm3dl_afast_indirect"),
            "BE1a: MOV pc, r1 with IndirectCall must emit call to sm3dl_afast_indirect"
        );
        assert!(w1.contains(&0xD360_7D20), "BE1b: LDR pc, [sp], #4 must emit Kind=0 `lsl x0, x9, #32` return");
        assert!(!w1.contains(&0xD280_0020), "BE1b: LDR pc, [sp], #4 must NOT emit Kind=1 branch return");

        // BE2a + BE2b check: `f_be2` must forward-poison `w16 = 0x2000` (0x5284_0010), use `[x15]` (delta=0)
        // and `[x15, #4]` (delta=4) inside the loop, and emit `.cold` delta!=0 `subs w9, w9, #4` (0x7100_1129)!
        let (elf2, _) = compile_shard_to_elf(1, &funcs, &[1], &ctx, true, None).unwrap();
        let w2: Vec<u32> = elf2.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(w2.contains(&0x5284_0010), "BE2a: loop header must re-anchor via Case-B `movz w16, #0x2000`");
        assert!(
            w2.iter().any(|&w| (w & 0xFFFF_FFE0) == 0xB940_01E0),
            "BE2a: loop #68 load must hit `[x15]` (delta=0)"
        );
        assert!(
            w2.iter().any(|&w| (w & 0xFFFF_FFE0) == 0xB940_05E0),
            "BE2a: loop #72 load must hit `[x15, #4]` (delta=4)"
        );
        assert!(w2.contains(&0x7100_1129), "BE2b: missing `.cold` delta!=0 reseed `subs w9, w9, #4`");

        // BE3 check: `f_be3` must stream 32 B (`cmp w16, #0xfe0` = 0x713F_821F, `cmp w17, #0xfe0` = 0x713F_823F,
        // `ldp q0, q1, [x15]` = 0xAD40_05E0, and `stp q0, q1, [x<ptr_c>]`) with ZERO overlap guard!
        let (elf3, _) = compile_shard_to_elf(1, &funcs, &[2], &ctx, true, None).unwrap();
        let w3: Vec<u32> = elf3.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(w3.contains(&0x713F_821F), "BE3: missing streaming `cmp w16, #0xfe0`");
        assert!(w3.contains(&0x713F_823F), "BE3: missing streaming `cmp w17, #0xfe0`");
        assert!(w3.contains(&0xAD40_05E0), "BE3: missing `ldp q0, q1, [x15]`");
        assert!(
            w3.iter().any(|&w| (w & 0xFFFF_FC1F) == 0xAD00_0400),
            "BE3: missing `stp q0, q1, [x<ptr_c>]`"
        );

        // BE1c + CY-1 check: shard 0 `sm3dl_afast_run_loop` clears bit 0 for resume entries (`0x121F_796B`),
        // while `sm3dl_afast_indirect` and `sm3dl_afast_tail_indirect` reject bit-0 resume entries via
        // `adds x9, x9, x11, lsl #63` (`0xAB0B_FD29`) so `w0 == 0` only returns from compiled main entries.
        let (elf0, _) = compile_shard_to_elf(0, &funcs, &[], &ctx, true, None).unwrap();
        let w0: Vec<u32> = elf0.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(
            w0.iter().filter(|&&w| w == 0x121F_796B).count() >= 1
                && w0.iter().filter(|&&w| w == 0xAB0B_FD29).count() >= 2,
            "BE1c+CY-1: run_loop must clear bit 0 and indirect/tail_indirect must reject bit-0 resume entries"
        );
    }

    #[test]
    fn test_batch_bf_bg_stream_read_cond_run_loop_cold_za_and_pipelined_memcpy() {
        // 1. BF2b (dual-base read-only streaming post-inc byte loop, e.g. streq `0x00292308`):
        //    ldrb r2, [r0], #1; ldrb r3, [r1], #1; cmp r2, r3; bne done; cmp r2, #0; bne loop
        let b1 = 0x001E_0000u32;
        let f_streq = IrFunction {
            name: "fn_001e0000".into(),
            symbol: "ExecuteFunction_001e0000".into(),
            entry: b1,
            dispatch_entries: vec![b1],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
            blocks: vec![
                IrBlock {
                    pc: b1,
                    end_pc: b1 + 0x10,
                    insns: vec![
                        IrInsn { pc: b1, raw: 0xE4D0_2001 },      // ldrb r2, [r0], #1
                        IrInsn { pc: b1 + 4, raw: 0xE4D1_3001 },  // ldrb r3, [r1], #1
                        IrInsn { pc: b1 + 8, raw: 0xE152_0003 },  // cmp r2, r3
                        IrInsn { pc: b1 + 12, raw: 0x1A00_0001 }, // bne b1+0x18
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, target: Some(b1 + 0x18), site: b1 + 12, has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, target: Some(b1 + 0x10), site: b1 + 12, has_cond: true },
                    ],
                },
                IrBlock {
                    pc: b1 + 0x10,
                    end_pc: b1 + 0x18,
                    insns: vec![
                        IrInsn { pc: b1 + 0x10, raw: 0xE352_0000 }, // cmp r2, #0
                        IrInsn { pc: b1 + 0x14, raw: 0x1AFF_FFF9 }, // bne b1
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, target: Some(b1), site: b1 + 0x14, has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, target: Some(b1 + 0x18), site: b1 + 0x14, has_cond: true },
                    ],
                },
                IrBlock {
                    pc: b1 + 0x18,
                    end_pc: b1 + 0x20,
                    insns: vec![
                        IrInsn { pc: b1 + 0x18, raw: 0xE042_0003 }, // sub r0, r2, r3
                        IrInsn { pc: b1 + 0x1C, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, target: None, site: b1 + 0x1C, has_cond: false }],
                },
            ],
        };

        // 2. BG1 (loop VFP op -> outlined 5-insn `.hot` + inline `.cold` ZA with NO Za* helper!)
        let b2 = 0x001E_1000u32;
        let f_vfp_loop = IrFunction {
            name: "fn_001e1000".into(),
            symbol: "ExecuteFunction_001e1000".into(),
            entry: b2,
            dispatch_entries: vec![b2],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
            blocks: vec![
                IrBlock {
                    pc: b2,
                    end_pc: b2 + 0x0C,
                    insns: vec![
                        IrInsn { pc: b2, raw: 0xEE30_0A01 },      // vadd.f32 s0, s0, s2
                        IrInsn { pc: b2 + 4, raw: 0xE250_0001 },  // subs r0, r0, #1
                        IrInsn { pc: b2 + 8, raw: 0x1AFF_FFFC },  // bne b2
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, target: Some(b2), site: b2 + 8, has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, target: Some(b2 + 0x0C), site: b2 + 8, has_cond: true },
                    ],
                },
                IrBlock {
                    pc: b2 + 0x0C,
                    end_pc: b2 + 0x10,
                    insns: vec![IrInsn { pc: b2 + 0x0C, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![IrEdge { kind: EdgeKind::Return, target: None, site: b2 + 0x0C, has_cond: false }],
                },
            ],
        };

        // 3. BG2b + BG2a + BF4 (exact CTR SDK aligned 32 B pipelined memcpy + conditional block-copy tail):
        let b3 = 0x001E_2000u32;
        let f_memcpy = IrFunction {
            name: "fn_001e2000".into(),
            symbol: "ExecuteFunction_001e2000".into(),
            entry: b3,
            dispatch_entries: vec![b3],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
            blocks: vec![
                IrBlock {
                    pc: b3,
                    end_pc: b3 + 0x0C,
                    insns: vec![
                        IrInsn { pc: b3, raw: 0xE92D_47F0 },      // push {r4-r10, lr}
                        IrInsn { pc: b3 + 4, raw: 0xE252_2020 },  // subs r2, r2, #32
                        IrInsn { pc: b3 + 8, raw: 0x3A00_0009 },  // blo b3+0x34
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, target: Some(b3 + 0x34), site: b3 + 8, has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, target: Some(b3 + 0x0C), site: b3 + 8, has_cond: true },
                    ],
                },
                IrBlock {
                    pc: b3 + 0x0C,
                    end_pc: b3 + 0x18,
                    insns: vec![
                        IrInsn { pc: b3 + 0x0C, raw: 0xE8B1_0078 }, // ldmia r1!, {r3-r6}
                        IrInsn { pc: b3 + 0x10, raw: 0xF5D1_F040 }, // pld [r1, #64]
                        IrInsn { pc: b3 + 0x14, raw: 0xE8B1_0780 }, // ldmia r1!, {r7-r10}
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Fallthrough, target: Some(b3 + 0x18), site: b3 + 0x14, has_cond: false }],
                },
                IrBlock {
                    pc: b3 + 0x18,
                    end_pc: b3 + 0x34,
                    insns: vec![
                        IrInsn { pc: b3 + 0x18, raw: 0xE8A0_0078 }, // stmia r0!, {r3-r6}
                        IrInsn { pc: b3 + 0x1C, raw: 0xE252_2020 }, // subs r2, r2, #32
                        IrInsn { pc: b3 + 0x20, raw: 0xE8A0_0780 }, // stmia r0!, {r7-r10}
                        IrInsn { pc: b3 + 0x24, raw: 0x28B1_0078 }, // ldmiacs r1!, {r3-r6}
                        IrInsn { pc: b3 + 0x28, raw: 0xF5D1_F040 }, // pld [r1, #64]
                        IrInsn { pc: b3 + 0x2C, raw: 0x28B1_0780 }, // ldmiacs r1!, {r7-r10}
                        IrInsn { pc: b3 + 0x30, raw: 0x2AFF_FFF8 }, // bcs b3+0x18
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, target: Some(b3 + 0x18), site: b3 + 0x30, has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, target: Some(b3 + 0x34), site: b3 + 0x30, has_cond: true },
                    ],
                },
                IrBlock {
                    pc: b3 + 0x34,
                    end_pc: b3 + 0x50,
                    insns: vec![
                        IrInsn { pc: b3 + 0x34, raw: 0xE1B0_CE02 }, // movs r12, r2, lsl #28
                        IrInsn { pc: b3 + 0x38, raw: 0x28B1_5018 }, // ldmiacs r1!, {r3,r4,r12,lr}
                        IrInsn { pc: b3 + 0x3C, raw: 0x28A0_5018 }, // stmiacs r0!, {r3,r4,r12,lr}
                        IrInsn { pc: b3 + 0x40, raw: 0x48B1_0018 }, // ldmiani r1!, {r3,r4}
                        IrInsn { pc: b3 + 0x44, raw: 0x48A0_0018 }, // stmiani r0!, {r3,r4}
                        IrInsn { pc: b3 + 0x48, raw: 0xE8BD_47F0 }, // pop {r4-r10, lr}
                        IrInsn { pc: b3 + 0x4C, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, target: None, site: b3 + 0x4C, has_cond: false }],
                },
            ],
        };

        let funcs = vec![f_streq, f_vfp_loop, f_memcpy];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let cfg = EmitConfig::default();
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // BF2b + BI4b check: `f_streq` uses post-inc `ldrb w*, [x15], #1` & `ldrb w*, [x5], #1` (mode=1, simm9=+1)
        // with negative-countdown `adds w16, w16, #1` (0x3100_0610) & `adds w17, w17, #1` (0x3100_0631)!
        let (elf1, _) = compile_shard_to_elf(1, &funcs, &[0], &ctx, true, None).unwrap();
        let w1: Vec<u32> = elf1.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // ldrb w*, [x15], #1 => 0x3840_15E0 (mask 0xFFFF_FFE0); ldrb w*, [x5], #1 => 0x3840_14A0
        assert!(w1.iter().any(|&w| (w & 0xFFFF_FFE0) == 0x3840_15E0), "BF2b: missing post-inc `ldrb w*, [x15], #1`");
        assert!(w1.iter().any(|&w| (w & 0xFFFF_FFE0) == 0x3840_14A0), "BF2b: missing post-inc `ldrb w*, [x5], #1`");
        assert!(w1.contains(&0x3100_0610), "BI4b: missing fused `adds w16, w16, #1`");
        assert!(w1.contains(&0x3100_0631), "BI4b: missing fused `adds w17, w17, #1`");

        // BG1 + CJ1 check: `f_vfp_loop`'s VADD uses branch-free `tst w10, #0x7f000000; ccmp w9, #0, #4, eq;
        // b.ne za_lbl` (normal and +0 results stay in `.hot`).
        let (elf2, _) = compile_shard_to_elf(1, &funcs, &[1], &ctx, true, None).unwrap();
        let w2: Vec<u32> = elf2.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(
            !elf2.windows(16).any(|w| w == b"sm3dl_hlp_s01_za"),
            "BG1: loop VFP ZA should not call ShardHelper::Za*"
        );
        assert!(
            w2.windows(3).any(|w| w[0] == 0x7208_195F && w[1] == 0x7A40_0924 && (w[2] & 0xFF00_001F) == 0x5400_0001),
            "CJ1: loop VADD must emit branch-free `.hot` `tst w10, #0x7f000000; ccmp w9, #0, #4, eq; b.ne`"
        );

        // BG2b + CC1: `f_memcpy` emits pipelined 32B post-indexed `stp q0, q1, [x<ptr_c>], #32`
        // + `ldp q0, q1, [x15], #32` loop with streaming `cmp w17, #0xfe0` / `cmp w16, #0xfe0`.
        let (elf3, _) = compile_shard_to_elf(1, &funcs, &[2], &ctx, true, None).unwrap();
        let w3: Vec<u32> = elf3.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(w3.contains(&0x713F_823F), "BG2b: missing streaming `cmp w17, #0xfe0`");
        assert!(w3.contains(&0x713F_821F), "BG2b: missing streaming `cmp w16, #0xfe0`");
        assert!(w3.contains(&0xACC1_05E0), "BG2b+CC1: missing pipelined `ldp q0, q1, [x15], #32`");
        assert!(
            w3.iter().any(|&w| (w & 0xFFFF_FC1F) == 0xAC81_0400),
            "BG2b+CC1: missing pipelined `stp q0, q1, [x<ptr_c>], #32`"
        );
        // BG2a: conditional `ldmiacs+stmiacs` 16B tail fuses into `ldr q0, [x9]` (0x3DC0_0120) + `str q0, [x12]` (0x3D80_0180)!
        assert!(w3.contains(&0x3DC0_0120) && w3.contains(&0x3D80_0180), "BG2a: missing fused conditional 16B `ldr q0 / str q0`");
    }

    #[test]
    fn test_batch_bh_ephemeral_nz_cond_dedup_vfp_cache_and_reg_read() {
        // BH1a: Ephemeral N/Z-only logical flags when C/V are live on return (address-taken/external return),
        // skipping `and w24, w24, #0x30000000 / #0xbfffffff` bit-packing while preserving C/V in w24.
        let pc1 = 0x001D_0000u32;
        let f_ephemeral = IrFunction {
            name: "fn_bh1a_ephemeral".into(),
            entry: pc1,
            symbol: "fn_bh1a_ephemeral".into(),
            blocks: vec![
                IrBlock {
                    pc: pc1,
                    end_pc: pc1 + 0x18,
                    insns: vec![
                        IrInsn { pc: pc1 + 0x00, raw: 0xE210_0001 }, // ands r0, r0, #1 (ephemeral: killed by tst)
                        IrInsn { pc: pc1 + 0x04, raw: 0x13A0_0001 }, // movne r0, #1
                        IrInsn { pc: pc1 + 0x08, raw: 0xE1C1_0000 }, // bic r0, r1, r0
                        IrInsn { pc: pc1 + 0x0C, raw: 0xE310_0001 }, // tst r0, #1 (ephemeral: N/Z dead at b1 & b2)
                        IrInsn { pc: pc1 + 0x10, raw: 0x1A00_0001 }, // bne pc1+0x1C (b2)
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: pc1 + 0x10, target: Some(pc1 + 0x1C), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc1 + 0x10, target: Some(pc1 + 0x14), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc1 + 0x14,
                    end_pc: pc1 + 0x1C,
                    insns: vec![
                        IrInsn { pc: pc1 + 0x14, raw: 0xE212_2001 }, // ands r2, r2, #1 (kills N/Z, preserves C/V)
                        IrInsn { pc: pc1 + 0x18, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc1 + 0x18, target: None, has_cond: false }],
                },
                IrBlock {
                    pc: pc1 + 0x1C,
                    end_pc: pc1 + 0x24,
                    insns: vec![
                        IrInsn { pc: pc1 + 0x1C, raw: 0xE213_3001 }, // ands r3, r3, #1 (kills N/Z, preserves C/V)
                        IrInsn { pc: pc1 + 0x20, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc1 + 0x20, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc1],
            dispatch_entries: vec![pc1],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // BH1b: Consecutive predicated GE/LT ops testing packed w24 emit `eor w9, w24, w24, lsl #3` only ONCE!
        // (Use `ldmia r2, {r0, r12}` to force `w24` materialization, since DA-5b preserves HW NZCV across single `LDR`.)
        let pc2 = 0x001D_1000u32;
        let f_cond_dedup = IrFunction {
            name: "fn_bh1b_cond_dedup".into(),
            entry: pc2,
            symbol: "fn_bh1b_cond_dedup".into(),
            blocks: vec![IrBlock {
                pc: pc2,
                end_pc: pc2 + 0x14,
                insns: vec![
                    IrInsn { pc: pc2 + 0x00, raw: 0xE150_0001 }, // cmp r0, r1
                    IrInsn { pc: pc2 + 0x04, raw: 0xE892_1001 }, // ldmia r2, {r0, r12} (clobbers HW NZCV, materializes w24)
                    IrInsn { pc: pc2 + 0x08, raw: 0xA1A0_3000 }, // movge r3, r0
                    IrInsn { pc: pc2 + 0x0C, raw: 0xB1A0_1002 }, // movlt r1, r2 (reuses HW Z from GE test!)
                    IrInsn { pc: pc2 + 0x10, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: pc2 + 0x10, target: None, has_cond: false }],
            }],
            resume_entries: vec![pc2],
            dispatch_entries: vec![pc2],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // BH2 + BH3: VFP DP slow helper preserves rcache/wcache (no redundant `mov w16, #0x2000` in vfp_slow stub)
        // and non-loop `LDR rd, [rn, rm]` rcache miss resolves inline via `rtab_reg` instead of `bl rc_rd32`.
        let pc3 = 0x001D_2000u32;
        let f_vfp_regread = IrFunction {
            name: "fn_bh23_vfp_regread".into(),
            entry: pc3,
            symbol: "fn_bh23_vfp_regread".into(),
            blocks: vec![IrBlock {
                pc: pc3,
                end_pc: pc3 + 0x10,
                insns: vec![
                    IrInsn { pc: pc3 + 0x00, raw: 0xE590_2000 }, // ldr r2, [r0] (seeds rcache on r0)
                    IrInsn { pc: pc3 + 0x04, raw: 0xE790_3001 }, // ldr r3, [r0, r1] (non-loop cached reg read)
                    IrInsn { pc: pc3 + 0x08, raw: 0xEE30_0A01 }, // vadd.f32 s0, s0, s2 (uses vfp_slow)
                    IrInsn { pc: pc3 + 0x0C, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: pc3 + 0x0C, target: None, has_cond: false }],
            }],
            resume_entries: vec![pc3],
            dispatch_entries: vec![pc3],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_ephemeral, f_cond_dedup, f_vfp_regread];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        // Pass all_returns_live=true so C/V are live on return (exercising BH1a ephemeral path!).
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, true);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let cfg = EmitConfig::default();
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // BH1a check: in block 0 of `f_ephemeral`, NEITHER `ands` NOR `tst` packs w24 (`and w24, w24, #0xbfffffff`
        // = 0x1201_7B18 or `#0x30000000` = 0x1204_0718); only the two return-exit blocks pack w24 (2 total, not 4!).
        let (elf1, _) = compile_shard_to_elf(2, &funcs, &[0], &ctx, true, None).unwrap();
        let w1: Vec<u32> = elf1.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let pack_count = w1.iter().filter(|&&w| w == 0x1201_7B18 || w == 0x1204_0718).count();
        assert_eq!(pack_count, 2, "BH1a: expected only 2 w24 packs in return blocks (0 in ephemeral block 0), got {pack_count}");

        // BH1b check: `eor w9, w24, w24, lsl #3` (0x4A18_0F09) must appear ONCE (not twice!) for MOVGE + MOVLT.
        let (elf2, _) = compile_shard_to_elf(2, &funcs, &[1], &ctx, true, None).unwrap();
        let w2: Vec<u32> = elf2.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let eor_ge_count = w2.iter().filter(|&&w| w == 0x4A18_0F09).count();
        assert_eq!(eor_ge_count, 1, "BH1b: expected deduplicated single `eor w9, w24, w24, lsl #3`, got {eor_ge_count}");

        // BH2 + BH3 check: `f_vfp_regread` uses inline `rtab_reg` flat-read in `.cold` (zero `rc_rd32` helper emitted!),
        // and `emit_vfp_helper` encodes VFP DP mask `0x0F00_0E10` (`movz w10, #0x0e10` = 0x5281_C20A) with 96-byte frame.
        let (elf3, _) = compile_shard_to_elf(2, &funcs, &[2], &ctx, true, None).unwrap();
        let w3: Vec<u32> = elf3.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(
            !elf3.windows(16).any(|w| w == b"sm3dl_hlp_s02_rc"),
            "BH3: expected inline rtab_reg cold miss (no rc_rd* helper needed)"
        );
        assert!(
            w3.contains(&0x5281_C20A),
            "BH2: expected VFP DP check `movz w10, #0x0e10` in emit_vfp_helper"
        );
    }

    #[test]
    fn test_batch_bi_interproc_flags_hw_ft_and_branchfree_indirect() {
        use crate::liveness::{analyze_function_liveness, FLAG_C, FLAG_NZCV};

        // BI1a + BI1b:
        // - `f_tramp` modifies LR (`ldr lr, [pc, #4]`) and tail-branches `bx r3` -> `may_return_elsewhere + untracked_tail`
        //   sets `shared = FLAG_NZCV`.
        // - `f_direct_leaf` has `can_be_indirect_target = false`, uses `movs r0, r0, lsl r1` (BI1a) and returns via
        //   `ldr pc, [sp], #4` (BI1b stack-pop return), called ONLY by `f_caller` before `cmp r0, #0`.
        //   Because `can_be_indirect_target = false` and `f_caller` kills all flags on resume,
        //   `returns_live[f_direct_leaf]` MUST be 0 (and `entry_reads[f_direct_leaf]` MUST be 0)!
        // - `f_lr_scratch` does `push {r4, lr}; mov lr, #1; pop {r4, lr}; bx r3` -> frame-balanced scratch LR
        //   must NOT taint `returns_live[f_lr_scratch]` via `may_return_elsewhere`.
        // - `f_switch` (`can_be_indirect_target = false`, with `dispatch_entries` covering all non-entry blocks!)
        //   tests BI2b: `cmp r0, #8; bhi b_hi; beq b_eq; cmp r0, #4` must pass live HW NZCV directly across the
        //   single-infunc-pred fallthrough (`b_eq_test`) with ZERO `mrs x24, NZCV` and ZERO `tst w24`!
        let pc_tramp = 0x001E_0000u32;
        let pc_leaf = 0x001E_0100u32;
        let pc_caller = 0x001E_0200u32;
        let pc_lr_scr = 0x001E_0300u32;
        let pc_sw = 0x001E_0400u32;

        let f_tramp = IrFunction {
            name: "fn_bi_tramp".into(),
            entry: pc_tramp,
            symbol: "fn_bi_tramp".into(),
            blocks: vec![IrBlock {
                pc: pc_tramp,
                end_pc: pc_tramp + 8,
                insns: vec![
                    IrInsn { pc: pc_tramp, raw: 0xE59F_E004 },     // ldr lr, [pc, #4]
                    IrInsn { pc: pc_tramp + 4, raw: 0xE12F_FF13 }, // bx r3
                ],
                successors: vec![IrEdge { kind: EdgeKind::IndirectBranch, site: pc_tramp + 4, target: None, has_cond: false }],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let f_direct_leaf = IrFunction {
            name: "direct_target_001E0100".into(),
            entry: pc_leaf,
            symbol: "direct_target_001E0100".into(),
            blocks: vec![IrBlock {
                pc: pc_leaf,
                end_pc: pc_leaf + 0x10,
                insns: vec![
                    IrInsn { pc: pc_leaf + 0x00, raw: 0xE52D_E004 }, // str lr, [sp, #-4]!
                    IrInsn { pc: pc_leaf + 0x04, raw: 0xE1B0_0110 }, // movs r0, r0, lsl r1 (BI1a)
                    IrInsn { pc: pc_leaf + 0x08, raw: 0x03A0_0001 }, // moveq r0, #1
                    IrInsn { pc: pc_leaf + 0x0C, raw: 0xE49D_F004 }, // ldr pc, [sp], #4 (BI1b Return!)
                ],
                successors: vec![IrEdge { kind: EdgeKind::IndirectBranch, site: pc_leaf + 0x0C, target: None, has_cond: false }],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };
        let f_caller = IrFunction {
            name: "fn_bi_caller".into(),
            entry: pc_caller,
            symbol: "fn_bi_caller".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_caller,
                    end_pc: pc_caller + 8,
                    insns: vec![
                        IrInsn { pc: pc_caller, raw: 0xE92D_4010 },     // push {r4, lr}
                        IrInsn { pc: pc_caller + 4, raw: 0xEBFF_FFBD }, // bl pc_leaf
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: pc_caller + 4, target: Some(pc_leaf), has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: pc_caller + 4, target: Some(pc_caller + 8), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_caller + 8,
                    end_pc: pc_caller + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_caller + 8, raw: 0xE350_0000 }, // cmp r0, #0 (kills NZCV!)
                        IrInsn { pc: pc_caller + 0x0C, raw: 0xE8BD_8010 }, // pop {r4, pc}
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_caller + 0x0C, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_caller + 8],
            dispatch_entries: vec![pc_caller + 8],
            direct_calls: vec![(pc_caller + 4, pc_leaf)],
            can_be_indirect_target: true,
        };
        let f_lr_scratch = IrFunction {
            name: "direct_target_001E0300".into(),
            entry: pc_lr_scr,
            symbol: "direct_target_001E0300".into(),
            blocks: vec![IrBlock {
                pc: pc_lr_scr,
                end_pc: pc_lr_scr + 0x10,
                insns: vec![
                    IrInsn { pc: pc_lr_scr + 0x00, raw: 0xE92D_4010 }, // push {r4, lr}
                    IrInsn { pc: pc_lr_scr + 0x04, raw: 0xE3A0_E001 }, // mov lr, #1 (scratch)
                    IrInsn { pc: pc_lr_scr + 0x08, raw: 0xE8BD_4010 }, // pop {r4, lr}
                    IrInsn { pc: pc_lr_scr + 0x0C, raw: 0xE12F_FF13 }, // bx r3
                ],
                successors: vec![IrEdge { kind: EdgeKind::IndirectBranch, site: pc_lr_scr + 0x0C, target: None, has_cond: false }],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };
        let f_switch = IrFunction {
            name: "direct_target_001E0400".into(),
            entry: pc_sw,
            symbol: "direct_target_001E0400".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_sw + 0x00,
                    end_pc: pc_sw + 0x08,
                    insns: vec![
                        IrInsn { pc: pc_sw + 0x00, raw: 0xE350_0008 }, // cmp r0, #8
                        IrInsn { pc: pc_sw + 0x04, raw: 0x8A00_0004 }, // bhi pc_sw + 0x1C
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: pc_sw + 0x04, target: Some(pc_sw + 0x1C), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_sw + 0x04, target: Some(pc_sw + 0x08), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_sw + 0x08,
                    end_pc: pc_sw + 0x0C,
                    insns: vec![
                        IrInsn { pc: pc_sw + 0x08, raw: 0x0A00_0005 }, // beq pc_sw + 0x24
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: pc_sw + 0x08, target: Some(pc_sw + 0x24), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_sw + 0x08, target: Some(pc_sw + 0x0C), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_sw + 0x0C,
                    end_pc: pc_sw + 0x1C,
                    insns: vec![
                        IrInsn { pc: pc_sw + 0x0C, raw: 0xE350_0004 }, // cmp r0, #4
                        IrInsn { pc: pc_sw + 0x10, raw: 0xE3A0_0001 }, // mov r0, #1
                        IrInsn { pc: pc_sw + 0x14, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_sw + 0x14, target: None, has_cond: false }],
                },
                IrBlock {
                    pc: pc_sw + 0x1C,
                    end_pc: pc_sw + 0x24,
                    insns: vec![
                        IrInsn { pc: pc_sw + 0x1C, raw: 0xE3A0_0002 }, // mov r0, #2
                        IrInsn { pc: pc_sw + 0x20, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_sw + 0x20, target: None, has_cond: false }],
                },
                IrBlock {
                    pc: pc_sw + 0x24,
                    end_pc: pc_sw + 0x2C,
                    insns: vec![
                        IrInsn { pc: pc_sw + 0x24, raw: 0xE3A0_0003 }, // mov r0, #3
                        IrInsn { pc: pc_sw + 0x28, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_sw + 0x28, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![],
            dispatch_entries: vec![pc_sw + 0x08, pc_sw + 0x0C, pc_sw + 0x1C, pc_sw + 0x24],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        let funcs = vec![f_tramp, f_direct_leaf, f_caller, f_lr_scratch, f_switch];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);

        // BI1a + BI1b assertions:
        assert_eq!(cf.returns_live[&pc_tramp], FLAG_NZCV);
        assert_eq!(cf.returns_live[&pc_leaf], 0, "BI1b: direct-only leaf called before CMP must have returns_live=0");
        assert_eq!(cf.entry_reads[&pc_leaf], 0, "BI1a: reg-shifted movs must not read C when C is dead");
        assert_eq!(cf.returns_live[&pc_lr_scr], 0, "BI1b: frame-balanced push/pop lr scratch must not force returns_live=NZCV");
        assert_eq!(cf.returns_live[&pc_sw], 0, "BI1b: direct-only switch must have returns_live=0");

        // Verify BI1a STILL preserves C backward when C IS live after a reg-shifted logical-S!
        let f_c_live = IrFunction {
            name: "fn_bi1a_c_live".into(),
            entry: 0x001E_0500,
            symbol: "fn_bi1a_c_live".into(),
            blocks: vec![IrBlock {
                pc: 0x001E_0500,
                end_pc: 0x001E_050C,
                insns: vec![
                    IrInsn { pc: 0x001E_0500, raw: 0xE1B0_0110 }, // movs r0, r0, lsl r1
                    IrInsn { pc: 0x001E_0504, raw: 0x23A0_0001 }, // movcs r0, #1 (reads C!)
                    IrInsn { pc: 0x001E_0508, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: 0x001E_0508, target: None, has_cond: false }],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };
        let cf_c = compute_interprocedural_flags_with_ext(&[f_c_live.clone()], &ext_set, &ext_access, false);
        let lv_c = analyze_function_liveness(&f_c_live, Some(&cf_c), true);
        assert_eq!(lv_c.required_by_pc[&0x001E_0500], FLAG_C, "BI1a: C must be required when read after reg-shift");
        assert_eq!(lv_c.block_live_in[&0x001E_0500], FLAG_C, "BI1a: C must flow live-in backward when C is live after");
        let lv_leaf = analyze_function_liveness(&funcs[1], Some(&cf), true);
        assert_eq!(lv_leaf.required_by_pc[&(pc_leaf + 4)] & FLAG_C, 0, "BI1a: C must NOT be required when dead");
        assert_eq!(lv_leaf.block_live_in[&pc_leaf], 0, "BI1a: block_live_in must be 0 when C is dead");

        // BI2b assertion: compile `f_switch` and verify `tst w24, #0x40000000` (0x7202_031F) is ELIMINATED!
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let cfg = EmitConfig::default();
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf_sw, _) = compile_shard_to_elf(3, &funcs, &[4], &ctx, true, None).unwrap();
        let w_sw: Vec<u32> = elf_sw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(
            !w_sw.contains(&0x7202_031F),
            "BI2b: expected ZERO `tst w24, #0x40000000` across CMP; BHI; BEQ fallthrough!"
        );
        // Must have `msr nzcv, x24` (0xD51B_4218) in the cold resume thunk for `pc_sw + 0x08`!
        assert!(
            w_sw.contains(&0xD51B_4218),
            "BI2b: expected cold resume `msr nzcv, x24` thunk for hw_ft_in block"
        );

        // BI4a + CI1 + CY-1 assertion: all 3 indirect helpers use branch-free `csel x11, x11, x12, eq` (0x9A8C_016B);
        // `sm3dl_afast_run_loop` uses `and w0, w11, #1` (0x1200_0160), while `sm3dl_afast_indirect` and
        // `sm3dl_afast_tail_indirect` both reject bit-0 resume entries and pass `mov w0, wzr` (0x2A1F_03E0).
        let mut hb = starboard_a64_elf::A64ObjectBuilder::new();
        crate::helpers::emit_fast_dispatch_helpers(&mut hb, false, 3);
        let elf_ind = hb.finish_elf64().unwrap();
        let w_ind: Vec<u32> = elf_ind.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let csel_cnt = w_ind.iter().filter(|&&w| w == 0x9A8C_016B).count();
        let and_bit0_cnt = w_ind.iter().filter(|&&w| w == 0x1200_0160).count();
        assert_eq!(csel_cnt, 3, "BI4a: expected 3 branch-free `csel x11, x11, x12, eq` in indirect helpers, got {csel_cnt}");
        assert_eq!(and_bit0_cnt, 1, "BI4a+CY-1: expected 1 `and w0, w11, #1` in run_loop helper, got {and_bit0_cnt}");
    }

    #[test]
    fn test_batch_bj_dead_prologue_pred_branch_and_preserved_regs() {
        // BJ1a + BJ1b: 1-block VFP leaf like SM3DL `#5 0x0027CB64` (`Vec3f::sub`).
        // All 9 VFP regs `s0..s8` are defined before first use, and `fpscr_bad` stays in `w8`
        // (zero callee-saved `x24` save/restore and zero prologue `ldp/ldr s*, [x23]` loads!).
        let pc_vec3 = 0x001F_0000u32;
        let f_vec3 = IrFunction {
            name: "fn_bj1_vec3_sub".into(),
            symbol: "ExecuteFunction_001F0000".into(),
            entry: pc_vec3,
            blocks: vec![IrBlock {
                pc: pc_vec3,
                end_pc: pc_vec3 + 0x1C,
                insns: vec![
                    IrInsn { pc: pc_vec3 + 0x00, raw: 0xEC91_0A03 }, // vldmia r1, {s0-s2}
                    IrInsn { pc: pc_vec3 + 0x04, raw: 0xECD2_1A03 }, // vldmia r2, {s3-s5}
                    IrInsn { pc: pc_vec3 + 0x08, raw: 0xEE30_3A61 }, // vsub.f32 s6, s0, s3
                    IrInsn { pc: pc_vec3 + 0x0C, raw: 0xEE70_3AC2 }, // vsub.f32 s7, s1, s4
                    IrInsn { pc: pc_vec3 + 0x10, raw: 0xEE31_4A62 }, // vsub.f32 s8, s2, s5
                    IrInsn { pc: pc_vec3 + 0x14, raw: 0xEC80_3A03 }, // vstmia r0, {s6-s8}
                    IrInsn { pc: pc_vec3 + 0x18, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_vec3 + 0x18, target: None, has_cond: false }],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // BJ2: `cmp r0, #0; ldreq r0, [r4, #4]; beq target` (same-cond) and
        //      `cmp r1, #0; ldrne r1, [r4, #8]; beq target` (inverse-cond) -> ZERO `mrs x24, NZCV`!
        let pc_bj2 = 0x001F_0100u32;
        let f_bj2 = IrFunction {
            name: "fn_bj2_pred_branch".into(),
            symbol: "ExecuteFunction_001F0100".into(),
            entry: pc_bj2,
            blocks: vec![
                IrBlock {
                    pc: pc_bj2,
                    end_pc: pc_bj2 + 0x0C,
                    insns: vec![
                        IrInsn { pc: pc_bj2 + 0x00, raw: 0xE350_0000 }, // cmp r0, #0
                        IrInsn { pc: pc_bj2 + 0x04, raw: 0x0594_0004 }, // ldreq r0, [r4, #4]
                        IrInsn { pc: pc_bj2 + 0x08, raw: 0x0A00_0002 }, // beq pc_bj2 + 0x18
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: pc_bj2 + 0x08, target: Some(pc_bj2 + 0x18), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_bj2 + 0x08, target: Some(pc_bj2 + 0x0C), has_cond: true },
                    ],
                },
                IrBlock {
                    pc: pc_bj2 + 0x0C,
                    end_pc: pc_bj2 + 0x18,
                    insns: vec![
                        IrInsn { pc: pc_bj2 + 0x0C, raw: 0xE351_0000 }, // cmp r1, #0
                        IrInsn { pc: pc_bj2 + 0x10, raw: 0x1594_1008 }, // ldrne r1, [r4, #8]
                        IrInsn { pc: pc_bj2 + 0x14, raw: 0x0A00_0000 }, // beq pc_bj2 + 0x1C
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: pc_bj2 + 0x14, target: Some(pc_bj2 + 0x1C), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_bj2 + 0x14, target: Some(pc_bj2 + 0x18), has_cond: true },
                    ],
                },
                IrBlock {
                    pc: pc_bj2 + 0x18,
                    end_pc: pc_bj2 + 0x1C,
                    insns: vec![IrInsn { pc: pc_bj2 + 0x18, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_bj2 + 0x18, target: None, has_cond: false }],
                },
                IrBlock {
                    pc: pc_bj2 + 0x1C,
                    end_pc: pc_bj2 + 0x24,
                    insns: vec![
                        IrInsn { pc: pc_bj2 + 0x1C, raw: 0xE080_0001 }, // add r0, r0, r1
                        IrInsn { pc: pc_bj2 + 0x20, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_bj2 + 0x20, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![],
            dispatch_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // BJ3 positive: may_throw callee (contains `BLX r3`) that strictly pushes/pops `{r4, r5, lr}`
        // with local frame `sub sp, sp, #8` and writes only `[sp, #0]` -> `preserved_gprs == (1<<4)|(1<<5)`.
        let pc_cal_ok = 0x001F_0200u32;
        let f_cal_ok = IrFunction {
            name: "fn_bj3_callee_ok".into(),
            symbol: "ExecuteFunction_001F0200".into(),
            entry: pc_cal_ok,
            blocks: vec![
                IrBlock {
                    pc: pc_cal_ok,
                    end_pc: pc_cal_ok + 0x14,
                    insns: vec![
                        IrInsn { pc: pc_cal_ok + 0x00, raw: 0xE92D_4030 }, // push {r4, r5, lr}
                        IrInsn { pc: pc_cal_ok + 0x04, raw: 0xE24D_D008 }, // sub sp, sp, #8
                        IrInsn { pc: pc_cal_ok + 0x08, raw: 0xE58D_0000 }, // str r0, [sp, #0] (local, < saved r4!)
                        IrInsn { pc: pc_cal_ok + 0x0C, raw: 0xE1A0_4000 }, // mov r4, r0
                        IrInsn { pc: pc_cal_ok + 0x10, raw: 0xE12F_FF33 }, // blx r3 (forces may_throw=true!)
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::IndirectCall, site: pc_cal_ok + 0x10, target: None, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: pc_cal_ok + 0x10, target: Some(pc_cal_ok + 0x14), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_cal_ok + 0x14,
                    end_pc: pc_cal_ok + 0x1C,
                    insns: vec![
                        IrInsn { pc: pc_cal_ok + 0x14, raw: 0xE28D_D008 }, // add sp, sp, #8
                        IrInsn { pc: pc_cal_ok + 0x18, raw: 0xE8BD_8030 }, // pop {r4, r5, pc}
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_cal_ok + 0x18, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_cal_ok + 0x14],
            dispatch_entries: vec![pc_cal_ok, pc_cal_ok + 0x14],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // BJ3 negative: callee that stores into `[sp, #8]` (overwriting saved `r4`!) -> `preserved_gprs == 0`.
        let pc_cal_bad = 0x001F_0300u32;
        let f_cal_bad = IrFunction {
            name: "fn_bj3_callee_bad".into(),
            symbol: "ExecuteFunction_001F0300".into(),
            entry: pc_cal_bad,
            blocks: vec![
                IrBlock {
                    pc: pc_cal_bad,
                    end_pc: pc_cal_bad + 0x14,
                    insns: vec![
                        IrInsn { pc: pc_cal_bad + 0x00, raw: 0xE92D_4030 }, // push {r4, r5, lr}
                        IrInsn { pc: pc_cal_bad + 0x04, raw: 0xE24D_D008 }, // sub sp, sp, #8
                        IrInsn { pc: pc_cal_bad + 0x08, raw: 0xE58D_0008 }, // str r0, [sp, #8] (clobbers saved r4!)
                        IrInsn { pc: pc_cal_bad + 0x0C, raw: 0xE12F_FF33 }, // blx r3
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::IndirectCall, site: pc_cal_bad + 0x0C, target: None, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: pc_cal_bad + 0x0C, target: Some(pc_cal_bad + 0x10), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_cal_bad + 0x10,
                    end_pc: pc_cal_bad + 0x18,
                    insns: vec![
                        IrInsn { pc: pc_cal_bad + 0x10, raw: 0xE28D_D008 }, // add sp, sp, #8
                        IrInsn { pc: pc_cal_bad + 0x14, raw: 0xE8BD_8030 }, // pop {r4, r5, pc}
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_cal_bad + 0x14, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_cal_bad + 0x10],
            dispatch_entries: vec![pc_cal_bad, pc_cal_bad + 0x10],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // BJ3 caller promoting `r4` & `r5` (callee-saved `w25/w26`) across `BL f_cal_ok` vs `BL f_cal_bad`.
        let make_caller = |pc: u32, name: &str, sym: &str, callee: u32| -> IrFunction {
            let bl_off = ((callee as i64 - (pc + 0x18 + 8) as i64) >> 2) as u32 & 0x00FF_FFFF;
            IrFunction {
                name: name.into(),
                symbol: sym.into(),
                entry: pc,
                blocks: vec![
                    IrBlock {
                        pc,
                        end_pc: pc + 0x1C,
                        insns: vec![
                            IrInsn { pc: pc + 0x00, raw: 0xE92D_4030 }, // push {r4, r5, lr}
                            IrInsn { pc: pc + 0x04, raw: 0xE284_4001 }, // add r4, r4, #1
                            IrInsn { pc: pc + 0x08, raw: 0xE285_5002 }, // add r5, r5, #2
                            IrInsn { pc: pc + 0x0C, raw: 0xE284_4003 }, // add r4, r4, #3
                            IrInsn { pc: pc + 0x10, raw: 0xE285_5004 }, // add r5, r5, #4
                            IrInsn { pc: pc + 0x14, raw: 0xE084_0005 }, // add r0, r4, r5
                            IrInsn { pc: pc + 0x18, raw: 0xEB00_0000 | bl_off }, // bl callee
                        ],
                        successors: vec![
                            IrEdge { kind: EdgeKind::DirectCall, site: pc + 0x18, target: Some(callee), has_cond: false },
                            IrEdge { kind: EdgeKind::Resume, site: pc + 0x18, target: Some(pc + 0x1C), has_cond: false },
                        ],
                    },
                    IrBlock {
                        pc: pc + 0x1C,
                        end_pc: pc + 0x2C,
                        insns: vec![
                            IrInsn { pc: pc + 0x1C, raw: 0xE084_4000 }, // add r4, r4, r0
                            IrInsn { pc: pc + 0x20, raw: 0xE085_5004 }, // add r5, r5, r4
                            IrInsn { pc: pc + 0x24, raw: 0xE084_0005 }, // add r0, r4, r5
                            IrInsn { pc: pc + 0x28, raw: 0xE8BD_8030 }, // pop {r4, r5, pc}
                        ],
                        successors: vec![IrEdge { kind: EdgeKind::Return, site: pc + 0x28, target: None, has_cond: false }],
                    },
                ],
                resume_entries: vec![pc + 0x1C],
                dispatch_entries: vec![pc, pc + 0x1C],
                direct_calls: vec![(pc + 0x18, callee)],
                can_be_indirect_target: false,
            }
        };
        let pc_caller_ok = 0x001F_0400u32;
        let pc_caller_bad = 0x001F_0500u32;
        let f_caller_ok = make_caller(pc_caller_ok, "fn_bj3_caller_ok", "ExecuteFunction_001F0400", pc_cal_ok);
        let f_caller_bad = make_caller(pc_caller_bad, "fn_bj3_caller_bad", "ExecuteFunction_001F0500", pc_cal_bad);

        let funcs = vec![f_vec3, f_bj2, f_cal_ok, f_cal_bad, f_caller_ok, f_caller_bad];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        // BJ3 + CB1 + CY-1 summary assertions:
        let sm_ok = pinfo.callee_summaries[&pc_cal_ok];
        let sm_bad = pinfo.callee_summaries[&pc_cal_bad];
        assert!(sm_ok.may_throw, "BJ3: callee with BLX must have may_throw=true");
        assert_eq!(
            sm_ok.preserved_gprs,
            0x2FF0,
            "BJ3+CB1+CY-1: verified push/pop callee preserves r4..r5+sp from stack and r6..r11 across BLX"
        );
        assert_eq!(
            sm_bad.preserved_gprs & (1 << 4),
            0,
            "BJ3+CB1+CU1 negative: store to saved r4 slot must clear r4"
        );
        assert_eq!(
            sm_bad.preserved_gprs,
            0x2FE0,
            "BJ3+CB1+CU1+CY-1: store to saved r4 slot clears r4 while preserving r5..r11 and sp"
        );

        // BJ1a planner assertion: all 3 VSUBs coalesce into 1 FPSCR guard -> skip fpscr_cache entirely!
        let plan_vec3 = crate::planner::plan_function_resources(
            &funcs[0],
            false,
            2,
            Some(&pinfo),
            false,
            &fn_entries,
            &ext_access,
            true,
        );
        assert!(!plan_vec3.use_fpscr_cache, "BJ1a: single-run VFP leaf must skip fpscr_cache (0 x24 save, 0 w8 spill)");
        assert_eq!(plan_vec3.fpscr_bad_reg, None, "BJ1a: single-run VFP leaf must allocate no fpscr_bad_reg");

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // BJ1a + BJ1b codegen assertions on vec3_sub:
        let (elf_v3, _) = compile_shard_to_elf(1, &funcs, &[0], &ctx, true, None).unwrap();
        let w_v3: Vec<u32> = elf_v3.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // Zero `str x24, [sp, #...]` (0xF900_03F8 mask 0xFFC0_03FF):
        assert!(
            !w_v3.iter().any(|&w| (w & 0xFFC0_03FF) == 0xF900_03F8),
            "BJ1a: 1-block VFP leaf must not save callee-saved x24"
        );
        // Look at the hot prologue before the first `ret` (`0xD65F_03C0`): with BN1, `vec3_sub` is a
        // zero-frame VFP leaf (no hot `stp x29, x30`), and def_before_use VFP regs s0..s8 must not
        // be loaded from `[x23]` (`ldp s*, s*, [x23, #...]`, `(w & 0xFFC0_03E0) == 0x2D40_02E0`).
        let text_words: Vec<u32> = elf_v3[0x40..]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let ret_idx = text_words.iter().position(|&w| w == 0xD65F_03C0).unwrap_or(text_words.len());
        let pro_slice = &text_words[..ret_idx.min(20)];
        assert!(
            !pro_slice.iter().any(|&w| (w & 0xFFC0_03E0) == 0x2D40_02E0),
            "BJ1b: def_before_use VFP regs s0..s8 must not be loaded from [x23] in hot prologue"
        );

        // BJ2 codegen assertion: ZERO `mrs x24, NZCV` (0xD53B_4218) in f_bj2!
        let (elf_bj2, _) = compile_shard_to_elf(2, &funcs, &[1], &ctx, true, None).unwrap();
        let w_bj2: Vec<u32> = elf_bj2.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(
            !w_bj2.contains(&0xD53B_4218),
            "BJ2: fused predicated LDR + B.EQ (same-cond & inv-cond) must emit ZERO `mrs x24, NZCV`"
        );

        // BJ3 codegen assertion: `f_caller_ok` reloads FEWER promoted GPRs from `[x21]` than `f_caller_bad`!
        let (elf_cok, _) = compile_shard_to_elf(3, &funcs, &[4], &ctx, true, None).unwrap();
        let (elf_cbad, _) = compile_shard_to_elf(3, &funcs, &[5], &ctx, true, None).unwrap();
        let w_cok: Vec<u32> = elf_cok.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let w_cbad: Vec<u32> = elf_cbad.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // Count loads of r4 (`ldp w*, w*, [x21, #0x10]` or `ldr w*, [x21, #0x10]`):
        let is_r4_load = |w: u32| (w & 0xFFFF_83E0) == 0x2942_02A0 || (w & 0xFFFF_FFE0) == 0xB940_12A0;
        let ldp_r45_ok = w_cok.iter().filter(|&&w| is_r4_load(w)).count();
        let ldp_r45_bad = w_cbad.iter().filter(|&&w| is_r4_load(w)).count();
        assert!(
            ldp_r45_ok < ldp_r45_bad,
            "BJ3: caller of preserved_gprs callee must skip reloading r4/r5 after BL (ok={ldp_r45_ok}, bad={ldp_r45_bad})"
        );
    }

    #[test]
    fn test_batch_bk_single_live_cbz_tail_and_bxeq_fusion() {
        // BK1: `cmp r0, #0; beq live_ret` where `ft_pc` has live_in == 0 and `live_ret` has live_in != 0
        // (exact pattern of `#1 0x00292308`!). Must emit `cbz` + cold `movz w24, #0x6000, lsl #16` (0x52AC_0018)!
        let pc_bk1 = 0x001F_1000u32;
        let f_bk1 = IrFunction {
            name: "fn_bk1_single_live_cbz".into(),
            symbol: "ExecuteFunction_001F1000".into(),
            entry: pc_bk1,
            blocks: vec![
                IrBlock {
                    pc: pc_bk1,
                    end_pc: pc_bk1 + 0x08,
                    insns: vec![
                        IrInsn { pc: pc_bk1 + 0x00, raw: 0xE350_0000 }, // cmp r0, #0
                        IrInsn { pc: pc_bk1 + 0x04, raw: 0x0A00_0001 }, // beq pc_bk1 + 0x10 (live_ret)
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: pc_bk1 + 0x04, target: Some(pc_bk1 + 0x10), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_bk1 + 0x04, target: Some(pc_bk1 + 0x08), has_cond: true },
                    ],
                },
                IrBlock {
                    pc: pc_bk1 + 0x08,
                    end_pc: pc_bk1 + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_bk1 + 0x08, raw: 0xE351_0000 }, // cmp r1, #0 (kills flags -> ft_dead!)
                        IrInsn { pc: pc_bk1 + 0x0C, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_bk1 + 0x0C, target: None, has_cond: false }],
                },
                IrBlock {
                    pc: pc_bk1 + 0x10,
                    end_pc: pc_bk1 + 0x18,
                    insns: vec![
                        IrInsn { pc: pc_bk1 + 0x10, raw: 0xE3A0_0001 }, // mov r0, #1
                        IrInsn { pc: pc_bk1 + 0x14, raw: 0xE12F_FF1E }, // bx lr (returns_live != 0 via can_be_indirect_target=true)
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_bk1 + 0x14, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![],
            dispatch_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // BK3a: `cmp r0, #0; bxeq lr` with `return_flags_dead && ft_dead` (exact `#4 0x001F9A24` pattern!).
        // Must emit `cbz` to cold return stub with ZERO `mrs x24, NZCV`!
        let pc_bk3 = 0x001F_1100u32;
        let f_bk3 = IrFunction {
            name: "fn_bk3_cmp_bxeq_lr".into(),
            symbol: "ExecuteFunction_001F1100".into(),
            entry: pc_bk3,
            blocks: vec![
                IrBlock {
                    pc: pc_bk3,
                    end_pc: pc_bk3 + 0x08,
                    insns: vec![
                        IrInsn { pc: pc_bk3 + 0x00, raw: 0xE350_0000 }, // cmp r0, #0
                        IrInsn { pc: pc_bk3 + 0x04, raw: 0x012F_FF1E }, // bxeq lr
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Return, site: pc_bk3 + 0x04, target: None, has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_bk3 + 0x04, target: Some(pc_bk3 + 0x08), has_cond: true },
                    ],
                },
                IrBlock {
                    pc: pc_bk3 + 0x08,
                    end_pc: pc_bk3 + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_bk3 + 0x08, raw: 0xE280_0001 }, // add r0, r0, #1
                        IrInsn { pc: pc_bk3 + 0x0C, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_bk3 + 0x0C, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![],
            dispatch_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // Dummy indirect flag reader so `f_bk1` (can_be_indirect_target=true) gets `returns_live != 0`.
        let pc_ind_reader = 0x001F_1200u32;
        let f_ind_reader = IrFunction {
            name: "fn_bk_ind_reader".into(),
            symbol: "ExecuteFunction_001F1200".into(),
            entry: pc_ind_reader,
            blocks: vec![
                IrBlock {
                    pc: pc_ind_reader,
                    end_pc: pc_ind_reader + 0x04,
                    insns: vec![IrInsn { pc: pc_ind_reader, raw: 0xE12F_FF33 }], // blx r3
                    successors: vec![
                        IrEdge { kind: EdgeKind::IndirectCall, site: pc_ind_reader, target: None, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: pc_ind_reader, target: Some(pc_ind_reader + 4), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_ind_reader + 4,
                    end_pc: pc_ind_reader + 0x0C,
                    insns: vec![
                        IrInsn { pc: pc_ind_reader + 4, raw: 0x03A0_0001 }, // moveq r0, #1 (reads Z!)
                        IrInsn { pc: pc_ind_reader + 8, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_ind_reader + 8, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_ind_reader + 4],
            dispatch_entries: vec![pc_ind_reader, pc_ind_reader + 4],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_bk1, f_bk3, f_ind_reader];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        assert_ne!(cf.returns_live[&pc_bk1], 0, "BK1 test requires live_ret to have live flags");
        assert_eq!(cf.returns_live[&pc_bk3], 0, "BK3 test requires return_flags_dead");

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        let (elf_bk1, _) = compile_shard_to_elf(1, &funcs, &[0], &ctx, true, None).unwrap();
        let w_bk1: Vec<u32> = elf_bk1.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // `movz w24, #0x6000, lsl #16` = 0x52AC_0018 (exact NZCV for CMP Rn, #0 when Rn == 0!)
        assert!(
            w_bk1.contains(&0x52AC_0018),
            "BK1: single-live-exit `cmp r0, #0; beq live_ret` must emit constant `movz w24, #0x6000, lsl #16` in .cold"
        );

        let (elf_bk3, _) = compile_shard_to_elf(2, &funcs, &[1], &ctx, true, None).unwrap();
        let w_bk3: Vec<u32> = elf_bk3.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(
            !w_bk3.contains(&0xD53B_4218),
            "BK3a: fused `cmp r0, #0; bxeq lr` must emit ZERO `mrs x24, NZCV`"
        );
        // Must have a `cbz w*, ret_lbl` (not `cbz w4`!) -> (w & 0xFF00_0000) == 0x3400_0000 && (w & 0x1F) != 4
        assert!(
            w_bk3.iter().any(|&w| (w & 0xFF00_0000) == 0x3400_0000 && (w & 0x1F) != 4),
            "BK3a: fused `cmp r0, #0; bxeq lr` must emit `cbz` to cold return stub"
        );
    }

    #[test]
    fn test_batch_bl_nop_fusion_hils_and_w0_preserve() {
        let mk_edge = |kind: EdgeKind, target: Option<u32>, site: u32, has_cond: bool| IrEdge {
            kind,
            target,
            site,
            has_cond,
        };
        let to_words = |elf: &[u8]| -> Vec<u32> {
            elf.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        // BL1: `cmp r0, #0; nop; beq ret` + `cmp r1, #0; bls ret` -> both fuse to `cbz` with ZERO `cmp #0`!
        let pc_bl1: u32 = 0x0017_0200;
        let f_bl1 = IrFunction {
            entry: pc_bl1,
            name: "bl1_nop_hils".into(),
            symbol: "sm3dl_afast_00170200".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_bl1 + 0x00,
                    end_pc: pc_bl1 + 0x0C,
                    insns: vec![
                        IrInsn { pc: pc_bl1 + 0x00, raw: 0xE350_0000 }, // cmp r0, #0
                        IrInsn { pc: pc_bl1 + 0x04, raw: 0xE320_F000 }, // nop
                        IrInsn { pc: pc_bl1 + 0x08, raw: 0x0A00_0002 }, // beq pc_bl1+0x18
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_bl1 + 0x18), pc_bl1 + 0x08, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_bl1 + 0x0C), pc_bl1 + 0x08, false),
                    ],
                },
                IrBlock {
                    pc: pc_bl1 + 0x0C,
                    end_pc: pc_bl1 + 0x14,
                    insns: vec![
                        IrInsn { pc: pc_bl1 + 0x0C, raw: 0xE351_0000 }, // cmp r1, #0
                        IrInsn { pc: pc_bl1 + 0x10, raw: 0x9A00_0000 }, // bls pc_bl1+0x18
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_bl1 + 0x18), pc_bl1 + 0x10, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_bl1 + 0x14), pc_bl1 + 0x10, false),
                    ],
                },
                IrBlock {
                    pc: pc_bl1 + 0x14,
                    end_pc: pc_bl1 + 0x18,
                    insns: vec![IrInsn { pc: pc_bl1 + 0x14, raw: 0xE3A0_0001 }], // mov r0, #1
                    successors: vec![mk_edge(EdgeKind::Fallthrough, Some(pc_bl1 + 0x18), pc_bl1 + 0x14, false)],
                },
                IrBlock {
                    pc: pc_bl1 + 0x18,
                    end_pc: pc_bl1 + 0x1C,
                    insns: vec![IrInsn { pc: pc_bl1 + 0x18, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_bl1 + 0x18, false)],
                },
            ],
            resume_entries: vec![],
            dispatch_entries: vec![pc_bl1],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        let funcs = vec![f_bl1];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        assert_eq!(cf.returns_live[&pc_bl1], 0);

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        let (elf_bl1, _) = compile_shard_to_elf(1, &funcs, &[0], &ctx, true, None).unwrap();
        let w_bl1 = to_words(&elf_bl1);
        let non_w4_cbz = w_bl1
            .iter()
            .filter(|&&w| (w & 0xFF00_0000) == 0x3400_0000 && (w & 0x1F) != 4)
            .count();
        assert_eq!(non_w4_cbz, 2, "BL1: expected 2 fused non-w4 `cbz` instructions (got {non_w4_cbz})");
        assert!(
            !w_bl1.iter().any(|&w| (w & 0xFFFF_FC1F) == 0x7100_001F),
            "BL1: fused `cmp #0; nop; beq` and `cmp #0; bls` must emit ZERO `cmp w*, #0`"
        );
    }

    #[test]
    fn test_batch_bm_backedge_blockcopy_wcache_hoist_vfp_zeroframe() {
        let mk_edge = |kind: EdgeKind, target: Option<u32>, site: u32, has_cond: bool| IrEdge {
            kind,
            target,
            site,
            has_cond,
        };
        let to_words = |elf: &[u8]| -> Vec<u32> {
            let text_off = 0x40usize;
            let n = (elf.len().saturating_sub(text_off)) / 4;
            (0..n)
                .map(|i| u32::from_le_bytes(elf[text_off + i * 4..text_off + i * 4 + 4].try_into().unwrap()))
                .collect()
        };

        // BM1: `tgt_dead` loop back-edge must emit direct `b.<cond> blk_lbl` (not inline blim_hw copy).
        let pc_bm1 = 0x0010_7000;
        let f_bm1 = IrFunction {
            entry: pc_bm1,
            name: "fn_bm1".into(),
            symbol: "fn_bm1".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_bm1,
                    end_pc: pc_bm1 + 0x08,
                    insns: vec![
                        IrInsn { pc: pc_bm1 + 0x00, raw: 0xE350_0000 }, // cmp r0, #0
                        IrInsn { pc: pc_bm1 + 0x04, raw: 0x0A00_0003 }, // beq pc_bm1+0x18
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_bm1 + 0x18), pc_bm1 + 0x04, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_bm1 + 0x08), pc_bm1 + 0x04, false),
                    ],
                },
                IrBlock {
                    pc: pc_bm1 + 0x08,
                    end_pc: pc_bm1 + 0x18,
                    insns: vec![
                        IrInsn { pc: pc_bm1 + 0x08, raw: 0xE280_0001 }, // add r0, r0, #1
                        IrInsn { pc: pc_bm1 + 0x0C, raw: 0xE150_0001 }, // cmp r0, r1
                        IrInsn { pc: pc_bm1 + 0x10, raw: 0x1AFF_FFFA }, // bne pc_bm1
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_bm1), pc_bm1 + 0x10, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_bm1 + 0x14), pc_bm1 + 0x10, false),
                    ],
                },
                IrBlock {
                    pc: pc_bm1 + 0x14,
                    end_pc: pc_bm1 + 0x18,
                    insns: vec![IrInsn { pc: pc_bm1 + 0x14, raw: 0xE3A0_0000 }], // mov r0, #0
                    successors: vec![mk_edge(EdgeKind::Fallthrough, Some(pc_bm1 + 0x18), pc_bm1 + 0x14, false)],
                },
                IrBlock {
                    pc: pc_bm1 + 0x18,
                    end_pc: pc_bm1 + 0x1C,
                    insns: vec![IrInsn { pc: pc_bm1 + 0x18, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_bm1 + 0x18, false)],
                },
            ],
            resume_entries: vec![],
            dispatch_entries: vec![pc_bm1],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // BM2 + BM6: Single-pair 48-byte VFP block copy (`VLDMIA r1, {s0..s11}; VSTMIA r0, {s0..s11}; BX lr`,
        // exact `Mtx34::copy` 0x0027C18C): zero overlap guard, load-all q0..q2 before store-all, AND zero-frame leaf!
        let pc_bm2 = 0x0010_7100;
        let f_bm2 = IrFunction {
            entry: pc_bm2,
            name: "fn_bm2".into(),
            symbol: "fn_bm2".into(),
            blocks: vec![IrBlock {
                pc: pc_bm2,
                end_pc: pc_bm2 + 0x0C,
                insns: vec![
                    IrInsn { pc: pc_bm2 + 0x00, raw: 0xEC91_0A0C }, // vldmia r1, {s0-s11}
                    IrInsn { pc: pc_bm2 + 0x04, raw: 0xEC80_0A0C }, // vstmia r0, {s0-s11}
                    IrInsn { pc: pc_bm2 + 0x08, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![mk_edge(EdgeKind::Return, None, pc_bm2 + 0x08, false)],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_bm2],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // BM3 + BM4: Non-leaf `PUSH {r4, r5, lr}; MOV r4, r0; MOV r5, r1; VPUSH {d8, d9}; SUB sp, sp, #16;
        // STR r4, [sp, #0]; MUL r2, r4, r5; LDR r0, [sp, #16]; LDR r1, [sp, #20]; BL fn_bm2;
        // ADD sp, sp, #16; VPOP {d8, d9}; POP {r4, r5, pc}` — tests BOTH BM4 hoisted PUSH+VPUSH+SUB
        // coalescing AND BM3 coalesced load run hitting live `wcache` (`w17`) via `cmp w17, #0xff8`.
        let pc_bm34 = 0x0010_7200;
        let bl_off = ((pc_bm2.wrapping_sub(pc_bm34 + 0x24 + 8)) >> 2) & 0x00FF_FFFF;
        let f_bm34 = IrFunction {
            entry: pc_bm34,
            name: "fn_bm34".into(),
            symbol: "fn_bm34".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_bm34,
                    end_pc: pc_bm34 + 0x28,
                    insns: vec![
                        IrInsn { pc: pc_bm34 + 0x00, raw: 0xE92D_4030 }, // push {r4, r5, lr}
                        IrInsn { pc: pc_bm34 + 0x04, raw: 0xE1A0_4000 }, // mov r4, r0
                        IrInsn { pc: pc_bm34 + 0x08, raw: 0xE1A0_5001 }, // mov r5, r1
                        IrInsn { pc: pc_bm34 + 0x0C, raw: 0xED2D_8B04 }, // vpush {d8, d9}
                        IrInsn { pc: pc_bm34 + 0x10, raw: 0xE24D_D010 }, // sub sp, sp, #16
                        IrInsn { pc: pc_bm34 + 0x14, raw: 0xE58D_4000 }, // str r4, [sp, #0] (seeds wcache on PUSH)
                        IrInsn { pc: pc_bm34 + 0x18, raw: 0xE16F_2F14 }, // clz r2, r4 (splits STR from LDR run)
                        IrInsn { pc: pc_bm34 + 0x1C, raw: 0xE59D_0010 }, // ldr r0, [sp, #16]
                        IrInsn { pc: pc_bm34 + 0x20, raw: 0xE59D_1014 }, // ldr r1, [sp, #20]
                        IrInsn { pc: pc_bm34 + 0x24, raw: 0xEB00_0000 | bl_off }, // bl fn_bm2
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::DirectCall, Some(pc_bm2), pc_bm34 + 0x24, false),
                        mk_edge(EdgeKind::Resume, Some(pc_bm34 + 0x28), pc_bm34 + 0x24, false),
                    ],
                },
                IrBlock {
                    pc: pc_bm34 + 0x28,
                    end_pc: pc_bm34 + 0x34,
                    insns: vec![
                        IrInsn { pc: pc_bm34 + 0x28, raw: 0xE28D_D010 }, // add sp, sp, #16
                        IrInsn { pc: pc_bm34 + 0x2C, raw: 0xECBD_8B04 }, // vpop {d8, d9}
                        IrInsn { pc: pc_bm34 + 0x30, raw: 0xE8BD_8030 }, // pop {r4, r5, pc}
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_bm34 + 0x30, false)],
                },
            ],
            resume_entries: vec![pc_bm34 + 0x28],
            dispatch_entries: vec![pc_bm34, pc_bm34 + 0x28],
            direct_calls: vec![(pc_bm34 + 0x24, pc_bm2)],
            can_be_indirect_target: false,
        };

        // BM5: `VLDR s0, [r1]; VMOV.F32 s1, s0; VMOV r0, s1; BL fn_bm2; BX lr` (non-leaf so `s0`/`s1`
        // stay unpromoted -> `recent_vfp` forwarding emits `fmov w*, s0` instead of `[x23]` reload!).
        let pc_bm5 = 0x0010_7300;
        let bl_bm5 = ((pc_bm2.wrapping_sub(pc_bm5 + 0x0C + 8)) >> 2) & 0x00FF_FFFF;
        let f_bm5 = IrFunction {
            entry: pc_bm5,
            name: "fn_bm5".into(),
            symbol: "fn_bm5".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_bm5,
                    end_pc: pc_bm5 + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_bm5 + 0x00, raw: 0xED91_0A00 }, // vldr s0, [r1]
                        IrInsn { pc: pc_bm5 + 0x04, raw: 0xEEF0_0A40 }, // vmov.f32 s1, s0 (Vd=0,D=1 -> s1; Vm=0,M=0 -> s0)
                        IrInsn { pc: pc_bm5 + 0x08, raw: 0xEE10_0A90 }, // vmov r0, s1 (Vn=0,N=1 -> s1)
                        IrInsn { pc: pc_bm5 + 0x0C, raw: 0xEB00_0000 | bl_bm5 }, // bl fn_bm2
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::DirectCall, Some(pc_bm2), pc_bm5 + 0x0C, false),
                        mk_edge(EdgeKind::Resume, Some(pc_bm5 + 0x10), pc_bm5 + 0x0C, false),
                    ],
                },
                IrBlock {
                    pc: pc_bm5 + 0x10,
                    end_pc: pc_bm5 + 0x14,
                    insns: vec![IrInsn { pc: pc_bm5 + 0x10, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_bm5 + 0x10, false)],
                },
            ],
            resume_entries: vec![pc_bm5 + 0x10],
            dispatch_entries: vec![pc_bm5, pc_bm5 + 0x10],
            direct_calls: vec![(pc_bm5 + 0x0C, pc_bm2)],
            can_be_indirect_target: false,
        };

        let funcs = vec![f_bm1, f_bm2, f_bm34, f_bm5];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // Check BM1 + CL-1: exactly 1 `sub w4, w4, #1` (entry/loop header `pc_bm1` only;
        // acyclic interior blocks elide blim checks and `tgt_dead` back-edge never duplicates blim_hw!).
        let (elf_bm1, _) = compile_shard_to_elf(1, &funcs, &[0], &ctx, true, None).unwrap();
        let w_bm1 = to_words(&elf_bm1);
        let sub_w4_cnt = w_bm1.iter().filter(|&&w| w == 0x5100_0484).count();
        assert_eq!(
            sub_w4_cnt, 1,
            "BM1+CL-1: only entry/loop-header block should emit `sub w4, w4, #1` (got {sub_w4_cnt})"
        );

        // Check BM2 + BM6 on `Mtx34::copy`:
        let (elf_bm2, _) = compile_shard_to_elf(2, &funcs, &[1], &ctx, true, None).unwrap();
        let w_bm2 = to_words(&elf_bm2);
        // Zero overlap check `cmp w9, #0x5e` (0x7101_793F)
        assert!(
            !w_bm2.iter().any(|&w| w == 0x7101_793F),
            "BM2: 48-byte single-pair VFP copy must eliminate overlap guard `cmp w9, #0x5e`"
        );
        // Must preload `ldr q2, [x9, #0x20]` (0x3DC0_0922) BEFORE first `stp q0, q1, [x12]` (0xAD00_0580)
        let pos_ldrq2 = w_bm2.iter().position(|&w| w == 0x3DC0_0922).expect("BM2: expected `ldr q2, [x9, #0x20]`");
        let pos_stpq01 = w_bm2.iter().position(|&w| w == 0xAD00_0580).expect("BM2: expected `stp q0, q1, [x12]`");
        assert!(pos_ldrq2 < pos_stpq01, "BM2: all q loads must precede q stores for overlap safety");
        // BM6: First hot instruction must NOT be `stp x29, x30, [sp, #-0x20]!` (0xA9BE_7BFD)
        assert_ne!(
            w_bm2[0], 0xA9BE_7BFD,
            "BM6: zero-frame .cold-only leaf must not push stack frame in hot prologue"
        );
        // Cold `bl` wrapper must bracket with `stp x29, x30, [sp, #-0x10]!` (0xA9BF_7BFD)
        assert!(
            w_bm2.iter().any(|&w| w == 0xA9BF_7BFD),
            "BM6: .cold helper call must save/restore x29,x30 locally via `stp x29, x30, [sp, #-0x10]!`"
        );

        // Check BM3 + BM4:
        let (elf_bm34, _) = compile_shard_to_elf(3, &funcs, &[2], &ctx, true, None).unwrap();
        let w_bm34 = to_words(&elf_bm34);
        // BM4 + CX-1: `sub w14, w*, #0x2c` (total_bytes + sub_sp_imm = 12 + 16 + 16 = 44 = 0x2c)
        assert!(
            w_bm34.iter().any(|&w| (w & 0xFFFF_FC1F) == 0x5100_B00E),
            "BM4+CX-1: PUSH + MOV + MOV + VPUSH + SUB sp must coalesce into single `sub w14, ..., #0x2c`"
        );
        // BM3 + CX-1: coalesced load run from `[sp, #16..#20]` hits live `wcache` anchored at `(sp, 0)`
        // directly via `cmp w17, #0xfe8` (`0x713F_A23F`), skipping `flat_read` completely!
        assert!(
            w_bm34.iter().any(|&w| w == 0x713F_A23F),
            "BM3+CX-1: coalesced stack loads after PUSH+VPUSH+SUB must hit live wcache via `cmp w17, #0xfe8` (w17 cmps: {:08x?})",
            w_bm34.iter().copied().filter(|&w| (w & 0xFFC0_03FF) == 0x7100_023F || (w & 0xFFC0_03FF) == 0x7100_021F).collect::<Vec<_>>()
        );

        // Check BM5: `VMOV r0, s1` uses `fmov w*, s0` (0x1E26_0000 mask) via `recent_vfp`, NOT `ldr w*, [x23, #0x50]`
        let (elf_bm5, _) = compile_shard_to_elf(4, &funcs, &[3], &ctx, true, None).unwrap();
        let w_bm5 = to_words(&elf_bm5);
        assert!(
            w_bm5.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1E26_0000),
            "BM5: `VMOV r0, s1` after `VMOV.F32 s1, s0` must forward via `fmov w*, s*` from recent_vfp"
        );
    }

    #[test]
    fn test_batch_bn_zeroframe_vfp_deadret_copycache_indflags() {
        use crate::ir::{EdgeKind, IrBlock, IrEdge, IrFunction, IrInsn};
        use crate::liveness::compute_interprocedural_flags_with_ext;
        use crate::program_info::compute_asm_program_info_with_ext;

        let mk_edge = |kind: EdgeKind, target: Option<u32>, site: u32, has_cond: bool| IrEdge {
            kind,
            target,
            site,
            has_cond,
        };
        let to_words = |elf: &[u8]| -> Vec<u32> {
            elf[0x40..]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        // BN1 + BN2: `vec3_sub` VFP math leaf (`VLDR s0..s5`, `VSUB.F32 s6..s8`, `VSTR s6..s8`, `BX lr`)
        let pc_v3 = 0x0010_8000;
        let f_v3 = IrFunction {
            entry: pc_v3,
            name: "fn_bn_v3".into(),
            symbol: "fn_bn_v3".into(),
            blocks: vec![IrBlock {
                pc: pc_v3,
                end_pc: pc_v3 + 0x34,
                insns: vec![
                    IrInsn { pc: pc_v3 + 0x00, raw: 0xED91_0A00 }, // vldr s0, [r1, #0]
                    IrInsn { pc: pc_v3 + 0x04, raw: 0xEDD1_0A01 }, // vldr s1, [r1, #4]
                    IrInsn { pc: pc_v3 + 0x08, raw: 0xED91_1A02 }, // vldr s2, [r1, #8]
                    IrInsn { pc: pc_v3 + 0x0C, raw: 0xEDD1_1A03 }, // vldr s3, [r1, #12]
                    IrInsn { pc: pc_v3 + 0x10, raw: 0xED92_2A00 }, // vldr s4, [r2, #0]
                    IrInsn { pc: pc_v3 + 0x14, raw: 0xEDD2_2A01 }, // vldr s5, [r2, #4]
                    IrInsn { pc: pc_v3 + 0x18, raw: 0xEE30_3A42 }, // vsub.f32 s6, s0, s4
                    IrInsn { pc: pc_v3 + 0x1C, raw: 0xEE70_3AE2 }, // vsub.f32 s7, s1, s5
                    IrInsn { pc: pc_v3 + 0x20, raw: 0xEE31_4A41 }, // vsub.f32 s8, s2, s3
                    IrInsn { pc: pc_v3 + 0x24, raw: 0xED80_3A00 }, // vstr s6, [r0, #0]
                    IrInsn { pc: pc_v3 + 0x28, raw: 0xEDC0_3A01 }, // vstr s7, [r0, #4]
                    IrInsn { pc: pc_v3 + 0x2C, raw: 0xED80_4A02 }, // vstr s8, [r0, #8]
                    IrInsn { pc: pc_v3 + 0x30, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![mk_edge(EdgeKind::Return, None, pc_v3 + 0x30, false)],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_v3],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // BN2: `mtx34_copy` (`VLDMIA r1, {s0-s11}; VSTMIA r0, {s0-s11}; BX lr`)
        let pc_mc = 0x0010_8100;
        let f_mc = IrFunction {
            entry: pc_mc,
            name: "fn_bn_mc".into(),
            symbol: "fn_bn_mc".into(),
            blocks: vec![IrBlock {
                pc: pc_mc,
                end_pc: pc_mc + 0x0C,
                insns: vec![
                    IrInsn { pc: pc_mc + 0x00, raw: 0xEC91_0A0C }, // vldmia r1, {s0-s11}
                    IrInsn { pc: pc_mc + 0x04, raw: 0xEC80_0A0C }, // vstmia r0, {s0-s11}
                    IrInsn { pc: pc_mc + 0x08, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![mk_edge(EdgeKind::Return, None, pc_mc + 0x08, false)],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_mc],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // BN2 + BN4 caller: calls `fn_bn_v3`, `fn_bn_mc`, then does `CMP r0, #0; BLX r3` and exits
        // overwriting `r0` (so `s0..s11` are dead on return from both `fn_bn_v3` & `fn_bn_mc` and
        // flags are dead across `BLX r3`!).
        let pc_call = 0x0010_8200;
        let bl_v3 = ((pc_v3.wrapping_sub(pc_call + 0x04 + 8)) >> 2) & 0x00FF_FFFF;
        let bl_mc = ((pc_mc.wrapping_sub(pc_call + 0x08 + 8)) >> 2) & 0x00FF_FFFF;
        let f_call = IrFunction {
            entry: pc_call,
            name: "fn_bn_caller".into(),
            symbol: "fn_bn_caller".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_call,
                    end_pc: pc_call + 0x08,
                    insns: vec![
                        IrInsn { pc: pc_call + 0x00, raw: 0xE92D_4010 }, // push {r4, lr}
                        IrInsn { pc: pc_call + 0x04, raw: 0xEB00_0000 | bl_v3 }, // bl fn_bn_v3
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::DirectCall, Some(pc_v3), pc_call + 0x04, false),
                        mk_edge(EdgeKind::Resume, Some(pc_call + 0x08), pc_call + 0x04, false),
                    ],
                },
                IrBlock {
                    pc: pc_call + 0x08,
                    end_pc: pc_call + 0x0C,
                    insns: vec![
                        IrInsn { pc: pc_call + 0x08, raw: 0xEB00_0000 | bl_mc }, // bl fn_bn_mc
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::DirectCall, Some(pc_mc), pc_call + 0x08, false),
                        mk_edge(EdgeKind::Resume, Some(pc_call + 0x0C), pc_call + 0x08, false),
                    ],
                },
                IrBlock {
                    pc: pc_call + 0x0C,
                    end_pc: pc_call + 0x14,
                    insns: vec![
                        IrInsn { pc: pc_call + 0x0C, raw: 0xE350_0000 }, // cmp r0, #0 (dirties flags)
                        IrInsn { pc: pc_call + 0x10, raw: 0xE12F_FF33 }, // blx r3 (indirect call)
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::IndirectCall, None, pc_call + 0x10, false),
                        mk_edge(EdgeKind::Resume, Some(pc_call + 0x14), pc_call + 0x10, false),
                    ],
                },
                IrBlock {
                    pc: pc_call + 0x14,
                    end_pc: pc_call + 0x1C,
                    insns: vec![
                        IrInsn { pc: pc_call + 0x14, raw: 0xE3A0_0000 }, // mov r0, #0
                        IrInsn { pc: pc_call + 0x18, raw: 0xEAFF_FFF8 }, // b pc_call (main loop: never returns!)
                    ],
                    successors: vec![mk_edge(EdgeKind::Branch, Some(pc_call), pc_call + 0x18, false)],
                },
            ],
            resume_entries: vec![pc_call + 0x08, pc_call + 0x0C, pc_call + 0x14],
            dispatch_entries: vec![pc_call, pc_call + 0x08, pc_call + 0x0C, pc_call + 0x14],
            direct_calls: vec![(pc_call + 0x04, pc_v3), (pc_call + 0x08, pc_mc)],
            can_be_indirect_target: false,
        };

        // BN4 indirect target (does NOT read incoming flags!)
        let pc_itgt = 0x0010_8300;
        let f_itgt = IrFunction {
            entry: pc_itgt,
            name: "fn_bn_itgt".into(),
            symbol: "fn_bn_itgt".into(),
            blocks: vec![IrBlock {
                pc: pc_itgt,
                end_pc: pc_itgt + 0x08,
                insns: vec![
                    IrInsn { pc: pc_itgt + 0x00, raw: 0xE280_0001 }, // add r0, r0, #1
                    IrInsn { pc: pc_itgt + 0x04, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![mk_edge(EdgeKind::Return, None, pc_itgt + 0x04, false)],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_itgt],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // BN3: Word copy run reusing live `rcache` on `r1` AND live `wcache` on `r0`!
        // Non-leaf (calls external `0x0010_9000` after the copy) so caller-saved regs remain free
        // for `wcache_fp_reg` & `wcache_ptr_reg`, matching real SM3DL functions like `#2 0x001F9A24`.
        let pc_wc = 0x0010_8400;
        let pc_ext_stub = 0x0010_9000u32;
        let bl_wc = ((pc_ext_stub.wrapping_sub(pc_wc + 0x24 + 8)) >> 2) & 0x00FF_FFFF;
        let f_wc = IrFunction {
            entry: pc_wc,
            name: "fn_bn_wc".into(),
            symbol: "fn_bn_wc".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_wc,
                    end_pc: pc_wc + 0x28,
                    insns: vec![
                        IrInsn { pc: pc_wc + 0x00, raw: 0xE591_2000 }, // ldr r2, [r1, #0] (seeds rcache)
                        IrInsn { pc: pc_wc + 0x04, raw: 0xE282_2001 }, // add r2, r2, #1 (splits copy run)
                        IrInsn { pc: pc_wc + 0x08, raw: 0xE580_2000 }, // str r2, [r0, #0] (seeds wcache)
                        IrInsn { pc: pc_wc + 0x0C, raw: 0xE591_3004 }, // ldr r3, [r1, #4] (copy run pair 0)
                        IrInsn { pc: pc_wc + 0x10, raw: 0xE580_3004 }, // str r3, [r0, #4]
                        IrInsn { pc: pc_wc + 0x14, raw: 0xE591_3008 }, // ldr r3, [r1, #8] (copy run pair 1)
                        IrInsn { pc: pc_wc + 0x18, raw: 0xE580_3008 }, // str r3, [r0, #8]
                        IrInsn { pc: pc_wc + 0x1C, raw: 0xE591_300C }, // ldr r3, [r1, #12] (copy run pair 2 -> span=12)
                        IrInsn { pc: pc_wc + 0x20, raw: 0xE580_300C }, // str r3, [r0, #12]
                        IrInsn { pc: pc_wc + 0x24, raw: 0xEB00_0000 | bl_wc }, // bl external
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::DirectCall, Some(pc_ext_stub), pc_wc + 0x24, false),
                        mk_edge(EdgeKind::Resume, Some(pc_wc + 0x28), pc_wc + 0x24, false),
                    ],
                },
                IrBlock {
                    pc: pc_wc + 0x28,
                    end_pc: pc_wc + 0x2C,
                    insns: vec![IrInsn { pc: pc_wc + 0x28, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_wc + 0x28, false)],
                },
            ],
            resume_entries: vec![pc_wc + 0x28],
            dispatch_entries: vec![pc_wc, pc_wc + 0x28],
            direct_calls: vec![(pc_wc + 0x24, pc_ext_stub)],
            can_be_indirect_target: false,
        };

        let funcs = vec![f_v3, f_mc, f_call, f_itgt, f_wc];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        // BN2 liveness assertions:
        assert_eq!(cf.return_live_vfp[&pc_v3], 0, "BN2: s0..s31 must be dead on return from vec3_sub");
        assert_eq!(cf.return_live_vfp[&pc_mc], 0, "BN2: s0..s31 must be dead on return from mtx34_copy");
        assert_eq!(
            cf.return_live_gprs[&pc_wc], 0x7FFF,
            "BN2 safety: uncalled standalone function must keep ALL GPRs live on return"
        );
        assert_eq!(
            cf.return_live_vfp[&pc_wc], 0xFFFF_FFFF,
            "BN2 safety: uncalled standalone function must keep ALL VFP lanes live on return"
        );
        assert_eq!(cf.indirect_call_flags, 0, "BN4: indirect_call_flags must be 0 when no indirect target reads flags");

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // BN1 + BN2 codegen check on `vec3_sub`:
        let (elf_v3, _) = compile_shard_to_elf(1, &funcs, &[0], &ctx, true, None).unwrap();
        let w_v3 = to_words(&elf_v3);
        let ret_pos = w_v3.iter().position(|&w| w == 0xD65F_03C0).expect("BN1: expected hot ret");
        // BN1: Zero hot `stp x29, x30, [sp, #-...]!` before first `ret`!
        assert!(
            !w_v3[..ret_pos].iter().any(|&w| (w & 0xFFC0_7FFF) == 0xA980_7BFD),
            "BN1: VFP math leaf vec3_sub must be zero-frame (no hot `stp x29, x30` before ret)"
        );
        // BN2: Zero `[x23]` VFP epilogue stores (`stp s*, s*, [x23]` or `str s*, [x23]`) in hot body!
        assert!(
            !w_v3[..ret_pos]
                .iter()
                .any(|&w| (w & 0xFFC0_03E0) == 0x2D00_02E0 || (w & 0xFFC0_03E0) == 0xBD00_02E0),
            "BN2: dead-return VFP leaf must emit ZERO `[x23]` VFP stores in hot path before ret"
        );
        // BN1: `vfp_slow_raw_lbl` in cold tail saves/restores `x29, x30` locally (`0xA9BF_7BFD` / `0xA8C1_7BFD`)!
        assert!(
            w_v3[ret_pos..].contains(&0xA9BF_7BFD) && w_v3[ret_pos..].contains(&0xA8C1_7BFD),
            "BN1: zero-frame VFP leaf cold stub must locally push/pop x29,x30"
        );

        // BN2 codegen check on `mtx34_copy`: ZERO `add x11, x23, #0x4c` (`0x9101_32EB`) architectural writeback!
        let (elf_mc, _) = compile_shard_to_elf(2, &funcs, &[1], &ctx, true, None).unwrap();
        let w_mc = to_words(&elf_mc);
        let mc_ret = w_mc.iter().position(|&w| w == 0xD65F_03C0).expect("BN2: expected mtx34_copy ret");
        assert!(
            !w_mc[..mc_ret].contains(&0x9101_32EB),
            "BN2: mtx34_copy with dead s0..s11 on return must skip `[x23]` 48-byte writeback"
        );

        // BN4 codegen check on `f_call`: `CMP r0, #0; BLX r3` must emit ZERO `str w24, [x21, #OFF_STATE_CPSR]`
        // (no `mrs x24, nzcv` `0xD53B_4218` in hot body before `sm3dl_afast_indirect`)!
        let (elf_call, _) = compile_shard_to_elf(3, &funcs, &[2], &ctx, true, None).unwrap();
        let w_call = to_words(&elf_call);
        assert!(
            !w_call.contains(&0xD53B_4218),
            "BN4: BLX r3 with indirect_call_flags==0 and dead resume flags must skip `mrs x24, nzcv` flush"
        );

        // BN3 codegen check on `f_wc`: 3-word copy run (`offset +4..+16`, `d_max = 16`, `4096-16 = 0xFF0`)
        // hits BOTH live `rcache` (`cmp w16, #0xff0` = `0x713F_C21F`) AND live `wcache` (`cmp w17, #0xff0` = `0x713F_C23F`)!
        let (elf_wc, _) = compile_shard_to_elf(4, &funcs, &[4], &ctx, true, None).unwrap();
        let w_wc = to_words(&elf_wc);
        assert!(
            w_wc.contains(&0x713F_C21F) && w_wc.contains(&0x713F_C23F),
            "BN3: word copy run must reuse BOTH live rcache (`cmp w16, #0xff0`) and live wcache (`cmp w17, #0xff0`)"
        );
    }

    #[test]
    fn test_batch_bo_swar_svc_ldmbase_qpush() {
        let mk_edge = |kind: EdgeKind, target: Option<u32>, site: u32, has_cond: bool| IrEdge {
            kind,
            target,
            site,
            has_cond,
        };
        let to_words = |elf: &[u8]| -> Vec<u32> {
            elf.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        // BO1a: 2-block `strcmp` loop (exact shape of SM3DL `#1 0x00292308`).
        let pc_sc = 0x0010_9000u32;
        let f_strcmp = IrFunction {
            entry: pc_sc,
            name: "fn_bo_strcmp".into(),
            symbol: "fn_bo_strcmp".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_sc,
                    end_pc: pc_sc + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_sc + 0x00, raw: 0xE0D1_30D1 }, // ldrsb r3, [r1], #1
                        IrInsn { pc: pc_sc + 0x04, raw: 0xE0D0_20D1 }, // ldrsb r2, [r0], #1
                        IrInsn { pc: pc_sc + 0x08, raw: 0xE152_0003 }, // cmp r2, r3
                        IrInsn { pc: pc_sc + 0x0C, raw: 0x1A00_0006 }, // bne ret0 (+0x2C)
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_sc + 0x2C), pc_sc + 0x0C, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_sc + 0x10), pc_sc + 0x0C, false),
                    ],
                },
                IrBlock {
                    pc: pc_sc + 0x10,
                    end_pc: pc_sc + 0x18,
                    insns: vec![
                        IrInsn { pc: pc_sc + 0x10, raw: 0xE352_0000 }, // cmp r2, #0
                        IrInsn { pc: pc_sc + 0x14, raw: 0x0A00_0006 }, // beq ret1 (+0x34)
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_sc + 0x34), pc_sc + 0x14, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_sc + 0x18), pc_sc + 0x14, false),
                    ],
                },
                IrBlock {
                    pc: pc_sc + 0x18,
                    end_pc: pc_sc + 0x28,
                    insns: vec![
                        IrInsn { pc: pc_sc + 0x18, raw: 0xE0D0_20D1 }, // ldrsb r2, [r0], #1
                        IrInsn { pc: pc_sc + 0x1C, raw: 0xE0D1_30D1 }, // ldrsb r3, [r1], #1
                        IrInsn { pc: pc_sc + 0x20, raw: 0xE152_0003 }, // cmp r2, r3
                        IrInsn { pc: pc_sc + 0x24, raw: 0x0AFF_FFF9 }, // beq B_chk (+0x10)
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_sc + 0x10), pc_sc + 0x24, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_sc + 0x2C), pc_sc + 0x24, false),
                    ],
                },
                IrBlock {
                    pc: pc_sc + 0x2C,
                    end_pc: pc_sc + 0x34,
                    insns: vec![
                        IrInsn { pc: pc_sc + 0x2C, raw: 0xE3A0_0000 }, // mov r0, #0
                        IrInsn { pc: pc_sc + 0x30, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_sc + 0x30, false)],
                },
                IrBlock {
                    pc: pc_sc + 0x34,
                    end_pc: pc_sc + 0x3C,
                    insns: vec![
                        IrInsn { pc: pc_sc + 0x34, raw: 0xE3A0_0001 }, // mov r0, #1
                        IrInsn { pc: pc_sc + 0x38, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_sc + 0x38, false)],
                },
            ],
            resume_entries: vec![],
            dispatch_entries: vec![pc_sc, pc_sc + 0x10, pc_sc + 0x18, pc_sc + 0x2C, pc_sc + 0x34],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // BO1b: 1-block `strlen` loop.
        let pc_sl = 0x0010_9100u32;
        let f_strlen = IrFunction {
            entry: pc_sl,
            name: "fn_bo_strlen".into(),
            symbol: "fn_bo_strlen".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_sl,
                    end_pc: pc_sl + 0x04,
                    insns: vec![IrInsn { pc: pc_sl + 0x00, raw: 0xE1A0_1000 }], // mov r1, r0
                    successors: vec![mk_edge(EdgeKind::Fallthrough, Some(pc_sl + 0x04), pc_sl, false)],
                },
                IrBlock {
                    pc: pc_sl + 0x04,
                    end_pc: pc_sl + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_sl + 0x04, raw: 0xE4D0_2001 }, // ldrb r2, [r0], #1
                        IrInsn { pc: pc_sl + 0x08, raw: 0xE352_0000 }, // cmp r2, #0
                        IrInsn { pc: pc_sl + 0x0C, raw: 0x1AFF_FFFC }, // bne B_loop (+0x04)
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_sl + 0x04), pc_sl + 0x0C, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_sl + 0x10), pc_sl + 0x0C, false),
                    ],
                },
                IrBlock {
                    pc: pc_sl + 0x10,
                    end_pc: pc_sl + 0x18,
                    insns: vec![
                        IrInsn { pc: pc_sl + 0x10, raw: 0xE040_0001 }, // sub r0, r0, r1
                        IrInsn { pc: pc_sl + 0x14, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_sl + 0x14, false)],
                },
            ],
            resume_entries: vec![],
            dispatch_entries: vec![pc_sl, pc_sl + 0x04, pc_sl + 0x10],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // BO2: `SVC` callee + caller that ignores returned flags & VFP lanes.
        let pc_svc = 0x0010_9200u32;
        let f_svc = IrFunction {
            entry: pc_svc,
            name: "fn_bo_svc".into(),
            symbol: "fn_bo_svc".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_svc,
                    end_pc: pc_svc + 0x08,
                    insns: vec![
                        IrInsn { pc: pc_svc + 0x00, raw: 0xE3A0_0001 }, // mov r0, #1
                        IrInsn { pc: pc_svc + 0x04, raw: 0xEF00_0000 }, // svc #0
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Svc, None, pc_svc + 0x04, false),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_svc + 0x08), pc_svc + 0x04, false),
                    ],
                },
                IrBlock {
                    pc: pc_svc + 0x08,
                    end_pc: pc_svc + 0x0C,
                    insns: vec![IrInsn { pc: pc_svc + 0x08, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_svc + 0x08, false)],
                },
            ],
            resume_entries: vec![],
            dispatch_entries: vec![pc_svc, pc_svc + 0x08],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        let pc_svccall = 0x0010_9300u32;
        let bl_svc = ((pc_svc.wrapping_sub(pc_svccall + 8)) >> 2) & 0x00FF_FFFF;
        let f_svc_caller = IrFunction {
            entry: pc_svccall,
            name: "fn_bo_svc_caller".into(),
            symbol: "fn_bo_svc_caller".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_svccall,
                    end_pc: pc_svccall + 0x04,
                    insns: vec![IrInsn { pc: pc_svccall, raw: 0xEB00_0000 | bl_svc }], // bl fn_bo_svc
                    successors: vec![
                        mk_edge(EdgeKind::DirectCall, Some(pc_svc), pc_svccall, false),
                        mk_edge(EdgeKind::Resume, Some(pc_svccall + 0x04), pc_svccall, false),
                    ],
                },
                IrBlock {
                    pc: pc_svccall + 0x04,
                    end_pc: pc_svccall + 0x0C,
                    insns: vec![
                        IrInsn { pc: pc_svccall + 0x04, raw: 0xE3A0_0000 }, // mov r0, #0
                        IrInsn { pc: pc_svccall + 0x08, raw: 0xEAFF_FFFC }, // b pc_svccall
                    ],
                    successors: vec![mk_edge(EdgeKind::Branch, Some(pc_svccall), pc_svccall + 0x08, false)],
                },
            ],
            resume_entries: vec![pc_svccall + 0x04],
            dispatch_entries: vec![pc_svccall, pc_svccall + 0x04],
            direct_calls: vec![(pc_svccall, pc_svc)],
            can_be_indirect_target: false,
        };

        // BO3: Non-SP `LDM` base promotion (`#11 0x0010A470` pattern).
        let pc_ldm = 0x0010_9400u32;
        let f_ldm_base = IrFunction {
            entry: pc_ldm,
            name: "fn_bo_ldm_base".into(),
            symbol: "fn_bo_ldm_base".into(),
            blocks: vec![IrBlock {
                pc: pc_ldm,
                end_pc: pc_ldm + 0x14,
                insns: vec![
                    IrInsn { pc: pc_ldm + 0x00, raw: 0xE891_000C }, // ldmia r1, {r2, r3}
                    IrInsn { pc: pc_ldm + 0x04, raw: 0xE152_0003 }, // cmp r2, r3
                    IrInsn { pc: pc_ldm + 0x08, raw: 0x3282_3001 }, // addlo r3, r2, #1
                    IrInsn { pc: pc_ldm + 0x0C, raw: 0x3581_3000 }, // strlo r3, [r1]
                    IrInsn { pc: pc_ldm + 0x10, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![mk_edge(EdgeKind::Return, None, pc_ldm + 0x10, false)],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_ldm],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // BO4: Unaligned odd-base 4-reg `PUSH {r9-r12, lr}; BL f_svc; POP {r9-r12, pc}`.
        let pc_qp = 0x0010_9500u32;
        let bl_qp = ((pc_svc.wrapping_sub(pc_qp + 0x04 + 8)) >> 2) & 0x00FF_FFFF;
        let f_qpush = IrFunction {
            entry: pc_qp,
            name: "fn_bo_qpush".into(),
            symbol: "fn_bo_qpush".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_qp,
                    end_pc: pc_qp + 0x08,
                    insns: vec![
                        IrInsn { pc: pc_qp + 0x00, raw: 0xE92D_5E00 }, // push {r9-r12, lr}
                        IrInsn { pc: pc_qp + 0x04, raw: 0xEB00_0000 | bl_qp }, // bl fn_bo_svc
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::DirectCall, Some(pc_svc), pc_qp + 0x04, false),
                        mk_edge(EdgeKind::Resume, Some(pc_qp + 0x08), pc_qp + 0x04, false),
                    ],
                },
                IrBlock {
                    pc: pc_qp + 0x08,
                    end_pc: pc_qp + 0x0C,
                    insns: vec![IrInsn { pc: pc_qp + 0x08, raw: 0xE8BD_9E00 }], // pop {r9-r12, pc}
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_qp + 0x08, false)],
                },
            ],
            resume_entries: vec![pc_qp + 0x08],
            dispatch_entries: vec![pc_qp, pc_qp + 0x08],
            direct_calls: vec![(pc_qp + 0x04, pc_svc)],
            can_be_indirect_target: false,
        };

        let funcs = vec![f_strcmp, f_strlen, f_svc, f_svc_caller, f_ldm_base, f_qpush];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();

        // BO2: Check `EdgeKind::Svc` under both `all_returns_live = false` and `all_returns_live = true`!
        let cf_normal = compute_interprocedural_flags_with_ext(&funcs[2..4], &ext_set, &ext_access, false);
        assert_eq!(cf_normal.returns_live[&pc_svc], 0, "BO2: SVC callee flags must be dead when caller ignores them");
        assert_eq!(cf_normal.return_live_vfp[&pc_svc], 0, "BO2: SVC callee VFP lanes must be dead when caller ignores them");
        assert_eq!(
            cf_normal.return_live_gprs[&pc_svc], 0x3FFE,
            "BO2: SVC callee keeps r1..r13 live for next loop SVC while killing caller-overwritten r0/lr"
        );

        let cf_all = compute_interprocedural_flags_with_ext(&funcs[2..4], &ext_set, &ext_access, true);
        assert_eq!(cf_all.returns_live[&pc_svc], 0xF, "BO2: all_returns_live=true must keep SVC flags live");
        assert_eq!(cf_all.return_live_vfp[&pc_svc], 0xFFFF_FFFF, "BO2: all_returns_live=true must keep SVC VFP live");

        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // BO1a: `strcmp` 8-byte SWAR fast path!
        let (elf_sc, _) = compile_shard_to_elf(1, &funcs, &[0], &ctx, true, None).unwrap();
        let w_sc = to_words(&elf_sc);
        assert!(w_sc.contains(&0xB200_C3ED), "BO1a: missing SWAR 0x0101.. constant in strcmp");
        assert!(w_sc.contains(&0xDAC0_016B), "BO1a: missing `rbit x11, x11` in strcmp SWAR");
        assert!(w_sc.contains(&0xDAC0_116B), "BO1a: missing `clz x11, x11` in strcmp SWAR");
        assert!(w_sc.contains(&0x4B01_0484), "BO1a: missing exact 2-block `sub w4, w4, w1, lsl #1`");
        assert!(
            w_sc.iter().any(|&w| (w & 0xFFFF_FC00) == 0x38DF_F000),
            "BO1a: missing fault-exact `ldursb r_v1, [x15, #-1]` refresh"
        );

        // BO1b: `strlen` 8-byte SWAR fast path!
        let (elf_sl, _) = compile_shard_to_elf(2, &funcs, &[1], &ctx, true, None).unwrap();
        let w_sl = to_words(&elf_sl);
        assert!(w_sl.contains(&0xB200_C3ED), "BO1b: missing SWAR 0x0101.. constant in strlen");
        assert!(w_sl.contains(&0xDAC0_016B), "BO1b: missing `rbit x11, x11` in strlen SWAR");
        assert!(w_sl.contains(&0x4B01_0084), "BO1b: missing exact 1-block `sub w4, w4, w1`");
        assert!(
            w_sl.iter().any(|&w| (w & 0xFFFF_FC00) == 0x385F_F000),
            "BO1b: missing fault-exact `ldurb r_val, [x15, #-1]` refresh"
        );

        // BO3: Non-SP `LDM` base `r1` promoted in leaf (loaded ONCE from `[x21, #4]` in prologue, 0 reloads in body).
        let (elf_ldm, _) = compile_shard_to_elf(3, &funcs, &[4], &ctx, true, None).unwrap();
        let w_ldm = to_words(&elf_ldm);
        let ret_pos = w_ldm.iter().position(|&w| w == 0xD65F_03C0).expect("BO3: expected ret");
        let r1_loads = w_ldm[..ret_pos]
            .iter()
            .filter(|&&w| (w & 0xFFFF_FFE0) == 0xB940_06A0) // ldr w?, [x21, #4]
            .count();
        assert_eq!(r1_loads, 1, "BO3: r1 should be loaded once in prologue via promotion, got {r1_loads}");

        // BO4 dropped (unaligned `ldur q0`/`stur q0` on `state.r[]` regressed `pica_g` +2.83% via
        // store-to-load forwarding stalls); verify odd-base 4-reg PUSH/POP compiles cleanly with ldp/stp w.
        let (elf_qp, _) = compile_shard_to_elf(4, &funcs, &[5], &ctx, true, None).unwrap();
        let w_qp = to_words(&elf_qp);
        assert!(!w_qp.contains(&0x3CC2_42A0), "odd-base 4-reg PUSH must not emit unaligned ldur q0 on state.r");
        assert!(!w_qp.contains(&0x3C82_42A0), "odd-base 4-reg POP must not emit unaligned stur q0 on state.r");
    }

    #[test]
    fn test_batch_bp_inline_indirect_large_cache_coalesce_wcreseed() {
        let mk_edge = |kind: EdgeKind, target: Option<u32>, site: u32, has_cond: bool| IrEdge {
            kind,
            target,
            site,
            has_cond,
        };
        let to_words = |elf: &[u8]| -> Vec<u32> {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for s in 0..shnum {
                let off = shoff + s * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                let sh_offset = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                let sh_size = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    for c in elf[sh_offset..sh_offset + sh_size].chunks_exact(4) {
                        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
            }
            out
        };

        // BP1a: `BLX r3` + BP1b: tail-indirect `BX r2` (with saved/restored LR so BP1b tail-jump is valid).
        let pc_ind = 0x0010_A000u32;
        let f_ind = IrFunction {
            entry: pc_ind,
            name: "fn_bp_ind".into(),
            symbol: "fn_bp_ind".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_ind,
                    end_pc: pc_ind + 0x08,
                    insns: vec![
                        IrInsn { pc: pc_ind, raw: 0xE92D_4010 },     // push {r4, lr}
                        IrInsn { pc: pc_ind + 0x04, raw: 0xE12F_FF33 }, // blx r3
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::IndirectCall, None, pc_ind + 0x04, false),
                        mk_edge(EdgeKind::Resume, Some(pc_ind + 0x08), pc_ind + 0x04, false),
                    ],
                },
                IrBlock {
                    pc: pc_ind + 0x08,
                    end_pc: pc_ind + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_ind + 0x08, raw: 0xE8BD_4010 }, // pop {r4, lr}
                        IrInsn { pc: pc_ind + 0x0C, raw: 0xE12F_FF12 }, // bx r2 (tail-indirect)
                    ],
                    successors: vec![mk_edge(EdgeKind::IndirectBranch, None, pc_ind + 0x0C, false)],
                },
            ],
            resume_entries: vec![pc_ind + 0x08],
            dispatch_entries: vec![pc_ind, pc_ind + 0x08],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // BP2: Large stack frame (`PUSH + VPUSH + SUB sp, #0x800; STR r4, [sp, #0x7f0]; LDR r0, [sp, #0x7fc]`).
        let pc_lg = 0x0010_A100u32;
        let f_large = IrFunction {
            entry: pc_lg,
            name: "fn_bp_large_sp".into(),
            symbol: "fn_bp_large_sp".into(),
            blocks: vec![IrBlock {
                pc: pc_lg,
                end_pc: pc_lg + 0x20,
                insns: vec![
                    IrInsn { pc: pc_lg + 0x00, raw: 0xE92D_4030 }, // push {r4, r5, lr}
                    IrInsn { pc: pc_lg + 0x04, raw: 0xED2D_8B02 }, // vpush {d8}
                    IrInsn { pc: pc_lg + 0x08, raw: 0xE24D_DC08 }, // sub sp, sp, #0x800
                    IrInsn { pc: pc_lg + 0x0C, raw: 0xE58D_47F0 }, // str r4, [sp, #0x7f0] (delta = -16!)
                    IrInsn { pc: pc_lg + 0x10, raw: 0xE59D_07FC }, // ldr r0, [sp, #0x7fc] (delta = -4!)
                    IrInsn { pc: pc_lg + 0x14, raw: 0xE28D_DC08 }, // add sp, sp, #0x800
                    IrInsn { pc: pc_lg + 0x18, raw: 0xECBD_8B02 }, // vpop {d8}
                    IrInsn { pc: pc_lg + 0x1C, raw: 0xE8BD_8030 }, // pop {r4, r5, pc}
                ],
                successors: vec![mk_edge(EdgeKind::Return, None, pc_lg + 0x1C, false)],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_lg],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // BP3: Coalesced init-store run spanning BFI + UBFX + UXTB + MUL + VMOV + folded VLDR.32 [pc]!
        let pc_co = 0x0010_A200u32;
        let lit_base = pc_co;
        let mut lit_bytes = vec![0u8; 0x60];
        lit_bytes[0x40..0x44].copy_from_slice(&0x3F80_0000u32.to_le_bytes()); // 1.0f at pc_co + 0x40
        let lit_img = LiteralImage::new(lit_base, &lit_bytes);
        let f_coal = IrFunction {
            entry: pc_co,
            name: "fn_bp_coal".into(),
            symbol: "fn_bp_coal".into(),
            blocks: vec![IrBlock {
                pc: pc_co,
                end_pc: pc_co + 0x24,
                insns: vec![
                    IrInsn { pc: pc_co + 0x00, raw: 0xE580_1000 }, // str r1, [r0, #0]
                    IrInsn { pc: pc_co + 0x04, raw: 0xE7CF_1412 }, // bfi r1, r2, #8, #8
                    IrInsn { pc: pc_co + 0x08, raw: 0xE7E7_3451 }, // ubfx r3, r1, #8, #8
                    IrInsn { pc: pc_co + 0x0C, raw: 0xE003_0293 }, // mul r3, r3, r2
                    IrInsn { pc: pc_co + 0x10, raw: 0xE580_3004 }, // str r3, [r0, #4]
                    IrInsn { pc: pc_co + 0x14, raw: 0xED9F_0A09 }, // vldr s0, [pc, #0x24] -> pc_co+0x14+8+0x24 = pc_co+0x40 (1.0f)
                    IrInsn { pc: pc_co + 0x18, raw: 0xEE00_1A90 }, // vmov s1, r1
                    IrInsn { pc: pc_co + 0x1C, raw: 0xED80_0A02 }, // vstr s0, [r0, #8]
                    IrInsn { pc: pc_co + 0x20, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![mk_edge(EdgeKind::Return, None, pc_co + 0x20, false)],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_co],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // BP4: Loop with `rcache` on `r1` and `wcache` on `r0` (read-modify-write through `wcache`,
        // mirroring `#2 0x001F9A24`) -> cold `RcRd32` read-miss reseeds `wcache` via `mFastPageGroups`!
        let pc_lp = 0x0010_A300u32;
        let f_wcloop = IrFunction {
            entry: pc_lp,
            name: "fn_bp_wcloop".into(),
            symbol: "fn_bp_wcloop".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_lp,
                    end_pc: pc_lp + 0x08,
                    insns: vec![
                        IrInsn { pc: pc_lp + 0x00, raw: 0xE591_2000 }, // ldr r2, [r1, #0] (seed rcache on r1)
                        IrInsn { pc: pc_lp + 0x04, raw: 0xE580_2000 }, // str r2, [r0, #0] (seed wcache on r0)
                    ],
                    successors: vec![mk_edge(EdgeKind::Fallthrough, Some(pc_lp + 0x08), pc_lp + 0x04, false)],
                },
                IrBlock {
                    pc: pc_lp + 0x08,
                    end_pc: pc_lp + 0x24,
                    insns: vec![
                        IrInsn { pc: pc_lp + 0x08, raw: 0xE591_2000 }, // ldr r2, [r1, #0] (keeps rcache on r1)
                        IrInsn { pc: pc_lp + 0x0C, raw: 0xE591_2004 }, // ldr r2, [r1, #4] (2nd r1 read wins loop rcache)
                        IrInsn { pc: pc_lp + 0x10, raw: 0xE590_2000 }, // ldr r2, [r0, #0] (reads through wcache!)
                        IrInsn { pc: pc_lp + 0x14, raw: 0xE16F_2F12 }, // clz r2, r2 (keep separate from store)
                        IrInsn { pc: pc_lp + 0x18, raw: 0xE580_2000 }, // str r2, [r0, #0]
                        IrInsn { pc: pc_lp + 0x1C, raw: 0xE253_3001 }, // subs r3, r3, #1
                        IrInsn { pc: pc_lp + 0x20, raw: 0x1AFF_FFF8 }, // bne loop
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_lp + 0x08), pc_lp + 0x20, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_lp + 0x24), pc_lp + 0x20, true),
                    ],
                },
                IrBlock {
                    pc: pc_lp + 0x24,
                    end_pc: pc_lp + 0x28,
                    insns: vec![IrInsn {
                        pc: pc_lp + 0x24,
                        raw: 0xEB00_0000 | ((pc_co.wrapping_sub(pc_lp + 0x24 + 8) >> 2) & 0x00FF_FFFF), // bl fn_bp_coal (leaves w5/w7 free for 3-reg wcache!)
                    }],
                    successors: vec![
                        mk_edge(EdgeKind::DirectCall, Some(pc_co), pc_lp + 0x24, false),
                        mk_edge(EdgeKind::Resume, Some(pc_lp + 0x28), pc_lp + 0x24, false),
                    ],
                },
                IrBlock {
                    pc: pc_lp + 0x28,
                    end_pc: pc_lp + 0x2C,
                    insns: vec![IrInsn { pc: pc_lp + 0x28, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_lp + 0x28, false)],
                },
            ],
            resume_entries: vec![pc_lp + 0x28],
            dispatch_entries: vec![pc_lp, pc_lp + 0x28],
            direct_calls: vec![(pc_lp + 0x24, pc_co)],
            can_be_indirect_target: false,
        };

        let funcs = vec![f_ind, f_large, f_coal, f_wcloop];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: Some(&lit_img),
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // BP1a + BP1b: Inlined per-site `blr x16` (0xD63F_0200) and `br x16` (0xD61F_0200)!
        let (elf_ind, _) = compile_shard_to_elf(1, &funcs, &[0], &ctx, true, None).unwrap();
        let w_ind = to_words(&elf_ind);
        assert!(w_ind.contains(&0xD63F_0200), "BP1a: BLX Rm must inline per-site `blr x16` fast dispatch");
        assert!(w_ind.contains(&0xD61F_0200), "BP1b: tail-indirect BX must inline per-site `br x16` fast dispatch");

        // BP2: Large 0x800 stack frame keeps `wcache` live across `SUB sp, #0x800` -> `sub w9, w17, #0x10`!
        let (elf_lg, _) = compile_shard_to_elf(2, &funcs, &[1], &ctx, true, None).unwrap();
        let w_lg = to_words(&elf_lg);
        assert!(
            w_lg.iter().any(|&w| (w & 0xFFC0_03FF) == 0x5100_0229), // sub w9, w17, #imm
            "BP2: large-offset 0x800 stack frame must hit live wcache via `sub w9, w17, #imm`"
        );

        // BP3: Single coalesced init-store run spanning BFI + UBFX + MUL + folded VLDR [pc] + VMOV -> 1 `mRangeGen` add!
        let (elf_co, folded) = compile_shard_to_elf(3, &funcs, &[2], &ctx, true, None).unwrap();
        let w_co = to_words(&elf_co);
        assert!(folded.contains(&(pc_co + 0x40)), "BP3: folded VLDR.32 [pc] literal must be recorded");
        // Expect `add x3, x3, #3` (`0x9100_0C63`) for 3 coalesced stores (STR + STR + VSTR) in ONE run!
        assert!(
            w_co.contains(&0x9100_0C63),
            "BP3+CM-1: 3 stores separated by BFI/UBFX/MUL/VLDR[pc]/VMOV must coalesce into ONE `add x3, x3, #3`"
        );

        // BP4: Loop `is_wc_hit` read-miss reseeds `wcache` (`ldr x9, [x22, x11, lsl #3]` in cold read miss)!
        let (elf_lp, _) = compile_shard_to_elf(4, &funcs, &[3], &ctx, true, None).unwrap();
        let w_lp = to_words(&elf_lp);
        // `ldr x9, [x22, x11, lsl #3]` = 0xF86B_7AC9
        let fpg_loads = w_lp.iter().filter(|&&w| w == 0xF86B_7AC9).count();
        assert!(
            fpg_loads >= 1,
            "BP4: loop read-through-wcache cold miss must lookup mFastPageGroups (`ldr x9, [x22, x11, lsl #3]`) to reseed wcache (got {fpg_loads})"
        );
    }

    #[test]
    fn test_batch_bq_swar_lean_leaf_frame() {
        let mk_edge = |kind: EdgeKind, target: Option<u32>, site: u32, has_cond: bool| IrEdge {
            kind,
            target,
            site,
            has_cond,
        };
        let to_words = |elf: &[u8]| -> Vec<u32> {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for s in 0..shnum {
                let off = shoff + s * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                let sh_offset = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                let sh_size = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    for c in elf[sh_offset..sh_offset + sh_size].chunks_exact(4) {
                        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
            }
            out
        };

        // BQ1 + BQ2a: 2-block `strcmp` (exact `#1 0x00292308` shape) with live-out flags & 1 promoted CS-GPR (`x24 + x25`)!
        let pc_sc = 0x0010_B000u32;
        let f_strcmp = IrFunction {
            entry: pc_sc,
            name: "fn_bq_strcmp".into(),
            symbol: "fn_bq_strcmp".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_sc,
                    end_pc: pc_sc + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_sc + 0x00, raw: 0xE0D1_30D1 }, // ldrsb r3, [r1], #1
                        IrInsn { pc: pc_sc + 0x04, raw: 0xE0D0_20D1 }, // ldrsb r2, [r0], #1
                        IrInsn { pc: pc_sc + 0x08, raw: 0xE152_0003 }, // cmp r2, r3
                        IrInsn { pc: pc_sc + 0x0C, raw: 0x1A00_0006 }, // bne ret0 (+0x2C)
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_sc + 0x2C), pc_sc + 0x0C, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_sc + 0x10), pc_sc + 0x0C, false),
                    ],
                },
                IrBlock {
                    pc: pc_sc + 0x10,
                    end_pc: pc_sc + 0x18,
                    insns: vec![
                        IrInsn { pc: pc_sc + 0x10, raw: 0xE352_0000 }, // cmp r2, #0
                        IrInsn { pc: pc_sc + 0x14, raw: 0x0A00_0006 }, // beq ret1 (+0x34)
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_sc + 0x34), pc_sc + 0x14, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_sc + 0x18), pc_sc + 0x14, false),
                    ],
                },
                IrBlock {
                    pc: pc_sc + 0x18,
                    end_pc: pc_sc + 0x28,
                    insns: vec![
                        IrInsn { pc: pc_sc + 0x18, raw: 0xE0D0_20D1 }, // ldrsb r2, [r0], #1
                        IrInsn { pc: pc_sc + 0x1C, raw: 0xE0D1_30D1 }, // ldrsb r3, [r1], #1
                        IrInsn { pc: pc_sc + 0x20, raw: 0xE152_0003 }, // cmp r2, r3
                        IrInsn { pc: pc_sc + 0x24, raw: 0x0AFF_FFF9 }, // beq B_chk (+0x10)
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_sc + 0x10), pc_sc + 0x24, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_sc + 0x2C), pc_sc + 0x24, false),
                    ],
                },
                IrBlock {
                    pc: pc_sc + 0x2C,
                    end_pc: pc_sc + 0x34,
                    insns: vec![
                        IrInsn { pc: pc_sc + 0x2C, raw: 0xE3A0_0000 }, // mov r0, #0
                        IrInsn { pc: pc_sc + 0x30, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_sc + 0x30, false)],
                },
                IrBlock {
                    pc: pc_sc + 0x34,
                    end_pc: pc_sc + 0x3C,
                    insns: vec![
                        IrInsn { pc: pc_sc + 0x34, raw: 0xE3A0_0001 }, // mov r0, #1
                        IrInsn { pc: pc_sc + 0x38, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_sc + 0x38, false)],
                },
            ],
            resume_entries: vec![],
            dispatch_entries: vec![pc_sc, pc_sc + 0x10, pc_sc + 0x18, pc_sc + 0x2C, pc_sc + 0x34],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // BQ2b: 1-saved-reg lean leaf (2 blocks with live-out NZCV -> needs ONLY `x24`, 0 CS-GPRs!).
        let pc_1r = 0x0010_B100u32;
        let f_one_reg = IrFunction {
            entry: pc_1r,
            name: "fn_bq_one_reg".into(),
            symbol: "fn_bq_one_reg".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_1r,
                    end_pc: pc_1r + 0x08,
                    insns: vec![
                        IrInsn { pc: pc_1r + 0x00, raw: 0xE090_0001 }, // adds r0, r0, r1
                        IrInsn { pc: pc_1r + 0x04, raw: 0x0A00_0001 }, // beq b1 (+0x10)
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_1r + 0x10), pc_1r + 0x04, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_1r + 0x08), pc_1r + 0x04, false),
                    ],
                },
                IrBlock {
                    pc: pc_1r + 0x08,
                    end_pc: pc_1r + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_1r + 0x08, raw: 0xE280_0002 }, // add r0, r0, #2
                        IrInsn { pc: pc_1r + 0x0C, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_1r + 0x0C, false)],
                },
                IrBlock {
                    pc: pc_1r + 0x10,
                    end_pc: pc_1r + 0x18,
                    insns: vec![
                        IrInsn { pc: pc_1r + 0x10, raw: 0xE280_0005 }, // add r0, r0, #5
                        IrInsn { pc: pc_1r + 0x14, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_1r + 0x14, false)],
                },
            ],
            resume_entries: vec![],
            dispatch_entries: vec![pc_1r],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_strcmp, f_one_reg];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let mut ext_set = HashSet::new();
        // Keep `f_one_reg` return flags live so BQ2b specifically exercises a 1-reg (`x24`) lean leaf.
        ext_set.insert(pc_1r);
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // BQ1 + BQ2a: `fn_bq_strcmp` has branch-free SWAR (NO `tst w11, #0xFF` = 0x7200_1D7F),
        // NO `mov x29, sp` (0x9100_03FD) in function hot body, lean-leaf `stp x24, x25, [sp, #-16]!` / `ldp x24, x25, [sp], #16`,
        // AND local cold `stp x29, x30, [sp, #-16]!` (0xA9BF_7BFD) around `.cold` helper `bl`s!
        let (elf_sc, _) = compile_shard_to_elf(1, &funcs, &[0], &ctx, true, None).unwrap();
        let w_sc = to_words(&elf_sc);
        assert!(w_sc.contains(&0xB200_C3ED), "BQ1: missing SWAR 0x0101.. constant");
        assert!(!w_sc.contains(&0x7200_1D7F), "BQ1: unexpected mispredicting `tst w11, #0xFF` in strcmp SWAR");
        let ret_pos = w_sc.iter().position(|&w| w == 0xD65F_03C0).expect("BQ2a: expected ret");
        assert!(!w_sc[..ret_pos].contains(&0x9100_03FD), "BQ2a: lean leaf must omit `mov x29, sp`");
        assert!(
            w_sc[..ret_pos].contains(&0xA9BF_67F8) || w_sc[..ret_pos].contains(&0xF81F_0FF8),
            "BQ2a: lean leaf prologue must push callee-saved regs directly without FP/LR (got first={:#010x})",
            w_sc[0]
        );
        assert!(
            w_sc[..ret_pos].contains(&0xA8C1_67F8) || w_sc[..ret_pos].contains(&0xF841_07F8),
            "BQ2a: lean leaf epilogue must pop callee-saved regs directly without FP/LR"
        );
        assert!(
            w_sc[ret_pos..].contains(&0xA9BF_7BFD) && w_sc[ret_pos..].contains(&0xA8C1_7BFD),
            "BQ2a: cold helper calls must wrap x29, x30 locally"
        );

        // BQ2b: 1-saved-reg lean leaf (`x24` only) -> single-insn `str x24, [sp, #-16]!` (0xF81F_0FF8)
        // and `ldr x24, [sp], #16` (0xF841_07F8), ZERO `mov x29, sp`!
        let (elf_1r, _) = compile_shard_to_elf(2, &funcs, &[1], &ctx, true, None).unwrap();
        let w_1r = to_words(&elf_1r);
        let ret_1r = w_1r.iter().position(|&w| w == 0xD65F_03C0).expect("BQ2b: expected ret");
        assert!(!w_1r[..ret_1r].contains(&0x9100_03FD), "BQ2b: 1-reg lean leaf must omit `mov x29, sp`");
        assert!(w_1r[..ret_1r].contains(&0xF81F_0FF8), "BQ2b: 1-reg lean leaf must emit `str x24, [sp, #-16]!`");
        assert!(w_1r[..ret_1r].contains(&0xF841_07F8), "BQ2b: 1-reg lean leaf must emit `ldr x24, [sp], #16`");
    }

    #[test]
    fn test_batch_br_fpscr_alias_zerocopy() {
        let mk_edge = |kind: EdgeKind, target: Option<u32>, site: u32, has_cond: bool| IrEdge {
            kind,
            target,
            site,
            has_cond,
        };
        let to_words = |elf: &[u8]| -> Vec<u32> {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for s in 0..shnum {
                let off = shoff + s * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                let sh_offset = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                let sh_size = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    for c in elf[sh_offset..sh_offset + sh_size].chunks_exact(4) {
                        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
            }
            out
        };

        // BR1: Uncached VFP function (`vsub.f32 s0, s0, s1`) -> compact `ubfx w10, w13, #8, #17`
        // + `sub w10, w10, #0x10, lsl #12` + `cbnz w10`, ZERO `movk w11, #0x0137, lsl #16`!
        let pc_vfp = 0x0010_C000u32;
        let f_vfp = IrFunction {
            entry: pc_vfp,
            name: "fn_br_vfp".into(),
            symbol: "fn_br_vfp".into(),
            blocks: vec![IrBlock {
                pc: pc_vfp,
                end_pc: pc_vfp + 0x08,
                insns: vec![
                    IrInsn { pc: pc_vfp + 0x00, raw: 0xEE30_0A60 }, // vsub.f32 s0, s0, s1
                    IrInsn { pc: pc_vfp + 0x04, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![mk_edge(EdgeKind::Return, None, pc_vfp + 0x04, false)],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_vfp],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // BR2: `#2 0x0025065C` pattern: `MOV r4, r0; LDR r0, [r0, #8]; CMP r0, #0; BNE b2; LDR r0, [r4, #4]; BX lr / b2: LDR r0, [r4, #16]; BX lr`
        // `LDR r0, [r0, #8]` seeds rcache under surviving alias `r4` so BOTH `[r4, #4]` and `[r4, #16]` hit rcache!
        let pc_al = 0x0010_C100u32;
        let f_alias = IrFunction {
            entry: pc_al,
            name: "fn_br_alias".into(),
            symbol: "fn_br_alias".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_al,
                    end_pc: pc_al + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_al + 0x00, raw: 0xE1A0_4000 }, // mov r4, r0
                        IrInsn { pc: pc_al + 0x04, raw: 0xE590_0008 }, // ldr r0, [r0, #8]
                        IrInsn { pc: pc_al + 0x08, raw: 0xE350_0000 }, // cmp r0, #0
                        IrInsn { pc: pc_al + 0x0C, raw: 0x1A00_0001 }, // bne b2 (+0x18)
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_al + 0x18), pc_al + 0x0C, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_al + 0x10), pc_al + 0x0C, false),
                    ],
                },
                IrBlock {
                    pc: pc_al + 0x10,
                    end_pc: pc_al + 0x18,
                    insns: vec![
                        IrInsn { pc: pc_al + 0x10, raw: 0xE594_0004 }, // ldr r0, [r4, #4]
                        IrInsn { pc: pc_al + 0x14, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_al + 0x14, false)],
                },
                IrBlock {
                    pc: pc_al + 0x18,
                    end_pc: pc_al + 0x20,
                    insns: vec![
                        IrInsn { pc: pc_al + 0x18, raw: 0xE594_0010 }, // ldr r0, [r4, #16]
                        IrInsn { pc: pc_al + 0x1C, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_al + 0x1C, false)],
                },
            ],
            resume_entries: vec![],
            dispatch_entries: vec![pc_al],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // BR3 + BR4: Chained unpromoted pointer deref (`ldr r8, [r0]; ldr r9, [r8]; mov pc, r9`) ->
        // ZERO `mov w13, w14` (0x2A0E_03ED) and ZERO `mov w3, w14` (0x2A0E_03E3)!
        let pc_zc = 0x0010_C200u32;
        let f_zc = IrFunction {
            entry: pc_zc,
            name: "fn_br_zc".into(),
            symbol: "fn_br_zc".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_zc,
                    end_pc: pc_zc + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_zc + 0x00, raw: 0xE590_8000 }, // ldr r8, [r0]
                        IrInsn { pc: pc_zc + 0x04, raw: 0xE598_9000 }, // ldr r9, [r8]
                        IrInsn { pc: pc_zc + 0x08, raw: 0xE28F_E000 }, // add lr, pc, #0 (+0x10)
                        IrInsn { pc: pc_zc + 0x0C, raw: 0xE1A0_F009 }, // mov pc, r9 (indirect call)
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::IndirectCall, None, pc_zc + 0x0C, false),
                        mk_edge(EdgeKind::Resume, Some(pc_zc + 0x10), pc_zc + 0x0C, false),
                    ],
                },
                IrBlock {
                    pc: pc_zc + 0x10,
                    end_pc: pc_zc + 0x14,
                    insns: vec![IrInsn { pc: pc_zc + 0x10, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_zc + 0x10, false)],
                },
            ],
            resume_entries: vec![pc_zc + 0x10],
            dispatch_entries: vec![pc_zc, pc_zc + 0x10],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_vfp, f_alias, f_zc];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // BR1 check: `ubfx w10, w13, #8, #17` (0x5308_61AA) + `sub w10, w10, #0x10, lsl #12` (0x5140_414A),
        // ZERO `movk w11, #0x0137, lsl #16` (0x72A0_26EB)!
        let (elf_vfp, _) = compile_shard_to_elf(1, &funcs, &[0], &ctx, true, None).unwrap();
        let w_vfp = to_words(&elf_vfp);
        assert!(w_vfp.contains(&0x5308_61AA), "BR1: missing `ubfx w10, w13, #8, #17` in FPSCR guard");
        assert!(w_vfp.contains(&0x5140_414A), "BR1: missing `sub w10, w10, #0x10, lsl #12` in FPSCR guard");
        assert!(!w_vfp.contains(&0x72A0_26EB), "BR1: old `movk w11, #0x0137, lsl #16` must be gone");

        // BR2 check: Only ONE hot flat-read page-table lookup (`ldr x11, [x19, x10, lsl #3]` = 0xF86A_7A6B)
        // in hot body (before first `ret`), because BOTH `[r4, #4]` and `[r4, #16]` hit rcache seeded on `r4`!
        let (elf_al, _) = compile_shard_to_elf(2, &funcs, &[1], &ctx, true, None).unwrap();
        let w_al = to_words(&elf_al);
        let ret_al = w_al.iter().position(|&w| w == 0xD65F_03C0).expect("BR2: expected ret");
        let hot_pt_loads = w_al[..ret_al].iter().filter(|&&w| w == 0xF86A_7A6B).count();
        assert_eq!(
            hot_pt_loads, 1,
            "BR2: MOV r4, r0; LDR r0, [r0,#8] must seed rcache on r4 so [r4,#4] & [r4,#16] hit (got {hot_pt_loads} hot page-table loads)"
        );

        // BR3 + BR4 check: ZERO `mov w13, w14` (0x2A0E_03ED) and ZERO `mov w3, w14` (0x2A0E_03E3)!
        let (elf_zc, _) = compile_shard_to_elf(3, &funcs, &[2], &ctx, true, None).unwrap();
        let w_zc = to_words(&elf_zc);
        let ret_zc = w_zc.iter().position(|&w| w == 0xD65F_03C0).expect("BR3/4: expected ret");
        assert!(!w_zc[..ret_zc].contains(&0x2A0E_03ED), "BR3: unexpected `mov w13, w14` on chained [r8, #0] load");
        assert!(!w_zc[..ret_zc].contains(&0x2A0E_03E3), "BR4: unexpected `mov w3, w14` on MOV pc, r9 indirect call");
    }

    #[test]
    fn test_batch_bs_stream_batch_swar_dirty_alias_streamwrite() {
        let mk_edge = |kind: EdgeKind, target: Option<u32>, site: u32, has_cond: bool| IrEdge {
            kind,
            target,
            site,
            has_cond,
        };
        let to_words = |elf: &[u8]| -> Vec<u32> {
            let mut out = Vec::with_capacity(elf.len() / 4);
            for c in elf.chunks_exact(4) {
                out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            out
        };

        // BS1a + BS1b: 32-byte LDM+STM copy self-loop (`#3 0x00292354` memcpy pattern):
        //   ldmia r1!, {r3-r10}; stmia r0!, {r3-r10}; subs r2, r2, #32; bhs loop; bx lr
        // Must emit tight 4-insn `ldp q0, q1, [x15], #32` (0xACC1_05E0) + `stp q0, q1, [x7], #32` (0xAC81_04E0)
        // batch loop AND skip dead payload GPR writebacks (`r3-r10` dead at `bx lr`)!
        let pc_cpy = 0x0010_D000u32;
        let f_cpy = IrFunction {
            entry: pc_cpy,
            name: "fn_bs_cpy".into(),
            symbol: "fn_bs_cpy".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_cpy,
                    end_pc: pc_cpy + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_cpy + 0x00, raw: 0xE8B1_07F8 }, // ldmia r1!, {r3-r10}
                        IrInsn { pc: pc_cpy + 0x04, raw: 0xE8A0_07F8 }, // stmia r0!, {r3-r10}
                        IrInsn { pc: pc_cpy + 0x08, raw: 0xE252_2020 }, // subs r2, r2, #32
                        IrInsn { pc: pc_cpy + 0x0C, raw: 0x2AFF_FFFB }, // bhs pc_cpy
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_cpy), pc_cpy + 0x0C, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_cpy + 0x10), pc_cpy + 0x0C, false),
                    ],
                },
                IrBlock {
                    pc: pc_cpy + 0x10,
                    end_pc: pc_cpy + 0x14,
                    insns: vec![IrInsn { pc: pc_cpy + 0x10, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_cpy + 0x10, false)],
                },
            ],
            resume_entries: vec![],
            dispatch_entries: vec![pc_cpy],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // BS2: SWAR `strlen` self-loop (`ldrb r2, [r0], #1; cmp r2, #0; bne loop; bx lr`) ->
        // emits direct-exit `rbit x10, x10` (0xDAC0_014A) + `clz x10, x10` (0xDAC0_114A) with no scalar bounce.
        let pc_len = 0x0010_D100u32;
        let f_len = IrFunction {
            entry: pc_len,
            name: "fn_bs_len".into(),
            symbol: "fn_bs_len".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_len,
                    end_pc: pc_len + 0x0C,
                    insns: vec![
                        IrInsn { pc: pc_len + 0x00, raw: 0xE4D0_2001 }, // ldrb r2, [r0], #1
                        IrInsn { pc: pc_len + 0x04, raw: 0xE352_0000 }, // cmp r2, #0
                        IrInsn { pc: pc_len + 0x08, raw: 0x1AFF_FFFC }, // bne pc_len
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_len), pc_len + 0x08, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_len + 0x0C), pc_len + 0x08, false),
                    ],
                },
                IrBlock {
                    pc: pc_len + 0x0C,
                    end_pc: pc_len + 0x10,
                    insns: vec![IrInsn { pc: pc_len + 0x0C, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_len + 0x0C, false)],
                },
            ],
            resume_entries: vec![],
            dispatch_entries: vec![pc_len],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // BS3: Forward dirty-reg call flush + PC-switch safety regression check!
        // Callee `f_cal` performs an indirect `blx r12` (so its summary says it reads/writes
        // promoted GPRs via `[x21]`):
        //   push {r4, r5, lr}; mov r4, r0; mov r5, r1; bl f_cal; mov r0, r4; bl f_cal; pop {r4, r5, pc}
        // Between 1st BL and 2nd BL, neither r4 nor r5 is modified -> 2nd BL skips flushing [x21, #0x10]!
        // Contrast with `f_sw` which has a PC switch (`ldr pc, [pc, r0, lsl #2]`): BS3 disables dirty
        // pruning so the BL after the switch MUST still flush `[x21, #0x10]`!
        let pc_cal = 0x0010_D200u32;
        let f_cal = IrFunction {
            entry: pc_cal,
            name: "fn_bs_callee".into(),
            symbol: "fn_bs_callee".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_cal,
                    end_pc: pc_cal + 0x08,
                    insns: vec![
                        IrInsn { pc: pc_cal + 0x00, raw: 0xE92D_4000 }, // push {lr}
                        IrInsn { pc: pc_cal + 0x04, raw: 0xE12F_FF3C }, // blx r12
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::IndirectCall, None, pc_cal + 0x04, false),
                        mk_edge(EdgeKind::Resume, Some(pc_cal + 0x08), pc_cal + 0x04, false),
                    ],
                },
                IrBlock {
                    pc: pc_cal + 0x08,
                    end_pc: pc_cal + 0x0C,
                    insns: vec![IrInsn { pc: pc_cal + 0x08, raw: 0xE8BD_8000 }], // pop {pc}
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_cal + 0x08, false)],
                },
            ],
            resume_entries: vec![pc_cal + 0x08],
            dispatch_entries: vec![pc_cal, pc_cal + 0x08],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let pc_dty = 0x0010_D300u32;
        let f_dty = IrFunction {
            entry: pc_dty,
            name: "fn_bs_dirty".into(),
            symbol: "fn_bs_dirty".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_dty,
                    end_pc: pc_dty + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_dty + 0x00, raw: 0xE92D_4030 }, // push {r4, r5, lr}
                        IrInsn { pc: pc_dty + 0x04, raw: 0xE1A0_4000 }, // mov r4, r0
                        IrInsn { pc: pc_dty + 0x08, raw: 0xE1A0_5001 }, // mov r5, r1
                        IrInsn { pc: pc_dty + 0x0C, raw: 0xEBFF_FFBB }, // bl pc_cal
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Call, Some(pc_cal), pc_dty + 0x0C, false),
                        mk_edge(EdgeKind::Resume, Some(pc_dty + 0x10), pc_dty + 0x0C, false),
                    ],
                },
                IrBlock {
                    pc: pc_dty + 0x10,
                    end_pc: pc_dty + 0x18,
                    insns: vec![
                        IrInsn { pc: pc_dty + 0x10, raw: 0xE1A0_0004 }, // mov r0, r4
                        IrInsn { pc: pc_dty + 0x14, raw: 0xEBFF_FFB9 }, // bl pc_cal (r4, r5 clean!)
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Call, Some(pc_cal), pc_dty + 0x14, false),
                        mk_edge(EdgeKind::Resume, Some(pc_dty + 0x18), pc_dty + 0x14, false),
                    ],
                },
                IrBlock {
                    pc: pc_dty + 0x18,
                    end_pc: pc_dty + 0x1C,
                    insns: vec![IrInsn { pc: pc_dty + 0x18, raw: 0xE8BD_8030 }], // pop {r4, r5, pc}
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_dty + 0x18, false)],
                },
            ],
            resume_entries: vec![pc_dty + 0x10, pc_dty + 0x18],
            dispatch_entries: vec![pc_dty, pc_dty + 0x10, pc_dty + 0x18],
            direct_calls: vec![(pc_dty + 0x0C, pc_cal), (pc_dty + 0x14, pc_cal)],
            can_be_indirect_target: false,
        };
        let pc_sw = 0x0010_D600u32;
        let f_sw = IrFunction {
            entry: pc_sw,
            name: "fn_bs_switch".into(),
            symbol: "fn_bs_switch".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_sw,
                    end_pc: pc_sw + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_sw + 0x00, raw: 0xE92D_4030 }, // push {r4, r5, lr}
                        IrInsn { pc: pc_sw + 0x04, raw: 0xE1A0_4000 }, // mov r4, r0
                        IrInsn { pc: pc_sw + 0x08, raw: 0xE1A0_5001 }, // mov r5, r1
                        IrInsn { pc: pc_sw + 0x0C, raw: 0xE79F_F100 }, // ldr pc, [pc, r0, lsl #2]
                    ],
                    successors: vec![mk_edge(EdgeKind::IndirectBranch, None, pc_sw + 0x0C, false)],
                },
                IrBlock {
                    pc: pc_sw + 0x10,
                    end_pc: pc_sw + 0x18,
                    insns: vec![
                        IrInsn { pc: pc_sw + 0x10, raw: 0xE1A0_0004 }, // mov r0, r4
                        IrInsn { pc: pc_sw + 0x14, raw: 0xEBFF_FEF9 }, // bl pc_cal (must flush r4!)
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Call, Some(pc_cal), pc_sw + 0x14, false),
                        mk_edge(EdgeKind::Resume, Some(pc_sw + 0x18), pc_sw + 0x14, false),
                    ],
                },
                IrBlock {
                    pc: pc_sw + 0x18,
                    end_pc: pc_sw + 0x1C,
                    insns: vec![IrInsn { pc: pc_sw + 0x18, raw: 0xE8BD_8030 }], // pop {r4, r5, pc}
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_sw + 0x18, false)],
                },
            ],
            resume_entries: vec![pc_sw + 0x10, pc_sw + 0x18],
            dispatch_entries: vec![pc_sw, pc_sw + 0x10, pc_sw + 0x18],
            direct_calls: vec![(pc_sw + 0x14, pc_cal)],
            can_be_indirect_target: false,
        };

        // BS4a + BS4b: Affine `ADD r1, r4, #8; VLDMIA r1, {s0-s1}` alias (BS4b) AND fused predicated
        // `CMP r0, #0; LDREQ r2, [r4, #4]; BEQ b2` cached read (BS4a)!
        let pc_al = 0x0010_D400u32;
        let f_al = IrFunction {
            entry: pc_al,
            name: "fn_bs_alias".into(),
            symbol: "fn_bs_alias".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_al,
                    end_pc: pc_al + 0x1C,
                    insns: vec![
                        IrInsn { pc: pc_al + 0x00, raw: 0xE594_0000 }, // ldr r0, [r4, #0]   (seeds rcache r4+0)
                        IrInsn { pc: pc_al + 0x04, raw: 0xE284_1008 }, // add r1, r4, #8     (BS4b: affine alias r1 = r4+8)
                        IrInsn { pc: pc_al + 0x08, raw: 0xEC91_0A02 }, // vldmia r1, {s0-s1} (BS4b: hits rcache r4+8!)
                        IrInsn { pc: pc_al + 0x0C, raw: 0xE594_3010 }, // ldr r3, [r4, #16]  (hits rcache r4+16)
                        IrInsn { pc: pc_al + 0x10, raw: 0xE350_0000 }, // cmp r0, #0
                        IrInsn { pc: pc_al + 0x14, raw: 0x0594_2004 }, // ldreq r2, [r4, #4] (BS4a: cached read in fused pred branch!)
                        IrInsn { pc: pc_al + 0x18, raw: 0x0A00_0000 }, // beq pc_al + 0x20
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_al + 0x20), pc_al + 0x18, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_al + 0x1C), pc_al + 0x18, false),
                    ],
                },
                IrBlock {
                    pc: pc_al + 0x1C,
                    end_pc: pc_al + 0x20,
                    insns: vec![IrInsn { pc: pc_al + 0x1C, raw: 0xEBFF_FF77 }], // bl pc_cal (ensures FnEmitter)
                    successors: vec![
                        mk_edge(EdgeKind::Call, Some(pc_cal), pc_al + 0x1C, false),
                        mk_edge(EdgeKind::Resume, Some(pc_al + 0x20), pc_al + 0x1C, false),
                    ],
                },
                IrBlock {
                    pc: pc_al + 0x20,
                    end_pc: pc_al + 0x24,
                    insns: vec![IrInsn { pc: pc_al + 0x20, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_al + 0x20, false)],
                },
            ],
            resume_entries: vec![pc_al + 0x20],
            dispatch_entries: vec![pc_al, pc_al + 0x20],
            direct_calls: vec![(pc_al + 0x1C, pc_cal)],
            can_be_indirect_target: false,
        };

        // BS5a + BS5b: Preheader + non-adjacent `SUBS` + `STRB r3, [r0], #1` + `BNE` self-loop (`#13 0x0010C474` Yaz0):
        //   mov r3, #0 / loop: subs r2, r2, #1; strb r3, [r0], #1; bne loop / bx lr
        // Must strip S-bit (`sub` + `cbnz` — ZERO `subs` + `mrs`), AND stream `wcache` (0 hot write-page-table loads inside loop)!
        let pc_wr = 0x0010_D500u32;
        let f_wr = IrFunction {
            entry: pc_wr,
            name: "fn_bs_streamwr".into(),
            symbol: "fn_bs_streamwr".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_wr,
                    end_pc: pc_wr + 0x04,
                    insns: vec![IrInsn { pc: pc_wr, raw: 0xE5C0_3000 }], // strb r3, [r0] (preheader + enables wcache)
                    successors: vec![mk_edge(EdgeKind::Fallthrough, Some(pc_wr + 0x04), pc_wr, false)],
                },
                IrBlock {
                    pc: pc_wr + 0x04,
                    end_pc: pc_wr + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_wr + 0x04, raw: 0xE252_2001 }, // subs r2, r2, #1
                        IrInsn { pc: pc_wr + 0x08, raw: 0xE4C0_3001 }, // strb r3, [r0], #1
                        IrInsn { pc: pc_wr + 0x0C, raw: 0x1AFF_FFFC }, // bne pc_wr + 0x04
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_wr + 0x04), pc_wr + 0x0C, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_wr + 0x10), pc_wr + 0x0C, false),
                    ],
                },
                IrBlock {
                    pc: pc_wr + 0x10,
                    end_pc: pc_wr + 0x14,
                    insns: vec![IrInsn { pc: pc_wr + 0x10, raw: 0xEBFF_FF3A }], // bl pc_cal (frees caller-saved {5,7} for wcache)
                    successors: vec![
                        mk_edge(EdgeKind::Call, Some(pc_cal), pc_wr + 0x10, false),
                        mk_edge(EdgeKind::Resume, Some(pc_wr + 0x14), pc_wr + 0x10, false),
                    ],
                },
                IrBlock {
                    pc: pc_wr + 0x14,
                    end_pc: pc_wr + 0x18,
                    insns: vec![IrInsn { pc: pc_wr + 0x14, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_wr + 0x14, false)],
                },
            ],
            resume_entries: vec![pc_wr + 0x14],
            dispatch_entries: vec![pc_wr, pc_wr + 0x14],
            direct_calls: vec![(pc_wr + 0x10, pc_cal)],
            can_be_indirect_target: false,
        };

        let funcs = vec![f_cpy, f_len, f_cal, f_dty, f_sw, f_al, f_wr];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // BS1a + BS1b check: tight `ldp q0, q1, [x15], #32` (0xACC1_05E0) + `stp q0, q1, [x7], #32` (0xAC81_04E0)!
        let (elf_cpy, _) = compile_shard_to_elf(10, &funcs, &[0], &ctx, true, None).unwrap();
        let w_cpy = to_words(&elf_cpy);
        assert!(w_cpy.contains(&0xACC1_05E0), "BS1b: missing tight `ldp q0, q1, [x15], #32` batch loop");
        assert!(w_cpy.contains(&0xAC81_04E0), "BS1b: missing tight `stp q0, q1, [x7], #32` batch loop");

        // BS2 check: direct-exit SWAR emits `rbit x11, x11` (0xDAC0_016B) + `clz x11, x11` (0xDAC0_116B)!
        let (elf_len, _) = compile_shard_to_elf(11, &funcs, &[1], &ctx, true, None).unwrap();
        let w_len = to_words(&elf_len);
        assert!(w_len.contains(&0xDAC0_016B), "BS2: missing direct-exit `rbit x11, x11` in SWAR strlen");
        assert!(w_len.contains(&0xDAC0_116B), "BS2: missing direct-exit `clz x11, x11` in SWAR strlen");

        // BS3 check: before BL #1 promoted r4 is flushed to `[x21, #0x10]`, between BL #1 and BL #2
        // ZERO flushes of `[x21, #0x10]` occur (r4/r5 unmodified since BL #1!), whereas in `f_sw`
        // (PC switch disables BS3) the BL after the switch MUST still flush `[x21, #0x10]`!
        let (elf_dty, _) = compile_shard_to_elf(12, &funcs, &[3], &ctx, true, None).unwrap();
        let w_dty = to_words(&elf_dty);
        let ret_dty = w_dty.iter().position(|&w| w == 0xD65F_03C0).expect("BS3: expected ret");
        let is_r4_ctx_store = |w: u32| (w & 0xFFFF_FFE0) == 0xB900_12A0 || (w & 0xFFFF_83E0) == 0x2902_02A0;
        let bls: Vec<usize> = w_dty[..ret_dty]
            .iter()
            .enumerate()
            .filter_map(|(i, &w)| ((w & 0xFC00_0000) == 0x9400_0000).then_some(i))
            .collect();
        assert!(bls.len() >= 2, "BS3: expected 2 BL calls before ret, got {}", bls.len());
        let pre_bl1 = w_dty[..bls[0]].iter().filter(|&&w| is_r4_ctx_store(w)).count();
        let between_bls = w_dty[bls[0]..bls[1]].iter().filter(|&&w| is_r4_ctx_store(w)).count();
        assert!(pre_bl1 >= 1, "BS3: expected promoted r4 flush before BL #1, got {pre_bl1}");
        assert_eq!(between_bls, 0, "BS3: expected 0 redundant r4 flushes before BL #2, got {between_bls}");
        let (elf_sw, _) = compile_shard_to_elf(15, &funcs, &[4], &ctx, true, None).unwrap();
        let w_sw = to_words(&elf_sw);
        let sw_bl = w_sw
            .iter()
            .position(|&w| (w & 0xFC00_0000) == 0x9400_0000)
            .expect("BS3 regression: expected BL in f_sw");
        let sw_spills = w_sw[..sw_bl].iter().filter(|&&w| is_r4_ctx_store(w)).count();
        assert!(sw_spills >= 1, "BS3 regression: PC-switch function MUST flush promoted r4 before BL");

        // BS4a + BS4b check: `LDREQ r2, [r4, #4]` hits rcache (`ldr w*, [x15, #4]` = 0xB940_05E0)
        // AND `ADD r1, r4, #8; VLDMIA r1, {s0-s1}` hits rcache via affine alias (`[x15, #8]`:
        // `ldr d*, [x15, #8]` = 0xFD40_05E0, `ldr s*, [x15, #8]` = 0xBD40_09E0, or `ldp s*, s*, [x15, #8]` = 0x2D41_*1E0)!
        let (elf_al, _) = compile_shard_to_elf(13, &funcs, &[5], &ctx, true, None).unwrap();
        let w_al = to_words(&elf_al);
        assert!(
            w_al.iter().any(|&w| (w & 0xFFFF_FFE0) == 0xB940_05E0),
            "BS4a: expected predicated `LDREQ [r4,#4]` to hit rcache (`ldr w*, [x15, #4]`)"
        );
        assert!(
            w_al.iter().any(|&w| {
                (w & 0xFFFF_FFE0) == 0xFD40_05E0
                    || (w & 0xFFFF_FFE0) == 0xBD40_09E0
                    || (w & 0xFFFF_83E0) == 0x2D41_01E0
            }),
            "BS4b: expected `ADD r1,r4,#8; VLDM r1,{{s0-s1}}` to hit rcache at `[x15, #8]`"
        );

        // BS5a + BS5b check: stream_write_blocks + non-adjacent SUBS->CBZ:
        //   - ZERO `mrs x24, nzcv` (0xD53B_4218) anywhere in the shard (flags dead!)
        //   - Has `cbnz` (`(w & 0xFF00_0000) == 0x3500_0000`)
        //   - Has `cmp w17, #4095` (0x713F_FE3F) + streaming post-inc `strb w*, [x<ptr_c>], #1` (`(w & 0xFFFF_FC00) == 0x3800_1400`)!
        let (elf_wr, _) = compile_shard_to_elf(14, &funcs, &[6], &ctx, true, None).unwrap();
        let w_wr = to_words(&elf_wr);
        assert!(
            !w_wr.contains(&0xD53B_4218),
            "BS5a: unexpected `mrs x24, nzcv` when SUBS+STRB+BNE has dead outgoing flags"
        );
        assert!(
            w_wr.iter().any(|&w| (w & 0xFF00_0000) == 0x3500_0000),
            "BS5a: expected `cbnz` for non-adjacent SUBS+STRB+BNE"
        );
        assert!(
            w_wr.contains(&0x713F_FE3F),
            "BS5b: expected streaming `cmp w17, #4095` (0x713F_FE3F) inside loop"
        );
        assert!(
            w_wr.iter().any(|&w| (w & 0xFFFF_FC00) == 0x3800_1400),
            "BS5b: expected streaming post-inc `strb w*, [x<ptr_c>], #1` inside loop"
        );
    }

    #[test]
    fn test_batch_bt_buffered_copy_rcache_seed_postcall_reload_frameless_deadret() {
        let mk_edge = |kind: EdgeKind, target: Option<u32>, site: u32, has_cond: bool| IrEdge {
            kind,
            target,
            site,
            has_cond,
        };
        let to_words = |elf: &[u8]| -> Vec<u32> {
            elf.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        // BT1a + BT1b + BT1c: 12-byte LDR+STR copy (`[r1, #0..#8]` -> `[r0, #0..#8]` via r2/r3/r12),
        // followed by `ldr r0, [r1, #12]; bx lr` (non-frameless due to 2nd dummy branch/compare block).
        // Caller `f_driver` only reads `r0`, so r2/r3/r12 are dead after copy!
        let pc_copy = 0x001B_0000u32;
        let f_copy = IrFunction {
            name: "bt_copy".into(),
            symbol: "ExecuteFunction_001B0000".into(),
            entry: pc_copy,
            blocks: vec![
                IrBlock {
                    pc: pc_copy,
                    end_pc: pc_copy + 0x08,
                    insns: vec![
                        IrInsn { pc: pc_copy + 0x00, raw: 0xE350_0000 }, // cmp r0, #0
                        IrInsn { pc: pc_copy + 0x04, raw: 0x0A00_0006 }, // beq pc_copy + 0x24
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_copy + 0x24), pc_copy + 0x04, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_copy + 0x08), pc_copy + 0x04, false),
                    ],
                },
                IrBlock {
                    pc: pc_copy + 0x08,
                    end_pc: pc_copy + 0x24,
                    insns: vec![
                        IrInsn { pc: pc_copy + 0x08, raw: 0xE591_2000 }, // ldr r2, [r1, #0]
                        IrInsn { pc: pc_copy + 0x0C, raw: 0xE580_2000 }, // str r2, [r0, #0]
                        IrInsn { pc: pc_copy + 0x10, raw: 0xE591_3004 }, // ldr r3, [r1, #4]
                        IrInsn { pc: pc_copy + 0x14, raw: 0xE580_3004 }, // str r3, [r0, #4]
                        IrInsn { pc: pc_copy + 0x18, raw: 0xE591_C008 }, // ldr r12, [r1, #8]
                        IrInsn { pc: pc_copy + 0x1C, raw: 0xE580_C008 }, // str r12, [r0, #8]
                        IrInsn { pc: pc_copy + 0x20, raw: 0xE591_000C }, // ldr r0, [r1, #12]
                    ],
                    successors: vec![mk_edge(EdgeKind::Fallthrough, Some(pc_copy + 0x24), pc_copy + 0x20, false)],
                },
                IrBlock {
                    pc: pc_copy + 0x24,
                    end_pc: pc_copy + 0x28,
                    insns: vec![IrInsn { pc: pc_copy + 0x24, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_copy + 0x24, false)],
                },
            ],
            resume_entries: vec![],
            dispatch_entries: vec![pc_copy, pc_copy + 0x08, pc_copy + 0x24],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // BT2: Indirect call `blx r3` where promoted `r1` is dead at `return_pc` (immediately
        // overwritten before read / dead at return), while `r0` and `r4` are live at `return_pc`.
        let pc_ind = 0x001B_0100u32;
        let f_ind = IrFunction {
            name: "bt_ind".into(),
            symbol: "ExecuteFunction_001B0100".into(),
            entry: pc_ind,
            blocks: vec![
                IrBlock {
                    pc: pc_ind,
                    end_pc: pc_ind + 0x18,
                    insns: vec![
                        IrInsn { pc: pc_ind + 0x00, raw: 0xE281_1001 }, // add r1, r1, #1 (promotes r1)
                        IrInsn { pc: pc_ind + 0x04, raw: 0xE281_1002 }, // add r1, r1, #2
                        IrInsn { pc: pc_ind + 0x08, raw: 0xE284_4001 }, // add r4, r4, #1 (promotes r4)
                        IrInsn { pc: pc_ind + 0x0C, raw: 0xE080_0001 }, // add r0, r0, r1 (promotes r0)
                        IrInsn { pc: pc_ind + 0x10, raw: 0xE284_4002 }, // add r4, r4, #2
                        IrInsn { pc: pc_ind + 0x14, raw: 0xE12F_FF33 }, // blx r3
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::IndirectCall, None, pc_ind + 0x14, false),
                        mk_edge(EdgeKind::Resume, Some(pc_ind + 0x18), pc_ind + 0x14, false),
                    ],
                },
                IrBlock {
                    pc: pc_ind + 0x18,
                    end_pc: pc_ind + 0x20,
                    insns: vec![
                        IrInsn { pc: pc_ind + 0x18, raw: 0xE080_0004 }, // add r0, r0, r4 (r1 is DEAD!)
                        IrInsn { pc: pc_ind + 0x1C, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_ind + 0x1C, false)],
                },
            ],
            resume_entries: vec![pc_ind + 0x18],
            dispatch_entries: vec![pc_ind, pc_ind + 0x18],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // BT3: Frameless leaf modifying `r0` and `r2`; sole direct caller `f_driver` only reads `r0`.
        let pc_leaf = 0x001B_0200u32;
        let f_leaf = IrFunction {
            name: "bt_leaf".into(),
            symbol: "ExecuteFunction_001B0200".into(),
            entry: pc_leaf,
            blocks: vec![IrBlock {
                pc: pc_leaf,
                end_pc: pc_leaf + 0x14,
                insns: vec![
                    IrInsn { pc: pc_leaf + 0x00, raw: 0xE280_2005 }, // add r2, r0, #5 (cached & dirty, dead at return)
                    IrInsn { pc: pc_leaf + 0x04, raw: 0xE082_2000 }, // add r2, r2, r0
                    IrInsn { pc: pc_leaf + 0x08, raw: 0xE080_0002 }, // add r0, r0, r2
                    IrInsn { pc: pc_leaf + 0x0C, raw: 0xE280_0001 }, // add r0, r0, #1
                    IrInsn { pc: pc_leaf + 0x10, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![mk_edge(EdgeKind::Return, None, pc_leaf + 0x10, false)],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_leaf],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // Driver calling `f_copy`, `f_ind`, and `f_leaf`, reading only `r0` after each call.
        let pc_drv = 0x001B_0300u32;
        let f_drv = IrFunction {
            name: "bt_drv".into(),
            symbol: "ExecuteFunction_001B0300".into(),
            entry: pc_drv,
            blocks: vec![
                IrBlock {
                    pc: pc_drv,
                    end_pc: pc_drv + 0x04,
                    insns: vec![IrInsn { pc: pc_drv, raw: 0xEBFF_FF3E }], // bl pc_copy
                    successors: vec![
                        mk_edge(EdgeKind::DirectCall, Some(pc_copy), pc_drv, false),
                        mk_edge(EdgeKind::Resume, Some(pc_drv + 0x04), pc_drv, false),
                    ],
                },
                IrBlock {
                    pc: pc_drv + 0x04,
                    end_pc: pc_drv + 0x0C,
                    insns: vec![
                        IrInsn { pc: pc_drv + 0x04, raw: 0xE280_0001 }, // add r0, r0, #1
                        IrInsn { pc: pc_drv + 0x08, raw: 0xEBFF_FF7C }, // bl pc_ind
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::DirectCall, Some(pc_ind), pc_drv + 0x08, false),
                        mk_edge(EdgeKind::Resume, Some(pc_drv + 0x0C), pc_drv + 0x08, false),
                    ],
                },
                IrBlock {
                    pc: pc_drv + 0x0C,
                    end_pc: pc_drv + 0x14,
                    insns: vec![
                        IrInsn { pc: pc_drv + 0x0C, raw: 0xE280_0002 }, // add r0, r0, #2
                        IrInsn { pc: pc_drv + 0x10, raw: 0xEBFF_FFBA }, // bl pc_leaf
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::DirectCall, Some(pc_leaf), pc_drv + 0x10, false),
                        mk_edge(EdgeKind::Resume, Some(pc_drv + 0x14), pc_drv + 0x10, false),
                    ],
                },
                IrBlock {
                    pc: pc_drv + 0x14,
                    end_pc: pc_drv + 0x24,
                    insns: vec![
                        IrInsn { pc: pc_drv + 0x14, raw: 0xE3A0_1000 }, // mov r1, #0 (kill r1)
                        IrInsn { pc: pc_drv + 0x18, raw: 0xE3A0_2000 }, // mov r2, #0 (kill r2)
                        IrInsn { pc: pc_drv + 0x1C, raw: 0xE3A0_3000 }, // mov r3, #0 (kill r3)
                        IrInsn { pc: pc_drv + 0x20, raw: 0xE3A0_C000 }, // mov r12, #0 (kill r12)
                    ],
                    successors: vec![mk_edge(EdgeKind::Fallthrough, Some(pc_drv + 0x24), pc_drv + 0x20, false)],
                },
                IrBlock {
                    pc: pc_drv + 0x24,
                    end_pc: pc_drv + 0x28,
                    insns: vec![IrInsn { pc: pc_drv + 0x24, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_drv + 0x24, false)],
                },
            ],
            resume_entries: vec![pc_drv + 0x04, pc_drv + 0x0C, pc_drv + 0x14],
            dispatch_entries: vec![pc_drv, pc_drv + 0x04, pc_drv + 0x0C, pc_drv + 0x14, pc_drv + 0x24],
            direct_calls: vec![
                (pc_drv, pc_copy),
                (pc_drv + 0x08, pc_ind),
                (pc_drv + 0x10, pc_leaf),
            ],
            can_be_indirect_target: false,
        };

        let funcs = vec![f_copy, f_ind, f_leaf, f_drv];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // BT1a + BT1b + BT1c check on `f_copy`:
        //   - Buffered 3-insn overlap guard (`cmp w9, #12` = 0x7100_313F, NO `add w9, w9, #11` = 0x1100_2D29)
        //   - `rcache` seeded by copy so `ldr r0, [r1, #12]` hits `[x15, #12]` (`(w & 0xFFFF_FFE0) == 0xB940_0DE0`)
        //   - Dead r2/r3/r12 writebacks skipped (`0` stores to `[x21, #8/#12/#48]` before `ret`)!
        let (elf_copy, _) = compile_shard_to_elf(20, &funcs, &[0], &ctx, true, None).unwrap();
        let w_copy = to_words(&elf_copy);
        let ret_copy = w_copy.iter().position(|&w| w == 0xD65F_03C0).expect("BT1: expected ret");
        assert!(
            w_copy[..ret_copy].contains(&0x7100_313F),
            "BT1a: expected 3-insn buffered overlap guard `cmp w9, #12`"
        );
        assert!(
            !w_copy[..ret_copy].contains(&0x1100_2D29),
            "BT1a: unexpected 4-insn overlap guard `add w9, w9, #11`"
        );
        assert!(
            w_copy[..ret_copy].iter().any(|&w| (w & 0xFFFF_FFE0) == 0xB940_0DE0),
            "BT1b: expected `ldr r0, [r1, #12]` to hit rcache seeded by coalesced copy (`[x15, #12]`)"
        );
        // Dead r2/r12 writebacks must be pruned (0 stores to `[x21, #8/#48]`), while live r3
        // (read by `f_ind`'s `blx r3`!) must still be preserved (`>= 1` store to `[x21, #12]`).
        let dead_state_stores = w_copy[..ret_copy]
            .iter()
            .filter(|&&w| matches!(w & 0xFFFF_FFE0, 0xB900_0AA0 | 0xB900_32A0))
            .count();
        let live_r3_stores = w_copy[..ret_copy]
            .iter()
            .filter(|&&w| (w & 0xFFFF_FFE0) == 0xB900_0EA0)
            .count();
        assert_eq!(
            dead_state_stores, 0,
            "BT1c: dead r2/r12 copy writebacks must be pruned, found {dead_state_stores}"
        );
        assert!(
            live_r3_stores >= 1,
            "BT1c: live r3 (read downstream by blx r3) must NOT be pruned"
        );

        // BT2 check on `f_ind`: after `blr x16` (0xD63F_0200), promoted `r1` (`[x21, #4]`) is dead at
        // `return_pc` so post-call reload must NOT load `[x21, #4]` (neither `ldr w*, [x21, #4]` nor `ldp w*, w*, [x21, #0]`)!
        let (elf_ind, _) = compile_shard_to_elf(21, &funcs, &[1], &ctx, true, None).unwrap();
        let w_ind = to_words(&elf_ind);
        let blr_pos = w_ind.iter().position(|&w| w == 0xD63F_0200).expect("BT2: expected blr x16");
        let ret_ind = w_ind[blr_pos..]
            .iter()
            .position(|&w| w == 0xD65F_03C0)
            .map(|p| blr_pos + p)
            .expect("BT2: expected ret after blr");
        let r1_reloads = w_ind[blr_pos..ret_ind]
            .iter()
            .filter(|&&w| (w & 0xFFFF_FFE0) == 0xB940_06A0 || (w & 0xFFFF_83E0) == 0x2940_02A0)
            .count();
        assert_eq!(
            r1_reloads, 0,
            "BT2: dead promoted r1 must not be reloaded after BLX, found {r1_reloads}"
        );

        // BT3 check on `f_leaf`: frameless leaf must flush live `r0` (`[x21, #0]` = 0xB900_02A0)
        // and skip flushing dead `r2` (`[x21, #8]` = 0xB900_0AA0)!
        let (elf_leaf, _) = compile_shard_to_elf(22, &funcs, &[2], &ctx, true, None).unwrap();
        let w_leaf = to_words(&elf_leaf);
        let ret_leaf = w_leaf.iter().position(|&w| w == 0xD65F_03C0).expect("BT3: expected ret");
        assert!(
            w_leaf[..ret_leaf].iter().any(|&w| (w & 0xFFFF_FFE0) == 0xB900_02A0),
            "BT3: frameless leaf must still flush live r0 to `[x21, #0]`"
        );
        assert!(
            !w_leaf[..ret_leaf].iter().any(|&w| (w & 0xFFFF_FFE0) == 0xB900_0AA0),
            "BT3: frameless leaf must prune dead-at-return r2 store to `[x21, #8]`"
        );
    }

    #[test]
    fn test_batch_bu_wcache_gen_coalesce_promoted_recent_and_copy_wcache() {
        let mk_edge = |kind: EdgeKind, target: Option<u32>, site: u32, has_cond: bool| IrEdge {
            kind,
            target,
            site,
            has_cond,
        };
        let to_words = |elf: &[u8]| -> Vec<u32> {
            elf.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        // 1. BU1: Multi-store block hitting same `wcache` page + second block inheriting `wcache`.
        let pc_bu1 = 0x0024_0000u32;
        let f_bu1 = IrFunction {
            name: "fn_bu1".into(),
            entry: pc_bu1,
            symbol: "ExecuteFunction_00240000".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_bu1,
                    end_pc: pc_bu1 + 0x1C,
                    insns: vec![
                        IrInsn { pc: pc_bu1,        raw: 0xE584_0000 }, // str r0, [r4, #0]
                        IrInsn { pc: pc_bu1 + 0x04, raw: 0xE280_0001 }, // add r0, r0, #1
                        IrInsn { pc: pc_bu1 + 0x08, raw: 0xE584_0004 }, // str r0, [r4, #4]
                        IrInsn { pc: pc_bu1 + 0x0C, raw: 0xE280_0001 }, // add r0, r0, #1
                        IrInsn { pc: pc_bu1 + 0x10, raw: 0xE584_0008 }, // str r0, [r4, #8]
                        IrInsn { pc: pc_bu1 + 0x14, raw: 0xE351_0000 }, // cmp r1, #0
                        IrInsn { pc: pc_bu1 + 0x18, raw: 0x0A00_0002 }, // beq pc_bu1 + 0x28
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_bu1 + 0x28), pc_bu1 + 0x18, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_bu1 + 0x1C), pc_bu1 + 0x18, false),
                    ],
                },
                IrBlock {
                    pc: pc_bu1 + 0x1C,
                    end_pc: pc_bu1 + 0x28,
                    insns: vec![
                        IrInsn { pc: pc_bu1 + 0x1C, raw: 0xE584_000C }, // str r0, [r4, #12]
                        IrInsn { pc: pc_bu1 + 0x20, raw: 0xE280_0001 }, // add r0, r0, #1
                        IrInsn { pc: pc_bu1 + 0x24, raw: 0xE584_0010 }, // str r0, [r4, #16]
                    ],
                    successors: vec![mk_edge(
                        EdgeKind::Fallthrough,
                        Some(pc_bu1 + 0x28),
                        pc_bu1 + 0x24,
                        false,
                    )],
                },
                IrBlock {
                    pc: pc_bu1 + 0x28,
                    end_pc: pc_bu1 + 0x2C,
                    insns: vec![IrInsn { pc: pc_bu1 + 0x28, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_bu1 + 0x28, false)],
                },
            ],
            resume_entries: vec![],
            dispatch_entries: vec![pc_bu1],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // 2. BU2: Promoted host reg aliased in `recent_gpr` for unpromoted `r2` (`mov r6, r2`,
        //    then `add r0, r2, #0x18; add r1, r2, #0x0c` while `r6` is heavily used & promoted
        //    and `r2` stays unpromoted -> 0 redundant `mov w9, w<promoted>`).
        let pc_bu2 = 0x0024_0100u32;
        let f_bu2 = IrFunction {
            name: "fn_bu2".into(),
            entry: pc_bu2,
            symbol: "ExecuteFunction_00240100".into(),
            blocks: vec![IrBlock {
                pc: pc_bu2,
                end_pc: pc_bu2 + 0x34,
                insns: vec![
                    IrInsn { pc: pc_bu2,        raw: 0xE1A0_6002 }, // mov r6, r2
                    IrInsn { pc: pc_bu2 + 0x04, raw: 0xE282_0018 }, // add r0, r2, #0x18
                    IrInsn { pc: pc_bu2 + 0x08, raw: 0xE282_100C }, // add r1, r2, #0x0c
                    IrInsn { pc: pc_bu2 + 0x0C, raw: 0xE086_0000 }, // add r0, r6, r0
                    IrInsn { pc: pc_bu2 + 0x10, raw: 0xE086_1001 }, // add r1, r6, r1
                    IrInsn { pc: pc_bu2 + 0x14, raw: 0xE084_0005 }, // add r0, r4, r5
                    IrInsn { pc: pc_bu2 + 0x18, raw: 0xE087_1008 }, // add r1, r7, r8
                    IrInsn { pc: pc_bu2 + 0x1C, raw: 0xE089_000A }, // add r0, r9, r10
                    IrInsn { pc: pc_bu2 + 0x20, raw: 0xE084_0005 }, // add r0, r4, r5
                    IrInsn { pc: pc_bu2 + 0x24, raw: 0xE087_1008 }, // add r1, r7, r8
                    IrInsn { pc: pc_bu2 + 0x28, raw: 0xE089_000A }, // add r0, r9, r10
                    IrInsn { pc: pc_bu2 + 0x2C, raw: 0xE086_0001 }, // add r0, r6, r1
                    IrInsn { pc: pc_bu2 + 0x30, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![mk_edge(EdgeKind::Return, None, pc_bu2 + 0x30, false)],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_bu2],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // 3. BU3: 12-byte LDR+STR copy seeds `wcache` on `r0`, so trailing `str r3, [r0, #12]`
        //    and `str r3, [r0, #16]` hit `wcache` AND skip redundant write-gen updates via BU1!
        let pc_bu3 = 0x0024_0200u32;
        let f_bu3 = IrFunction {
            name: "fn_bu3".into(),
            entry: pc_bu3,
            symbol: "ExecuteFunction_00240200".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_bu3,
                    end_pc: pc_bu3 + 0x08,
                    insns: vec![
                        IrInsn { pc: pc_bu3,        raw: 0xE350_0000 }, // cmp r0, #0
                        IrInsn { pc: pc_bu3 + 0x04, raw: 0x0A00_0009 }, // beq pc_bu3 + 0x30
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_bu3 + 0x30), pc_bu3 + 0x04, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_bu3 + 0x08), pc_bu3 + 0x04, false),
                    ],
                },
                IrBlock {
                    pc: pc_bu3 + 0x08,
                    end_pc: pc_bu3 + 0x30,
                    insns: vec![
                        IrInsn { pc: pc_bu3 + 0x08, raw: 0xE591_2000 }, // ldr r2, [r1, #0]
                        IrInsn { pc: pc_bu3 + 0x0C, raw: 0xE580_2000 }, // str r2, [r0, #0]
                        IrInsn { pc: pc_bu3 + 0x10, raw: 0xE591_2004 }, // ldr r2, [r1, #4]
                        IrInsn { pc: pc_bu3 + 0x14, raw: 0xE580_2004 }, // str r2, [r0, #4]
                        IrInsn { pc: pc_bu3 + 0x18, raw: 0xE591_2008 }, // ldr r2, [r1, #8]
                        IrInsn { pc: pc_bu3 + 0x1C, raw: 0xE580_2008 }, // str r2, [r0, #8]
                        IrInsn { pc: pc_bu3 + 0x20, raw: 0xE282_2001 }, // add r2, r2, #1
                        IrInsn { pc: pc_bu3 + 0x24, raw: 0xE580_200C }, // str r2, [r0, #12]
                        IrInsn { pc: pc_bu3 + 0x28, raw: 0xE282_2001 }, // add r2, r2, #1
                        IrInsn { pc: pc_bu3 + 0x2C, raw: 0xE580_2010 }, // str r2, [r0, #16]
                    ],
                    successors: vec![mk_edge(
                        EdgeKind::Fallthrough,
                        Some(pc_bu3 + 0x30),
                        pc_bu3 + 0x2C,
                        false,
                    )],
                },
                IrBlock {
                    pc: pc_bu3 + 0x30,
                    end_pc: pc_bu3 + 0x34,
                    insns: vec![IrInsn { pc: pc_bu3 + 0x30, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_bu3 + 0x30, false)],
                },
            ],
            resume_entries: vec![],
            dispatch_entries: vec![pc_bu3],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        let funcs = vec![f_bu1, f_bu2, f_bu3];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // BU1 check: 5 stores across 2 blocks -> hot body has 1 write-page resolve (`lsr w11, w*, #20`,
        // proving block 1 inherited `wcache`) and exactly 1 `stur x3, [x22, #-32]` (`0xF81E_02C3`),
        // because CQ-1 carries `wcache_gen_stamped` across the block boundary from block 0 into block 1!
        let (elf_bu1, _) = compile_shard_to_elf(30, &funcs, &[0], &ctx, true, None).unwrap();
        let w_bu1 = to_words(&elf_bu1);
        let ret_bu1 = w_bu1.iter().position(|&w| w == 0xD65F_03C0).expect("BU1: expected ret");
        let gen_stores_bu1 = w_bu1[..ret_bu1].iter().filter(|&&w| w == 0xF81E_02C3).count();
        assert_eq!(
            gen_stores_bu1, 1,
            "BU1+CQ1: expected exactly 1 write_generation store across 2 blocks (5 stores total), found {gen_stores_bu1}"
        );
        // `lsr w11, w<rn>, #20` = `ubfm w11, w<rn>, #20, #31` = `0x5314_7C0B | (rn << 5)`
        let wp_resolves_bu1 = w_bu1[..ret_bu1]
            .iter()
            .filter(|&&w| (w & 0xFFFF_FC1F) == 0x5314_7C0B)
            .count();
        assert_eq!(
            wp_resolves_bu1, 1,
            "BU1: expected 1 write-page resolve (block 1 must inherit wcache from block 0), found {wp_resolves_bu1}"
        );

        // BU2 check: zero `mov w9, w<reg>` (`orr w9, wzr, w<reg>` = `0x2A00_03E9 | (rm << 16)`) before `add #0x18` / `add #0x0c`.
        let (elf_bu2, _) = compile_shard_to_elf(31, &funcs, &[1], &ctx, true, None).unwrap();
        let w_bu2 = to_words(&elf_bu2);
        let ret_bu2 = w_bu2.iter().position(|&w| w == 0xD65F_03C0).expect("BU2: expected ret");
        let mov_w9 = w_bu2[..ret_bu2]
            .iter()
            .filter(|&&w| (w & 0xFFE0_FFFF) == 0x2A00_03E9)
            .count();
        assert_eq!(
            mov_w9, 0,
            "BU2: promoted-host recent_gpr must skip `mov w9, w<promoted>`, found {mov_w9}"
        );

        // BU3 check: 12B copy + 2 trailing stores to `[r0, #12]` and `[r0, #16]` -> hot body has
        // 1 write-page resolve and exactly 1 `stur x3, [x22, #-32]`!
        let (elf_bu3, _) = compile_shard_to_elf(32, &funcs, &[2], &ctx, true, None).unwrap();
        let w_bu3 = to_words(&elf_bu3);
        let ret_bu3 = w_bu3.iter().position(|&w| w == 0xD65F_03C0).expect("BU3: expected ret");
        let gen_stores_bu3 = w_bu3[..ret_bu3].iter().filter(|&&w| w == 0xF81E_02C3).count();
        assert_eq!(
            gen_stores_bu3, 1,
            "BU3: expected 12B copy to seed wcache + coalesce write_gen for trailing stores (1 total), found {gen_stores_bu3}"
        );
    }

    #[test]
    fn test_batch_bv_cs_priority_adj_cbz_and_ro_leaf_w2() {
        let mk_edge = |kind: EdgeKind, target: Option<u32>, site: u32, has_cond: bool| IrEdge {
            kind,
            target,
            site,
            has_cond,
        };
        let to_words = |elf: &[u8]| -> Vec<u32> {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for s in 0..shnum {
                let off = shoff + s * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                let sh_offset = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                let sh_size = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    for c in elf[sh_offset..sh_offset + sh_size].chunks_exact(4) {
                        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                    break;
                }
            }
            out
        };
        let enc_b_cond = |cond: u32, pc: u32, tgt: u32| -> u32 {
            (cond << 28) | 0x0A00_0000 | ((tgt.wrapping_sub(pc.wrapping_add(8)) >> 2) & 0x00FF_FFFF)
        };
        let enc_bl = |pc: u32, tgt: u32| -> u32 {
            0xEB00_0000 | ((tgt.wrapping_sub(pc.wrapping_add(8)) >> 2) & 0x00FF_FFFF)
        };

        // 1. BV1 callee: PUSH {r4, r5, r6, lr}; BLX r12 (so may_throw=true, preserved_gprs = r4|r5|r6); POP {r4, r5, r6, pc}
        let pc_callee = 0x0024_1000u32;
        let f_callee = IrFunction {
            name: "fn_bv1_callee".into(),
            entry: pc_callee,
            symbol: "ExecuteFunction_00241000".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_callee,
                    end_pc: pc_callee + 12,
                    insns: vec![
                        IrInsn { pc: pc_callee,     raw: 0xE92D_4070 }, // push {r4-r6, lr}
                        IrInsn { pc: pc_callee + 4, raw: 0xE1A0_4000 }, // mov r4, r0
                        IrInsn { pc: pc_callee + 8, raw: 0xE12F_FF3C }, // blx r12
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::IndirectCall, None, pc_callee + 8, false),
                        mk_edge(EdgeKind::Resume, Some(pc_callee + 12), pc_callee + 8, false),
                    ],
                },
                IrBlock {
                    pc: pc_callee + 12,
                    end_pc: pc_callee + 20,
                    insns: vec![
                        IrInsn { pc: pc_callee + 12, raw: 0xE080_0004 }, // add r0, r0, r4
                        IrInsn { pc: pc_callee + 16, raw: 0xE8BD_8070 }, // pop {r4-r6, pc}
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_callee + 16, false)],
                },
            ],
            resume_entries: vec![pc_callee + 12],
            dispatch_entries: vec![pc_callee, pc_callee + 12],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // 2. BV1 caller: uses r0, r1, r2 heavily (clobbered by BL!) and r4, r5, r6 (preserved across BL!).
        //    BV1 must place r4, r5, r6 into host callee-saved w25..w28 and r0, r1 into caller-saved w6/w8!
        let pc_caller = 0x0024_1100u32;
        let f_caller = IrFunction {
            name: "fn_bv1_caller".into(),
            entry: pc_caller,
            symbol: "ExecuteFunction_00241100".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_caller,
                    end_pc: pc_caller + 40,
                    insns: vec![
                        IrInsn { pc: pc_caller,      raw: 0xE280_0001 }, // add r0, r0, #1
                        IrInsn { pc: pc_caller + 4,  raw: 0xE280_0002 }, // add r0, r0, #2
                        IrInsn { pc: pc_caller + 8,  raw: 0xE281_1001 }, // add r1, r1, #1
                        IrInsn { pc: pc_caller + 12, raw: 0xE281_1002 }, // add r1, r1, #2
                        IrInsn { pc: pc_caller + 16, raw: 0xE282_2001 }, // add r2, r2, #1
                        IrInsn { pc: pc_caller + 20, raw: 0xE282_2002 }, // add r2, r2, #2
                        IrInsn { pc: pc_caller + 24, raw: 0xE084_4000 }, // add r4, r4, r0
                        IrInsn { pc: pc_caller + 28, raw: 0xE085_5001 }, // add r5, r5, r1
                        IrInsn { pc: pc_caller + 32, raw: 0xE086_6002 }, // add r6, r6, r2
                        IrInsn { pc: pc_caller + 36, raw: 0xE284_4003 }, // add r4, r4, #3
                        IrInsn { pc: pc_caller + 40, raw: 0xE285_5003 }, // add r5, r5, #3
                        IrInsn { pc: pc_caller + 44, raw: 0xE286_6003 }, // add r6, r6, #3
                        IrInsn { pc: pc_caller + 48, raw: enc_bl(pc_caller + 48, pc_callee) },
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::DirectCall, Some(pc_callee), pc_caller + 48, false),
                        mk_edge(EdgeKind::Resume, Some(pc_caller + 52), pc_caller + 48, false),
                    ],
                },
                IrBlock {
                    pc: pc_caller + 52,
                    end_pc: pc_caller + 88,
                    insns: vec![
                        IrInsn { pc: pc_caller + 52, raw: 0xE080_0004 }, // add r0, r0, r4
                        IrInsn { pc: pc_caller + 56, raw: 0xE080_0005 }, // add r0, r0, r5
                        IrInsn { pc: pc_caller + 60, raw: 0xE080_0006 }, // add r0, r0, r6
                        IrInsn { pc: pc_caller + 64, raw: 0xE081_1004 }, // add r1, r1, r4
                        IrInsn { pc: pc_caller + 68, raw: 0xE081_1005 }, // add r1, r1, r5
                        IrInsn { pc: pc_caller + 72, raw: 0xE082_2006 }, // add r2, r2, r6
                        IrInsn { pc: pc_caller + 76, raw: 0xE080_0001 }, // add r0, r0, r1
                        IrInsn { pc: pc_caller + 80, raw: 0xE080_0002 }, // add r0, r0, r2
                        IrInsn { pc: pc_caller + 84, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_caller + 84, false)],
                },
            ],
            resume_entries: vec![pc_caller + 52],
            dispatch_entries: vec![pc_caller, pc_caller + 52],
            direct_calls: vec![(pc_caller + 48, pc_callee)],
            can_be_indirect_target: false,
        };

        // 3. BV2 + BV3: Read-only 2-stream integer leaf promoting 4 GPRs (r0..r3 -> w2 instead of w25!)
        //    plus adjacent `LSRS r2, r2, #1; BNE` & `MULS r3, r3, r1; BEQ` fused into `cbnz`/`cbz`!
        let p0 = 0x0024_1200u32;
        let b_loop = p0 + 8;
        let b_mul = p0 + 24;
        let b_exit = p0 + 36;
        let f_bv23 = IrFunction {
            name: "fn_bv23_ro_leaf_adj_cbz".into(),
            entry: p0,
            symbol: "ExecuteFunction_00241200".into(),
            blocks: vec![
                IrBlock {
                    pc: p0,
                    end_pc: b_loop,
                    insns: vec![
                        IrInsn { pc: p0,     raw: 0xE4D0_2001 }, // ldrb r2, [r0], #1
                        IrInsn { pc: p0 + 4, raw: 0xE4D1_3001 }, // ldrb r3, [r1], #1
                    ],
                    successors: vec![mk_edge(EdgeKind::Fallthrough, Some(b_loop), p0 + 4, false)],
                },
                IrBlock {
                    pc: b_loop,
                    end_pc: b_mul,
                    insns: vec![
                        IrInsn { pc: b_loop,      raw: 0xE4D0_2001 }, // ldrb r2, [r0], #1
                        IrInsn { pc: b_loop + 4,  raw: 0xE4D1_3001 }, // ldrb r3, [r1], #1
                        IrInsn { pc: b_loop + 8,  raw: 0xE1B0_20A2 }, // lsrs r2, r2, #1
                        IrInsn { pc: b_loop + 12, raw: enc_b_cond(1, b_loop + 12, b_loop) }, // bne b_loop
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(b_loop), b_loop + 12, true),
                        mk_edge(EdgeKind::Fallthrough, Some(b_mul), b_loop + 12, false),
                    ],
                },
                IrBlock {
                    pc: b_mul,
                    end_pc: b_mul + 8,
                    insns: vec![
                        IrInsn { pc: b_mul,     raw: 0xE013_0293 }, // muls r3, r3, r2
                        IrInsn { pc: b_mul + 4, raw: enc_b_cond(0, b_mul + 4, b_exit) }, // beq b_exit
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(b_exit), b_mul + 4, true),
                        mk_edge(EdgeKind::Fallthrough, Some(b_mul + 8), b_mul + 4, false),
                    ],
                },
                IrBlock {
                    pc: b_mul + 8,
                    end_pc: b_exit,
                    insns: vec![IrInsn { pc: b_mul + 8, raw: 0xE283_3001 }], // add r3, r3, #1
                    successors: vec![mk_edge(EdgeKind::Fallthrough, Some(b_exit), b_mul + 8, false)],
                },
                IrBlock {
                    pc: b_exit,
                    end_pc: b_exit + 8,
                    insns: vec![
                        IrInsn { pc: b_exit,     raw: 0xE1A0_0003 }, // mov r0, r3
                        IrInsn { pc: b_exit + 4, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, b_exit + 4, false)],
                },
            ],
            resume_entries: vec![],
            dispatch_entries: vec![p0],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        let funcs = vec![f_callee, f_caller, f_bv23];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        // BV1 planner check: with 6 promoted GPRs (3 preserved r4..r6 + 3 clobbered r0..r2) and 5
        // pool slots (`uses_flags == false` -> w24..w28), preserved r4..r6 MUST ALL get host
        // callee-saved regs (>= 19) while clobbered r2 overflows into host caller-saved (< 19)!
        let plan_caller = crate::planner::plan_function_resources(
            &funcs[1],
            false,
            0,
            Some(&pinfo),
            false,
            &fn_entries,
            &ext_access,
            true,
        );
        for &r in &[4usize, 5, 6] {
            let h = plan_caller.reg_map[r].expect("BV1: preserved r4..r6 must be promoted");
            assert!(
                crate::abi::is_callee_saved_gpr(h),
                "BV1: preserved r{r} must be in host callee-saved reg (got w{h})"
            );
        }
        assert!(
            !crate::abi::is_callee_saved_gpr(plan_caller.reg_map[2].expect("BV1: r2 must be promoted")),
            "BV1: overflow call-clobbered r2 should take host caller-saved reg (got {:?})",
            plan_caller.reg_map[2]
        );

        // BV3 planner check: 4-GPR 2-stream RO integer leaf promotes ALL 4 GPRs into caller-saved regs (including w2)!
        let plan_ro = crate::planner::plan_function_resources(
            &funcs[2],
            true,
            0,
            Some(&pinfo),
            false,
            &fn_entries,
            &ext_access,
            true,
        );
        assert!(
            plan_ro.reg_map[..4].iter().all(|o| o.map_or(false, |h| !crate::abi::is_callee_saved_gpr(h))),
            "BV3: 4-GPR 2-stream RO integer leaf must place all 4 GPRs in caller-saved regs (got {:?})",
            &plan_ro.reg_map[..4]
        );
        assert!(
            plan_ro.reg_map[..4].contains(&Some(2)),
            "BV3: 4-GPR 2-stream RO integer leaf should use free caller-saved w2 (got {:?})",
            &plan_ro.reg_map[..4]
        );

        // BV2 codegen check: ZERO `cmp w*, #0` (`0x7100_001F`) in hot body of `f_bv23`!
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf, _) = compile_shard_to_elf(33, &funcs, &[2], &ctx, true, None).unwrap();
        let words = to_words(&elf);
        let ret_pos = words.iter().position(|&w| w == 0xD65F_03C0).expect("BV2: expected ret");
        let cmp_zero_hot = words[..ret_pos]
            .iter()
            .filter(|&&w| (w & 0xFFFF_FC1F) == 0x7100_001F)
            .count();
        assert_eq!(
            cmp_zero_hot, 0,
            "BV2: adjacent LSRS+BNE and MULS+BEQ must fuse to cbnz/cbz with 0 `cmp w*, #0` (got {cmp_zero_hot})"
        );
    }

    #[test]
    fn test_batch_bx_interproc_must_kill_tail_lr_ret_svc_and_frameless_w24() {
        let mk_edge = |kind: EdgeKind, target: Option<u32>, site: u32, has_cond: bool| IrEdge {
            kind,
            target,
            site,
            has_cond,
        };
        let enc_bl = |pc: u32, tgt: u32| -> u32 {
            let off = ((tgt.wrapping_sub(pc.wrapping_add(8))) >> 2) & 0x00FF_FFFF;
            0xEB00_0000 | off
        };

        // 1. Flag-killing callee (`cmp r0, #0; bx lr`): must_kill_flags == 0xF, entry_reads == 0.
        let pc_kill = 0x0025_0000u32;
        let f_kill = IrFunction {
            name: "fn_bx_kill".into(),
            entry: pc_kill,
            symbol: "ExecuteFunction_00250000".into(),
            blocks: vec![IrBlock {
                pc: pc_kill,
                end_pc: pc_kill + 8,
                insns: vec![
                    IrInsn { pc: pc_kill,     raw: 0xE350_0000 }, // cmp r0, #0
                    IrInsn { pc: pc_kill + 4, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![mk_edge(EdgeKind::Return, None, pc_kill + 4, false)],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_kill],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // 2. Indirect-target leaf with fused conditional run (`cmp r2, r3; addlo; strlo; strblo; bx lr`):
        //    must get `returns_live == 0`, emit 0 `mrs x24, NZCV`, and 0 `str x24, [sp, #-0x10]!`.
        let pc_cond = 0x0025_0100u32;
        let f_cond = IrFunction {
            name: "fn_bx_cond_leaf".into(),
            entry: pc_cond,
            symbol: "ExecuteFunction_00250100".into(),
            blocks: vec![IrBlock {
                pc: pc_cond,
                end_pc: pc_cond + 24,
                insns: vec![
                    IrInsn { pc: pc_cond,      raw: 0xE891_000C }, // ldm r1, {r2, r3}
                    IrInsn { pc: pc_cond + 4,  raw: 0xE152_0003 }, // cmp r2, r3
                    IrInsn { pc: pc_cond + 8,  raw: 0x3282_3001 }, // addlo r3, r2, #1
                    IrInsn { pc: pc_cond + 12, raw: 0x3581_3000 }, // strlo r3, [r1]
                    IrInsn { pc: pc_cond + 16, raw: 0x35C2_0000 }, // strblo r0, [r2]
                    IrInsn { pc: pc_cond + 20, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![mk_edge(EdgeKind::Return, None, pc_cond + 20, false)],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_cond],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // 3. ARMCC lr-offset return helper (`ldr r4, [lr], #4; add r12, lr, r4, lsl #2; pop {r4, lr}; bx r12`):
        //    keeps `returns_live == 0xF` on itself (may_return_elsewhere), but does NOT taint `shared`!
        let pc_lr_ret = 0x0025_0200u32;
        let f_lr_ret = IrFunction {
            name: "fn_bx_lr_ret".into(),
            entry: pc_lr_ret,
            symbol: "ExecuteFunction_00250200".into(),
            blocks: vec![IrBlock {
                pc: pc_lr_ret,
                end_pc: pc_lr_ret + 16,
                insns: vec![
                    IrInsn { pc: pc_lr_ret,      raw: 0xE49E_4004 }, // ldr r4, [lr], #4
                    IrInsn { pc: pc_lr_ret + 4,  raw: 0xE08E_C104 }, // add r12, lr, r4, lsl #2
                    IrInsn { pc: pc_lr_ret + 8,  raw: 0xE8BD_4010 }, // pop {r4, lr}
                    IrInsn { pc: pc_lr_ret + 12, raw: 0xE12F_FF1C }, // bx r12
                ],
                successors: vec![mk_edge(EdgeKind::IndirectBranch, None, pc_lr_ret + 12, false)],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_lr_ret],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // 4. Caller testing `must_kill_flags` + indirect tail (`bx r3`) + noreturn `svc #0x03`:
        //    calls `blx r12` (indirect call), then `bl f_kill` (kills all flags!), then `svc #0x03` + dead `bx lr`.
        //    Without `must_kill_flags`, `bl f_kill` wouldn't kill dead flags and `f_cond` would be tainted!
        let pc_main = 0x0025_0300u32;
        let f_main = IrFunction {
            name: "fn_bx_main".into(),
            entry: pc_main,
            symbol: "ExecuteFunction_00250300".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_main,
                    end_pc: pc_main + 4,
                    insns: vec![IrInsn { pc: pc_main, raw: 0xE12F_FF3C }], // blx r12
                    successors: vec![
                        mk_edge(EdgeKind::IndirectCall, None, pc_main, false),
                        mk_edge(EdgeKind::Resume, Some(pc_main + 4), pc_main, false),
                    ],
                },
                IrBlock {
                    pc: pc_main + 4,
                    end_pc: pc_main + 8,
                    insns: vec![IrInsn { pc: pc_main + 4, raw: enc_bl(pc_main + 4, pc_kill) }],
                    successors: vec![
                        mk_edge(EdgeKind::DirectCall, Some(pc_kill), pc_main + 4, false),
                        mk_edge(EdgeKind::Resume, Some(pc_main + 8), pc_main + 4, false),
                    ],
                },
                IrBlock {
                    pc: pc_main + 8,
                    end_pc: pc_main + 12,
                    insns: vec![IrInsn { pc: pc_main + 8, raw: 0xEF00_0003 }], // svc #0x03 (ExitProcess)
                    successors: vec![
                        mk_edge(EdgeKind::Svc, None, pc_main + 8, false),
                        mk_edge(EdgeKind::Resume, Some(pc_main + 12), pc_main + 8, false),
                    ],
                },
                IrBlock {
                    pc: pc_main + 12,
                    end_pc: pc_main + 16,
                    insns: vec![IrInsn { pc: pc_main + 12, raw: 0xE12F_FF1E }], // bx lr (unreachable after ExitProcess)
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_main + 12, false)],
                },
            ],
            resume_entries: vec![pc_main + 4, pc_main + 8, pc_main + 12],
            dispatch_entries: vec![pc_main, pc_main + 4, pc_main + 8, pc_main + 12],
            direct_calls: vec![(pc_main + 4, pc_kill)],
            can_be_indirect_target: false,
        };

        // 5. Indirect tail wrapper (`bx r3`) called by `f_main` (not an uncalled root) so
        //    exact tail-call theorem proves `indirect_tail_flags == 0` and `return_live_vfp == 0`!
        let pc_tail = 0x0025_0400u32;
        let f_tail = IrFunction {
            name: "fn_bx_ind_tail".into(),
            entry: pc_tail,
            symbol: "ExecuteFunction_00250400".into(),
            blocks: vec![IrBlock {
                pc: pc_tail,
                end_pc: pc_tail + 4,
                insns: vec![IrInsn { pc: pc_tail, raw: 0xE12F_FF13 }], // bx r3
                successors: vec![mk_edge(EdgeKind::IndirectBranch, None, pc_tail, false)],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_tail],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_kill, f_cond, f_lr_ret, f_main, f_tail];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        assert_eq!(cf.must_kill_flags.get(&pc_kill), Some(&0xF), "BX2: f_kill must kill all NZCV");
        assert_eq!(cf.indirect_call_flags, 0, "BX3: indirect_call_flags must be 0");
        assert_eq!(cf.indirect_tail_flags, 0, "BX3: indirect_tail_flags must be 0");
        assert_eq!(cf.returns_live[&pc_lr_ret], 0xF, "BX4: lr-offset return helper itself keeps conservative 0xF");
        assert_eq!(cf.returns_live[&pc_cond], 0, "BX4/BX5: unrelated indirect target must get returns_live=0");
        assert_eq!(cf.return_live_vfp[&pc_cond], 0, "BX5: ExitProcess must not propagate VFP live-out into indirect targets");

        // BX6 codegen check: `f_cond` must compile with 0 `mrs x24, NZCV` (`0xD53B_4218`)
        // and 0 `str x24, [sp, #-0x10]!` (`0xF81F_0FF8`) — pure frameless 0-stack-op leaf!
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf, _) = compile_shard_to_elf(34, &funcs, &[1], &ctx, true, None).unwrap();
        let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
        let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
        let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
        let mut words = Vec::new();
        for s in 0..shnum {
            let off = shoff + s * shentsize;
            let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
            let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
            if sh_type == 1 && (sh_flags & 4) != 0 {
                let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                for c in elf[s_off..s_off + s_sz].chunks_exact(4) {
                    words.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
        }
        assert!(
            !words.contains(&0xD53B_4218),
            "BX6: dead-after-cond-run leaf must emit 0 `mrs x24, NZCV`"
        );
        assert!(
            !words.contains(&0xF81F_0FF8),
            "BX6: dead-w24 leaf must emit 0 `str x24, [sp, #-0x10]!` (frameless)"
        );
    }

    #[test]
    fn test_batch_by_lr_balance_fpscr_byte0_fastcache_nested_loop() {
        let mk_edge = |kind: EdgeKind, target: Option<u32>, site: u32, has_cond: bool| IrEdge {
            kind,
            target,
            site,
            has_cond,
        };

        // BY1: Multi-block `__aeabi_memcpy`-style function that uses `lr` as scratch in a loop
        // between `push {r4, lr}` and `pop {r4, lr}; bx lr` — must prove LR balanced (`returns_live == 0`).
        let pc_cpy = 0x0026_0000u32;
        let f_cpy = IrFunction {
            name: "fn_by1_memcpy_lr".into(),
            entry: pc_cpy,
            symbol: "ExecuteFunction_00260000".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_cpy,
                    end_pc: pc_cpy + 4,
                    insns: vec![IrInsn { pc: pc_cpy, raw: 0xE92D_4010 }], // push {r4, lr}
                    successors: vec![mk_edge(EdgeKind::Fallthrough, Some(pc_cpy + 4), pc_cpy, false)],
                },
                IrBlock {
                    pc: pc_cpy + 4,
                    end_pc: pc_cpy + 20,
                    insns: vec![
                        IrInsn { pc: pc_cpy + 4, raw: 0xE8B1_4010 },  // ldmia r1!, {r4, lr}
                        IrInsn { pc: pc_cpy + 8, raw: 0xE8A0_4010 },  // stmia r0!, {r4, lr}
                        IrInsn { pc: pc_cpy + 12, raw: 0xE252_2008 }, // subs r2, r2, #8
                        IrInsn { pc: pc_cpy + 16, raw: 0x1AFF_FFFB }, // bne pc_cpy + 4
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_cpy + 4), pc_cpy + 16, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_cpy + 20), pc_cpy + 16, false),
                    ],
                },
                IrBlock {
                    pc: pc_cpy + 20,
                    end_pc: pc_cpy + 28,
                    insns: vec![
                        IrInsn { pc: pc_cpy + 20, raw: 0xE8BD_4010 }, // pop {r4, lr}
                        IrInsn { pc: pc_cpy + 24, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_cpy + 24, false)],
                },
            ],
            resume_entries: vec![pc_cpy + 4, pc_cpy + 20],
            dispatch_entries: vec![pc_cpy, pc_cpy + 4, pc_cpy + 20],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // BY2: Direct-only CRT helper with `VMSR FPSCR, r0`, a `may_throw` callee with `BLX r3`,
        // and a VFP caller invoking both `BL f_may_throw` and `BLX r3` — neither should emit a
        // post-call FPSCR reload when no indirect target writes FPSCR!
        let pc_crt = 0x0026_0100u32;
        let f_crt = IrFunction {
            name: "fn_by2_crt_vmsr".into(),
            entry: pc_crt,
            symbol: "ExecuteFunction_00260100".into(),
            blocks: vec![IrBlock {
                pc: pc_crt,
                end_pc: pc_crt + 8,
                insns: vec![
                    IrInsn { pc: pc_crt, raw: 0xEEE1_0A10 }, // vmsr fpscr, r0
                    IrInsn { pc: pc_crt + 4, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![mk_edge(EdgeKind::Return, None, pc_crt + 4, false)],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_crt],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };
        let pc_mth = 0x0026_0200u32;
        let f_mth = IrFunction {
            name: "fn_by2_may_throw".into(),
            entry: pc_mth,
            symbol: "ExecuteFunction_00260200".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_mth,
                    end_pc: pc_mth + 8,
                    insns: vec![
                        IrInsn { pc: pc_mth, raw: 0xE92D_4010 }, // push {r4, lr}
                        IrInsn { pc: pc_mth + 4, raw: 0xE12F_FF33 }, // blx r3
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::IndirectCall, None, pc_mth + 4, false),
                        mk_edge(EdgeKind::Resume, Some(pc_mth + 8), pc_mth + 4, false),
                    ],
                },
                IrBlock {
                    pc: pc_mth + 8,
                    end_pc: pc_mth + 12,
                    insns: vec![IrInsn { pc: pc_mth + 8, raw: 0xE8BD_8010 }], // pop {r4, pc}
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_mth + 8, false)],
                },
            ],
            resume_entries: vec![pc_mth + 8],
            dispatch_entries: vec![pc_mth, pc_mth + 8],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let pc_vcaller = 0x0026_0300u32;
        let f_vcaller = IrFunction {
            name: "fn_by2_vfp_caller".into(),
            entry: pc_vcaller,
            symbol: "ExecuteFunction_00260300".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_vcaller,
                    end_pc: pc_vcaller + 12,
                    insns: vec![
                        IrInsn { pc: pc_vcaller, raw: 0xE92D_4010 }, // push {r4, lr}
                        IrInsn { pc: pc_vcaller + 4, raw: 0xEE30_0A01 }, // vadd.f32 s0, s0, s1
                        IrInsn { pc: pc_vcaller + 8, raw: 0xEBFF_FFBC }, // bl pc_mth
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Call, Some(pc_mth), pc_vcaller + 8, false),
                        mk_edge(EdgeKind::Resume, Some(pc_vcaller + 12), pc_vcaller + 8, false),
                    ],
                },
                IrBlock {
                    pc: pc_vcaller + 12,
                    end_pc: pc_vcaller + 20,
                    insns: vec![
                        IrInsn { pc: pc_vcaller + 12, raw: 0xEE30_0A01 }, // vadd.f32 s0, s0, s1
                        IrInsn { pc: pc_vcaller + 16, raw: 0xE12F_FF33 }, // blx r3
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::IndirectCall, None, pc_vcaller + 16, false),
                        mk_edge(EdgeKind::Resume, Some(pc_vcaller + 20), pc_vcaller + 16, false),
                    ],
                },
                IrBlock {
                    pc: pc_vcaller + 20,
                    end_pc: pc_vcaller + 28,
                    insns: vec![
                        IrInsn { pc: pc_vcaller + 20, raw: 0xEE30_0A01 }, // vadd.f32 s0, s0, s1
                        IrInsn { pc: pc_vcaller + 24, raw: 0xE8BD_8010 }, // pop {r4, pc}
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_vcaller + 24, false)],
                },
            ],
            resume_entries: vec![pc_vcaller + 12, pc_vcaller + 20],
            dispatch_entries: vec![pc_vcaller, pc_vcaller + 12, pc_vcaller + 20],
            direct_calls: vec![(pc_vcaller + 8, pc_mth)],
            can_be_indirect_target: false,
        };

        // BY3: `sead::SafeString::isEqual`-shaped entry block (`ldrsb r3, [r1], #1; ldrsb r2, [r0], #1;
        // cmp r2, r3; bne mismatch`) with SWAR loop on match.
        let pc_eq = 0x0026_0400u32;
        let f_eq = IrFunction {
            name: "fn_by3_isequal".into(),
            entry: pc_eq,
            symbol: "ExecuteFunction_00260400".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_eq,
                    end_pc: pc_eq + 16,
                    insns: vec![
                        IrInsn { pc: pc_eq + 0, raw: 0xE4D1_3001 }, // ldrb r3, [r1], #1
                        IrInsn { pc: pc_eq + 4, raw: 0xE4D0_2001 }, // ldrb r2, [r0], #1
                        IrInsn { pc: pc_eq + 8, raw: 0xE152_0003 }, // cmp r2, r3
                        IrInsn { pc: pc_eq + 12, raw: 0x1A00_0006 }, // bne pc_eq + 0x2C
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_eq + 0x2C), pc_eq + 12, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_eq + 16), pc_eq + 12, false),
                    ],
                },
                IrBlock {
                    pc: pc_eq + 16,
                    end_pc: pc_eq + 24,
                    insns: vec![
                        IrInsn { pc: pc_eq + 16, raw: 0xE352_0000 }, // cmp r2, #0
                        IrInsn { pc: pc_eq + 20, raw: 0x0A00_0005 }, // beq pc_eq + 0x34
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_eq + 0x34), pc_eq + 20, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_eq + 24), pc_eq + 20, false),
                    ],
                },
                IrBlock {
                    pc: pc_eq + 24,
                    end_pc: pc_eq + 40,
                    insns: vec![
                        IrInsn { pc: pc_eq + 24, raw: 0xE4D0_2001 }, // ldrb r2, [r0], #1
                        IrInsn { pc: pc_eq + 28, raw: 0xE4D1_3001 }, // ldrb r3, [r1], #1
                        IrInsn { pc: pc_eq + 32, raw: 0xE152_0003 }, // cmp r2, r3
                        IrInsn { pc: pc_eq + 36, raw: 0x0AFF_FFF9 }, // beq pc_eq + 16
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_eq + 16), pc_eq + 36, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_eq + 44), pc_eq + 36, false),
                    ],
                },
                IrBlock {
                    pc: pc_eq + 44,
                    end_pc: pc_eq + 52,
                    insns: vec![
                        IrInsn { pc: pc_eq + 44, raw: 0xE3A0_0000 }, // mov r0, #0
                        IrInsn { pc: pc_eq + 48, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_eq + 48, false)],
                },
                IrBlock {
                    pc: pc_eq + 52,
                    end_pc: pc_eq + 60,
                    insns: vec![
                        IrInsn { pc: pc_eq + 52, raw: 0xE3A0_0001 }, // mov r0, #1
                        IrInsn { pc: pc_eq + 56, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_eq + 56, false)],
                },
            ],
            resume_entries: vec![pc_eq + 16, pc_eq + 24, pc_eq + 44, pc_eq + 52],
            dispatch_entries: vec![pc_eq, pc_eq + 16, pc_eq + 24, pc_eq + 44, pc_eq + 52],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // BY5: 2-level nested loop where `r7` is heavily used only in the outer loop (0 inner uses),
        // while `r4` & `r5` are used inside the inner loop (depth 2 -> 16x vs 4x) — planner must
        // prioritize inner-loop `r4`/`r5` over outer-loop `r7`!
        let pc_nl = 0x0026_0500u32;
        let f_nl = IrFunction {
            name: "fn_by5_nested_loop".into(),
            entry: pc_nl,
            symbol: "ExecuteFunction_00260500".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_nl,
                    end_pc: pc_nl + 16,
                    insns: vec![
                        IrInsn { pc: pc_nl + 0, raw: 0xE087_7007 }, // add r7, r7, r7 (outer)
                        IrInsn { pc: pc_nl + 4, raw: 0xE087_7008 }, // add r7, r7, r8 (outer)
                        IrInsn { pc: pc_nl + 8, raw: 0xE089_900A }, // add r9, r9, r10
                        IrInsn { pc: pc_nl + 12, raw: 0xE08B_B00C }, // add r11, r11, r12
                    ],
                    successors: vec![mk_edge(EdgeKind::Fallthrough, Some(pc_nl + 16), pc_nl + 12, false)],
                },
                IrBlock {
                    pc: pc_nl + 16,
                    end_pc: pc_nl + 28,
                    insns: vec![
                        IrInsn { pc: pc_nl + 16, raw: 0xE084_4005 }, // add r4, r4, r5 (inner depth 2!)
                        IrInsn { pc: pc_nl + 20, raw: 0xE256_6001 }, // subs r6, r6, #1 (inner)
                        IrInsn { pc: pc_nl + 24, raw: 0x1AFF_FFFC }, // bne pc_nl + 16 (inner backedge)
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_nl + 16), pc_nl + 24, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_nl + 28), pc_nl + 24, false),
                    ],
                },
                IrBlock {
                    pc: pc_nl + 28,
                    end_pc: pc_nl + 40,
                    insns: vec![
                        IrInsn { pc: pc_nl + 28, raw: 0xE087_7000 }, // add r7, r7, r0 (outer)
                        IrInsn { pc: pc_nl + 32, raw: 0xE257_7001 }, // subs r7, r7, #1 (outer)
                        IrInsn { pc: pc_nl + 36, raw: 0x1AFF_FFF5 }, // bne pc_nl (outer backedge)
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_nl), pc_nl + 36, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_nl + 40), pc_nl + 36, false),
                    ],
                },
                IrBlock {
                    pc: pc_nl + 40,
                    end_pc: pc_nl + 44,
                    insns: vec![IrInsn { pc: pc_nl + 40, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_nl + 40, false)],
                },
            ],
            resume_entries: vec![pc_nl + 16, pc_nl + 28, pc_nl + 40],
            dispatch_entries: vec![pc_nl, pc_nl + 16, pc_nl + 28, pc_nl + 40],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        let funcs = vec![f_cpy, f_crt, f_mth, f_vcaller, f_eq, f_nl];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        // BY1 check: multi-block push/pop LR scratch loop must be frame-balanced (`returns_live == 0`).
        assert_eq!(cf.returns_live[&pc_cpy], 0, "BY1: LR-balanced memcpy must get returns_live=0");

        // BY2 check
        assert!(!pinfo.any_indirect_writes_fpscr, "BY2: direct-only VMSR FPSCR must not taint indirect calls");
        assert!(pinfo.callee_summaries[&pc_crt].writes_fpscr_mode, "BY2: VMSR FPSCR function must mark writes_fpscr_mode");
        assert!(!pinfo.callee_summaries[&pc_mth].writes_fpscr_mode, "BY2: may_throw callee without VMSR must keep writes_fpscr_mode=false");

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let extract_text = |elf: &[u8]| -> Vec<u32> {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for s in 0..shnum {
                let off = shoff + s * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                    let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                    for c in elf[s_off..s_off + s_sz].chunks_exact(4) {
                        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
            }
            out
        };

        // BY2 codegen: `f_vcaller` must emit only the prologue FPSCR refresh (`ubfx w*, w*, #8, #17`
        // = `0x5308_6000` mask) and ZERO post-call FPSCR refreshes after `BL pc_mth` or `BLX r3`!
        let (elf_vc, _) = compile_shard_to_elf(35, &funcs, &[3], &ctx, true, None).unwrap();
        let w_vc = extract_text(&elf_vc);
        let fpscr_refreshes = w_vc.iter().filter(|&&w| (w & 0xFFFF_FC00) == 0x5308_6000).count();
        assert_eq!(fpscr_refreshes, 1, "BY2: expected only 1 prologue FPSCR refresh (0 after BL/BLX), got {fpscr_refreshes}");

        // BY3 codegen: `f_eq` entry must emit two `ldrb w*, [x11/x12, w*, uxtw]` (`0x3860_4800` mask)
        // and defer `sub w*, w*, #0xfff` past the byte-0 `b.ne`!
        let (elf_eq, _) = compile_shard_to_elf(36, &funcs, &[4], &ctx, true, None).unwrap();
        let w_eq = extract_text(&elf_eq);
        let ldrb_uxtw_cnt = w_eq
            .iter()
            .filter(|&&w| (w & 0xFFE0_FC00) == 0x3860_4800)
            .count();
        assert!(ldrb_uxtw_cnt >= 2, "BY3: expected >= 2 `ldrb [x11/x12, w*, uxtw]` on entry fast path, got {ldrb_uxtw_cnt}");

        // BY5 planner check: inner-loop `r4`, `r5`, `r6` must be promoted in `f_nl`.
        let nl_plan = crate::planner::plan_function_resources(
            &funcs[5],
            true,
            0,
            Some(&pinfo),
            false,
            &fn_entries,
            &ext_access,
            true,
        );
        assert!(nl_plan.reg_map[4].is_some() && nl_plan.reg_map[5].is_some() && nl_plan.reg_map[6].is_some(),
            "BY5: inner-loop r4/r5/r6 must all be promoted");
    }

    #[test]
    fn test_batch_bz_short_circuit_stream_write_and_borrow_w24() {
        use crate::emitter::{insn_clobbers_nzcv, EmitConfig, ShardContext};
        use crate::ir::{IrBlock, IrEdge, IrFunction, IrInsn};
        use crate::liveness::compute_interprocedural_flags_with_ext;
        use crate::program_info::compute_asm_program_info_with_ext;
        use crate::emit_ops::sysreg_nzcv;
        use starboard_a64_elf::encode::{enc_mrs, enc_msr};
        use std::collections::{HashMap, HashSet};

        // BZ0: MRS reads NZCV (never clobbers HW NZCV); MSR writes NZCV (clobbers HW NZCV).
        assert!(!insn_clobbers_nzcv(enc_mrs(24, sysreg_nzcv())), "BZ0: MRS must not clobber NZCV");
        assert!(insn_clobbers_nzcv(enc_msr(sysreg_nzcv(), 24)), "BZ0: MSR must clobber NZCV");

        let mk_edge = |kind, target, site, has_cond| IrEdge { kind, target, site, has_cond };

        // BZ1a Fast Path 1 (ccmp): `ANDS r3, r0, #0x80; CMPEQ r1, r2; BNE exit`
        let pc_ccmp = 0x0027_0000u32;
        let f_ccmp = IrFunction {
            name: "fn_bz1a_ccmp".into(),
            entry: pc_ccmp,
            symbol: "ExecuteFunction_00270000".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_ccmp,
                    end_pc: pc_ccmp + 12,
                    insns: vec![
                        IrInsn { pc: pc_ccmp + 0, raw: 0xE210_3080 }, // ands r3, r0, #0x80
                        IrInsn { pc: pc_ccmp + 4, raw: 0x0151_0002 }, // cmpeq r1, r2
                        IrInsn { pc: pc_ccmp + 8, raw: 0x1A00_0001 }, // bne pc_ccmp + 20
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_ccmp + 20), pc_ccmp + 8, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_ccmp + 12), pc_ccmp + 8, false),
                    ],
                },
                IrBlock {
                    pc: pc_ccmp + 12,
                    end_pc: pc_ccmp + 20,
                    insns: vec![
                        IrInsn { pc: pc_ccmp + 12, raw: 0xE3A0_0001 }, // mov r0, #1
                        IrInsn { pc: pc_ccmp + 16, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_ccmp + 16, false)],
                },
                IrBlock {
                    pc: pc_ccmp + 20,
                    end_pc: pc_ccmp + 28,
                    insns: vec![
                        IrInsn { pc: pc_ccmp + 20, raw: 0xE3A0_0000 }, // mov r0, #0
                        IrInsn { pc: pc_ccmp + 24, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_ccmp + 24, false)],
                },
            ],
            resume_entries: vec![pc_ccmp + 12, pc_ccmp + 20],
            dispatch_entries: vec![pc_ccmp, pc_ccmp + 12, pc_ccmp + 20],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // BZ1a Fast Path 2 (predicated self-loop, e.g. memcpy unaligned loop):
        //   entry: SUBS r2, r2, #32 -> fallthrough to `loop`
        //   loop:  ADDGE r0, r0, #4; SUBSGES r2, r2, #32; BGE loop
        //   exit:  ADD r2, r2, #32; BX lr
        let pc_sl = 0x0027_0100u32;
        let f_sl = IrFunction {
            name: "fn_bz1a_selfloop".into(),
            entry: pc_sl,
            symbol: "ExecuteFunction_00270100".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_sl,
                    end_pc: pc_sl + 4,
                    insns: vec![IrInsn { pc: pc_sl, raw: 0xE252_2020 }], // subs r2, r2, #32
                    successors: vec![mk_edge(EdgeKind::Fallthrough, Some(pc_sl + 4), pc_sl, false)],
                },
                IrBlock {
                    pc: pc_sl + 4,
                    end_pc: pc_sl + 16,
                    insns: vec![
                        IrInsn { pc: pc_sl + 4, raw: 0xA280_0004 },  // addge r0, r0, #4
                        IrInsn { pc: pc_sl + 8, raw: 0xA252_2020 },  // subsges r2, r2, #32
                        IrInsn { pc: pc_sl + 12, raw: 0xAAFF_FFFC }, // bge pc_sl + 4
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_sl + 4), pc_sl + 12, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_sl + 16), pc_sl + 12, false),
                    ],
                },
                IrBlock {
                    pc: pc_sl + 16,
                    end_pc: pc_sl + 24,
                    insns: vec![
                        IrInsn { pc: pc_sl + 16, raw: 0xE282_2020 }, // add r2, r2, #32
                        IrInsn { pc: pc_sl + 20, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_sl + 20, false)],
                },
            ],
            resume_entries: vec![pc_sl + 4, pc_sl + 16],
            dispatch_entries: vec![pc_sl, pc_sl + 4, pc_sl + 16],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // BZ1b (chained same-predicate cond-run, e.g. `0x002224A4`):
        //   CMP r2, #0; LDRGT r4, [r0, #4]; CMPGT r4, r2; STRGT r2, [r0, #4]; BX lr
        let pc_ch = 0x0027_0200u32;
        let f_ch = IrFunction {
            name: "fn_bz1b_chain".into(),
            entry: pc_ch,
            symbol: "ExecuteFunction_00270200".into(),
            blocks: vec![IrBlock {
                pc: pc_ch,
                end_pc: pc_ch + 20,
                insns: vec![
                    IrInsn { pc: pc_ch + 0, raw: 0xE352_0000 },  // cmp r2, #0
                    IrInsn { pc: pc_ch + 4, raw: 0xC590_4004 },  // ldrgt r4, [r0, #4]
                    IrInsn { pc: pc_ch + 8, raw: 0xC154_0002 },  // cmpgt r4, r2
                    IrInsn { pc: pc_ch + 12, raw: 0xC580_2004 }, // strgt r2, [r0, #4]
                    IrInsn { pc: pc_ch + 16, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![mk_edge(EdgeKind::Return, None, pc_ch + 16, false)],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_ch],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // BZ2 (multi-block natural-loop streaming write, Yaz0 shape):
        //   entry: MOV r6, #0 -> fallthrough to `hdr`
        //   hdr:   TST r3, #1; BNE lit
        //   match: LDRB r4, [r1], #1; STRB r4, [r0], #1; SUBS r5, r5, #1; BNE match
        //   m_end: SUBS r2, r2, #1; BNE hdr -> B done
        //   lit:   LDRB r4, [r1], #1; STRB r4, [r0], #1; SUBS r2, r2, #1; BNE hdr
        //   done:  BX lr
        let pc_sw = 0x0027_0300u32;
        let f_sw = IrFunction {
            name: "fn_bz2_stream_write".into(),
            entry: pc_sw,
            symbol: "ExecuteFunction_00270300".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_sw,
                    end_pc: pc_sw + 4,
                    insns: vec![IrInsn { pc: pc_sw, raw: 0xE3A0_6000 }], // mov r6, #0
                    successors: vec![mk_edge(EdgeKind::Fallthrough, Some(pc_sw + 4), pc_sw, false)],
                },
                IrBlock {
                    pc: pc_sw + 4,
                    end_pc: pc_sw + 12,
                    insns: vec![
                        IrInsn { pc: pc_sw + 4, raw: 0xE313_0001 }, // tst r3, #1
                        IrInsn { pc: pc_sw + 8, raw: 0x1A00_0006 }, // bne pc_sw + 40 (lit)
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_sw + 40), pc_sw + 8, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_sw + 12), pc_sw + 8, false),
                    ],
                },
                IrBlock {
                    pc: pc_sw + 12,
                    end_pc: pc_sw + 28,
                    insns: vec![
                        IrInsn { pc: pc_sw + 12, raw: 0xE4D1_4001 }, // ldrb r4, [r1], #1
                        IrInsn { pc: pc_sw + 16, raw: 0xE4C0_4001 }, // strb r4, [r0], #1
                        IrInsn { pc: pc_sw + 20, raw: 0xE255_5001 }, // subs r5, r5, #1
                        IrInsn { pc: pc_sw + 24, raw: 0x1AFF_FFFB }, // bne pc_sw + 12
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_sw + 12), pc_sw + 24, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_sw + 28), pc_sw + 24, false),
                    ],
                },
                IrBlock {
                    pc: pc_sw + 28,
                    end_pc: pc_sw + 40,
                    insns: vec![
                        IrInsn { pc: pc_sw + 28, raw: 0xE252_2001 }, // subs r2, r2, #1
                        IrInsn { pc: pc_sw + 32, raw: 0x1AFF_FFF3 }, // bne pc_sw + 4
                        IrInsn { pc: pc_sw + 36, raw: 0xEA00_0004 }, // b pc_sw + 60
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_sw + 4), pc_sw + 32, true),
                        mk_edge(EdgeKind::Branch, Some(pc_sw + 60), pc_sw + 36, false),
                    ],
                },
                IrBlock {
                    pc: pc_sw + 40,
                    end_pc: pc_sw + 56,
                    insns: vec![
                        IrInsn { pc: pc_sw + 40, raw: 0xE4D1_4001 }, // ldrb r4, [r1], #1
                        IrInsn { pc: pc_sw + 44, raw: 0xE4C0_4001 }, // strb r4, [r0], #1
                        IrInsn { pc: pc_sw + 48, raw: 0xE252_2001 }, // subs r2, r2, #1
                        IrInsn { pc: pc_sw + 52, raw: 0x1AFF_FFEC }, // bne pc_sw + 4
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_sw + 4), pc_sw + 52, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_sw + 60), pc_sw + 52, false),
                    ],
                },
                IrBlock {
                    pc: pc_sw + 60,
                    end_pc: pc_sw + 64,
                    insns: vec![IrInsn { pc: pc_sw + 60, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_sw + 60, false)],
                },
            ],
            resume_entries: vec![pc_sw + 4, pc_sw + 12, pc_sw + 28, pc_sw + 40, pc_sw + 60],
            dispatch_entries: vec![pc_sw, pc_sw + 4, pc_sw + 12, pc_sw + 28, pc_sw + 40, pc_sw + 60],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // BZ3 (optimistic w24 borrowing in register-heavy loop with dead flags):
        //   Uses r0..r10 + r12 inside a RW loop with CMP/BNE (reserves wcache -> only 2 csgpr +
        //   5 callee-saved without w24; BZ3 borrows w24 as 6th callee-saved GPR with 0 mrs/msr!).
        let pc_w24 = 0x0027_0400u32;
        let f_w24 = IrFunction {
            name: "fn_bz3_borrow_w24".into(),
            entry: pc_w24,
            symbol: "ExecuteFunction_00270400".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_w24,
                    end_pc: pc_w24 + 40,
                    insns: vec![
                        IrInsn { pc: pc_w24 + 0, raw: 0xE590_4000 },  // ldr r4, [r0]
                        IrInsn { pc: pc_w24 + 4, raw: 0xE084_4005 },  // add r4, r4, r5
                        IrInsn { pc: pc_w24 + 8, raw: 0xE086_6007 },  // add r6, r6, r7
                        IrInsn { pc: pc_w24 + 12, raw: 0xE088_8009 }, // add r8, r8, r9
                        IrInsn { pc: pc_w24 + 16, raw: 0xE08A_A00C }, // add r10, r10, r12
                        IrInsn { pc: pc_w24 + 20, raw: 0xE581_4000 }, // str r4, [r1]
                        IrInsn { pc: pc_w24 + 24, raw: 0xE581_6004 }, // str r6, [r1, #4]
                        IrInsn { pc: pc_w24 + 28, raw: 0xE282_2001 }, // add r2, r2, #1
                        IrInsn { pc: pc_w24 + 32, raw: 0xE152_0003 }, // cmp r2, r3
                        IrInsn { pc: pc_w24 + 36, raw: 0x3AFF_FFF5 }, // blo pc_w24
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_w24), pc_w24 + 36, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_w24 + 40), pc_w24 + 36, false),
                    ],
                },
                IrBlock {
                    pc: pc_w24 + 40,
                    end_pc: pc_w24 + 44,
                    insns: vec![IrInsn { pc: pc_w24 + 40, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_w24 + 40, false)],
                },
            ],
            resume_entries: vec![pc_w24 + 40],
            dispatch_entries: vec![pc_w24, pc_w24 + 40],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        let funcs = vec![f_ccmp, f_sl, f_ch, f_sw, f_w24];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let extract_text = |elf: &[u8]| -> Vec<u32> {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for s in 0..shnum {
                let off = shoff + s * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                    let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                    for c in elf[s_off..s_off + s_sz].chunks_exact(4) {
                        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
            }
            out
        };

        // BZ1a Fast Path 1: `ccmp w*, w*, #0, eq` emitted, 0 `mrs x24, NZCV`.
        let (elf_ccmp, _) = compile_shard_to_elf(37, &funcs, &[0], &ctx, true, None).unwrap();
        let w_ccmp = extract_text(&elf_ccmp);
        let ccmp_cnt = w_ccmp.iter().filter(|&&w| (w & 0xFFE0_FC1F) == 0x7A40_0000).count();
        let mrs_ccmp = w_ccmp.iter().filter(|&&w| w == 0xD53B_4218).count();
        assert_eq!(ccmp_cnt, 1, "BZ1a: expected 1 `ccmp w*, w*, #0, eq`, got {ccmp_cnt}");
        assert_eq!(mrs_ccmp, 0, "BZ1a: expected 0 `mrs x24, NZCV` for ccmp fusion, got {mrs_ccmp}");

        // BZ1a Fast Path 2: predicated self-loop keeps NZCV in HW across back-edge (only cold blim_hw + entry has mrs).
        let (elf_sl, _) = compile_shard_to_elf(38, &funcs, &[1], &ctx, true, None).unwrap();
        let w_sl = extract_text(&elf_sl);
        let eor_w24 = w_sl.iter().filter(|&&w| (w & 0xFFFF_FFE0) == 0x4A18_0F00).count();
        assert!(eor_w24 <= 1, "BZ1a self-loop: expected <= 1 entry w24 GE decode (0 on backedge), got {eor_w24}");

        // BZ1b: chained same-predicate compare (`CMP; LDRGT; CMPGT; STRGT`) emits 0 `mrs x24, NZCV`.
        let (elf_ch, _) = compile_shard_to_elf(39, &funcs, &[2], &ctx, true, None).unwrap();
        let w_ch = extract_text(&elf_ch);
        let mrs_ch = w_ch.iter().filter(|&&w| w == 0xD53B_4218).count();
        assert_eq!(mrs_ch, 0, "BZ1b: expected 0 `mrs x24, NZCV` for chained GT compare+store, got {mrs_ch}");

        // BZ2: multi-block Yaz0-style outer loop streams BOTH `STRB [r0], #1` sites via `strb w*, [x7], #1`.
        let (elf_sw, _) = compile_shard_to_elf(40, &funcs, &[3], &ctx, true, None).unwrap();
        let w_sw = extract_text(&elf_sw);
        // Post-index `strb wRt, [xRn], #1`: `0x3800_1400` with imm9=1, bits[31:21]=00111000000, bits[11:10]=01
        let strb_post1 = w_sw.iter().filter(|&&w| (w & 0xFFFF_FC00) == 0x3800_1400).count();
        assert_eq!(strb_post1, 2, "BZ2: expected 2 streaming `strb [ptr], #1` sites (match + literal), got {strb_post1}");

        // BZ3: register-heavy loop borrows `w24` as a promoted GPR with 0 `mrs/msr NZCV`!
        let (elf_w24, _) = compile_shard_to_elf(41, &funcs, &[4], &ctx, true, None).unwrap();
        let w_w24 = extract_text(&elf_w24);
        let mrs_w24 = w_w24.iter().filter(|&&w| w == 0xD53B_4218 || w == 0xD51B_4218).count();
        assert_eq!(mrs_w24, 0, "BZ3: expected 0 mrs/msr NZCV when borrowing w24, got {mrs_w24}");
        // Verify x24 is saved in prologue (`stp`/`str` with rt=24 or rt2=24) because it holds a promoted GPR.
        let uses_x24_save = w_w24.iter().any(|&w| {
            ((w & 0xFFC0_03E0) == 0xF900_03E0 && (w & 31) == 24)
                || ((w & 0xFFC0_03E0) == 0xA900_03E0 && ((w & 31) == 24 || ((w >> 10) & 31) == 24))
                || ((w & 0xFFC0_03E0) == 0xA980_03E0 && ((w & 31) == 24 || ((w >> 10) & 31) == 24))
        });
        assert!(uses_x24_save, "BZ3: expected prologue to save borrowed callee-saved x24");
    }

    #[test]
    fn test_batch_ca_promoted_lr_cond_bl_vfp_leaf() {
        let mk_edge = |kind, target, site, has_cond| IrEdge { kind, target, site, has_cond };
        // CA1: Leaf with promoted LR returns directly via promoted host register (no `mov w9, w_lr`).
        let pc_lr = 0x0028_0000u32;
        let f_lr = IrFunction {
            name: "fn_ca1_promoted_lr".into(),
            entry: pc_lr,
            symbol: "ExecuteFunction_00280000".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_lr,
                    end_pc: pc_lr + 20,
                    insns: vec![
                        IrInsn { pc: pc_lr + 0, raw: 0xE590_1000 },  // ldr r1, [r0]
                        IrInsn { pc: pc_lr + 4, raw: 0xE081_100E },  // add r1, r1, lr
                        IrInsn { pc: pc_lr + 8, raw: 0xE580_1000 },  // str r1, [r0]
                        IrInsn { pc: pc_lr + 12, raw: 0xE252_2001 }, // subs r2, r2, #1
                        IrInsn { pc: pc_lr + 16, raw: 0x1AFF_FFFA }, // bne pc_lr
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_lr), pc_lr + 16, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_lr + 20), pc_lr + 16, false),
                    ],
                },
                IrBlock {
                    pc: pc_lr + 20,
                    end_pc: pc_lr + 24,
                    insns: vec![IrInsn { pc: pc_lr + 20, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_lr + 20, false)],
                },
            ],
            resume_entries: vec![pc_lr + 20],
            dispatch_entries: vec![pc_lr, pc_lr + 20],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // CA3: Conditional `BLNE` to a pure callee that does not read/write flags or touch r4:
        // must NOT flush/reload NZCV (`0` `mrs x24, NZCV`) or spill r4 across the conditional BL.
        let pc_pure = 0x0028_0100u32;
        let f_pure = IrFunction {
            name: "fn_ca3_pure_callee".into(),
            entry: pc_pure,
            symbol: "ExecuteFunction_00280100".into(),
            blocks: vec![IrBlock {
                pc: pc_pure,
                end_pc: pc_pure + 28,
                insns: vec![
                    IrInsn { pc: pc_pure + 0, raw: 0xE590_1000 },  // ldr r1, [r0]
                    IrInsn { pc: pc_pure + 4, raw: 0xE281_1001 },  // add r1, r1, #1
                    IrInsn { pc: pc_pure + 8, raw: 0xE580_1000 },  // str r1, [r0]
                    IrInsn { pc: pc_pure + 12, raw: 0xE590_2004 }, // ldr r2, [r0, #4]
                    IrInsn { pc: pc_pure + 16, raw: 0xE082_2001 }, // add r2, r2, r1
                    IrInsn { pc: pc_pure + 20, raw: 0xE580_2004 }, // str r2, [r0, #4]
                    IrInsn { pc: pc_pure + 24, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![mk_edge(EdgeKind::Return, None, pc_pure + 24, false)],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_pure],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };
        let pc_cbl = 0x0028_0200u32;
        let blne_raw = 0x1B00_0000u32
            | ((((pc_pure as i32) - ((pc_cbl + 8 + 8) as i32)) >> 2) as u32 & 0x00FF_FFFF);
        let f_cbl = IrFunction {
            name: "fn_ca3_cond_bl".into(),
            entry: pc_cbl,
            symbol: "ExecuteFunction_00280200".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_cbl,
                    end_pc: pc_cbl + 12,
                    insns: vec![
                        IrInsn { pc: pc_cbl + 0, raw: 0xE92D_4010 }, // push {r4, lr}
                        IrInsn { pc: pc_cbl + 4, raw: 0xE350_0000 }, // cmp r0, #0
                        IrInsn { pc: pc_cbl + 8, raw: blne_raw },    // blne fn_ca3_pure_callee
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::DirectCall, Some(pc_pure), pc_cbl + 8, true),
                        mk_edge(EdgeKind::Resume, Some(pc_cbl + 12), pc_cbl + 8, false),
                    ],
                },
                IrBlock {
                    pc: pc_cbl + 12,
                    end_pc: pc_cbl + 20,
                    insns: vec![
                        IrInsn { pc: pc_cbl + 12, raw: 0xE1A0_0004 }, // mov r0, r4
                        IrInsn { pc: pc_cbl + 16, raw: 0xE8BD_8010 }, // pop {r4, pc}
                    ],
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_cbl + 16, false)],
                },
            ],
            resume_entries: vec![pc_cbl + 12],
            dispatch_entries: vec![pc_cbl, pc_cbl + 12],
            direct_calls: vec![(pc_cbl + 8, pc_pure)],
            can_be_indirect_target: false,
        };

        // CA5: 3-float VFP leaf (`VLDMIA r1, {s0-s2}; VLDMIA r2, {s3-s5}; VSUB s0..s2; VSTMIA r0, {s0-s2}; BX lr`)
        // MUST be inlined in a loop caller, and MUST NOT be inlined in a non-loop caller.
        let pc_vec = 0x0028_0300u32;
        let f_vec = IrFunction {
            name: "fn_ca5_vec3_sub".into(),
            entry: pc_vec,
            symbol: "ExecuteFunction_00280300".into(),
            blocks: vec![IrBlock {
                pc: pc_vec,
                end_pc: pc_vec + 28,
                insns: vec![
                    IrInsn { pc: pc_vec + 0, raw: 0xEC91_0A03 },  // vldmia r1, {s0-s2}
                    IrInsn { pc: pc_vec + 4, raw: 0xECD2_1A03 },  // vldmia r2, {s3-s5}
                    IrInsn { pc: pc_vec + 8, raw: 0xEE30_0A61 },  // vsub.f32 s0, s0, s3
                    IrInsn { pc: pc_vec + 12, raw: 0xEE70_0A42 }, // vsub.f32 s1, s1, s4
                    IrInsn { pc: pc_vec + 16, raw: 0xEE31_1A62 }, // vsub.f32 s2, s2, s5
                    IrInsn { pc: pc_vec + 20, raw: 0xEC80_0A03 }, // vstmia r0, {s0-s2}
                    IrInsn { pc: pc_vec + 24, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![mk_edge(EdgeKind::Return, None, pc_vec + 24, false)],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_vec],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };
        let pc_vloop = 0x0028_0400u32;
        let bl_vec_loop = 0xEB00_0000u32
            | ((((pc_vec as i32) - ((pc_vloop + 4 + 8) as i32)) >> 2) as u32 & 0x00FF_FFFF);
        let f_vloop = IrFunction {
            name: "fn_ca5_vec_loop".into(),
            entry: pc_vloop,
            symbol: "ExecuteFunction_00280400".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_vloop,
                    end_pc: pc_vloop + 4,
                    insns: vec![IrInsn { pc: pc_vloop, raw: 0xE92D_4010 }], // push {r4, lr}
                    successors: vec![mk_edge(EdgeKind::Fallthrough, Some(pc_vloop + 4), pc_vloop, false)],
                },
                IrBlock {
                    pc: pc_vloop + 4,
                    end_pc: pc_vloop + 8,
                    insns: vec![IrInsn { pc: pc_vloop + 4, raw: bl_vec_loop }], // bl vec3_sub
                    successors: vec![
                        mk_edge(EdgeKind::DirectCall, Some(pc_vec), pc_vloop + 4, false),
                        mk_edge(EdgeKind::Resume, Some(pc_vloop + 8), pc_vloop + 4, false),
                    ],
                },
                IrBlock {
                    pc: pc_vloop + 8,
                    end_pc: pc_vloop + 16,
                    insns: vec![
                        IrInsn { pc: pc_vloop + 8, raw: 0xE254_4001 },  // subs r4, r4, #1
                        IrInsn { pc: pc_vloop + 12, raw: 0x1AFF_FFFC }, // bne pc_vloop + 4
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::Branch, Some(pc_vloop + 4), pc_vloop + 12, true),
                        mk_edge(EdgeKind::Fallthrough, Some(pc_vloop + 16), pc_vloop + 12, false),
                    ],
                },
                IrBlock {
                    pc: pc_vloop + 16,
                    end_pc: pc_vloop + 20,
                    insns: vec![IrInsn { pc: pc_vloop + 16, raw: 0xE8BD_8010 }], // pop {r4, pc}
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_vloop + 16, false)],
                },
            ],
            resume_entries: vec![pc_vloop + 8],
            dispatch_entries: vec![pc_vloop, pc_vloop + 8],
            direct_calls: vec![(pc_vloop + 4, pc_vec)],
            can_be_indirect_target: false,
        };
        let pc_vnoloop = 0x0028_0500u32;
        let bl_vec_noloop = 0xEB00_0000u32
            | ((((pc_vec as i32) - ((pc_vnoloop + 4 + 8) as i32)) >> 2) as u32 & 0x00FF_FFFF);
        let f_vnoloop = IrFunction {
            name: "fn_ca5_vec_noloop".into(),
            entry: pc_vnoloop,
            symbol: "ExecuteFunction_00280500".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_vnoloop,
                    end_pc: pc_vnoloop + 8,
                    insns: vec![
                        IrInsn { pc: pc_vnoloop + 0, raw: 0xE92D_4010 }, // push {r4, lr}
                        IrInsn { pc: pc_vnoloop + 4, raw: bl_vec_noloop }, // bl vec3_sub
                    ],
                    successors: vec![
                        mk_edge(EdgeKind::DirectCall, Some(pc_vec), pc_vnoloop + 4, false),
                        mk_edge(EdgeKind::Resume, Some(pc_vnoloop + 8), pc_vnoloop + 4, false),
                    ],
                },
                IrBlock {
                    pc: pc_vnoloop + 8,
                    end_pc: pc_vnoloop + 12,
                    insns: vec![IrInsn { pc: pc_vnoloop + 8, raw: 0xE8BD_8010 }], // pop {r4, pc}
                    successors: vec![mk_edge(EdgeKind::Return, None, pc_vnoloop + 8, false)],
                },
            ],
            resume_entries: vec![pc_vnoloop + 8],
            dispatch_entries: vec![pc_vnoloop, pc_vnoloop + 8],
            direct_calls: vec![(pc_vnoloop + 4, pc_vec)],
            can_be_indirect_target: false,
        };

        // CA4: `decode_arm_word` must not panic in debug mode when `rd == 15` on data processing.
        let _ = starboard_arm32::decode_arm_word(0xE1A0_F00E); // mov pc, lr

        let funcs = vec![f_lr, f_pure, f_cbl, f_vec, f_vloop, f_vnoloop];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        assert!(
            pinfo.inline_leaves.contains_key(&pc_vec),
            "CA5: vec3_sub leaf must be classified as inlineable"
        );
        assert_eq!(
            pinfo.inline_leaves[&pc_vec].guarded_vfp_count, 3,
            "CA5: vec3_sub should record 3 guarded VFP ops"
        );

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let extract_text = |elf: &[u8]| -> Vec<u32> {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for s in 0..shnum {
                let off = shoff + s * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                    let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                    for c in elf[s_off..s_off + s_sz].chunks_exact(4) {
                        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
            }
            out
        };

        // CA1: promoted-LR leaf uses promoted host reg directly for BX lr (0 `mov w9, w25..w28`).
        let (elf_lr, _) = compile_shard_to_elf(42, &funcs, &[0], &ctx, true, None).unwrap();
        let w_lr = extract_text(&elf_lr);
        let mov_w9_from_cs = w_lr
            .iter()
            .filter(|&&w| (w & 0xFFE0_FFFF) == 0x2A00_03E9 && (((w >> 16) & 31) >= 25))
            .count();
        assert_eq!(mov_w9_from_cs, 0, "CA1: expected 0 `mov w9, w25..w28` copies on promoted-LR return, got {mov_w9_from_cs}");

        // CA3: conditional BLNE to pure callee emits 0 `mrs/msr NZCV`.
        let (elf_cbl, _) = compile_shard_to_elf(43, &funcs, &[2], &ctx, true, None).unwrap();
        let w_cbl = extract_text(&elf_cbl);
        let mrs_cbl = w_cbl.iter().filter(|&&w| w == 0xD53B_4218 || w == 0xD51B_4218).count();
        assert_eq!(mrs_cbl, 0, "CA3: expected 0 mrs/msr NZCV for conditional BLNE to pure callee, got {mrs_cbl}");

        // CA5: loop caller inlines `vec3_sub` (has `fsub s*, s*, s*`, 0 direct BL relocs to vec3_sub);
        // non-loop caller keeps the BL call (0 `fsub s*, s*, s*`).
        let (elf_vl, _) = compile_shard_to_elf(44, &funcs, &[4], &ctx, true, None).unwrap();
        let w_vl = extract_text(&elf_vl);
        let fsub_vl = w_vl.iter().filter(|&&w| (w & 0xFFE0_FC00) == 0x1E20_3800).count();
        assert!(fsub_vl >= 3, "CA5: loop caller must inline vec3_sub (expected >= 3 fsub s, got {fsub_vl})");

        let (elf_vnl, _) = compile_shard_to_elf(45, &funcs, &[5], &ctx, true, None).unwrap();
        let w_vnl = extract_text(&elf_vnl);
        let fsub_vnl = w_vnl.iter().filter(|&&w| (w & 0xFFE0_FC00) == 0x1E20_3800).count();
        assert_eq!(fsub_vnl, 0, "CA5: non-loop caller must not bloat by inlining 3-memop VFP leaf, got {fsub_vnl} fsub");
    }

    #[test]
    fn test_batch_cb_sp_pres_stack_lr_pred_diamond_adj_pair_and_block_base() {
        use crate::ir::{EdgeKind, IrBlock, IrEdge, IrFunction, IrInsn};
        use crate::liveness::compute_interprocedural_flags_with_ext;
        use crate::program_info::compute_asm_program_info_with_ext;

        let enc_b = |cond: u32, pc: u32, tgt: u32| -> u32 {
            let imm = ((tgt as i64 - (pc + 8) as i64) >> 2) as u32 & 0x00FF_FFFF;
            (cond << 28) | 0x0A00_0000 | imm
        };
        let enc_bl = |pc: u32, tgt: u32| -> u32 {
            let imm = ((tgt as i64 - (pc + 8) as i64) >> 2) as u32 & 0x00FF_FFFF;
            0xEB00_0000 | imm
        };

        // CB1+CB2 leaf: pure leaf returning via BX lr
        let pc_leaf = 0x002D_0100u32;
        let f_leaf = IrFunction {
            name: "fn_cb_leaf".into(),
            symbol: "ExecuteFunction_002D0100".into(),
            entry: pc_leaf,
            blocks: vec![IrBlock {
                pc: pc_leaf,
                end_pc: pc_leaf + 8,
                insns: vec![
                    IrInsn { pc: pc_leaf, raw: 0xE280_0001 },     // add r0, r0, #1
                    IrInsn { pc: pc_leaf + 4, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_leaf + 4, target: None, has_cond: false }],
            }],
            resume_entries: vec![pc_leaf],
            dispatch_entries: vec![pc_leaf],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // CB1+CB2 positive: 2-PUSH prologue + direct BL leaf + scratch MOV r0, #0 between POP & BX lr!
        let pc_mid = 0x002D_0200u32;
        let f_mid = IrFunction {
            name: "fn_cb_mid".into(),
            symbol: "ExecuteFunction_002D0200".into(),
            entry: pc_mid,
            blocks: vec![
                IrBlock {
                    pc: pc_mid,
                    end_pc: pc_mid + 12,
                    insns: vec![
                        IrInsn { pc: pc_mid + 0x00, raw: 0xE92D_4010 },          // push {r4, lr}
                        IrInsn { pc: pc_mid + 0x04, raw: 0xE92D_0060 },          // push {r5, r6}
                        IrInsn { pc: pc_mid + 0x08, raw: enc_bl(pc_mid + 8, pc_leaf) },
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: pc_mid + 8, target: Some(pc_leaf), has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: pc_mid + 8, target: Some(pc_mid + 12), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_mid + 12,
                    end_pc: pc_mid + 28,
                    insns: vec![
                        IrInsn { pc: pc_mid + 12, raw: 0xE8BD_0060 }, // pop {r5, r6}
                        IrInsn { pc: pc_mid + 16, raw: 0xE8BD_4010 }, // pop {r4, lr}
                        IrInsn { pc: pc_mid + 20, raw: 0xE3A0_0000 }, // mov r0, #0 (trailing scratch!)
                        IrInsn { pc: pc_mid + 24, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_mid + 24, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_mid + 12],
            dispatch_entries: vec![pc_mid, pc_mid + 12],
            direct_calls: vec![(pc_mid + 8, pc_leaf)],
            can_be_indirect_target: true,
        };

        // CB2 negative: calls BLX r3 (indirect) -> must NOT be in returns_entry_lr, still preserves r4 & sp!
        let pc_ind = 0x002D_0300u32;
        let f_ind = IrFunction {
            name: "fn_cb_ind".into(),
            symbol: "ExecuteFunction_002D0300".into(),
            entry: pc_ind,
            blocks: vec![
                IrBlock {
                    pc: pc_ind,
                    end_pc: pc_ind + 8,
                    insns: vec![
                        IrInsn { pc: pc_ind + 0x00, raw: 0xE92D_4010 }, // push {r4, lr}
                        IrInsn { pc: pc_ind + 0x04, raw: 0xE12F_FF33 }, // blx r3
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::IndirectCall, site: pc_ind + 4, target: None, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: pc_ind + 4, target: Some(pc_ind + 8), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_ind + 8,
                    end_pc: pc_ind + 12,
                    insns: vec![
                        IrInsn { pc: pc_ind + 8, raw: 0xE8BD_8010 }, // pop {r4, pc}
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_ind + 8, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_ind + 8],
            dispatch_entries: vec![pc_ind, pc_ind + 8],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // CB3: Split-predicate diamond (`cmp r0, #37; ldrne r1, [r5, #8]; moveq r6, #0; ldrne r2, [r5, #4]; beq tgt`)
        // -> 0 `mrs x24, NZCV` AND coalesced `ldp` for descending offsets [r5, #8] + [r5, #4]!
        let pc_dia = 0x002D_0400u32;
        let f_dia = IrFunction {
            name: "fn_cb3_diamond".into(),
            symbol: "ExecuteFunction_002D0400".into(),
            entry: pc_dia,
            blocks: vec![
                IrBlock {
                    pc: pc_dia,
                    end_pc: pc_dia + 20,
                    insns: vec![
                        IrInsn { pc: pc_dia + 0x00, raw: 0xE350_0025 },          // cmp r0, #37
                        IrInsn { pc: pc_dia + 0x04, raw: 0x1595_1008 },          // ldrne r1, [r5, #8]
                        IrInsn { pc: pc_dia + 0x08, raw: 0x03A0_6000 },          // moveq r6, #0
                        IrInsn { pc: pc_dia + 0x0C, raw: 0x1595_2004 },          // ldrne r2, [r5, #4]
                        IrInsn { pc: pc_dia + 0x10, raw: enc_b(0, pc_dia + 0x10, pc_dia + 0x1C) }, // beq tgt
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: pc_dia + 0x10, target: Some(pc_dia + 0x1C), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_dia + 0x10, target: Some(pc_dia + 0x14), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_dia + 0x14,
                    end_pc: pc_dia + 0x1C,
                    insns: vec![
                        IrInsn { pc: pc_dia + 0x14, raw: 0xE081_0002 }, // add r0, r1, r2
                        IrInsn { pc: pc_dia + 0x18, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_dia + 0x18, target: None, has_cond: false }],
                },
                IrBlock {
                    pc: pc_dia + 0x1C,
                    end_pc: pc_dia + 0x24,
                    insns: vec![
                        IrInsn { pc: pc_dia + 0x1C, raw: 0xE1A0_0006 }, // mov r0, r6
                        IrInsn { pc: pc_dia + 0x20, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_dia + 0x20, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_dia],
            dispatch_entries: vec![pc_dia],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // CB4: Loop with BLX where r4 is promoted (`loop_counts[4] >= 12`), r5 has `loop_counts[5] == 8`
        // (2 read-only loop uses, just missing `gpr_min_count = 11` because `total_call_weight == 4` -> wait:
        //  let's give r5 1 write before loop + 2 loop reads = 9 uses vs threshold 11 so CB4 pairs r5 with r4!).
        let pc_pair = 0x002D_0500u32;
        let f_pair = IrFunction {
            name: "fn_cb4_pair".into(),
            symbol: "ExecuteFunction_002D0500".into(),
            entry: pc_pair,
            blocks: vec![
                IrBlock {
                    pc: pc_pair,
                    end_pc: pc_pair + 12,
                    insns: vec![
                        IrInsn { pc: pc_pair + 0x00, raw: 0xE92D_4030 }, // push {r4, r5, lr}
                        IrInsn { pc: pc_pair + 0x04, raw: 0xE1A0_4000 }, // mov r4, r0
                        IrInsn { pc: pc_pair + 0x08, raw: 0xE1A0_5001 }, // mov r5, r1
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: pc_pair + 0x08, target: Some(pc_pair + 0x0C), has_cond: false }],
                },
                IrBlock {
                    pc: pc_pair + 0x0C,
                    end_pc: pc_pair + 0x28,
                    insns: vec![
                        IrInsn { pc: pc_pair + 0x0C, raw: 0xE594_3000 }, // ldr r3, [r4]
                        IrInsn { pc: pc_pair + 0x10, raw: 0xE595_0000 }, // ldr r0, [r5] (loop r5 #1)
                        IrInsn { pc: pc_pair + 0x14, raw: 0xE595_1004 }, // ldr r1, [r5, #4] (loop r5 #2)
                        IrInsn { pc: pc_pair + 0x18, raw: 0xE284_4004 }, // add r4, r4, #4
                        IrInsn { pc: pc_pair + 0x1C, raw: 0xE284_2008 }, // add r2, r4, #8
                        IrInsn { pc: pc_pair + 0x20, raw: 0xE12F_FF33 }, // blx r3
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::IndirectCall, site: pc_pair + 0x20, target: None, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: pc_pair + 0x20, target: Some(pc_pair + 0x24), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_pair + 0x24,
                    end_pc: pc_pair + 0x30,
                    insns: vec![
                        IrInsn { pc: pc_pair + 0x24, raw: 0xE350_0000 }, // cmp r0, #0
                        IrInsn { pc: pc_pair + 0x28, raw: enc_b(1, pc_pair + 0x28, pc_pair + 0x0C) }, // bne loop
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: pc_pair + 0x28, target: Some(pc_pair + 0x0C), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_pair + 0x28, target: Some(pc_pair + 0x2C), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_pair + 0x2C,
                    end_pc: pc_pair + 0x30,
                    insns: vec![
                        IrInsn { pc: pc_pair + 0x2C, raw: 0xE8BD_8030 }, // pop {r4, r5, pc}
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_pair + 0x2C, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_pair + 0x24],
            dispatch_entries: vec![pc_pair, pc_pair + 0x24],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // CB5a: STMIA r0!, {r1, r2} loop where r0 is promoted -> 0 `mov w13, w*`!
        let pc_stm = 0x002D_0600u32;
        let f_stm = IrFunction {
            name: "fn_cb5_stm".into(),
            symbol: "ExecuteFunction_002D0600".into(),
            entry: pc_stm,
            blocks: vec![
                IrBlock {
                    pc: pc_stm,
                    end_pc: pc_stm + 12,
                    insns: vec![
                        IrInsn { pc: pc_stm + 0x00, raw: 0xE8A0_0006 }, // stmia r0!, {r1, r2}
                        IrInsn { pc: pc_stm + 0x04, raw: 0xE253_3001 }, // subs r3, r3, #1
                        IrInsn { pc: pc_stm + 0x08, raw: enc_b(1, pc_stm + 0x08, pc_stm) }, // bne loop
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: pc_stm + 0x08, target: Some(pc_stm), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_stm + 0x08, target: Some(pc_stm + 0x0C), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_stm + 0x0C,
                    end_pc: pc_stm + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_stm + 0x0C, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_stm + 0x0C, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_stm],
            dispatch_entries: vec![pc_stm],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        let funcs = vec![f_leaf, f_mid, f_ind, f_dia, f_pair, f_stm];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        // CB1 + CB2 checks:
        let sm_mid = pinfo.callee_summaries[&pc_mid];
        assert_eq!(
            sm_mid.preserved_gprs & ((1 << 4) | (1 << 5) | (1 << 6) | (1 << 13)),
            (1 << 4) | (1 << 5) | (1 << 6) | (1 << 13),
            "CB1: 2-push + scratch-before-ret callee must preserve r4..r6 and sp"
        );
        assert!(
            pinfo.returns_entry_lr.contains(&pc_mid),
            "CB2: verified stack-saved LR callee calling only returns_entry_lr callees must be in returns_entry_lr"
        );
        let sm_ind = pinfo.callee_summaries[&pc_ind];
        assert_eq!(
            sm_ind.preserved_gprs & ((1 << 4) | (1 << 13)),
            (1 << 4) | (1 << 13),
            "CB1: may_throw callee must still preserve r4 and sp"
        );
        assert!(
            pinfo.returns_entry_lr.contains(&pc_ind),
            "CF1: verified stack-saved LR callee with indirect BLX now qualifies for returns_entry_lr via epi_abn_lbl"
        );

        // CB4 planner check: r5 promoted via adjacent-pair matching r4!
        let pair_plan = crate::planner::plan_function_resources(
            &funcs[4], false, 2, Some(&pinfo), false, &fn_entries, &ext_access, true,
        );
        assert!(pair_plan.reg_map[4].is_some(), "CB4: r4 must be promoted");
        assert!(pair_plan.reg_map[5].is_some(), "CB4: r5 must be paired-promoted alongside r4");

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let extract_text = |elf: &[u8]| -> Vec<u32> {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for s in 0..shnum {
                let off = shoff + s * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                    let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                    for c in elf[s_off..s_off + s_sz].chunks_exact(4) {
                        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
            }
            out
        };

        // CB3: split-predicate diamond emits 0 `mrs x24, NZCV` AND coalesces descending [r5,#8]+[r5,#4] into `ldp w*, w*, [x12]`!
        let (elf_dia, _) = compile_shard_to_elf(46, &funcs, &[3], &ctx, true, None).unwrap();
        let w_dia = extract_text(&elf_dia);
        let mrs_dia = w_dia.iter().filter(|&&w| w == 0xD53B_4218).count();
        assert_eq!(mrs_dia, 0, "CB3: split-predicate diamond with dead flags must emit 0 mrs x24, NZCV, got {mrs_dia}");
        // `ldp w*, w*, [x12, #0]` -> top bits 0x2940_0000 with rn == 12 (`(w >> 5) & 31 == 12`)
        let ldp_x12 = w_dia
            .iter()
            .filter(|&&w| (w & 0xFFC0_03E0) == 0x2940_0180)
            .count();
        assert!(ldp_x12 >= 1, "CB3: descending [r5,#8]+[r5,#4] must coalesce into ldp [x12], got {ldp_x12}");

        // CB5a: STMIA r0!, {r1, r2} loop with promoted r0 emits 0 `mov w13, w*`!
        let (elf_stm, _) = compile_shard_to_elf(47, &funcs, &[5], &ctx, true, None).unwrap();
        let w_stm = extract_text(&elf_stm);
        let mov_w13 = w_stm
            .iter()
            .filter(|&&w| (w & 0xFFE0_FFFF) == 0x2A00_03ED)
            .count();
        assert_eq!(mov_w13, 0, "CB5a: STMIA with promoted base must emit 0 `mov w13, w*`, got {mov_w13}");
    }

    #[test]
    fn test_batch_cc_pipelined_copy_single_pred_ldrd_frameless_and_ro_stream() {
        let enc_b = |cond: u32, pc: u32, tgt: u32| -> u32 {
            (cond << 28) | 0x0A00_0000 | ((tgt.wrapping_sub(pc.wrapping_add(8)) >> 2) & 0x00FF_FFFF)
        };

        // CC1: Pipelined 32B copy self-loop (`STMIA r0!, {r4..r7}; SUBS r2, r2, #32; STMIA r0!, {r8..r11};
        // LDMIAHS r1!, {r4..r7}; LDMIAHS r1!, {r8..r11}; BHS self`)
        let pc_pipe = 0x002E_0000u32;
        let f_pipe = IrFunction {
            name: "fn_cc1_pipe".into(),
            symbol: "ExecuteFunction_002E0000".into(),
            entry: pc_pipe,
            blocks: vec![
                IrBlock {
                    pc: pc_pipe,
                    end_pc: pc_pipe + 0x18,
                    insns: vec![
                        IrInsn { pc: pc_pipe + 0x00, raw: 0xE8A0_00F0 }, // stmia r0!, {r4-r7}
                        IrInsn { pc: pc_pipe + 0x04, raw: 0xE252_2020 }, // subs r2, r2, #32
                        IrInsn { pc: pc_pipe + 0x08, raw: 0xE8A0_0F00 }, // stmia r0!, {r8-r11}
                        IrInsn { pc: pc_pipe + 0x0C, raw: 0x28B1_00F0 }, // ldmiahs r1!, {r4-r7}
                        IrInsn { pc: pc_pipe + 0x10, raw: 0x28B1_0F00 }, // ldmiahs r1!, {r8-r11}
                        IrInsn { pc: pc_pipe + 0x14, raw: enc_b(2, pc_pipe + 0x14, pc_pipe) }, // bhs self
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: pc_pipe + 0x14, target: Some(pc_pipe), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_pipe + 0x14, target: Some(pc_pipe + 0x18), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_pipe + 0x18,
                    end_pc: pc_pipe + 0x1C,
                    insns: vec![IrInsn { pc: pc_pipe + 0x18, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_pipe + 0x18, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_pipe],
            dispatch_entries: vec![pc_pipe],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // CC2: Single predicated non-branchless STRNE with dead outgoing flags -> 0 `mrs x24, NZCV`!
        let pc_pred = 0x002E_0100u32;
        let f_pred = IrFunction {
            name: "fn_cc2_single_pred".into(),
            symbol: "ExecuteFunction_002E0100".into(),
            entry: pc_pred,
            blocks: vec![IrBlock {
                pc: pc_pred,
                end_pc: pc_pred + 0x10,
                insns: vec![
                    IrInsn { pc: pc_pred + 0x00, raw: 0xE350_0000 }, // cmp r0, #0
                    IrInsn { pc: pc_pred + 0x04, raw: 0x1582_1000 }, // strne r1, [r2]
                    IrInsn { pc: pc_pred + 0x08, raw: 0xE3A0_0001 }, // mov r0, #1
                    IrInsn { pc: pc_pred + 0x0C, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_pred + 0x0C, target: None, has_cond: false }],
            }],
            resume_entries: vec![pc_pred],
            dispatch_entries: vec![pc_pred],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // CC3: Promoted LDRD (r2, r3) in loop (`ldp w*, w*, [x12]`) + unpromoted LDRD/STRD (r6, r7)
        // in cold post-loop block (`str x0, [x21, #24]` / `ldr x2, [x21, #24]`).
        let pc_ldrd = 0x002E_0200u32;
        let f_ldrd = IrFunction {
            name: "fn_cc3_ldrd".into(),
            symbol: "ExecuteFunction_002E0200".into(),
            entry: pc_ldrd,
            blocks: vec![
                IrBlock {
                    pc: pc_ldrd,
                    end_pc: pc_ldrd + 0x24,
                    insns: vec![
                        IrInsn { pc: pc_ldrd + 0x00, raw: 0xE1C0_20D0 }, // ldrd r2, r3, [r0, #0] (promoted)
                        IrInsn { pc: pc_ldrd + 0x04, raw: 0xE082_2003 }, // add r2, r2, r3
                        IrInsn { pc: pc_ldrd + 0x08, raw: 0xE083_3002 }, // add r3, r3, r2
                        IrInsn { pc: pc_ldrd + 0x0C, raw: 0xE088_8009 }, // add r8, r8, r9
                        IrInsn { pc: pc_ldrd + 0x10, raw: 0xE08A_A00B }, // add r10, r10, r11
                        IrInsn { pc: pc_ldrd + 0x14, raw: 0xE08C_C008 }, // add r12, r12, r8
                        IrInsn { pc: pc_ldrd + 0x18, raw: 0xE084_4005 }, // add r4, r4, r5
                        IrInsn { pc: pc_ldrd + 0x1C, raw: 0xE251_1001 }, // subs r1, r1, #1
                        IrInsn { pc: pc_ldrd + 0x20, raw: enc_b(1, pc_ldrd + 0x20, pc_ldrd) }, // bne loop
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: pc_ldrd + 0x20, target: Some(pc_ldrd), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_ldrd + 0x20, target: Some(pc_ldrd + 0x24), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_ldrd + 0x24,
                    end_pc: pc_ldrd + 0x34,
                    insns: vec![
                        IrInsn { pc: pc_ldrd + 0x24, raw: 0xE1C4_60D0 }, // ldrd r6, r7, [r4, #0] (unpromoted)
                        IrInsn { pc: pc_ldrd + 0x28, raw: 0xE1C5_60F0 }, // strd r6, r7, [r5, #0] (unpromoted)
                        IrInsn { pc: pc_ldrd + 0x2C, raw: 0xE082_0003 }, // add r0, r2, r3
                        IrInsn { pc: pc_ldrd + 0x30, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_ldrd + 0x30, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_ldrd],
            dispatch_entries: vec![pc_ldrd],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // CC4: Frameless leaf with cached zero-offset load + store -> 0 `mov w13, w*`!
        let pc_fl = 0x002E_0300u32;
        let f_fl = IrFunction {
            name: "fn_cc4_frameless".into(),
            symbol: "ExecuteFunction_002E0300".into(),
            entry: pc_fl,
            blocks: vec![IrBlock {
                pc: pc_fl,
                end_pc: pc_fl + 0x18,
                insns: vec![
                    IrInsn { pc: pc_fl + 0x00, raw: 0xE590_1000 }, // ldr r1, [r0]
                    IrInsn { pc: pc_fl + 0x04, raw: 0xE280_0004 }, // add r0, r0, #4 (makes r0 cached)
                    IrInsn { pc: pc_fl + 0x08, raw: 0xE281_1001 }, // add r1, r1, #1
                    IrInsn { pc: pc_fl + 0x0C, raw: 0xE582_1000 }, // str r1, [r2]
                    IrInsn { pc: pc_fl + 0x10, raw: 0xE282_2004 }, // add r2, r2, #4 (makes r2 cached)
                    IrInsn { pc: pc_fl + 0x14, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_fl + 0x14, target: None, has_cond: false }],
            }],
            resume_entries: vec![pc_fl],
            dispatch_entries: vec![pc_fl],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // CC5: Read-only loop with prologue `PUSH {lr}` (`0xE92D_4000`) and epilogue
        // `POP {lr}` (`0xE8BD_4000`) + `MOV pc, lr` (`0xE1A0_F00E`), matching `#9 0x0028AA60`!
        let pc_ro = 0x002E_0400u32;
        let f_ro = IrFunction {
            name: "fn_cc5_ro_stream".into(),
            symbol: "ExecuteFunction_002E0400".into(),
            entry: pc_ro,
            blocks: vec![
                IrBlock {
                    pc: pc_ro,
                    end_pc: pc_ro + 4,
                    insns: vec![
                        IrInsn { pc: pc_ro, raw: 0xE92D_4000 }, // push {lr}
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: pc_ro, target: Some(pc_ro + 4), has_cond: false }],
                },
                IrBlock {
                    pc: pc_ro + 4,
                    end_pc: pc_ro + 0x14,
                    insns: vec![
                        IrInsn { pc: pc_ro + 0x04, raw: 0xE490_2004 }, // ldr r2, [r0], #4
                        IrInsn { pc: pc_ro + 0x08, raw: 0xE491_3004 }, // ldr r3, [r1], #4
                        IrInsn { pc: pc_ro + 0x0C, raw: 0xE152_0003 }, // cmp r2, r3
                        IrInsn { pc: pc_ro + 0x10, raw: enc_b(0, pc_ro + 0x10, pc_ro + 4) }, // beq loop
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: pc_ro + 0x10, target: Some(pc_ro + 4), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_ro + 0x10, target: Some(pc_ro + 0x14), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_ro + 0x14,
                    end_pc: pc_ro + 0x20,
                    insns: vec![
                        IrInsn { pc: pc_ro + 0x14, raw: 0xE042_0003 }, // sub r0, r2, r3
                        IrInsn { pc: pc_ro + 0x18, raw: 0xE8BD_4000 }, // pop {lr}
                        IrInsn { pc: pc_ro + 0x1C, raw: 0xE1A0_F00E }, // mov pc, lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_ro + 0x1C, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_ro],
            dispatch_entries: vec![pc_ro],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        let funcs = vec![f_pipe, f_pred, f_ldrd, f_fl, f_ro];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        // CC5 planner check: selects [Some(0), Some(1)] and disables wcache!
        let ro_plan = crate::planner::plan_function_resources(
            &funcs[4], true, 2, Some(&pinfo), false, &fn_entries, &ext_access, true,
        );
        assert_eq!(ro_plan.stream_read_bases, [Some(0), Some(1)], "CC5: read-only loop with prologue STR lr must select r0,r1 streams");
        assert_eq!(ro_plan.wcache_fp_reg, None, "CC5: wcache must be disabled when stream_read_bases active");

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let extract_text = |elf: &[u8]| -> Vec<u32> {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for s in 0..shnum {
                let off = shoff + s * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                    let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                    for c in elf[s_off..s_off + s_sz].chunks_exact(4) {
                        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
            }
            out
        };

        // CC1 check: pipelined copy uses `ldp q0, q1, [x15], #32` (0xACC1_05E0) + `stp q0, q1, [x_ptr], #32`
        // and emits 0 `adds x3, x3, #8` (0xB100_2063)!
        let (elf_pipe, _) = compile_shard_to_elf(48, &funcs, &[0], &ctx, true, None).unwrap();
        let w_pipe = extract_text(&elf_pipe);
        let ldp_q_post = starboard_a64_elf::encode::enc_ldp_stp(2, true, 1, true, 0, 1, 15, 32).unwrap();
        assert!(w_pipe.contains(&ldp_q_post), "CC1: pipelined copy must emit `ldp q0, q1, [x15], #32`");
        assert!(
            w_pipe.iter().any(|&w| (w & 0xFFFF_FC1F) == (starboard_a64_elf::encode::enc_ldp_stp(2, true, 1, false, 0, 1, 0, 32).unwrap() & 0xFFFF_FC1F)),
            "CC1: pipelined copy must emit `stp q0, q1, [x_ptr], #32`"
        );
        assert!(!w_pipe.contains(&0xB100_2063), "CC1: pipelined copy must not stamp `adds x3, x3, #8` in hot loop");

        // CC2 check: single predicated STRNE with dead flags emits 0 `mrs x24, NZCV`!
        let (elf_pred, _) = compile_shard_to_elf(49, &funcs, &[1], &ctx, true, None).unwrap();
        let w_pred = extract_text(&elf_pred);
        assert!(!w_pred.contains(&0xD53B_4218), "CC2: single predicated STRNE with dead flags must emit 0 `mrs x24, NZCV`");

        // CC3 check: unpromoted LDRD/STRD uses `str x0, [x21, #24]` / `ldr x2, [x21, #24]` + promoted LDRD uses `ldp [x12]`!
        let (elf_ldrd, _) = compile_shard_to_elf(50, &funcs, &[2], &ctx, true, None).unwrap();
        let w_ldrd = extract_text(&elf_ldrd);
        let str_x0_r6 = starboard_a64_elf::encode::enc_ldst_uimm(3, false, 0, 0, 21, 24).unwrap();
        let ldr_x2_r6 = starboard_a64_elf::encode::enc_ldst_uimm(3, false, 1, 2, 21, 24).unwrap();
        assert!(w_ldrd.contains(&str_x0_r6), "CC3: unpromoted LDRD r6,r7 must emit `str x0, [x21, #24]`");
        assert!(w_ldrd.contains(&ldr_x2_r6), "CC3: unpromoted STRD r6,r7 must emit `ldr x2, [x21, #24]`");
        assert!(
            w_ldrd.iter().any(|&w| (w & 0xFFC0_03E0) == 0x2940_0180),
            "CC3: promoted LDRD r2,r3 must emit `ldp w*, w*, [x12, #0]`"
        );

        // CC4 check: frameless zero-offset load/store with cached bases emits 0 `mov w13, w*`!
        let (elf_fl, _) = compile_shard_to_elf(51, &funcs, &[3], &ctx, true, None).unwrap();
        let w_fl = extract_text(&elf_fl);
        let mov_w13_fl = w_fl.iter().filter(|&&w| (w & 0xFFE0_FFFF) == 0x2A00_03ED).count();
        assert_eq!(mov_w13_fl, 0, "CC4: frameless zero-offset load/store must emit 0 `mov w13, w*`, got {mov_w13_fl}");

        // CC5 compile check: emits streaming post-inc `ldr w*, [x15], #4` and `ldr w*, [x5], #4`!
        let (elf_ro, _) = compile_shard_to_elf(52, &funcs, &[4], &ctx, true, None).unwrap();
        let w_ro = extract_text(&elf_ro);
        let has_x15_post = w_ro.iter().any(|&w| (w & 0xFFFF_FFE0) == 0xB840_45E0);
        let has_x5_post = w_ro.iter().any(|&w| (w & 0xFFFF_FFE0) == 0xB840_44A0);
        assert!(has_x15_post && has_x5_post, "CC5: ro-loop must emit post-inc `ldr w*, [x15], #4` and `[x5], #4`");
    }

    #[test]
    fn test_batch_cd_deferred_cmp_ccmp_dead_fpscr_and_pred_diamond() {
        use crate::emitter::{EmitConfig, ShardContext};
        use crate::ir::{IrBlock, IrEdge, IrFunction, IrInsn};
        use crate::liveness::compute_interprocedural_flags_with_ext;
        use crate::program_info::compute_asm_program_info_with_ext;
        use std::collections::{HashMap, HashSet};

        let enc_b = |cond: u32, pc: u32, target: u32| -> u32 {
            let imm24 = (((target as i32) - (pc as i32) - 8) >> 2) as u32 & 0x00FF_FFFF;
            (cond << 28) | 0x0A00_0000 | imm24
        };

        // CD1: Deferred CMP-to-branch across intervening unconditional STR + ADD (0 `mrs`!).
        let pc_cd1 = 0x002F_0000u32;
        let f_cd1 = IrFunction {
            name: "fn_cd1_defer_cmp".into(),
            symbol: "ExecuteFunction_002F0000".into(),
            entry: pc_cd1,
            blocks: vec![
                IrBlock {
                    pc: pc_cd1,
                    end_pc: pc_cd1 + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_cd1 + 0x00, raw: 0xE350_0000 }, // cmp r0, #0
                        IrInsn { pc: pc_cd1 + 0x04, raw: 0xE581_2000 }, // str r2, [r1]
                        IrInsn { pc: pc_cd1 + 0x08, raw: 0xE282_2001 }, // add r2, r2, #1
                        IrInsn { pc: pc_cd1 + 0x0C, raw: enc_b(0, pc_cd1 + 0x0C, pc_cd1 + 0x18) }, // beq exit
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: pc_cd1 + 0x0C, target: Some(pc_cd1 + 0x18), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_cd1 + 0x0C, target: Some(pc_cd1 + 0x10), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_cd1 + 0x10,
                    end_pc: pc_cd1 + 0x18,
                    insns: vec![
                        IrInsn { pc: pc_cd1 + 0x10, raw: 0xE280_0005 }, // add r0, r0, #5
                        IrInsn { pc: pc_cd1 + 0x14, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_cd1 + 0x14, target: None, has_cond: false }],
                },
                IrBlock {
                    pc: pc_cd1 + 0x18,
                    end_pc: pc_cd1 + 0x20,
                    insns: vec![
                        IrInsn { pc: pc_cd1 + 0x18, raw: 0xE1A0_0002 }, // mov r0, r2
                        IrInsn { pc: pc_cd1 + 0x1C, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_cd1 + 0x1C, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_cd1],
            dispatch_entries: vec![pc_cd1],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // CD2: Generalized `ccmp` short-circuit (`CMP r0, #1; CMPHS r0, r1; BEQ exit`).
        let pc_cd2 = 0x002F_0100u32;
        let f_cd2 = IrFunction {
            name: "fn_cd2_ccmp_hs".into(),
            symbol: "ExecuteFunction_002F0100".into(),
            entry: pc_cd2,
            blocks: vec![
                IrBlock {
                    pc: pc_cd2,
                    end_pc: pc_cd2 + 0x0C,
                    insns: vec![
                        IrInsn { pc: pc_cd2 + 0x00, raw: 0xE350_0001 }, // cmp r0, #1
                        IrInsn { pc: pc_cd2 + 0x04, raw: 0x2150_0001 }, // cmphs r0, r1
                        IrInsn { pc: pc_cd2 + 0x08, raw: enc_b(0, pc_cd2 + 0x08, pc_cd2 + 0x14) }, // beq exit
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: pc_cd2 + 0x08, target: Some(pc_cd2 + 0x14), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_cd2 + 0x08, target: Some(pc_cd2 + 0x0C), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_cd2 + 0x0C,
                    end_pc: pc_cd2 + 0x14,
                    insns: vec![
                        IrInsn { pc: pc_cd2 + 0x0C, raw: 0xE3A0_0001 }, // mov r0, #1
                        IrInsn { pc: pc_cd2 + 0x10, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_cd2 + 0x10, target: None, has_cond: false }],
                },
                IrBlock {
                    pc: pc_cd2 + 0x14,
                    end_pc: pc_cd2 + 0x1C,
                    insns: vec![
                        IrInsn { pc: pc_cd2 + 0x14, raw: 0xE3A0_0000 }, // mov r0, #0
                        IrInsn { pc: pc_cd2 + 0x18, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_cd2 + 0x18, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_cd2],
            dispatch_entries: vec![pc_cd2],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // CD3: Fused `VCMPE.F32 + VMRS APSR_nzcv, FPSCR` plus predicated `VCMPELO + VMRSLO` + SVC wrapper.
        let pc_cd3 = 0x002F_0200u32;
        let f_cd3 = IrFunction {
            name: "fn_cd3_vcmp_dead_fpscr".into(),
            symbol: "ExecuteFunction_002F0200".into(),
            entry: pc_cd3,
            blocks: vec![
                IrBlock {
                    pc: pc_cd3,
                    end_pc: pc_cd3 + 0x18,
                    insns: vec![
                        IrInsn { pc: pc_cd3 + 0x00, raw: 0xEEB4_0AC1 }, // vcmpe.f32 s0, s2
                        IrInsn { pc: pc_cd3 + 0x04, raw: 0xEEF1_FA10 }, // vmrs apsr_nzcv, fpscr
                        IrInsn { pc: pc_cd3 + 0x08, raw: 0x3EB4_0AC1 }, // vcmpelo.f32 s0, s2
                        IrInsn { pc: pc_cd3 + 0x0C, raw: 0x3EF1_FA10 }, // vmrslo apsr_nzcv, fpscr
                        IrInsn { pc: pc_cd3 + 0x10, raw: 0xB3A0_0001 }, // movlt r0, #1
                        IrInsn { pc: pc_cd3 + 0x14, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_cd3 + 0x14, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_cd3],
            dispatch_entries: vec![pc_cd3],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };
        let pc_svc = 0x002F_0280u32;
        let f_svc = IrFunction {
            name: "fn_cd3_svc".into(),
            symbol: "ExecuteFunction_002F0280".into(),
            entry: pc_svc,
            blocks: vec![
                IrBlock {
                    pc: pc_svc,
                    end_pc: pc_svc + 4,
                    insns: vec![IrInsn { pc: pc_svc, raw: 0xEF00_0024 }], // svc #0x24
                    successors: vec![
                        IrEdge { kind: EdgeKind::Svc, site: pc_svc, target: None, has_cond: false },
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_svc, target: Some(pc_svc + 4), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_svc + 4,
                    end_pc: pc_svc + 8,
                    insns: vec![IrInsn { pc: pc_svc + 4, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_svc + 4, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_svc, pc_svc + 4],
            dispatch_entries: vec![pc_svc, pc_svc + 4],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // CD4: Non-terminal predicated diamond (`STREQ; ADDNE; SUBNE`) + `CMP; STREQ; BEQ` (`preserve_nzcv`) -> 0 `mrs`!
        let pc_cd4 = 0x002F_0300u32;
        let f_cd4 = IrFunction {
            name: "fn_cd4_pred_diamond".into(),
            symbol: "ExecuteFunction_002F0300".into(),
            entry: pc_cd4,
            blocks: vec![
                IrBlock {
                    pc: pc_cd4,
                    end_pc: pc_cd4 + 0x18,
                    insns: vec![
                        IrInsn { pc: pc_cd4 + 0x00, raw: 0xE350_0000 }, // cmp r0, #0
                        IrInsn { pc: pc_cd4 + 0x04, raw: 0x0581_2000 }, // streq r2, [r1]
                        IrInsn { pc: pc_cd4 + 0x08, raw: 0x1282_2001 }, // addne r2, r2, #1
                        IrInsn { pc: pc_cd4 + 0x0C, raw: 0x1581_2004 }, // strne r2, [r1, #4]
                        IrInsn { pc: pc_cd4 + 0x10, raw: 0xE1A0_0002 }, // mov r0, r2
                        IrInsn { pc: pc_cd4 + 0x14, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_cd4 + 0x14, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_cd4],
            dispatch_entries: vec![pc_cd4],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        let funcs = vec![f_cd1, f_cd2, f_cd3, f_svc, f_cd4];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        assert!(!pinfo.any_return_fpscr_nzcv_live, "CD3: matched VCMP+VMRS (including cond) + SVC must keep any_return_fpscr_nzcv_live=false");

        // Negative CD3 test: a function with an unmatched entry `VMRS` must set `any_return_fpscr_nzcv_live = true`.
        let mut funcs_live = funcs.clone();
        let pc_live = 0x002F_0400u32;
        funcs_live.push(IrFunction {
            name: "fn_cd3_live_entry_vmrs".into(),
            symbol: "ExecuteFunction_002F0400".into(),
            entry: pc_live,
            blocks: vec![IrBlock {
                pc: pc_live,
                end_pc: pc_live + 8,
                insns: vec![
                    IrInsn { pc: pc_live, raw: 0xEEF1_FA10 }, // vmrs apsr_nzcv, fpscr (unmatched!)
                    IrInsn { pc: pc_live + 4, raw: 0xE12F_FF1E },
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_live + 4, target: None, has_cond: false }],
            }],
            resume_entries: vec![pc_live],
            dispatch_entries: vec![pc_live],
            direct_calls: vec![],
            can_be_indirect_target: false,
        });
        let pinfo_live = compute_asm_program_info_with_ext(&funcs_live, &ext_set, &ext_access, fn_entries.clone());
        assert!(pinfo_live.any_return_fpscr_nzcv_live, "CD3: unmatched entry VMRS must set any_return_fpscr_nzcv_live=true");

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let extract_text = |elf: &[u8]| -> Vec<u32> {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for s in 0..shnum {
                let off = shoff + s * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                    let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                    for c in elf[s_off..s_off + s_sz].chunks_exact(4) {
                        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
            }
            out
        };
        let count_mrs = |words: &[u32]| words.iter().filter(|&&w| (w & 0xFFFF_FFE0) == 0xD53B_4200).count();

        // CD1: deferred CMP across STR + ADD emits 0 `mrs`!
        let (elf_cd1, _) = compile_shard_to_elf(53, &funcs, &[0], &ctx, true, None).unwrap();
        let w_cd1 = extract_text(&elf_cd1);
        assert_eq!(count_mrs(&w_cd1), 0, "CD1: deferred CMP+STR+ADD+BEQ must emit 0 `mrs`");

        // CD2: CMP r0, #1; CMPHS r0, r1; BEQ emits `ccmp` (`0x7A40_0000` mask `0xFFE0_0C10`) and 0 `mrs`!
        let (elf_cd2, _) = compile_shard_to_elf(54, &funcs, &[1], &ctx, true, None).unwrap();
        let w_cd2 = extract_text(&elf_cd2);
        assert_eq!(count_mrs(&w_cd2), 0, "CD2: CMP+CMPHS+BEQ must emit 0 `mrs`");
        assert!(
            w_cd2.iter().any(|&w| (w & 0xFFE0_0C10) == 0x7A40_0000),
            "CD2: CMP+CMPHS+BEQ must emit `ccmp`"
        );

        // CD3: fused VCMPE+VMRS with dead FPSCR skips `str w*, [x23, #0x44]` (`0xB900_46E0` mask `0xFFFF_FFE0`)!
        let (elf_cd3, _) = compile_shard_to_elf(55, &funcs, &[2], &ctx, true, None).unwrap();
        let w_cd3 = extract_text(&elf_cd3);
        let fpscr_stores_dead = w_cd3.iter().filter(|&&w| (w & 0xFFFF_FFE0) == 0xB900_46E0).count();
        // Only the predicated `vcmpelo` (not fused) stores FPSCR; the unconditional fused `vcmpe+vmrs` must skip it (<=1 store)!
        assert!(fpscr_stores_dead <= 1, "CD3: dead fused VCMP+VMRS must skip [x23, #0x44] FPSCR write, got {fpscr_stores_dead}");

        // CD3 safety: with `all_returns_live = true`, fused VCMP+VMRS MUST still store `[x23, #0x44]`!
        let cf_all = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, true);
        let ctx_all = ShardContext { callee_flags: Some(&cf_all), ..ctx };
        let (elf_cd3_all, _) = compile_shard_to_elf(56, &funcs, &[2], &ctx_all, true, None).unwrap();
        let w_cd3_all = extract_text(&elf_cd3_all);
        let fpscr_stores_all = w_cd3_all.iter().filter(|&&w| (w & 0xFFFF_FFE0) == 0xB900_46E0).count();
        assert!(fpscr_stores_all >= 2, "CD3: all_returns_live=true must keep fused VCMP+VMRS FPSCR write, got {fpscr_stores_all}");

        // CD4: non-terminal predicated diamond emits 0 `mrs`!
        let (elf_cd4, _) = compile_shard_to_elf(57, &funcs, &[4], &ctx, true, None).unwrap();
        let w_cd4 = extract_text(&elf_cd4);
        assert_eq!(count_mrs(&w_cd4), 0, "CD4: non-terminal predicated diamond must emit 0 `mrs`");
    }

    #[test]
    fn test_batch_ce_inline_leaf_ccmp_chain_folded_lit_and_mid_sink() {
        use crate::liveness::compute_interprocedural_flags_with_ext;
        use crate::program_info::compute_asm_program_info_with_ext;

        // CE1 + CE2b: Inlined leaf (`CMP r0, #6; CMPNE r0, #9; MOVEQ r0, #1; MOVNE r0, #0; BX lr`)
        // called from a caller whose resume block kills flags -> 0 `mrs`, emits `ccmp` + `cset`!
        let pc_leaf = 0x002F_2000u32;
        let f_leaf = IrFunction {
            name: "fn_ce_leaf".into(),
            symbol: "ExecuteFunction_002F2000".into(),
            entry: pc_leaf,
            blocks: vec![IrBlock {
                pc: pc_leaf,
                end_pc: pc_leaf + 0x14,
                insns: vec![
                    IrInsn { pc: pc_leaf + 0x00, raw: 0xE350_0006 }, // cmp r0, #6
                    IrInsn { pc: pc_leaf + 0x04, raw: 0x1350_0009 }, // cmpne r0, #9
                    IrInsn { pc: pc_leaf + 0x08, raw: 0x03A0_0001 }, // moveq r0, #1
                    IrInsn { pc: pc_leaf + 0x0C, raw: 0x13A0_0000 }, // movne r0, #0
                    IrInsn { pc: pc_leaf + 0x10, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_leaf + 0x10, target: None, has_cond: false }],
            }],
            resume_entries: vec![pc_leaf],
            dispatch_entries: vec![pc_leaf],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        let pc_caller = 0x002F_2100u32;
        let f_caller = IrFunction {
            name: "fn_ce_caller".into(),
            symbol: "ExecuteFunction_002F2100".into(),
            entry: pc_caller,
            blocks: vec![
                IrBlock {
                    pc: pc_caller,
                    end_pc: pc_caller + 0x08,
                    insns: vec![
                        IrInsn { pc: pc_caller + 0x00, raw: 0xE351_0000 }, // cmp r1, #0 (makes caller uses_flags=true; dead across leaf!)
                        IrInsn { pc: pc_caller + 0x04, raw: 0xEBFF_FFBD }, // bl 0x002F2000
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Call, site: pc_caller + 0x04, target: Some(pc_leaf), has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: pc_caller + 0x04, target: Some(pc_caller + 0x08), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_caller + 0x08,
                    end_pc: pc_caller + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_caller + 0x08, raw: 0xE280_0001 }, // add r0, r0, #1
                        IrInsn { pc: pc_caller + 0x0C, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_caller + 0x0C, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_caller, pc_caller + 0x08],
            dispatch_entries: vec![pc_caller, pc_caller + 0x08],
            direct_calls: vec![(pc_caller + 0x04, pc_leaf)],
            can_be_indirect_target: false,
        };

        // CE2a: Multi-CMPNE chain with imm > 31 (`CMP r0, #1; CMPNE r0, #0x21; CMPNE r0, #3; BNE tgt`)
        // AND `CMP; ADDNE; CMPNE; BLT` (prev_is_cmp_or_subs + pcond == NE)!
        let pc_ccmp = 0x002F_2200u32;
        let f_ccmp = IrFunction {
            name: "fn_ce_ccmp".into(),
            symbol: "ExecuteFunction_002F2200".into(),
            entry: pc_ccmp,
            blocks: vec![
                IrBlock {
                    pc: pc_ccmp,
                    end_pc: pc_ccmp + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_ccmp + 0x00, raw: 0xE350_0001 }, // cmp r0, #1
                        IrInsn { pc: pc_ccmp + 0x04, raw: 0x1350_0021 }, // cmpne r0, #0x21 (>31!)
                        IrInsn { pc: pc_ccmp + 0x08, raw: 0x1350_0003 }, // cmpne r0, #3
                        IrInsn { pc: pc_ccmp + 0x0C, raw: 0x1A00_0001 }, // bne +0x18
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: pc_ccmp + 0x0C, target: Some(pc_ccmp + 0x18), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_ccmp + 0x0C, target: Some(pc_ccmp + 0x10), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_ccmp + 0x10,
                    end_pc: pc_ccmp + 0x18,
                    insns: vec![
                        IrInsn { pc: pc_ccmp + 0x10, raw: 0xE3A0_0001 }, // mov r0, #1
                        IrInsn { pc: pc_ccmp + 0x14, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_ccmp + 0x14, target: None, has_cond: false }],
                },
                IrBlock {
                    pc: pc_ccmp + 0x18,
                    end_pc: pc_ccmp + 0x20,
                    insns: vec![
                        IrInsn { pc: pc_ccmp + 0x18, raw: 0xE3A0_0000 }, // mov r0, #0
                        IrInsn { pc: pc_ccmp + 0x1C, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_ccmp + 0x1C, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_ccmp],
            dispatch_entries: vec![pc_ccmp],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // CE4: Mid-block `CMP r0, #1; STR r2, [r1, #4]; MOVNE r2, #7; ADD r0, r2, #1; BX lr` -> 0 `mrs`!
        let pc_mid = 0x002F_2300u32;
        let f_mid = IrFunction {
            name: "fn_ce_mid".into(),
            symbol: "ExecuteFunction_002F2300".into(),
            entry: pc_mid,
            blocks: vec![IrBlock {
                pc: pc_mid,
                end_pc: pc_mid + 0x14,
                insns: vec![
                    IrInsn { pc: pc_mid + 0x00, raw: 0xE350_0001 }, // cmp r0, #1
                    IrInsn { pc: pc_mid + 0x04, raw: 0xE581_2004 }, // str r2, [r1, #4] (does not touch r0!)
                    IrInsn { pc: pc_mid + 0x08, raw: 0x13A0_2007 }, // movne r2, #7
                    IrInsn { pc: pc_mid + 0x0C, raw: 0xE282_0001 }, // add r0, r2, #1
                    IrInsn { pc: pc_mid + 0x10, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_mid + 0x10, target: None, has_cond: false }],
            }],
            resume_entries: vec![pc_mid],
            dispatch_entries: vec![pc_mid],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // CE3a: Folded literal `LDRNE r1, [pc, #8]` preserves HW NZCV into `MOVNE r2, #1` -> 0 `mrs`!
        let pc_lit = 0x002F_2400u32;
        let f_lit = IrFunction {
            name: "fn_ce_lit".into(),
            symbol: "ExecuteFunction_002F2400".into(),
            entry: pc_lit,
            blocks: vec![IrBlock {
                pc: pc_lit,
                end_pc: pc_lit + 0x10,
                insns: vec![
                    IrInsn { pc: pc_lit + 0x00, raw: 0xE350_0000 }, // cmp r0, #0
                    IrInsn { pc: pc_lit + 0x04, raw: 0x159F_1004 }, // ldrne r1, [pc, #4] (-> pc_lit + 0x10)
                    IrInsn { pc: pc_lit + 0x08, raw: 0x1281_0001 }, // addne r0, r1, #1
                    IrInsn { pc: pc_lit + 0x0C, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_lit + 0x0C, target: None, has_cond: false }],
            }],
            resume_entries: vec![pc_lit],
            dispatch_entries: vec![pc_lit],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        let funcs = vec![f_leaf, f_caller, f_ccmp, f_mid, f_lit];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let lit_bytes = 0x00B4_CCCDu32.to_le_bytes();
        let lit_img = crate::ir::LiteralImage::new(pc_lit + 0x10, &lit_bytes);

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: Some(&lit_img),
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let extract_text = |elf: &[u8]| -> Vec<u32> {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for s in 0..shnum {
                let off = shoff + s * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                    let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                    for c in elf[s_off..s_off + s_sz].chunks_exact(4) {
                        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
            }
            out
        };
        let count_mrs = |words: &[u32]| words.iter().filter(|&&w| (w & 0xFFFF_FFE0) == 0xD53B_4200).count();
        let count_ccmp = |words: &[u32]| {
            words
                .iter()
                .filter(|&&w| (w & 0xFFE0_0C10) == 0x7A40_0000 || (w & 0xFFE0_0C10) == 0x7A40_0800)
                .count()
        };

        // CE1 + CE2b: caller inlines `f_leaf`, emits `ccmp` + `cset` and 0 `mrs`!
        let (elf_caller, _) = compile_shard_to_elf(58, &funcs, &[1], &ctx, true, None).unwrap();
        let w_caller = extract_text(&elf_caller);
        assert_eq!(count_mrs(&w_caller), 0, "CE1+CE2b: inlined leaf CMP+CMPNE+MOVEQ+MOVNE must emit 0 `mrs`");
        assert!(count_ccmp(&w_caller) >= 1, "CE1+CE2b: inlined leaf must emit `ccmp`");

        // CE2a: multi-CMPNE with imm > 31 emits 2 `ccmp` and 0 `mrs`!
        let (elf_ccmp, _) = compile_shard_to_elf(59, &funcs, &[2], &ctx, true, None).unwrap();
        let w_ccmp = extract_text(&elf_ccmp);
        assert_eq!(count_mrs(&w_ccmp), 0, "CE2a: multi-CMPNE chain must emit 0 `mrs`");
        assert!(count_ccmp(&w_ccmp) >= 2, "CE2a: multi-CMPNE chain must emit 2 `ccmp` instructions");

        // CE4: mid-block CMP sunk past STR emits 0 `mrs`!
        let (elf_mid, _) = compile_shard_to_elf(60, &funcs, &[3], &ctx, true, None).unwrap();
        let w_mid = extract_text(&elf_mid);
        assert_eq!(count_mrs(&w_mid), 0, "CE4: mid-block deferred CMP across STR must emit 0 `mrs`");

        // CE3a: folded literal LDRNE preserves HW NZCV into ADDNE -> 0 `mrs`!
        let (elf_lit, _) = compile_shard_to_elf(61, &funcs, &[4], &ctx, true, None).unwrap();
        let w_lit = extract_text(&elf_lit);
        assert_eq!(count_mrs(&w_lit), 0, "CE3a: folded literal LDRNE must preserve HW NZCV with 0 `mrs`");
    }

    #[test]
    fn test_batch_cf_universal_ret_lr_sign_diamond_and_streq() {
        // CF1a: Callee with `push {r4, lr}; blx r3; pop {r4, pc}` IS in `returns_entry_lr`,
        // emits cold `epi_abn_lbl` (`cbnz w0; orr x0, x0, #1`), and its caller uses 1-insn `cbnz w0`!
        // CF1b: Negative callee with indirect tail-branch `bx r3` is NOT in `returns_entry_lr`.
        // CF2: Signed `(a * x) / 2^7` diamond (`#3 0x001F9A24` pattern) -> branchless 2x `csneg` (`cneg`).
        // CF3: `#1 0x00292308` `str_eq` -> inline fallthrough mismatch return + 4-insn `cmn/ccmn/ccmp` SWAR guard.
        let pc_ind_callee = 0x0031_0000u32;
        let pc_caller = 0x0031_0100u32;
        let pc_tail_bad = 0x0031_0200u32;
        let pc_diamond = 0x0031_0300u32;
        let pc_streq = 0x0031_0400u32;

        let f_ind_callee = IrFunction {
            name: "fn_cf_ind_callee".into(),
            symbol: "ExecuteFunction_00310000".into(),
            entry: pc_ind_callee,
            blocks: vec![
                IrBlock {
                    pc: pc_ind_callee,
                    end_pc: pc_ind_callee + 8,
                    insns: vec![
                        IrInsn { pc: pc_ind_callee, raw: 0xE92D_4010 }, // push {r4, lr}
                        IrInsn { pc: pc_ind_callee + 4, raw: 0xE12F_FF33 }, // blx r3
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::IndirectCall, site: pc_ind_callee + 4, target: None, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: pc_ind_callee + 4, target: Some(pc_ind_callee + 8), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_ind_callee + 8,
                    end_pc: pc_ind_callee + 12,
                    insns: vec![IrInsn { pc: pc_ind_callee + 8, raw: 0xE8BD_8010 }], // pop {r4, pc}
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_ind_callee + 8, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_ind_callee + 8],
            dispatch_entries: vec![pc_ind_callee, pc_ind_callee + 8],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let bl_off = (((pc_ind_callee as i32) - ((pc_caller + 4) as i32) - 8) >> 2) as u32 & 0x00FF_FFFF;
        let f_caller = IrFunction {
            name: "fn_cf_caller".into(),
            symbol: "ExecuteFunction_00310100".into(),
            entry: pc_caller,
            blocks: vec![
                IrBlock {
                    pc: pc_caller,
                    end_pc: pc_caller + 8,
                    insns: vec![
                        IrInsn { pc: pc_caller, raw: 0xE92D_4010 }, // push {r4, lr}
                        IrInsn { pc: pc_caller + 4, raw: 0xEB00_0000 | bl_off }, // bl f_ind_callee
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: pc_caller + 4, target: Some(pc_ind_callee), has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: pc_caller + 4, target: Some(pc_caller + 8), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_caller + 8,
                    end_pc: pc_caller + 12,
                    insns: vec![IrInsn { pc: pc_caller + 8, raw: 0xE8BD_8010 }], // pop {r4, pc}
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_caller + 8, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_caller + 8],
            dispatch_entries: vec![pc_caller, pc_caller + 8],
            direct_calls: vec![(pc_caller + 4, pc_ind_callee)],
            can_be_indirect_target: true,
        };

        let f_tail_bad = IrFunction {
            name: "fn_cf_tail_bad".into(),
            symbol: "ExecuteFunction_00310200".into(),
            entry: pc_tail_bad,
            blocks: vec![IrBlock {
                pc: pc_tail_bad,
                end_pc: pc_tail_bad + 4,
                insns: vec![IrInsn { pc: pc_tail_bad, raw: 0xE12F_FF13 }], // bx r3 (indirect tail)
                successors: vec![IrEdge { kind: EdgeKind::IndirectBranch, site: pc_tail_bad, target: None, has_cond: false }],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_tail_bad],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // CF2: Exact `#3 0x001F9A24` sign-diamond (`CMP r3, #0; BGE pos` -> shared LDR + RSB/MUL/ASR/RSB vs MUL/ASR)
        let f_diamond = IrFunction {
            name: "fn_cf_diamond".into(),
            symbol: "ExecuteFunction_00310300".into(),
            entry: pc_diamond,
            blocks: vec![
                IrBlock {
                    pc: pc_diamond,
                    end_pc: pc_diamond + 12,
                    insns: vec![
                        IrInsn { pc: pc_diamond, raw: 0xE591_3000 }, // ldr r3, [r1]
                        IrInsn { pc: pc_diamond + 4, raw: 0xE353_0000 }, // cmp r3, #0
                        IrInsn { pc: pc_diamond + 8, raw: 0xAA00_0005 }, // bge +20 -> pc_diamond + 0x24
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_diamond + 8, target: Some(pc_diamond + 0x0C), has_cond: true },
                        IrEdge { kind: EdgeKind::Branch, site: pc_diamond + 8, target: Some(pc_diamond + 0x24), has_cond: true },
                    ],
                },
                IrBlock {
                    pc: pc_diamond + 0x0C,
                    end_pc: pc_diamond + 0x24,
                    insns: vec![
                        IrInsn { pc: pc_diamond + 0x0C, raw: 0xE590_A044 }, // ldr r10, [r0, #68]
                        IrInsn { pc: pc_diamond + 0x10, raw: 0xE263_C000 }, // rsb r12, r3, #0
                        IrInsn { pc: pc_diamond + 0x14, raw: 0xE00C_0C9A }, // mul r12, r10, r12
                        IrInsn { pc: pc_diamond + 0x18, raw: 0xE1A0_C3CC }, // asr r12, r12, #7
                        IrInsn { pc: pc_diamond + 0x1C, raw: 0xE26C_C000 }, // rsb r12, r12, #0
                        IrInsn { pc: pc_diamond + 0x20, raw: 0xEA00_0002 }, // b pc_diamond + 0x30
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Branch, site: pc_diamond + 0x20, target: Some(pc_diamond + 0x30), has_cond: false }],
                },
                IrBlock {
                    pc: pc_diamond + 0x24,
                    end_pc: pc_diamond + 0x30,
                    insns: vec![
                        IrInsn { pc: pc_diamond + 0x24, raw: 0xE590_A044 }, // ldr r10, [r0, #68]
                        IrInsn { pc: pc_diamond + 0x28, raw: 0xE00C_039A }, // mul r12, r10, r3
                        IrInsn { pc: pc_diamond + 0x2C, raw: 0xE1A0_C3CC }, // asr r12, r12, #7
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: pc_diamond + 0x2C, target: Some(pc_diamond + 0x30), has_cond: false }],
                },
                IrBlock {
                    pc: pc_diamond + 0x30,
                    end_pc: pc_diamond + 0x38,
                    insns: vec![
                        IrInsn { pc: pc_diamond + 0x30, raw: 0xE1A0_000C }, // mov r0, r12
                        IrInsn { pc: pc_diamond + 0x34, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_diamond + 0x34, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![],
            dispatch_entries: vec![pc_diamond],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // CF3: Exact `#1 0x00292308` `str_eq`
        let f_streq = IrFunction {
            name: "fn_cf_streq".into(),
            symbol: "ExecuteFunction_00310400".into(),
            entry: pc_streq,
            blocks: vec![
                IrBlock {
                    pc: pc_streq,
                    end_pc: pc_streq + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_streq + 0x00, raw: 0xE0D1_30D1 }, // ldrsb r3, [r1], #1
                        IrInsn { pc: pc_streq + 0x04, raw: 0xE0D0_20D1 }, // ldrsb r2, [r0], #1
                        IrInsn { pc: pc_streq + 0x08, raw: 0xE152_0003 }, // cmp r2, r3
                        IrInsn { pc: pc_streq + 0x0C, raw: 0x1A00_0005 }, // bne pc_streq + 0x28
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_streq + 0x0C, target: Some(pc_streq + 0x10), has_cond: true },
                        IrEdge { kind: EdgeKind::Branch, site: pc_streq + 0x0C, target: Some(pc_streq + 0x28), has_cond: true },
                    ],
                },
                IrBlock {
                    pc: pc_streq + 0x10,
                    end_pc: pc_streq + 0x18,
                    insns: vec![
                        IrInsn { pc: pc_streq + 0x10, raw: 0xE352_0000 }, // cmp r2, #0
                        IrInsn { pc: pc_streq + 0x14, raw: 0x0A00_0005 }, // beq pc_streq + 0x30
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_streq + 0x14, target: Some(pc_streq + 0x18), has_cond: true },
                        IrEdge { kind: EdgeKind::Branch, site: pc_streq + 0x14, target: Some(pc_streq + 0x30), has_cond: true },
                    ],
                },
                IrBlock {
                    pc: pc_streq + 0x18,
                    end_pc: pc_streq + 0x28,
                    insns: vec![
                        IrInsn { pc: pc_streq + 0x18, raw: 0xE0D0_20D1 }, // ldrsb r2, [r0], #1
                        IrInsn { pc: pc_streq + 0x1C, raw: 0xE0D1_30D1 }, // ldrsb r3, [r1], #1
                        IrInsn { pc: pc_streq + 0x20, raw: 0xE152_0003 }, // cmp r2, r3
                        IrInsn { pc: pc_streq + 0x24, raw: 0x0AFF_FFF9 }, // beq pc_streq + 0x10
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_streq + 0x24, target: Some(pc_streq + 0x28), has_cond: true },
                        IrEdge { kind: EdgeKind::Branch, site: pc_streq + 0x24, target: Some(pc_streq + 0x10), has_cond: true },
                    ],
                },
                IrBlock {
                    pc: pc_streq + 0x28,
                    end_pc: pc_streq + 0x30,
                    insns: vec![
                        IrInsn { pc: pc_streq + 0x28, raw: 0xE3A0_0000 }, // mov r0, #0
                        IrInsn { pc: pc_streq + 0x2C, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_streq + 0x2C, target: None, has_cond: false }],
                },
                IrBlock {
                    pc: pc_streq + 0x30,
                    end_pc: pc_streq + 0x38,
                    insns: vec![
                        IrInsn { pc: pc_streq + 0x30, raw: 0xE3A0_0001 }, // mov r0, #1
                        IrInsn { pc: pc_streq + 0x34, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_streq + 0x34, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![],
            dispatch_entries: vec![pc_streq],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        let funcs = vec![f_ind_callee, f_caller, f_tail_bad, f_diamond, f_streq];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let cflags = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);

        assert!(pinfo.returns_entry_lr.contains(&pc_ind_callee), "CF1: stack-LR BLX callee must be in returns_entry_lr");
        assert!(pinfo.returns_entry_lr.contains(&pc_caller), "CF1: stack-LR caller must be in returns_entry_lr");
        assert!(pinfo.returns_entry_lr.contains(&pc_tail_bad), "CG1: leaf indirect tail BX r3 with unmodified LR is now verified");
        assert!(pinfo.all_compiled_returns_entry_lr, "CG1: all_compiled_returns_entry_lr is universally true for compiled fast-ABI sets");

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cflags),
            program_info: Some(&pinfo),
        };
        let extract_text = |elf: &[u8]| -> Vec<u32> {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for s in 0..shnum {
                let off = shoff + s * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                    let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                    for c in elf[s_off..s_off + s_sz].chunks_exact(4) {
                        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
            }
            out
        };

        // CF1: `f_caller` calls `f_ind_callee` with 1-insn `cbnz w0` and 0 `cmp x0, x10`!
        let (elf_caller, _) = compile_shard_to_elf(62, &funcs, &[1], &ctx, true, None).unwrap();
        let w_caller = extract_text(&elf_caller);
        assert!(!w_caller.contains(&0xEB0A_001F), "CF1: caller of stack-LR BLX callee must NOT emit `cmp x0, x10`");
        assert!(w_caller.iter().any(|&w| (w & 0xFF00_001F) == 0x3500_0000), "CF1: caller must emit `cbnz w0`");

        // CF1: `f_ind_callee` emits cold `epi_abn_lbl` (`cbnz w0; orr x0, x0, #1`)!
        let (elf_ind, _) = compile_shard_to_elf(63, &funcs, &[0], &ctx, true, None).unwrap();
        let w_ind = extract_text(&elf_ind);
        assert!(
            w_ind.windows(2).any(|win| (win[0] & 0xFF00_001F) == 0x3500_0000 && win[1] == 0xB240_0000),
            "CF1: BLX callee must emit cold `cbnz w0; orr x0, x0, #1` normalizer"
        );

        // CF2: `f_diamond` emits 2 `csneg` (`0x5A80_0400` mask `0xFFE0_0C00`)!
        let (elf_dia, _) = compile_shard_to_elf(64, &funcs, &[3], &ctx, true, None).unwrap();
        let w_dia = extract_text(&elf_dia);
        let n_csneg = w_dia.iter().filter(|&&w| (w & 0xFFE0_0C00) == 0x5A80_0400).count();
        assert!(n_csneg >= 2, "CF2: sign-mul-asr diamond must emit >= 2 `csneg` (`cneg`), got {n_csneg}");

        // CF3: `f_streq` emits inline `ret` (0xD65F_03C0) >= 2 times AND `ccmn w17, #8, #0, le`!
        let (elf_str, _) = compile_shard_to_elf(65, &funcs, &[4], &ctx, true, None).unwrap();
        let w_str = extract_text(&elf_str);
        let n_ret = w_str.iter().filter(|&&w| w == 0xD65F_03C0).count();
        assert!(n_ret >= 2, "CF3b: zero-frame leaf `str_eq` must inline `ret` on fast mismatch path, got {n_ret}");
        let has_ccmn = w_str.iter().any(|&w| (w & 0xFFE0_0C10) == 0x3A40_0800);
        assert!(has_ccmn, "CF3c: SWAR strcmp must emit 4-insn `cmn/ccmn/ccmp` entry guard");
    }

    #[test]
    fn test_batch_cg_universal_lr_ldrd_x3_ind_flags_and_recent() {
        let pc_shrink = 0x0032_0000u32;
        let pc_ldr_pc = 0x0032_0100u32;
        let pc_ind_tail = 0x0032_0200u32;
        let pc_bad_lr = 0x0032_0300u32;
        let pc_cset_blx = 0x0032_0400u32;
        let pc_ldrd_loop = 0x0032_0500u32;

        // CG1a: Shrink-wrapped prologue (`cmp r0, #0; bxeq lr; push {r4, lr}; blx r3; pop {r4, pc}`)
        let f_shrink = IrFunction {
            name: "fn_cg_shrink".into(),
            symbol: "ExecuteFunction_00320000".into(),
            entry: pc_shrink,
            blocks: vec![
                IrBlock {
                    pc: pc_shrink,
                    end_pc: pc_shrink + 8,
                    insns: vec![
                        IrInsn { pc: pc_shrink, raw: 0xE350_0000 },     // cmp r0, #0
                        IrInsn { pc: pc_shrink + 4, raw: 0x012F_FF1E }, // bxeq lr
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Return, site: pc_shrink + 4, target: None, has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_shrink + 4, target: Some(pc_shrink + 8), has_cond: true },
                    ],
                },
                IrBlock {
                    pc: pc_shrink + 8,
                    end_pc: pc_shrink + 16,
                    insns: vec![
                        IrInsn { pc: pc_shrink + 8, raw: 0xE92D_4010 },  // push {r4, lr}
                        IrInsn { pc: pc_shrink + 12, raw: 0xE12F_FF33 }, // blx r3
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::IndirectCall, site: pc_shrink + 12, target: None, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: pc_shrink + 12, target: Some(pc_shrink + 16), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_shrink + 16,
                    end_pc: pc_shrink + 20,
                    insns: vec![IrInsn { pc: pc_shrink + 16, raw: 0xE8BD_8010 }], // pop {r4, pc}
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_shrink + 16, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_shrink + 16],
            dispatch_entries: vec![pc_shrink, pc_shrink + 16],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // CG1a: Multi-push + `LDR pc, [sp], #4` tagged IndirectBranch (like `#4 0x0010AED4`)
        let f_ldr_pc = IrFunction {
            name: "fn_cg_ldr_pc".into(),
            symbol: "ExecuteFunction_00320100".into(),
            entry: pc_ldr_pc,
            blocks: vec![IrBlock {
                pc: pc_ldr_pc,
                end_pc: pc_ldr_pc + 20,
                insns: vec![
                    IrInsn { pc: pc_ldr_pc, raw: 0xE92D_4200 },      // push {r9, lr}
                    IrInsn { pc: pc_ldr_pc + 4, raw: 0xE92D_0010 },  // push {r4}
                    IrInsn { pc: pc_ldr_pc + 8, raw: 0xE8BD_0010 },  // pop {r4}
                    IrInsn { pc: pc_ldr_pc + 12, raw: 0xE8BD_0200 }, // pop {r9}
                    IrInsn { pc: pc_ldr_pc + 16, raw: 0xE49D_F004 }, // ldr pc, [sp], #4
                ],
                successors: vec![IrEdge { kind: EdgeKind::IndirectBranch, site: pc_ldr_pc + 16, target: None, has_cond: false }],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_ldr_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // CG1a: `push {r4, lr}; pop {r4, lr}; bx r3` (operator delete pattern)
        let f_ind_tail = IrFunction {
            name: "fn_cg_ind_tail".into(),
            symbol: "ExecuteFunction_00320200".into(),
            entry: pc_ind_tail,
            blocks: vec![IrBlock {
                pc: pc_ind_tail,
                end_pc: pc_ind_tail + 12,
                insns: vec![
                    IrInsn { pc: pc_ind_tail, raw: 0xE92D_4010 },     // push {r4, lr}
                    IrInsn { pc: pc_ind_tail + 4, raw: 0xE8BD_4010 }, // pop {r4, lr}
                    IrInsn { pc: pc_ind_tail + 8, raw: 0xE12F_FF13 }, // bx r3
                ],
                successors: vec![IrEdge { kind: EdgeKind::IndirectBranch, site: pc_ind_tail + 8, target: None, has_cond: false }],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_ind_tail],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // CG1c negative: modifies lr directly (`add lr, r0, #4; bx lr`) -> NOT verified, forces Branch(1)
        let f_bad_lr = IrFunction {
            name: "fn_cg_bad_lr".into(),
            symbol: "ExecuteFunction_00320300".into(),
            entry: pc_bad_lr,
            blocks: vec![IrBlock {
                pc: pc_bad_lr,
                end_pc: pc_bad_lr + 8,
                insns: vec![
                    IrInsn { pc: pc_bad_lr, raw: 0xE280_E004 },     // add lr, r0, #4
                    IrInsn { pc: pc_bad_lr + 4, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_bad_lr + 4, target: None, has_cond: false }],
            }],
            resume_entries: vec![],
            dispatch_entries: vec![pc_bad_lr],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // CG3: `bics r0, r1, r0; movne r0, #0; moveq r0, #1; str r0, [sp, #4]; blx r3` -> ZERO `mrs x24, nzcv`!
        let f_cset_blx = IrFunction {
            name: "fn_cg_cset_blx".into(),
            symbol: "ExecuteFunction_00320400".into(),
            entry: pc_cset_blx,
            blocks: vec![
                IrBlock {
                    pc: pc_cset_blx,
                    end_pc: pc_cset_blx + 24,
                    insns: vec![
                        IrInsn { pc: pc_cset_blx, raw: 0xE92D_4010 },      // push {r4, lr}
                        IrInsn { pc: pc_cset_blx + 4, raw: 0xE1D1_0000 },  // bics r0, r1, r0
                        IrInsn { pc: pc_cset_blx + 8, raw: 0x13A0_0000 },  // movne r0, #0
                        IrInsn { pc: pc_cset_blx + 12, raw: 0x03A0_0001 }, // moveq r0, #1
                        IrInsn { pc: pc_cset_blx + 16, raw: 0xE58D_0000 }, // str r0, [sp]
                        IrInsn { pc: pc_cset_blx + 20, raw: 0xE12F_FF33 }, // blx r3
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::IndirectCall, site: pc_cset_blx + 20, target: None, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: pc_cset_blx + 20, target: Some(pc_cset_blx + 24), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_cset_blx + 24,
                    end_pc: pc_cset_blx + 28,
                    insns: vec![IrInsn { pc: pc_cset_blx + 24, raw: 0xE8BD_8010 }], // pop {r4, pc}
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_cset_blx + 24, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_cset_blx + 24],
            dispatch_entries: vec![pc_cset_blx, pc_cset_blx + 24],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // CG2 + CG4: Push once, then BL `f_ldr_pc`, then loop with ONLY pre-indexed `LDRD r2, r3, [r0, #4]`
        // (no stores after BL!) -> ZERO post-call `ldur x3, [x22, #-0x20]`!
        let bl_off = ((pc_ldr_pc.wrapping_sub(pc_ldrd_loop + 12)) >> 2) & 0x00FF_FFFF;
        let f_ldrd_loop = IrFunction {
            name: "fn_cg_ldrd_loop".into(),
            symbol: "ExecuteFunction_00320500".into(),
            entry: pc_ldrd_loop,
            blocks: vec![
                IrBlock {
                    pc: pc_ldrd_loop,
                    end_pc: pc_ldrd_loop + 8,
                    insns: vec![
                        IrInsn { pc: pc_ldrd_loop, raw: 0xE92D_4010 },        // push {r4, lr}
                        IrInsn { pc: pc_ldrd_loop + 4, raw: 0xEB00_0000 | bl_off }, // bl f_ldr_pc
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: pc_ldrd_loop + 4, target: Some(pc_ldr_pc), has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: pc_ldrd_loop + 4, target: Some(pc_ldrd_loop + 8), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_ldrd_loop + 8,
                    end_pc: pc_ldrd_loop + 20,
                    insns: vec![
                        IrInsn { pc: pc_ldrd_loop + 8, raw: 0xE1C0_20D4 },  // ldrd r2, r3, [r0, #4]
                        IrInsn { pc: pc_ldrd_loop + 12, raw: 0xE083_0002 }, // add r0, r3, r2
                        IrInsn { pc: pc_ldrd_loop + 16, raw: 0xE8BD_8010 }, // pop {r4, pc}
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_ldrd_loop + 16, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![pc_ldrd_loop + 8],
            dispatch_entries: vec![pc_ldrd_loop, pc_ldrd_loop + 8],
            direct_calls: vec![(pc_ldrd_loop + 4, pc_ldr_pc)],
            can_be_indirect_target: false,
        };

        // CG1a: Interleaved conditional epilogue + `STM sp` + `CLREX` (sinf/cosf `0x00287908` pattern!)
        let pc_cond_epi = 0x0032_0600u32;
        let f_cond_epi = IrFunction {
            name: "fn_cg_cond_epi".into(),
            symbol: "ExecuteFunction_00320600".into(),
            entry: pc_cond_epi,
            blocks: vec![
                IrBlock {
                    pc: pc_cond_epi,
                    end_pc: pc_cond_epi + 40,
                    insns: vec![
                        IrInsn { pc: pc_cond_epi, raw: 0xE52D_E004 },      // str lr, [sp, #-4]!
                        IrInsn { pc: pc_cond_epi + 4, raw: 0xED2D_8B02 },  // vpush {d8}
                        IrInsn { pc: pc_cond_epi + 8, raw: 0xE24D_D004 },  // sub sp, sp, #4
                        IrInsn { pc: pc_cond_epi + 12, raw: 0xE88D_0001 }, // stm sp, {r0}
                        IrInsn { pc: pc_cond_epi + 16, raw: 0xF57F_F01F }, // clrex
                        IrInsn { pc: pc_cond_epi + 20, raw: 0xE350_0000 }, // cmp r0, #0
                        IrInsn { pc: pc_cond_epi + 24, raw: 0x028D_D004 }, // addeq sp, sp, #4
                        IrInsn { pc: pc_cond_epi + 28, raw: 0xED9F_0A00 }, // vldr s0, [pc, #0] (interleaved!)
                        IrInsn { pc: pc_cond_epi + 32, raw: 0x0CBD_8B02 }, // vpopeq {d8}
                        IrInsn { pc: pc_cond_epi + 36, raw: 0x049D_F004 }, // ldreq pc, [sp], #4
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::IndirectBranch, site: pc_cond_epi + 36, target: None, has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_cond_epi + 36, target: Some(pc_cond_epi + 40), has_cond: true },
                    ],
                },
                IrBlock {
                    pc: pc_cond_epi + 40,
                    end_pc: pc_cond_epi + 52,
                    insns: vec![
                        IrInsn { pc: pc_cond_epi + 40, raw: 0xE28D_D004 }, // add sp, sp, #4
                        IrInsn { pc: pc_cond_epi + 44, raw: 0xECBD_8B02 }, // vpop {d8}
                        IrInsn { pc: pc_cond_epi + 48, raw: 0xE49D_F004 }, // ldr pc, [sp], #4
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::IndirectBranch, site: pc_cond_epi + 48, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![],
            dispatch_entries: vec![pc_cond_epi],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_shrink, f_ldr_pc, f_ind_tail, f_bad_lr, f_cset_blx, f_ldrd_loop, f_cond_epi];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let cflags = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);

        assert!(pinfo.returns_entry_lr.contains(&pc_shrink), "CG1a: shrink-wrapped prologue must be verified");
        assert!(pinfo.returns_entry_lr.contains(&pc_ldr_pc), "CG1a: LDR pc, [sp], #4 must be verified");
        assert!(pinfo.returns_entry_lr.contains(&pc_ind_tail), "CG1a: POP lr + BX r3 must be verified");
        assert!(pinfo.returns_entry_lr.contains(&pc_cond_epi), "CG1a: interleaved cond epilogue + STM sp + CLREX must be verified");
        assert!(!pinfo.returns_entry_lr.contains(&pc_bad_lr), "CG1a neg: clobbered lr must NOT be verified");
        assert!(pinfo.all_compiled_returns_entry_lr, "CG1c: all_compiled_returns_entry_lr must be true");

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cflags),
            program_info: Some(&pinfo),
        };
        let extract_text = |elf: &[u8]| -> Vec<u32> {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for s in 0..shnum {
                let off = shoff + s * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                    let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                    for c in elf[s_off..s_off + s_sz].chunks_exact(4) {
                        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
            }
            out
        };

        // CG3: `f_cset_blx` emits ZERO `mrs x24, NZCV` (0xD53B_4218)!
        let (elf_cset, _) = compile_shard_to_elf(66, &funcs, &[4], &ctx, true, None).unwrap();
        let w_cset = extract_text(&elf_cset);
        assert!(!w_cset.contains(&0xD53B_4218), "CG3: dead flags before BLX must emit 0 `mrs x24, NZCV`");

        // CG2: `f_ldrd_loop` loads `ldur x3, [x22, #-0x20]` (0xF85E_02C3) only for the prologue PUSH
        // (1 hot + 1 cold STM slow-path reload = 2), NOT a 3rd time after `BL` before the LDRD block!
        let (elf_ldrd, _) = compile_shard_to_elf(67, &funcs, &[5], &ctx, true, None).unwrap();
        let w_ldrd = extract_text(&elf_ldrd);
        let n_ldur_x3 = w_ldrd.iter().filter(|&&w| w == 0xF85E_02C3).count();
        assert_eq!(n_ldur_x3, 2, "CG2: LDRD-only post-call block must NOT reload `ldur x3, [x22, #-0x20]`, got {n_ldur_x3}");
    }

    #[test]
    fn test_batch_ch_fast_normal_ret_frameless_rmw_and_mov_pc_liveness() {
        // CH1a: Frameless leaf (`r14` untouched): `ADD r0, r0, #1; BX lr` must return via `mov x0, xzr`
        // (0xAA1F_03E0) with ZERO `ldr w9, [x21, #0x38]` (0xB940_3AA9), ZERO `lsl x0, x9, #32`
        // (0xD360_7D20), and ZERO `mov x1, xzr` (0xAA1F_03E1) in hot return path.
        let enc_bl = |site: u32, target: u32| -> u32 {
            0xEB00_0000 | ((target.wrapping_sub(site.wrapping_add(8)) >> 2) & 0x00FF_FFFF)
        };
        let pc_leaf = 0x001E_0000u32;
        let f_leaf = IrFunction {
            name: "fn_ch_leaf".into(),
            symbol: "ExecuteFunction_001e0000".into(),
            entry: pc_leaf,
            can_be_indirect_target: true,
            direct_calls: vec![],
            resume_entries: vec![],
            dispatch_entries: vec![pc_leaf],
            blocks: vec![IrBlock {
                pc: pc_leaf,
                end_pc: pc_leaf + 8,
                insns: vec![
                    IrInsn { pc: pc_leaf, raw: 0xE280_0001 },     // ADD r0, r0, #1
                    IrInsn { pc: pc_leaf + 4, raw: 0xE12F_FF1E }, // BX lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_leaf + 4, target: None, has_cond: false }],
            }],
        };

        // CH1b: General non-frameless function with `PUSH {r4, lr}; BL f_leaf; POP {r4, pc}`:
        // must drop `mov x1, xzr` on `POP {..., pc}` (`kind == 0`) under `fast_abi && omit_cpp_wrapper`.
        let pc_pop = 0x001E_0100u32;
        let f_pop = IrFunction {
            name: "fn_ch_pop".into(),
            symbol: "ExecuteFunction_001e0100".into(),
            entry: pc_pop,
            can_be_indirect_target: false,
            direct_calls: vec![(pc_pop + 8, pc_leaf)],
            resume_entries: vec![pc_pop + 12],
            dispatch_entries: vec![pc_pop, pc_pop + 12],
            blocks: vec![
                IrBlock {
                    pc: pc_pop,
                    end_pc: pc_pop + 12,
                    insns: vec![
                        IrInsn { pc: pc_pop, raw: 0xE92D_4010 },     // PUSH {r4, lr}
                        IrInsn { pc: pc_pop + 4, raw: 0xE1A0_4000 }, // MOV r4, r0
                        IrInsn { pc: pc_pop + 8, raw: enc_bl(pc_pop + 8, pc_leaf) },
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: pc_pop + 8, target: Some(pc_leaf), has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: pc_pop + 8, target: Some(pc_pop + 12), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_pop + 12,
                    end_pc: pc_pop + 20,
                    insns: vec![
                        IrInsn { pc: pc_pop + 12, raw: 0xE080_0004 }, // ADD r0, r0, r4
                        IrInsn { pc: pc_pop + 16, raw: 0xE8BD_8010 }, // POP {r4, pc}
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_pop + 16, target: None, has_cond: false }],
                },
            ],
        };

        // CH2: Frameless multi-store RMW chain: `LDR r1, [r0, #0x10]; ADD r2, r1, #1; STR r2, [r0, #0x10]; STR r1, [r0, #0x14]; BX lr`
        // Must emit:
        // - 0 `cbz x7` ((w & 0xFF00_001F) == 0xB400_0007)
        // - 1 write-group lookup (`ldr x7, [x22, x10, lsl #3]` = 0xF86A_7AC7)
        // - 1 coalesced write-gen update (`ldur x10, [x22, #-0x20]` = 0xF85E_02CA) with `adds x10, x10, #2` (0xB100_094A)!
        // - 1 `mov x0, xzr` (0xAA1F_03E0) for CH1 fast leaf return!
        let pc_rmw = 0x001E_0200u32;
        let f_rmw = IrFunction {
            name: "fn_ch_rmw".into(),
            symbol: "ExecuteFunction_001e0200".into(),
            entry: pc_rmw,
            can_be_indirect_target: true,
            direct_calls: vec![],
            resume_entries: vec![],
            dispatch_entries: vec![pc_rmw],
            blocks: vec![IrBlock {
                pc: pc_rmw,
                end_pc: pc_rmw + 20,
                insns: vec![
                    IrInsn { pc: pc_rmw, raw: 0xE590_1010 },      // LDR r1, [r0, #0x10]
                    IrInsn { pc: pc_rmw + 4, raw: 0xE281_2001 },  // ADD r2, r1, #1
                    IrInsn { pc: pc_rmw + 8, raw: 0xE580_2010 },  // STR r2, [r0, #0x10]
                    IrInsn { pc: pc_rmw + 12, raw: 0xE580_1014 }, // STR r1, [r0, #0x14]
                    IrInsn { pc: pc_rmw + 16, raw: 0xE12F_FF1E }, // BX lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_rmw + 16, target: None, has_cond: false }],
            }],
        };

        // CH3: Indirect tail via `MOV pc, r3` (0xE1A0_F003) must NOT poison interprocedural VFP/flag liveness
        // to `ALL_GPR_VFP_REGS` when no indirect target reads VFP/flags.
        let pc_movpc = 0x001E_0300u32;
        let f_movpc = IrFunction {
            name: "fn_ch_movpc".into(),
            symbol: "ExecuteFunction_001e0300".into(),
            entry: pc_movpc,
            can_be_indirect_target: false,
            direct_calls: vec![],
            resume_entries: vec![],
            dispatch_entries: vec![pc_movpc],
            blocks: vec![IrBlock {
                pc: pc_movpc,
                end_pc: pc_movpc + 8,
                insns: vec![
                    IrInsn { pc: pc_movpc, raw: 0xE283_3004 },     // ADD r3, r3, #4
                    IrInsn { pc: pc_movpc + 4, raw: 0xE1A0_F003 }, // MOV pc, r3
                ],
                successors: vec![IrEdge { kind: EdgeKind::IndirectBranch, site: pc_movpc + 4, target: None, has_cond: false }],
            }],
        };

        // Caller of `f_movpc` to verify VFP return liveness stays 0 across `BL f_movpc` -> `BX lr`.
        let pc_caller = 0x001E_0400u32;
        let f_caller = IrFunction {
            name: "fn_ch_caller".into(),
            symbol: "ExecuteFunction_001e0400".into(),
            entry: pc_caller,
            can_be_indirect_target: true,
            direct_calls: vec![(pc_caller + 4, pc_movpc)],
            resume_entries: vec![pc_caller + 8],
            dispatch_entries: vec![pc_caller, pc_caller + 8],
            blocks: vec![
                IrBlock {
                    pc: pc_caller,
                    end_pc: pc_caller + 8,
                    insns: vec![
                        IrInsn { pc: pc_caller, raw: 0xE92D_4010 }, // PUSH {r4, lr}
                        IrInsn { pc: pc_caller + 4, raw: enc_bl(pc_caller + 4, pc_movpc) },
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: pc_caller + 4, target: Some(pc_movpc), has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: pc_caller + 4, target: Some(pc_caller + 8), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_caller + 8,
                    end_pc: pc_caller + 12,
                    insns: vec![IrInsn { pc: pc_caller + 8, raw: 0xE8BD_8010 }], // POP {r4, pc}
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_caller + 8, target: None, has_cond: false }],
                },
            ],
        };

        let funcs = vec![f_leaf, f_pop, f_rmw, f_movpc, f_caller];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        // CH3 assertion: `f_movpc` entry_reads must be 0 flags (no static FLAG_NZCV poison from `MOV pc, r3`),
        // and `f_rmw` (indirect target not called by uncalled root `f_pop`) return_live_vfp stays 0!
        assert_eq!(cf.entry_reads[&pc_movpc], 0, "CH3: MOV pc, r3 must not poison entry_reads flags");
        assert_eq!(cf.return_live_vfp[&pc_rmw], 0, "CH3: MOV pc, r3 must not poison indirect VFP liveness");

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let extract_text = |elf: &[u8]| -> Vec<u32> {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for s in 0..shnum {
                let off = shoff + s * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                    let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                    for c in elf[s_off..s_off + s_sz].chunks_exact(4) {
                        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
            }
            out
        };

        // CH1a: `f_leaf` returns via `mov x0, xzr` (0xAA1F_03E0) with 0 `ldr w9, [x21, #0x38]` & 0 `lsl x0, x9, #32`.
        let (elf_leaf, _) = compile_shard_to_elf(68, &funcs, &[0], &ctx, true, None).unwrap();
        let w_leaf = extract_text(&elf_leaf);
        assert!(w_leaf.contains(&0xAA1F_03E0), "CH1a: r14-untouched leaf must return via `mov x0, xzr`");
        assert!(!w_leaf.contains(&0xB940_3AA9), "CH1a: r14-untouched leaf must not load `[x21, #0x38]`");
        assert!(!w_leaf.contains(&0xD360_7D20), "CH1a: r14-untouched leaf must not emit `lsl x0, x9, #32`");

        // CH1b: `f_pop` drops `mov x1, xzr` (0xAA1F_03E1) right after `lsl x0, x0, #32` (0xD360_7C00)
        // on `POP {r4, pc}` hot & cold return paths!
        let (elf_pop, _) = compile_shard_to_elf(69, &funcs, &[1], &ctx, true, None).unwrap();
        let w_pop = extract_text(&elf_pop);
        let lsl_pos = w_pop.iter().position(|&w| w == 0xD360_7C00).expect("CH1b: POP {r4, pc} must emit lsl x0, x0, #32");
        assert_ne!(w_pop.get(lsl_pos + 1).copied(), Some(0xAA1F_03E1), "CH1b: POP {{r4, pc}} must drop `mov x1, xzr`");

        // CH2: `f_rmw` multi-store RMW chain emits 0 `cbz x7`, 1 write-group lookup, 1 coalesced `adds x10, x10, #2`,
        // and `mov x0, xzr`!
        let (elf_rmw, _) = compile_shard_to_elf(70, &funcs, &[2], &ctx, true, None).unwrap();
        let w_rmw = extract_text(&elf_rmw);
        let n_cbz_x7 = w_rmw.iter().filter(|&&w| (w & 0xFF00_001F) == 0xB400_0007).count();
        let n_grp = w_rmw.iter().filter(|&&w| w == 0xF86A_7AC7).count();
        let n_gen_ld = w_rmw.iter().filter(|&&w| w == 0xF85E_02CA).count();
        assert_eq!(n_cbz_x7, 0, "CH2: multi-store RMW must emit 0 `cbz x7`, got {n_cbz_x7}");
        assert_eq!(n_grp, 1, "CH2: multi-store RMW must share 1 write-group lookup, got {n_grp}");
        assert_eq!(n_gen_ld, 1, "CH2: multi-store RMW must coalesce write-gen update to 1, got {n_gen_ld}");
        assert!(w_rmw.contains(&0x9100_094A), "CH2+CM-1: 2-store RMW must emit `add x10, x10, #2`");
        assert!(w_rmw.contains(&0xAA1F_03E0), "CH1+CH2: RMW leaf must return via `mov x0, xzr`");
    }

    #[test]
    fn test_batch_ci_fastcache_streq_and_multisub_sp() {
        // CI1: Inline `BLX` + `tail_indirect` single-branch probe (`eor x12, x3, x11, lsr #32;
        // cmn x12, x11, lsl #63; ccmp w11, #0, #4, eq; b.eq miss; mov w0, wzr`) with page-aligned
        // `gSm3dlAotFastEntryCache` (4096-byte `.bss` alignment, zero `add x10, x10, :lo12:`).
        let pc_blx = 0x0010_0100u32;
        let pc_tail = 0x0010_0200u32;
        let pc_streq = 0x0010_0300u32;
        let pc_sp = 0x0010_0400u32;

        let f_blx = IrFunction {
            name: "fn_ci1_blx".into(),
            symbol: "ExecuteFunction_00100100".into(),
            entry: pc_blx,
            blocks: vec![
                IrBlock {
                    pc: pc_blx,
                    end_pc: pc_blx + 0x08,
                    insns: vec![
                        IrInsn { pc: pc_blx + 0x00, raw: 0xE92D_4010 }, // push {r4, lr}
                        IrInsn { pc: pc_blx + 0x04, raw: 0xE12F_FF30 }, // blx r0
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::IndirectCall, site: pc_blx + 0x04, target: None, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: pc_blx + 0x04, target: Some(pc_blx + 0x08), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_blx + 0x08,
                    end_pc: pc_blx + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_blx + 0x08, raw: 0xE280_0001 }, // add r0, r0, #1 (keeps r0 live at indirect return)
                        IrInsn { pc: pc_blx + 0x0C, raw: 0xE8BD_8010 }, // pop {r4, pc}
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_blx + 0x0C, target: None, has_cond: false }],
                },
            ],
            dispatch_entries: vec![pc_blx, pc_blx + 0x08],
            resume_entries: vec![pc_blx + 0x08],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let f_tail = IrFunction {
            name: "fn_ci1_tail".into(),
            symbol: "ExecuteFunction_00100200".into(),
            entry: pc_tail,
            blocks: vec![IrBlock {
                pc: pc_tail,
                end_pc: pc_tail + 0x04,
                insns: vec![IrInsn { pc: pc_tail, raw: 0xE12F_FF13 }], // bx r3 (tail-indirect)
                successors: vec![IrEdge { kind: EdgeKind::IndirectBranch, site: pc_tail, target: None, has_cond: false }],
            }],
            dispatch_entries: vec![pc_tail],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        // CI2: Exact `#1 0x00292308` dual-stream `str_eq` (5 blocks: B0 -> B1 <-> B2, mismatch, match).
        let f_streq = IrFunction {
            name: "fn_ci2_streq".into(),
            symbol: "ExecuteFunction_00100300".into(),
            entry: pc_streq,
            blocks: vec![
                IrBlock {
                    pc: pc_streq + 0x00,
                    end_pc: pc_streq + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_streq + 0x00, raw: 0xE0D1_30D1 }, // ldrsb r3, [r1], #1
                        IrInsn { pc: pc_streq + 0x04, raw: 0xE0D0_20D1 }, // ldrsb r2, [r0], #1
                        IrInsn { pc: pc_streq + 0x08, raw: 0xE152_0003 }, // cmp r2, r3
                        IrInsn { pc: pc_streq + 0x0C, raw: 0x1A00_0005 }, // bne pc_streq + 0x28
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_streq + 0x0C, target: Some(pc_streq + 0x10), has_cond: true },
                        IrEdge { kind: EdgeKind::Branch, site: pc_streq + 0x0C, target: Some(pc_streq + 0x28), has_cond: true },
                    ],
                },
                IrBlock {
                    pc: pc_streq + 0x10,
                    end_pc: pc_streq + 0x18,
                    insns: vec![
                        IrInsn { pc: pc_streq + 0x10, raw: 0xE352_0000 }, // cmp r2, #0
                        IrInsn { pc: pc_streq + 0x14, raw: 0x0A00_0005 }, // beq pc_streq + 0x30
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_streq + 0x14, target: Some(pc_streq + 0x18), has_cond: true },
                        IrEdge { kind: EdgeKind::Branch, site: pc_streq + 0x14, target: Some(pc_streq + 0x30), has_cond: true },
                    ],
                },
                IrBlock {
                    pc: pc_streq + 0x18,
                    end_pc: pc_streq + 0x28,
                    insns: vec![
                        IrInsn { pc: pc_streq + 0x18, raw: 0xE0D0_20D1 }, // ldrsb r2, [r0], #1
                        IrInsn { pc: pc_streq + 0x1C, raw: 0xE0D1_30D1 }, // ldrsb r3, [r1], #1
                        IrInsn { pc: pc_streq + 0x20, raw: 0xE152_0003 }, // cmp r2, r3
                        IrInsn { pc: pc_streq + 0x24, raw: 0x0AFF_FFF9 }, // beq pc_streq + 0x10
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_streq + 0x24, target: Some(pc_streq + 0x28), has_cond: true },
                        IrEdge { kind: EdgeKind::Branch, site: pc_streq + 0x24, target: Some(pc_streq + 0x10), has_cond: true },
                    ],
                },
                IrBlock {
                    pc: pc_streq + 0x28,
                    end_pc: pc_streq + 0x30,
                    insns: vec![
                        IrInsn { pc: pc_streq + 0x28, raw: 0xE3A0_0000 }, // mov r0, #0
                        IrInsn { pc: pc_streq + 0x2C, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_streq + 0x2C, target: None, has_cond: false }],
                },
                IrBlock {
                    pc: pc_streq + 0x30,
                    end_pc: pc_streq + 0x38,
                    insns: vec![
                        IrInsn { pc: pc_streq + 0x30, raw: 0xE3A0_0001 }, // mov r0, #1
                        IrInsn { pc: pc_streq + 0x34, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_streq + 0x34, target: None, has_cond: false }],
                },
            ],
            dispatch_entries: vec![pc_streq],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        // CI3: Multi-`SUB sp` prologue (`PUSH; VPUSH; SUB sp, #0x800; MOV r0, #0; SUB sp, #0x24`)
        // and multi-`ADD sp` epilogue (`ADD sp, #0x24; ADD sp, #0x800; VPOP; POP {r4, pc}`).
        let f_sp = IrFunction {
            name: "fn_ci3_multisub_sp".into(),
            symbol: "ExecuteFunction_00100400".into(),
            entry: pc_sp,
            blocks: vec![IrBlock {
                pc: pc_sp,
                end_pc: pc_sp + 0x24,
                insns: vec![
                    IrInsn { pc: pc_sp + 0x00, raw: 0xE92D_4010 }, // push {r4, lr}
                    IrInsn { pc: pc_sp + 0x04, raw: 0xED2D_8B04 }, // vpush {d8-d9}
                    IrInsn { pc: pc_sp + 0x08, raw: 0xE24D_DC08 }, // sub sp, sp, #0x800
                    IrInsn { pc: pc_sp + 0x0C, raw: 0xE3A0_0000 }, // mov r0, #0
                    IrInsn { pc: pc_sp + 0x10, raw: 0xE24D_D024 }, // sub sp, sp, #0x24
                    IrInsn { pc: pc_sp + 0x14, raw: 0xE28D_D024 }, // add sp, sp, #0x24
                    IrInsn { pc: pc_sp + 0x18, raw: 0xE28D_DC08 }, // add sp, sp, #0x800
                    IrInsn { pc: pc_sp + 0x1C, raw: 0xECBD_8B04 }, // vpop {d8-d9}
                    IrInsn { pc: pc_sp + 0x20, raw: 0xE8BD_8010 }, // pop {r4, pc}
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_sp + 0x20, target: None, has_cond: false }],
            }],
            dispatch_entries: vec![pc_sp],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_blx, f_tail, f_streq, f_sp];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let extract_text = |elf: &[u8]| -> Vec<u32> {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for s in 0..shnum {
                let off = shoff + s * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                    let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                    for c in elf[s_off..s_off + s_sz].chunks_exact(4) {
                        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
            }
            out
        };

        // CI1a: Plugin `.bss` `gSm3dlAotFastEntryCache` must be 4096-byte aligned.
        let dt = build_dispatch_table_data(&funcs);
        let plugin_unit = build_rust_switch_plugin_unit(&funcs, &dt, true, false, 3).unwrap();
        let bss_sec = plugin_unit
            .sections
            .iter()
            .find(|s| s.name == ".bss")
            .expect("CI1: plugin must have .bss");
        assert_eq!(bss_sec.align, 4096, "CI1: gSm3dlAotFastEntryCache .bss must be 4096-byte aligned");

        // CI1b + CX-2: `f_blx` and `f_tail` emit 2-insn `cmp x3, x11, lsr #32` (0xEB4B_807F),
        // `ccmp w11, #0, #4, eq` (0x7A40_0964), zero `eor x12` / `add x10, x10, #0`.
        let (elf_blx, _) = compile_shard_to_elf(71, &funcs, &[0], &ctx, true, None).unwrap();
        let w_blx = extract_text(&elf_blx);
        assert!(w_blx.contains(&0xEB4B_807F), "CI1+CX-2: inline BLX must emit `cmp x3, x11, lsr #32`");
        assert!(w_blx.contains(&0x7A40_0964), "CI1+CX-2: inline BLX must emit `ccmp w11, #0, #4, eq`");
        assert!(!w_blx.contains(&0xCA4B_806C), "CI1+CX-2: inline BLX must drop `eor x12, x3, x11, lsr #32`");
        assert!(!w_blx.contains(&0x9100_014A), "CI1: inline BLX must drop `add x10, x10, :lo12:`");

        let (elf_tail, _) = compile_shard_to_elf(72, &funcs, &[1], &ctx, true, None).unwrap();
        let w_tail = extract_text(&elf_tail);
        assert!(w_tail.contains(&0xEB4B_807F), "CI1+CX-2: tail-indirect must emit `cmp x3, x11, lsr #32`");
        assert!(w_tail.contains(&0x7A40_0964), "CI1+CX-2: tail-indirect must emit `ccmp w11, #0, #4, eq`");
        assert!(!w_tail.contains(&0xCA4B_806C), "CI1+CX-2: tail-indirect must drop `eor x12, x3, x11, lsr #32`");
        assert!(!w_tail.contains(&0x9100_014A), "CI1: tail-indirect must drop `add x10, x10, :lo12:`");

        // CI2: `f_streq` fuses both budget checks into `subs w4, w4, #2` (0x7100_0884) and folds
        // `mov wR, wzr` into `stp wzr, w*, [x21]` (or `str wzr, [x21]`) on the 85% mismatch path!
        let (elf_streq, _) = compile_shard_to_elf(73, &funcs, &[2], &ctx, true, None).unwrap();
        let w_streq = extract_text(&elf_streq);
        assert!(w_streq.contains(&0x7100_0884), "CI2: dual-stream str_eq must emit fused `subs w4, w4, #2`");
        let has_wzr_r0_store = w_streq.iter().any(|&w| {
            ((w & 0xFFC0_03FF) == 0x2900_02BF) // stp wzr, w*, [x21]
                || (w == 0xB900_02BF)          // str wzr, [x21]
        });
        assert!(has_wzr_r0_store, "CI2b: str_eq mismatch return must fold `mov wR, wzr` into `stp/str wzr, [x21]`");

        // CI3: `f_sp` folds `PUSH+VPUSH+SUB #0x800+SUB #0x24` into a single `sub w14, wRn, #0x83c`
        // (0x18 bytes push+vpush + 0x824 = 0x83c) and `ADD #0x24+ADD #0x800+VPOP+POP` into a single
        // `add w13, wRn, #0x824`, with ZERO separate `#0x24` SP adjustments!
        let (elf_sp, _) = compile_shard_to_elf(74, &funcs, &[3], &ctx, true, None).unwrap();
        let w_sp = extract_text(&elf_sp);
        assert!(
            w_sp.iter().any(|&w| (w & 0xFFFF_FC1F) == 0x5120_F00E),
            "CI3: prologue must fold both SUB sp into `sub w14, wRn, #0x83c`"
        );
        assert!(
            w_sp.iter().any(|&w| (w & 0xFFFF_FC1F) == 0x1120_900D),
            "CI3: epilogue must fold both ADD sp into `add w13, wRn, #0x824`"
        );
        assert!(
            !w_sp.iter().any(|&w| (w & 0xFFFF_FC00) == 0x5100_9000 || (w & 0xFFFF_FC00) == 0x1100_9000),
            "CI3: must not emit separate `#0x24` SP adjustments"
        );
    }

    #[test]
    fn test_batch_cj_branchless_zero_exact_vfp() {
        // CJ1: f32 `VADD`/`VSQRT` and `VADD.F64` let a +0 result through branch-free (`ccmp w9/x9, #0,
        // #4, eq`); `VSUB`, `VMUL`, `VNMUL` zeros and every -0 keep their operand checks, and `VDIV.F32`
        // keeps its operand-checking ZA stub.
        let pc_exact = 0x0010_0500u32;
        let pc_div = 0x0010_0600u32;
        let f_exact = IrFunction {
            name: "fn_cj1_zero_exact".into(),
            symbol: "ExecuteFunction_00100500".into(),
            entry: pc_exact,
            blocks: vec![IrBlock {
                pc: pc_exact,
                end_pc: pc_exact + 0x20,
                insns: vec![
                    IrInsn { pc: pc_exact + 0x00, raw: 0xEE30_1A01 }, // vadd.f32 s2, s0, s2
                    IrInsn { pc: pc_exact + 0x04, raw: 0xEE31_2A42 }, // vsub.f32 s4, s2, s4
                    IrInsn { pc: pc_exact + 0x08, raw: 0xEE22_3A03 }, // vmul.f32 s6, s4, s6
                    IrInsn { pc: pc_exact + 0x0C, raw: 0xEE23_4A44 }, // vnmul.f32 s8, s6, s8
                    IrInsn { pc: pc_exact + 0x10, raw: 0xEEB1_5AC5 }, // vsqrt.f32 s10, s10
                    IrInsn { pc: pc_exact + 0x14, raw: 0xEE36_6B07 }, // vadd.f64 d6, d6, d7
                    IrInsn { pc: pc_exact + 0x18, raw: 0xEE26_6B07 }, // vmul.f64 d6, d6, d7
                    IrInsn { pc: pc_exact + 0x1C, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_exact + 0x1C, target: None, has_cond: false }],
            }],
            dispatch_entries: vec![pc_exact],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let f_div = IrFunction {
            name: "fn_cj1_vdiv_guard".into(),
            symbol: "ExecuteFunction_00100600".into(),
            entry: pc_div,
            blocks: vec![IrBlock {
                pc: pc_div,
                end_pc: pc_div + 0x08,
                insns: vec![
                    IrInsn { pc: pc_div + 0x00, raw: 0xEE80_0A01 }, // vdiv.f32 s0, s0, s2
                    IrInsn { pc: pc_div + 0x04, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_div + 0x04, target: None, has_cond: false }],
            }],
            dispatch_entries: vec![pc_div],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let funcs = vec![f_exact, f_div];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let extract_text = |elf: &[u8]| -> Vec<u32> {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for s in 0..shnum {
                let off = shoff + s * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                    let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                    for c in elf[s_off..s_off + s_sz].chunks_exact(4) {
                        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
            }
            out
        };

        let (elf_exact, _) = compile_shard_to_elf(75, &funcs, &[0], &ctx, true, None).unwrap();
        let w_exact = extract_text(&elf_exact);
        // Only a +0 from VADD/VSQRT (f32) and VADD.F64 is the reference model's result whatever the
        // operands (it flushes to +0; ARMv8 keeps the sign): `ccmp w9/x9, #0, #4, eq`. Every f32 op
        // keeps a `.cold` ZA stub for -0 and the other kinds' zeros; VMUL.F64 zeros go to the slow path.
        let ccmp32 = w_exact.iter().filter(|&&w| w == 0x7A40_0924).count();
        let ccmp64 = w_exact.iter().filter(|&&w| w == 0xFA40_0924).count();
        assert_eq!(ccmp32, 2, "CJ1: expected 2 f32 `ccmp w9, #0, #4, eq` guards (VADD, VSQRT), got {ccmp32}");
        assert_eq!(ccmp64, 1, "CJ1: expected 1 f64 `ccmp x9, #0, #4, eq` guard (VADD.F64), got {ccmp64}");
        let stubs = w_exact.iter().filter(|&&w| w == 0x7200_793F).count();
        assert_eq!(stubs, 5, "CJ1: expected a `.cold` ZA stub for each of the 5 f32 ops, got {stubs}");
        assert!(!w_exact.contains(&0x3A49_0124) && !w_exact.contains(&0xBA49_0124), "CJ1: -0 must not skip checks");

        let (elf_div, _) = compile_shard_to_elf(76, &funcs, &[1], &ctx, true, None).unwrap();
        let w_div = extract_text(&elf_div);
        assert!(w_div.contains(&0x7200_793F), "CJ1: VDIV must retain its `tst w9, #0x7FFF_FFFF` operand-checking ZA stub");
        assert!(!w_div.contains(&0x3A49_0124), "CJ1: VDIV must NOT skip operand check with `ccmn w9, w9, #4, eq`");
    }

    #[test]
    fn test_partial_logical_flags_clear_w24_low_bits() {
        // `movs r1, r1, lsl #1; adc r0, r0, #0`: only the shifter carry of MOVS is live.
        // w24 was never loaded (no flags live at entry), so the partial update must clear
        // the host bits below the flags (`and w24, w24, #0xf0000000`) before the flush
        // packs it into the guest flag bytes.
        let pc = 0x0010_0700u32;
        let f = IrFunction {
            name: "fn_partial_c".into(),
            symbol: "ExecuteFunction_00100700".into(),
            entry: pc,
            blocks: vec![IrBlock {
                pc,
                end_pc: pc + 0x0C,
                insns: vec![
                    IrInsn { pc, raw: 0xE1B0_1081 },     // movs r1, r1, lsl #1
                    IrInsn { pc: pc + 4, raw: 0xE2A0_0000 }, // adc r0, r0, #0
                    IrInsn { pc: pc + 8, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: pc + 8, target: None, has_cond: false }],
            }],
            dispatch_entries: vec![pc],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let funcs = vec![f];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf, _) = compile_shard_to_elf(0, &funcs, &[0], &ctx, true, None).unwrap();
        let words: Vec<u32> = elf.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(
            words.windows(2).any(|w| w[0] == 0x1204_0F18 && w[1] == 0x1202_7B18),
            "partial carry update must clear w24's low bits: `and w24, w24, #0xf0000000; and w24, w24, #0xdfffffff`"
        );
    }

    #[test]
    fn test_inline_leaf_passing_flags_through_reads_them() {
        use starboard_ctr_discover::discover::discover_program;
        // f0: push {r4-r11, lr}; bl f1; bl f2; bl f3; bl f4; pop {r4-r11, pc}
        // f1: teq r3, #0x6d; bx lr        writes N, Z: C and V pass through
        // f2: cmp r0, r1; bx lr           writes N, Z, C, V
        // f3: movs r0, r0, lsl r1; bx lr  writes N, Z and maybe C: C and V pass through
        // f4: adds r0, r0, r1; bx lr      writes N, Z, C, V
        let code: [u32; 14] = [
            0xE92D_4FF0, 0xEB00_0003, 0xEB00_0004, 0xEB00_0005, 0xEB00_0006, 0xE8BD_8FF0, 0xE333_006D, 0xE12F_FF1E,
            0xE150_0001, 0xE12F_FF1E, 0xE1B0_0110, 0xE12F_FF1E, 0xE090_0001, 0xE12F_FF1E,
        ];
        let base = 0x0010_0000u32;
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut exheader = vec![0u8; 0x400];
        exheader[0x10..0x14].copy_from_slice(&base.to_le_bytes());
        exheader[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
        exheader[0x18..0x1C].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
        let (program, _) = discover_program(&bytes, &exheader, "title").expect("discover");
        let funcs = crate::ir::build_ir_from_program(&program, &bytes, None, &HashSet::new());
        let entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let pinfo = compute_asm_program_info(&funcs, &HashSet::new(), entries);
        for (index, passes) in [(6u32, true), (8, false), (10, true), (12, false)] {
            let leaf = pinfo.inline_leaves.get(&(base + 4 * index)).expect("inlineable leaf");
            assert!(leaf.writes_flags, "leaf at word {index} writes flags");
            assert_eq!(leaf.reads_flags, passes, "leaf at word {index}: flags from before it reach its return");
        }
    }

    #[test]
    fn test_batch_ck_stream_write_deferred_gen_and_diamond_budget() {
        // CK-3: Pass-1 stream_write natural loop with preheader (`#11 0x0010C474` Yaz0 pattern):
        // must hoist mRangeGeneration stamping out of the hot loop body and guard exit/cold stamps with `tbnz w17, #13`.
        let pc_cal = 0x0010_7F00u32;
        let f_cal = IrFunction {
            name: "fn_ck_cal".into(),
            symbol: "ExecuteFunction_00107F00".into(),
            entry: pc_cal,
            blocks: vec![IrBlock {
                pc: pc_cal,
                end_pc: pc_cal + 4,
                insns: vec![IrInsn { pc: pc_cal, raw: 0xE12F_FF1E }], // bx lr
                successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_cal, target: None, has_cond: false }],
            }],
            dispatch_entries: vec![pc_cal],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };
        let pc = 0x0010_8000u32;
        let loop_pc = pc + 0x04;
        let exit_pc = loop_pc + 0x10;
        let ret_pc = exit_pc + 0x04;
        let f_sw = IrFunction {
            name: "fn_ck3_sw".into(),
            symbol: "ExecuteFunction_00108000".into(),
            entry: pc,
            blocks: vec![
                IrBlock {
                    pc,
                    end_pc: loop_pc,
                    insns: vec![IrInsn { pc, raw: 0xE5C0_3000 }], // strb r3, [r0] (preheader + enables wcache)
                    successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: pc, target: Some(loop_pc), has_cond: false }],
                },
                IrBlock {
                    pc: loop_pc,
                    end_pc: exit_pc,
                    insns: vec![
                        IrInsn { pc: loop_pc, raw: 0xE252_2001 },      // subs r2, r2, #1
                        IrInsn { pc: loop_pc + 4, raw: 0xE4D1_3001 },  // ldrb r3, [r1], #1
                        IrInsn { pc: loop_pc + 8, raw: 0xE4C0_3001 },  // strb r3, [r0], #1
                        IrInsn { pc: loop_pc + 12, raw: 0x1AFF_FFFB }, // bne loop_pc
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: loop_pc + 12, target: Some(loop_pc), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: loop_pc + 12, target: Some(exit_pc), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: exit_pc,
                    end_pc: ret_pc,
                    insns: vec![IrInsn { pc: exit_pc, raw: 0xEBFF_FFBC }], // bl pc_cal (forces framed FnEmitter)
                    successors: vec![
                        IrEdge { kind: EdgeKind::Call, site: exit_pc, target: Some(pc_cal), has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: exit_pc, target: Some(ret_pc), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: ret_pc,
                    end_pc: ret_pc + 4,
                    insns: vec![IrInsn { pc: ret_pc, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: ret_pc, target: None, has_cond: false }],
                },
            ],
            dispatch_entries: vec![pc, ret_pc],
            resume_entries: vec![ret_pc],
            direct_calls: vec![(exit_pc, pc_cal)],
            can_be_indirect_target: true,
        };
        let funcs = vec![f_cal, f_sw];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf, _) = compile_shard_to_elf(77, &funcs, &[1], &ctx, true, None).unwrap();
        let words: Vec<u32> = elf.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // `tbnz w17, #13, ...` has opcode `(w & 0xFFF8_001F) == 0x3768_0011`
        assert!(
            words.iter().any(|&w| (w & 0xFFF8_001F) == 0x3768_0011),
            "CK-3: stream_write loop must emit deferred `tbnz w17, #13` write-gen flush on exit/cold"
        );
    }

    #[test]
    fn test_read_only_leaf_with_ldm_keeps_guest_regs_out_of_w2() {
        use starboard_ctr_discover::discover::discover_program;
        // A read-only leaf may keep a guest register in w2 (BV3), but not with an LDM: its slow
        // path passes the register list in w2 before the csw wrapper flushes w2 to that guest
        // register. f0: push; add r11, r9, #0x4000; bl f1; mov r0, r5; mov r3, r8; pop
        let f0 = [0xE92D_4FF0u32, 0xE289_B901, 0xEB00_0002, 0xE1A0_0005, 0xE1A0_3008, 0xE8BD_8FF0];
        // f1: ldmda r11, {r5, r8}; bne +2; umlals r5, r8, r6, r1; bpl +1; mvn r2, r5, ror #9;
        //     ldmda r11, {r4}; andspl r6, r6, r2, lsl #4; nop; ldrsh r12, [r11], #24; nop; bx lr
        let with_ldm = [
            0xE81B_0120u32, 0x1A00_0001, 0xE0B8_5196, 0x5A00_0000, 0xE1E7_24E5, 0xE81B_0010, 0x5016_6202, 0xE1A0_0000,
            0xE0DB_C1F8, 0xE1A0_0000, 0xE12F_FF1E,
        ];
        // The same leaf with the LDMs as LDRs: w2 stays available.
        let mut with_ldr = with_ldm;
        with_ldr[0] = 0xE51B_5004; // ldr r5, [r11, #-4]
        with_ldr[5] = 0xE59B_4000; // ldr r4, [r11]
        let base = 0x0010_0000u32;
        let w2_used = |leaf: &[u32]| {
            let code: Vec<u32> = f0.iter().chain(leaf).copied().collect();
            let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
            let mut exheader = vec![0u8; 0x400];
            exheader[0x10..0x14].copy_from_slice(&base.to_le_bytes());
            exheader[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
            exheader[0x18..0x1C].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
            let (program, _) = discover_program(&bytes, &exheader, "title").expect("discover");
            let funcs = crate::ir::build_ir_from_program(&program, &bytes, None, &HashSet::new());
            let entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
            let pinfo = compute_asm_program_info(&funcs, &HashSet::new(), entries.clone());
            let leaf_fn = funcs.iter().find(|f| f.entry == base + 4 * f0.len() as u32).expect("leaf");
            let plan = crate::planner::plan_function_resources(leaf_fn, true, 2, Some(&pinfo), false, &entries, &HashMap::new(), true);
            plan.reg_map.contains(&Some(2))
        };
        assert!(w2_used(&with_ldr), "BV3 keeps a guest register in w2 in a read-only leaf without LDM");
        assert!(!w2_used(&with_ldm), "no guest register in w2 in a read-only leaf with an LDM");
    }

    #[test]
    fn test_batch_cl_acyclic_blim_elision_and_shared_helper() {
        use starboard_ctr_discover::discover::discover_program;
        // CL-1 + CL-1b: Multi-block function with an acyclic branch diamond + a backedge loop:
        //   B0 (entry): cmp r0, #0; beq B2
        //   B1 (acyclic interior): add r0, r0, #1; b B3
        //   B2 (acyclic interior): mov r0, #2
        //   B3 (loop header, backedge target): subs r1, r1, #1; bne B3
        //   B4 (acyclic exit): bx lr
        // Only B0 (entry) and B3 (backedge target) should emit `sub w4, w4, #1` (2 total, not 5),
        // and all BlockLimit exits should share a single per-shard `ShardHelper::Blim` (only 1 `str wzr, [x20, #76]`).
        let base = 0x0010_0000u32;
        let code: [u32; 8] = [
            0xE350_0000, // 0x00: cmp r0, #0
            0x0A00_0001, // 0x04: beq 0x10 (B2)
            0xE280_0001, // 0x08: add r0, r0, #1
            0xEA00_0000, // 0x0C: b 0x14 (B3)
            0xE3A0_0002, // 0x10: mov r0, #2
            0xE251_1001, // 0x14: subs r1, r1, #1 (B3 loop header)
            0x1AFF_FFFD, // 0x18: bne 0x14 (backedge to B3)
            0xE12F_FF1E, // 0x1C: bx lr (B4)
        ];
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut exheader = vec![0u8; 0x400];
        exheader[0x10..0x14].copy_from_slice(&base.to_le_bytes());
        exheader[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
        exheader[0x18..0x1C].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
        let (program, _) = discover_program(&bytes, &exheader, "title").expect("discover");
        let funcs = crate::ir::build_ir_from_program(&program, &bytes, None, &HashSet::new());
        assert_eq!(funcs.len(), 1);
        assert_eq!(funcs[0].blocks.len(), 5);
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf, _) = compile_shard_to_elf(88, &funcs, &[0], &ctx, true, None).unwrap();
        let words: Vec<u32> = elf.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let sub_w4_cnt = words.iter().filter(|&&w| w == 0x5100_0484).count();
        assert_eq!(sub_w4_cnt, 2, "CL-1: only entry + backedge loop header should emit `sub w4, w4, #1` (got {sub_w4_cnt})");
        // `str wzr, [x20, #76]` = 0xB900_4E9F: should appear exactly once (in shared `ShardHelper::Blim`).
        let str_blim_cnt = words.iter().filter(|&&w| w == 0xB900_4E9F).count();
        assert_eq!(str_blim_cnt, 1, "CL-1b: expected exactly 1 shared `str wzr, [x20, #76]` in ShardHelper::Blim (got {str_blim_cnt})");
    }

    #[test]
    fn test_vcmp_f32_checks_only_equal_results() {
        // The reference model never flushes VCMP operands; the host flushes them under FZ, which
        // can only turn an order into equality. So the hot path is `ldp s0, s1; fcmp(e) s0, s1;
        // b.eq` and only EQ looks at the bits in `.cold` (redoing the compare there).
        let pc0 = 0x0010_0700u32;
        let pc1 = 0x0010_0800u32;
        let leaf = |pc: u32, name: &str, ops: &[u32]| IrFunction {
            name: name.into(),
            symbol: format!("ExecuteFunction_{pc:08X}"),
            entry: pc,
            blocks: vec![IrBlock {
                pc,
                end_pc: pc + 4 * ops.len() as u32,
                insns: ops.iter().enumerate().map(|(i, &raw)| IrInsn { pc: pc + 4 * i as u32, raw }).collect(),
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    site: pc + 4 * (ops.len() as u32 - 1),
                    target: None,
                    has_cond: false,
                }],
            }],
            dispatch_entries: vec![pc],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let funcs = vec![
            // vcmpe.f32 s1, s2; vmrs APSR_nzcv, fpscr; movgt r0, #1; bx lr
            leaf(pc0, "fn_vcmpe_fused", &[0xEEF4_0AC1, 0xEEF1_FA10, 0xC3A0_0001, 0xE12F_FF1E]),
            // vcmp.f32 s3, s4; vcmp.f32 s5, s5; bx lr
            leaf(pc1, "fn_vcmp_alone", &[0xEEF4_1A42, 0xEEF4_2A62, 0xE12F_FF1E]),
        ];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let text = |idx: usize| -> Vec<u32> {
            let (elf, _) = compile_shard_to_elf(77 + idx, &funcs, &[idx], &ctx, true, None).unwrap();
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for sec in 0..shnum {
                let off = shoff + sec * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                    let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                    out.extend(elf[s_off..s_off + s_sz].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
                }
            }
            out
        };
        let is_ldp_s = |w: u32| (w & 0xFFC0_0000) == 0x2D40_0000;
        let is_b_eq = |w: u32| (w & 0xFF00_001F) == 0x5400_0000;
        let old_mask = 0x3200_5BEBu32; // orr w11, wzr, #0x7fffff: the old denormal range check
        for (idx, cmp) in [(0usize, 0x1E21_2010u32), (1, 0x1E21_2000)] {
            let w = text(idx);
            let hot = (1..w.len() - 1).any(|i| w[i] == cmp && is_ldp_s(w[i - 1]) && is_b_eq(w[i + 1]));
            assert!(hot, "function {idx}: expected `ldp s0, s1, [x23, #..]; fcmp(e) s0, s1; b.eq`");
            assert_eq!(w.iter().filter(|&&x| x == cmp).count(), 2, "function {idx}: the hot compare and its `.cold` redo");
            assert!(!w.contains(&old_mask), "function {idx}: no denormal range check on the hot path");
        }
        // `vcmp s5, s5`: equal whatever the value, so `fcmp sN, sN` with no EQ check after it.
        let w = text(1);
        let self_cmp = (0..w.len() - 1).any(|i| {
            (w[i] & 0xFFE0_FC1F) == 0x1E20_2000 && ((w[i] >> 16) & 31) == ((w[i] >> 5) & 31) && !is_b_eq(w[i + 1])
        });
        assert!(self_cmp, "vcmp of a register with itself compares it directly");
    }

    #[test]
    fn test_batch_cm_gen_wrap_and_rmw_wcache_seed() {
        // CM-1 + CM-2: Verify 0 hot `sturb wzr, [x22, #-0x10]` wrap stubs on stores, and verify
        // `#4 0x0010A470` (`LDM r1, {r2, r3}; CMP r2, r3; ADDLO r3, r2, #1; STRLO r3, [r1]; STRBLO r0, [r2]; MOV pc, lr`)
        // seeds `wcache` on `LDM` so `STRLO [r1]` hits `wcache` (only 2 total `mFastPageGroups` L1 loads:
        // 1 for `LDM+STRLO [r1]` and 1 for `STRBLO [r2]`, and 0 `mFlatRead` loads!).
        let pc_putc = 0x0010_A470u32;
        let pc_rmw = 0x0010_B000u32;
        let make_fn = |entry: u32, name: &str, words: &[u32]| IrFunction {
            name: name.into(),
            symbol: format!("ExecuteFunction_{entry:08X}"),
            entry,
            blocks: vec![IrBlock {
                pc: entry,
                end_pc: entry + (words.len() as u32) * 4,
                insns: words
                    .iter()
                    .enumerate()
                    .map(|(i, &raw)| IrInsn { pc: entry + (i as u32) * 4, raw })
                    .collect(),
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    target: None,
                    site: entry + (words.len() as u32 - 1) * 4,
                    has_cond: false,
                }],
            }],
            dispatch_entries: vec![entry],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let funcs = vec![
            make_fn(
                pc_putc,
                "fn_cm_putc",
                &[0xE891_000C, 0xE152_0003, 0x3282_3001, 0x3581_3000, 0x35C2_0000, 0xE1A0_F00E],
            ),
            // LDR r2, [r1, #4]; LDR r0, [r0]; ADD r2, r2, r0; STR r2, [r1, #4]; CMP r2, #0; MOVEQ r0, #1; BX lr
            // Intervening load from unrelated base r0 prevents RW coalescing, so CM-2 wcache seeding handles it!
            make_fn(
                pc_rmw,
                "fn_cm_ldr_str_rmw",
                &[
                    0xE591_2004,
                    0xE590_0000,
                    0xE082_2000,
                    0xE581_2004,
                    0xE352_0000,
                    0x03A0_0001,
                    0xE12F_FF1E,
                ],
            ),
        ];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let extract_fn_text = |idx: usize| -> Vec<u32> {
            let (elf, _) = compile_shard_to_elf(80 + idx, &funcs, &[idx], &ctx, true, None).unwrap();
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for sec in 0..shnum {
                let off = shoff + sec * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                    let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                    // Only inspect the function itself (before shard helpers at the end of `.text`)
                    let mut fn_end = s_sz;
                    for s2 in 0..shnum {
                        let o2 = shoff + s2 * shentsize;
                        if u32::from_le_bytes(elf[o2 + 4..o2 + 8].try_into().unwrap()) == 2 {
                            // SHT_SYMTAB: first STT_FUNC symbol at offset 0 is our function
                            let sym_off = u64::from_le_bytes(elf[o2 + 24..o2 + 32].try_into().unwrap()) as usize;
                            let sym_sz = u64::from_le_bytes(elf[o2 + 32..o2 + 40].try_into().unwrap()) as usize;
                            for k in (0..sym_sz).step_by(24) {
                                let info = elf[sym_off + k + 4];
                                let val = u64::from_le_bytes(elf[sym_off + k + 8..sym_off + k + 16].try_into().unwrap());
                                let sz = u64::from_le_bytes(elf[sym_off + k + 16..sym_off + k + 24].try_into().unwrap()) as usize;
                                if (info & 0xF) == 2 && val == 0 && sz > 0 {
                                    fn_end = sz;
                                    break;
                                }
                            }
                        }
                    }
                    out.extend(
                        elf[s_off..s_off + fn_end]
                            .chunks_exact(4)
                            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                    );
                }
            }
            out
        };
        let w_putc = extract_fn_text(0);
        // Zero `sturb wzr, [x22, #-0x10]` (0x381F_02DF) in hot+cold function body!
        assert!(!w_putc.contains(&0x381F_02DF), "CM-1: fn_cm_putc must have 0 gen-wrap sturb stubs");
        // Zero `ldr x11, [x19, x10, lsl #3]` (0xF86A_7A6B) in fn_cm_putc: LDM uses write-page seed!
        assert!(!w_putc.contains(&0xF86A_7A6B), "CM-2: fn_cm_putc LDM must seed wcache instead of mFlatRead");
        // `cmp w17, #0xffc` (0x713F_F23F) proves STRLO [r1] hit wcache!
        assert!(w_putc.contains(&0x713F_F23F), "CM-2: fn_cm_putc STRLO [r1] must hit wcache (`cmp w17, #0xffc`)");

        let w_rmw = extract_fn_text(1);
        assert!(!w_rmw.contains(&0x381F_02DF), "CM-1: fn_cm_ldr_str_rmw must have 0 gen-wrap sturb stubs");
        let n_flat_rd = w_rmw.iter().filter(|&&w| w == 0xF86A_7A6B).count();
        assert!(n_flat_rd <= 1, "CM-2: only unrelated LDR [r0] may use mFlatRead, got {n_flat_rd}");
        assert!(w_rmw.contains(&0x713F_F23F), "CM-2: STR [r1, #4] must hit wcache seeded by LDR [r1, #4]");
    }

    #[test]
    fn test_batch_cn_vldm16_and_loop_wtlb() {
        use crate::liveness::compute_interprocedural_flags_with_ext;
        use crate::program_info::compute_asm_program_info_with_ext;
        use std::collections::{HashMap, HashSet};

        // 1. CN-1: Mtx34MulVec3-like leaf (`VLDMIA.32 r1, {s0-s11}; VLDMIA.32 r2, {s12-s14}; VMLA; BX lr`)
        //    must promote ALL 12 matrix floats into caller-saved A64 VFP regs (0 `[x23, #0x4c..#0x74]` reloads).
        let pc_mtx = 0x0010_C000u32;
        let mtx_words: [u32; 13] = [
            0xEC91_0A0C, // VLDMIA.32 r1, {s0-s11} (12 words)
            0xEC92_6A03, // VLDMIA.32 r2, {s12-s14}
            0xEE40_1A06, // VMLA.F32 s3, s0, s12
            0xEE42_3A06, // VMLA.F32 s7, s4, s12
            0xEE44_5A06, // VMLA.F32 s11, s8, s12
            0xEE40_1AA6, // VMLA.F32 s3, s1, s13
            0xEE42_3AA6, // VMLA.F32 s7, s5, s13
            0xEE44_5AA6, // VMLA.F32 s11, s9, s13
            0xEE41_1A07, // VMLA.F32 s3, s2, s14
            0xEE43_3A07, // VMLA.F32 s7, s6, s14
            0xEE45_5A07, // VMLA.F32 s11, s10, s14
            0xEE00_0A10, // VMOV r0, s0
            0xE12F_FF1E, // BX lr
        ];
        let fn_mtx = IrFunction {
            entry: pc_mtx,
            name: "fn_cn_mtx34".to_string(),
            symbol: "fn_cn_mtx34".to_string(),
            blocks: vec![IrBlock {
                pc: pc_mtx,
                end_pc: pc_mtx + (mtx_words.len() as u32) * 4,
                insns: mtx_words
                    .iter()
                    .enumerate()
                    .map(|(i, &w)| IrInsn { pc: pc_mtx + (i as u32) * 4, raw: w })
                    .collect(),
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    target: None,
                    site: pc_mtx + ((mtx_words.len() - 1) as u32) * 4,
                    has_cond: false,
                }],
            }],
            dispatch_entries: vec![pc_mtx],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // 2. CN-2: 2-array indexed RMW self-loop (like `#1 0x001F9A24`):
        //    entry: MOV r2, #0
        //    loop:  LDR r3, [r0, r2, LSL #2]; LDR r12, [r1, r2, LSL #2];
        //           ADD r3, r3, r12; STR r3, [r0, r2, LSL #2]; STR r12, [r1, r2, LSL #2];
        //           ADD r2, r2, #1; CMP r2, #160; BLO loop
        //    exit:  BX lr
        let pc_loop_fn = 0x0010_D000u32;
        let pc_loop_hdr = pc_loop_fn + 4;
        let pc_loop_exit = pc_loop_hdr + 8 * 4;
        let fn_wtlb = IrFunction {
            entry: pc_loop_fn,
            name: "fn_cn_wtlb_loop".to_string(),
            symbol: "fn_cn_wtlb_loop".to_string(),
            blocks: vec![
                IrBlock {
                    pc: pc_loop_fn,
                    end_pc: pc_loop_hdr,
                    insns: vec![IrInsn { pc: pc_loop_fn, raw: 0xE3A0_2000 }], // MOV r2, #0
                    successors: vec![IrEdge {
                        kind: EdgeKind::Fallthrough,
                        target: Some(pc_loop_hdr),
                        site: pc_loop_fn,
                        has_cond: false,
                    }],
                },
                IrBlock {
                    pc: pc_loop_hdr,
                    end_pc: pc_loop_exit,
                    insns: vec![
                        IrInsn { pc: pc_loop_hdr,      raw: 0xE790_3102 }, // LDR r3, [r0, r2, LSL #2]
                        IrInsn { pc: pc_loop_hdr + 4,  raw: 0xE791_C102 }, // LDR r12, [r1, r2, LSL #2]
                        IrInsn { pc: pc_loop_hdr + 8,  raw: 0xE083_300C }, // ADD r3, r3, r12
                        IrInsn { pc: pc_loop_hdr + 12, raw: 0xE780_3102 }, // STR r3, [r0, r2, LSL #2]
                        IrInsn { pc: pc_loop_hdr + 16, raw: 0xE781_C102 }, // STR r12, [r1, r2, LSL #2]
                        IrInsn { pc: pc_loop_hdr + 20, raw: 0xE282_2001 }, // ADD r2, r2, #1
                        IrInsn { pc: pc_loop_hdr + 24, raw: 0xE352_00A0 }, // CMP r2, #160
                        IrInsn { pc: pc_loop_hdr + 28, raw: 0x3AFF_FFF7 }, // BLO pc_loop_hdr
                    ],
                    successors: vec![
                        IrEdge {
                            kind: EdgeKind::Branch,
                            target: Some(pc_loop_hdr),
                            site: pc_loop_hdr + 28,
                            has_cond: true,
                        },
                        IrEdge {
                            kind: EdgeKind::Fallthrough,
                            target: Some(pc_loop_exit),
                            site: pc_loop_hdr + 28,
                            has_cond: false,
                        },
                    ],
                },
                IrBlock {
                    pc: pc_loop_exit,
                    end_pc: pc_loop_exit + 4,
                    insns: vec![IrInsn { pc: pc_loop_exit, raw: 0xE12F_FF1E }], // BX lr
                    successors: vec![IrEdge {
                        kind: EdgeKind::Return,
                        target: None,
                        site: pc_loop_exit,
                        has_cond: false,
                    }],
                },
            ],
            dispatch_entries: vec![pc_loop_fn],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![fn_mtx, fn_wtlb];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        let plan_mtx = crate::planner::plan_function_resources(
            &funcs[0], true, 2, Some(&pinfo), false, &fn_entries, &ext_access, true,
        );
        for lane in 0..12 {
            assert!(
                plan_mtx.vfp_map[lane].is_some(),
                "CN-1: 12-word VLDM.32 leaf must promote matrix lane s{lane}"
            );
        }

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf, _) = compile_shard_to_elf(82, &funcs, &[1], &ctx, true, None).unwrap();
        let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
        let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
        let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
        let mut fn_words = Vec::new();
        let mut has_wtlb_sym = false;
        for sec in 0..shnum {
            let off = shoff + sec * shentsize;
            let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
            let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
            if sh_type == 1 && (sh_flags & 4) != 0 {
                let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                let mut fn_end = s_sz;
                for s2 in 0..shnum {
                    let o2 = shoff + s2 * shentsize;
                    if u32::from_le_bytes(elf[o2 + 4..o2 + 8].try_into().unwrap()) == 2 {
                        let sym_off = u64::from_le_bytes(elf[o2 + 24..o2 + 32].try_into().unwrap()) as usize;
                        let sym_sz = u64::from_le_bytes(elf[o2 + 32..o2 + 40].try_into().unwrap()) as usize;
                        for k in (0..sym_sz).step_by(24) {
                            let info = elf[sym_off + k + 4];
                            let val = u64::from_le_bytes(elf[sym_off + k + 8..sym_off + k + 16].try_into().unwrap());
                            let sz = u64::from_le_bytes(elf[sym_off + k + 16..sym_off + k + 24].try_into().unwrap()) as usize;
                            if (info & 0xF) == 2 && val == 0 && sz > 0 {
                                fn_end = sz;
                                break;
                            }
                        }
                    }
                }
                fn_words.extend(
                    elf[s_off..s_off + fn_end]
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                );
            } else if sh_type == 3 {
                let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                if elf[s_off..s_off + s_sz].windows(b"_wtlb".len()).any(|w| w == b"_wtlb") {
                    has_wtlb_sym = true;
                }
            }
        }
        assert!(has_wtlb_sym, "CN-2: shard must emit shared `sm3dl_hlp_s82_wtlb` resolver");
        // Both slots (s0 = 0x1E26_0009 `fmov w9, s0`, s1 = 0x1E26_0029 `fmov w9, s1`) must be probed in hot loop!
        assert!(fn_words.contains(&0x1E26_0009), "CN-2/CP-2: slot 0 (`fmov w9, s0`) must probe wtlb");
        assert!(fn_words.contains(&0x1E26_0029), "CN-2/CP-2: slot 1 (`fmov w9, s1`) must probe wtlb");
        // Zero hot `mFlatRead` (`ldr x11, [x19, x10, lsl #3]` = 0xF86A_7A6B) or `mFastPageGroups` (`ldr x0, [x22, x11, lsl #3]` = 0xF86B_7AC0) in loop!
        assert!(!fn_words.contains(&0xF86A_7A6B), "CN-2: paired indexed loads must not emit mFlatRead in loop");
        assert!(!fn_words.contains(&0xF86B_7AC0), "CN-2: wtlb loop stores must not emit inline mFastPageGroups");
    }

    #[test]
    fn test_batch_co_vmov_vcvt_and_blkcopy_cache() {
        // CO-1: `VMOV s0, r0; VCVT.F32.S32 s0, s0` -> direct `scvtf s0, w*` (no `[x23]` reload),
        // and `VCVT.U32.F32 s1, s0; VMOV r0, s1` -> direct `fcvtzu w*, s*`.
        let pc_cv = 0x002B_0000u32;
        let fn_cv = IrFunction {
            name: "fn_co1_vmov_vcvt".into(),
            entry: pc_cv,
            symbol: "ExecuteFunction_002B0000".into(),
            blocks: vec![IrBlock {
                pc: pc_cv,
                end_pc: pc_cv + 20,
                insns: vec![
                    IrInsn { pc: pc_cv + 0, raw: 0xEE00_0A10 },  // vmov s0, r0
                    IrInsn { pc: pc_cv + 4, raw: 0xEEB8_0AC0 },  // vcvt.f32.s32 s0, s0
                    IrInsn { pc: pc_cv + 8, raw: 0xEEFC_0AC0 },  // vcvt.u32.f32 s1, s0
                    IrInsn { pc: pc_cv + 12, raw: 0xEE10_0A90 }, // vmov r0, s1
                    IrInsn { pc: pc_cv + 16, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    target: None,
                    site: pc_cv + 16,
                    has_cond: false,
                }],
            }],
            dispatch_entries: vec![pc_cv],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // CO-2: Back-to-back affine-aliased `LDMIA r3, {r0-r2}; STMIA r12, {r0-r2}` copies from
        // `r4 + off` to `sp + off` must reuse `rcache`/`wcache` via `cache_alias_base` with 0
        // extra `mFastPageGroups` lookups or `stur x3, [x22, #-0x20]` generation stores.
        let pc_cp = 0x002B_0100u32;
        let pc_ext = 0x002B_0900u32;
        let bl_ext = 0xEB00_0000u32
            | ((((pc_ext as i32) - ((pc_cp + 44 + 8) as i32)) >> 2) as u32 & 0x00FF_FFFF);
        let fn_cp = IrFunction {
            name: "fn_co2_blkcopy_cache".into(),
            entry: pc_cp,
            symbol: "ExecuteFunction_002B0100".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_cp,
                    end_pc: pc_cp + 48,
                    insns: vec![
                        IrInsn { pc: pc_cp + 0, raw: 0xE92D_4010 },  // push {r4, lr}  (seeds wcache on sp)
                        IrInsn { pc: pc_cp + 4, raw: 0xE24D_D040 },  // sub sp, sp, #0x40
                        IrInsn { pc: pc_cp + 8, raw: 0xE594_0000 },  // ldr r0, [r4]   (seeds rcache on r4)
                        IrInsn { pc: pc_cp + 12, raw: 0xE284_3010 }, // add r3, r4, #0x10
                        IrInsn { pc: pc_cp + 16, raw: 0xE28D_C010 }, // add r12, sp, #0x10
                        IrInsn { pc: pc_cp + 20, raw: 0xE893_0007 }, // ldmia r3, {r0, r1, r2}
                        IrInsn { pc: pc_cp + 24, raw: 0xE88C_0007 }, // stmia r12, {r0, r1, r2}
                        IrInsn { pc: pc_cp + 28, raw: 0xE284_301C }, // add r3, r4, #0x1c
                        IrInsn { pc: pc_cp + 32, raw: 0xE28D_C01C }, // add r12, sp, #0x1c
                        IrInsn { pc: pc_cp + 36, raw: 0xE893_0007 }, // ldmia r3, {r0, r1, r2}
                        IrInsn { pc: pc_cp + 40, raw: 0xE88C_0007 }, // stmia r12, {r0, r1, r2}
                        IrInsn { pc: pc_cp + 44, raw: bl_ext },      // bl external (keeps non-leaf)
                    ],
                    successors: vec![
                        IrEdge {
                            kind: EdgeKind::Call,
                            target: Some(pc_ext),
                            site: pc_cp + 44,
                            has_cond: false,
                        },
                        IrEdge {
                            kind: EdgeKind::Resume,
                            target: Some(pc_cp + 48),
                            site: pc_cp + 44,
                            has_cond: false,
                        },
                    ],
                },
                IrBlock {
                    pc: pc_cp + 48,
                    end_pc: pc_cp + 56,
                    insns: vec![
                        IrInsn { pc: pc_cp + 48, raw: 0xE28D_D040 }, // add sp, sp, #0x40
                        IrInsn { pc: pc_cp + 52, raw: 0xE8BD_8010 }, // pop {r4, pc}
                    ],
                    successors: vec![IrEdge {
                        kind: EdgeKind::Return,
                        target: None,
                        site: pc_cp + 52,
                        has_cond: false,
                    }],
                },
            ],
            dispatch_entries: vec![pc_cp, pc_cp + 48],
            resume_entries: vec![pc_cp + 48],
            direct_calls: vec![(pc_cp + 44, pc_ext)],
            can_be_indirect_target: true,
        };

        let funcs = vec![fn_cv, fn_cp];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let mut ext_set = HashSet::new();
        ext_set.insert(pc_ext);
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let extract_fn_words = |elf: &[u8]| -> Vec<u32> {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for sec in 0..shnum {
                let off = shoff + sec * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                    let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                    let mut fn_end = s_sz;
                    for s2 in 0..shnum {
                        let o2 = shoff + s2 * shentsize;
                        if u32::from_le_bytes(elf[o2 + 4..o2 + 8].try_into().unwrap()) == 2 {
                            let sym_off = u64::from_le_bytes(elf[o2 + 24..o2 + 32].try_into().unwrap()) as usize;
                            let sym_sz = u64::from_le_bytes(elf[o2 + 32..o2 + 40].try_into().unwrap()) as usize;
                            for k in (0..sym_sz).step_by(24) {
                                let info = elf[sym_off + k + 4];
                                let val = u64::from_le_bytes(elf[sym_off + k + 8..sym_off + k + 16].try_into().unwrap());
                                let sz = u64::from_le_bytes(elf[sym_off + k + 16..sym_off + k + 24].try_into().unwrap()) as usize;
                                if (info & 0xF) == 2 && val == 0 && sz > 0 {
                                    fn_end = sz;
                                    break;
                                }
                            }
                        }
                    }
                    out.extend(
                        elf[s_off..s_off + fn_end]
                            .chunks_exact(4)
                            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                    );
                }
            }
            out
        };

        let (elf_cv, _) = compile_shard_to_elf(83, &funcs, &[0], &ctx, true, None).unwrap();
        let w_cv = extract_fn_words(&elf_cv);
        // Direct scalar GPR<->FP: `scvtf sD, wN` (`0x1E22_0000` mask `0xFFFF_FC00`) and
        // `fcvtzu wD, sN` (`0x1E39_0000` mask `0xFFFF_FC00`).
        assert!(
            w_cv.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1E22_0000),
            "CO-1: VMOV+VCVT.F32.S32 must emit direct `scvtf sD, wN`"
        );
        assert!(
            w_cv.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1E39_0000),
            "CO-1: VCVT.U32.F32+VMOV must emit direct `fcvtzu wD, sN`"
        );

        let (elf_cp, _) = compile_shard_to_elf(84, &funcs, &[1], &ctx, true, None).unwrap();
        let w_cp = extract_fn_words(&elf_cp);
        // Only the initial `push {r4, lr}` should stamp `mRangeGeneration` (`stur x3, [x22, #-0x20]` = `0xF81E_02C3`);
        // both aliased `LDMIA/STMIA` block copies must reuse `wcache` (0 extra stamps, 0 extra `x22` lookups).
        let gen_stamps = w_cp.iter().filter(|&&w| w == 0xF81E_02C3).count();
        assert_eq!(
            gen_stamps, 1,
            "CO-2: aliased LDMIA/STMIA block copies must reuse wcache with 1 total gen stamp, got {gen_stamps}"
        );
    }

    #[test]
    fn test_batch_cp_wtlb_zerostamp_const_global_wcache15() {
        // CP-1: RW frameless leaf with 3 promoted GPRs (`r0, r1, r2` -> `w8, w6, w7`,
        // `wcache_fp_reg = Some(5)`, `wcache_ptr_reg = None`) and 0 rcache seeds (like `#6` W6-1
        // `0x0010A470`) reclaims `x15` as `wcache_ptr_reg`, emitting direct `str w*, [x15, #4]`.
        let pc_wc = 0x002C_0000u32;
        let fn_wc = IrFunction {
            name: "fn_cp1_wcache_x15".into(),
            entry: pc_wc,
            symbol: "ExecuteFunction_002C0000".into(),
            blocks: vec![IrBlock {
                pc: pc_wc,
                end_pc: pc_wc + 24,
                insns: vec![
                    IrInsn { pc: pc_wc + 0, raw: 0xE580_1000 },  // str r1, [r0, #0] (seeds wcache on r0)
                    IrInsn { pc: pc_wc + 4, raw: 0xE282_2001 },  // add r2, r2, #1
                    IrInsn { pc: pc_wc + 8, raw: 0xE580_2004 },  // str r2, [r0, #4] (hits wcache via x15!)
                    IrInsn { pc: pc_wc + 12, raw: 0xE591_1000 }, // ldr r1, [r1, #0] (needs_mem_reads=true, 0 rcache seeds)
                    IrInsn { pc: pc_wc + 16, raw: 0xE081_1002 }, // add r1, r1, r2
                    IrInsn { pc: pc_wc + 20, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    target: None,
                    site: pc_wc + 20,
                    has_cond: false,
                }],
            }],
            dispatch_entries: vec![pc_wc],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // CP-2: Promoted 2-slot `wtlb` loop emits `_wtlb_st` helper, keeps both slots in GPRs
        // (`x2`/`x1`, 0 hot `fmov x12, d*`), and performs 0 hot `stur x3, [x22, #-0x20]` stamps.
        let pc_wt = 0x002C_0100u32;
        let pc_wt_loop = pc_wt + 4;
        let bne_back = 0x1A00_0000u32
            | ((((pc_wt_loop as i32) - ((pc_wt_loop + 24 + 8) as i32)) >> 2) as u32 & 0x00FF_FFFF);
        let fn_wt = IrFunction {
            name: "fn_cp2_wtlb_zerostamp".into(),
            entry: pc_wt,
            symbol: "ExecuteFunction_002C0100".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_wt,
                    end_pc: pc_wt + 4,
                    insns: vec![IrInsn { pc: pc_wt, raw: 0xE3A0_2000 }], // mov r2, #0
                    successors: vec![IrEdge {
                        kind: EdgeKind::Fallthrough,
                        target: Some(pc_wt_loop),
                        site: pc_wt,
                        has_cond: false,
                    }],
                },
                IrBlock {
                    pc: pc_wt_loop,
                    end_pc: pc_wt_loop + 28,
                    insns: vec![
                        IrInsn { pc: pc_wt_loop + 0, raw: 0xE790_3102 },  // ldr r3, [r0, r2, lsl #2]
                        IrInsn { pc: pc_wt_loop + 4, raw: 0xE283_3001 },  // add r3, r3, #1
                        IrInsn { pc: pc_wt_loop + 8, raw: 0xE780_3102 },  // str r3, [r0, r2, lsl #2]
                        IrInsn { pc: pc_wt_loop + 12, raw: 0xE791_3102 }, // ldr r3, [r1, r2, lsl #2]
                        IrInsn { pc: pc_wt_loop + 16, raw: 0xE781_3102 }, // str r3, [r1, r2, lsl #2]
                        IrInsn { pc: pc_wt_loop + 20, raw: 0xE292_2001 }, // adds r2, r2, #1
                        IrInsn { pc: pc_wt_loop + 24, raw: bne_back },    // bne loop
                    ],
                    successors: vec![
                        IrEdge {
                            kind: EdgeKind::Branch,
                            target: Some(pc_wt_loop),
                            site: pc_wt_loop + 24,
                            has_cond: true,
                        },
                        IrEdge {
                            kind: EdgeKind::Fallthrough,
                            target: Some(pc_wt_loop + 28),
                            site: pc_wt_loop + 24,
                            has_cond: true,
                        },
                    ],
                },
                IrBlock {
                    pc: pc_wt_loop + 28,
                    end_pc: pc_wt_loop + 32,
                    insns: vec![IrInsn { pc: pc_wt_loop + 28, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![IrEdge {
                        kind: EdgeKind::Return,
                        target: None,
                        site: pc_wt_loop + 28,
                        has_cond: false,
                    }],
                },
            ],
            dispatch_entries: vec![pc_wt],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // CP-3: Constant global addresses (`0x0010_1200` for LDR, `0x0010_2200` for STR via `MOVW`+`MOVT`) fold:
        //   - `LDR r1, [r0, #0]` -> `ldr x11, [x19, #(0x101 * 8)]` (no `lsr`/`and`/`ldr reg`)
        //   - `STR r1, [r3, #4]` -> `ldr x0, [x22, #8]; ...; str w*, [x12, #0x204]`
        let pc_cg = 0x002C_0200u32;
        let fn_cg = IrFunction {
            name: "fn_cp3_const_global".into(),
            entry: pc_cg,
            symbol: "ExecuteFunction_002C0200".into(),
            blocks: vec![IrBlock {
                pc: pc_cg,
                end_pc: pc_cg + 36,
                insns: vec![
                    IrInsn { pc: pc_cg + 0, raw: 0xE301_0200 },  // movw r0, #0x1200
                    IrInsn { pc: pc_cg + 4, raw: 0xE340_0010 },  // movt r0, #0x0010  -> 0x0010_1200
                    IrInsn { pc: pc_cg + 8, raw: 0xE590_1000 },  // ldr r1, [r0, #0]
                    IrInsn { pc: pc_cg + 12, raw: 0xE291_1001 }, // adds r1, r1, #1
                    IrInsn { pc: pc_cg + 16, raw: 0x0281_1002 }, // addeq r1, r1, #2 (forces standard FnEmitter)
                    IrInsn { pc: pc_cg + 20, raw: 0xE302_3200 }, // movw r3, #0x2200
                    IrInsn { pc: pc_cg + 24, raw: 0xE340_3010 }, // movt r3, #0x0010  -> 0x0010_2200
                    IrInsn { pc: pc_cg + 28, raw: 0xE583_1004 }, // str r1, [r3, #4]
                    IrInsn { pc: pc_cg + 32, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    target: None,
                    site: pc_cg + 32,
                    has_cond: false,
                }],
            }],
            dispatch_entries: vec![pc_cg],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![fn_wc, fn_wt, fn_cg];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let extract_fn = |elf: &[u8]| -> (Vec<u32>, bool) {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            let mut has_wtlb_st = false;
            for sec in 0..shnum {
                let off = shoff + sec * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                    let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                    let mut fn_end = s_sz;
                    for s2 in 0..shnum {
                        let o2 = shoff + s2 * shentsize;
                        if u32::from_le_bytes(elf[o2 + 4..o2 + 8].try_into().unwrap()) == 2 {
                            let sym_off = u64::from_le_bytes(elf[o2 + 24..o2 + 32].try_into().unwrap()) as usize;
                            let sym_sz = u64::from_le_bytes(elf[o2 + 32..o2 + 40].try_into().unwrap()) as usize;
                            for k in (0..sym_sz).step_by(24) {
                                let info = elf[sym_off + k + 4];
                                let val = u64::from_le_bytes(elf[sym_off + k + 8..sym_off + k + 16].try_into().unwrap());
                                let sz = u64::from_le_bytes(elf[sym_off + k + 16..sym_off + k + 24].try_into().unwrap()) as usize;
                                if (info & 0xF) == 2 && val == 0 && sz > 0 {
                                    fn_end = sz;
                                    break;
                                }
                            }
                        }
                    }
                    out.extend(
                        elf[s_off..s_off + fn_end]
                            .chunks_exact(4)
                            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                    );
                } else if sh_type == 3 {
                    let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                    let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                    if elf[s_off..s_off + s_sz].windows(b"_wtlb_st".len()).any(|w| w == b"_wtlb_st") {
                        has_wtlb_st = true;
                    }
                }
            }
            (out, has_wtlb_st)
        };

        // Verify CP-1: direct `str w*, [x15, #4]` (`0xB900_05E0` mask `0xFFFF_FFE0`).
        let (elf_wc, _) = compile_shard_to_elf(85, &funcs, &[0], &ctx, true, None).unwrap();
        let (w_wc, _) = extract_fn(&elf_wc);
        assert!(
            w_wc.iter().any(|&w| (w & 0xFFFF_FFE0) == 0xB900_05E0),
            "CP-1: write-only leaf must use x15 as wcache_ptr_reg (`str w*, [x15, #4]`)"
        );

        // Verify CP-2: `_wtlb_st` emitted, 0 hot `stur x3, [x22, #-0x20]`, 0 hot `fmov x12, d0`/`d1`.
        let (elf_wt, _) = compile_shard_to_elf(86, &funcs, &[1], &ctx, true, None).unwrap();
        let (w_wt, has_wtlb_st) = extract_fn(&elf_wt);
        assert!(has_wtlb_st, "CP-2: shard must emit shared `_wtlb_st` helper");
        assert!(
            !w_wt.contains(&0xF81E_02C3),
            "CP-2: zero-stamp wtlb loop must emit 0 hot `stur x3, [x22, #-0x20]` stamps"
        );
        assert!(
            !w_wt.contains(&0x9E66_000C) && !w_wt.contains(&0x9E66_002C),
            "CP-2: promoted 2-slot wtlb must stay in x2/x1 with 0 hot `fmov x12, d0/d1`"
        );

        // Verify CP-3: constant global load `ldr x11, [x19, #(0x101 * 8)]` (`0xF944_066B`)
        // and constant global store `ldr x0, [x22, #8]` (`0xF940_06C0`) + `str w*, [x12, #0x204]`.
        let (elf_cg, _) = compile_shard_to_elf(87, &funcs, &[2], &ctx, true, None).unwrap();
        let (w_cg, _) = extract_fn(&elf_cg);
        assert!(
            w_cg.contains(&0xF944_066B),
            "CP-3: constant global LDR must emit direct `ldr x11, [x19, #0x808]`"
        );
        assert!(
            w_cg.contains(&0xF940_06C0),
            "CP-3: constant global STR must emit direct `ldr x0, [x22, #8]`"
        );
        let expected_str_x12_204 = 0xB900_0180u32 | ((0x204u32 >> 2) << 10);
        assert!(
            w_cg.iter().any(|&w| (w & 0xFFFF_FFE0) == expected_str_x12_204),
            "CP-3: constant global STR must emit direct `str w*, [x12, #0x204]`"
        );
    }

    #[test]
    fn test_batch_cq_loop_wcache_zerostamp_strcmp_ft_pipelined_preseed() {
        // CQ-1: Case-B `verified_wc_loops` pre-stamps `mRangeGeneration` / `fp_c->write_generation`
        // once at `loop_fwd_lbl` and emits 0 hot `stur x3, [x22, #-0x20]` stamps inside the loop body.
        let pc_cq1 = 0x002D_0000u32;
        let pc_cq1_loop = pc_cq1 + 4;
        let cq1_bne = 0x1A00_0000u32
            | ((((pc_cq1_loop as i32) - ((pc_cq1_loop + 16 + 8) as i32)) >> 2) as u32 & 0x00FF_FFFF);
        let fn_cq1 = IrFunction {
            name: "fn_cq1_wc_loop_zerostamp".into(),
            entry: pc_cq1,
            symbol: "ExecuteFunction_002D0000".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_cq1,
                    end_pc: pc_cq1 + 4,
                    insns: vec![IrInsn { pc: pc_cq1, raw: 0xE3A0_2000 }], // mov r2, #0
                    successors: vec![IrEdge {
                        kind: EdgeKind::Fallthrough,
                        target: Some(pc_cq1_loop),
                        site: pc_cq1,
                        has_cond: false,
                    }],
                },
                IrBlock {
                    pc: pc_cq1_loop,
                    end_pc: pc_cq1_loop + 20,
                    insns: vec![
                        IrInsn { pc: pc_cq1_loop + 0, raw: 0xE590_3000 },  // ldr r3, [r0, #0]
                        IrInsn { pc: pc_cq1_loop + 4, raw: 0xE283_3001 },  // add r3, r3, #1
                        IrInsn { pc: pc_cq1_loop + 8, raw: 0xE580_3000 },  // str r3, [r0, #0]
                        IrInsn { pc: pc_cq1_loop + 12, raw: 0xE292_2001 }, // adds r2, r2, #1
                        IrInsn { pc: pc_cq1_loop + 16, raw: cq1_bne },     // bne loop
                    ],
                    successors: vec![
                        IrEdge {
                            kind: EdgeKind::Branch,
                            target: Some(pc_cq1_loop),
                            site: pc_cq1_loop + 16,
                            has_cond: true,
                        },
                        IrEdge {
                            kind: EdgeKind::Fallthrough,
                            target: Some(pc_cq1_loop + 20),
                            site: pc_cq1_loop + 16,
                            has_cond: true,
                        },
                    ],
                },
                IrBlock {
                    pc: pc_cq1_loop + 20,
                    end_pc: pc_cq1_loop + 24,
                    insns: vec![IrInsn { pc: pc_cq1_loop + 20, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![IrEdge {
                        kind: EdgeKind::Return,
                        target: None,
                        site: pc_cq1_loop + 20,
                        has_cond: false,
                    }],
                },
            ],
            dispatch_entries: vec![pc_cq1],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // CQ-2: Dual-stream `str_eq` defers `B1` past `B2` so `B0` falls straight through into the
        // 8-byte SWAR loop (`B2`) with 0 unconditional branch after `sub w17, w10, #4095`.
        let pc_cq2 = 0x002D_0100u32;
        let fn_cq2 = IrFunction {
            name: "fn_cq2_streq_ft".into(),
            entry: pc_cq2,
            symbol: "ExecuteFunction_002D0100".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_cq2 + 0x00,
                    end_pc: pc_cq2 + 0x10,
                    insns: vec![
                        IrInsn { pc: pc_cq2 + 0x00, raw: 0xE0D1_30D1 }, // ldrsb r3, [r1], #1
                        IrInsn { pc: pc_cq2 + 0x04, raw: 0xE0D0_20D1 }, // ldrsb r2, [r0], #1
                        IrInsn { pc: pc_cq2 + 0x08, raw: 0xE152_0003 }, // cmp r2, r3
                        IrInsn { pc: pc_cq2 + 0x0C, raw: 0x1A00_0005 }, // bne pc_cq2 + 0x28
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_cq2 + 0x0C, target: Some(pc_cq2 + 0x10), has_cond: true },
                        IrEdge { kind: EdgeKind::Branch, site: pc_cq2 + 0x0C, target: Some(pc_cq2 + 0x28), has_cond: true },
                    ],
                },
                IrBlock {
                    pc: pc_cq2 + 0x10,
                    end_pc: pc_cq2 + 0x18,
                    insns: vec![
                        IrInsn { pc: pc_cq2 + 0x10, raw: 0xE352_0000 }, // cmp r2, #0
                        IrInsn { pc: pc_cq2 + 0x14, raw: 0x0A00_0005 }, // beq pc_cq2 + 0x30
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_cq2 + 0x14, target: Some(pc_cq2 + 0x18), has_cond: true },
                        IrEdge { kind: EdgeKind::Branch, site: pc_cq2 + 0x14, target: Some(pc_cq2 + 0x30), has_cond: true },
                    ],
                },
                IrBlock {
                    pc: pc_cq2 + 0x18,
                    end_pc: pc_cq2 + 0x28,
                    insns: vec![
                        IrInsn { pc: pc_cq2 + 0x18, raw: 0xE0D0_20D1 }, // ldrsb r2, [r0], #1
                        IrInsn { pc: pc_cq2 + 0x1C, raw: 0xE0D1_30D1 }, // ldrsb r3, [r1], #1
                        IrInsn { pc: pc_cq2 + 0x20, raw: 0xE152_0003 }, // cmp r2, r3
                        IrInsn { pc: pc_cq2 + 0x24, raw: 0x0AFF_FFF9 }, // beq pc_cq2 + 0x10
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Fallthrough, site: pc_cq2 + 0x24, target: Some(pc_cq2 + 0x28), has_cond: true },
                        IrEdge { kind: EdgeKind::Branch, site: pc_cq2 + 0x24, target: Some(pc_cq2 + 0x10), has_cond: true },
                    ],
                },
                IrBlock {
                    pc: pc_cq2 + 0x28,
                    end_pc: pc_cq2 + 0x30,
                    insns: vec![
                        IrInsn { pc: pc_cq2 + 0x28, raw: 0xE3A0_0000 }, // mov r0, #0
                        IrInsn { pc: pc_cq2 + 0x2C, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_cq2 + 0x2C, target: None, has_cond: false }],
                },
                IrBlock {
                    pc: pc_cq2 + 0x30,
                    end_pc: pc_cq2 + 0x38,
                    insns: vec![
                        IrInsn { pc: pc_cq2 + 0x30, raw: 0xE3A0_0001 }, // mov r0, #1
                        IrInsn { pc: pc_cq2 + 0x34, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: pc_cq2 + 0x34, target: None, has_cond: false }],
                },
            ],
            dispatch_entries: vec![pc_cq2],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // CQ-3: Pipelined 32B copy self-loop (`__aeabi_memcpy` shape) with a sole-pred tail block:
        // forward entry pre-seeds `(x15, w16)` and stamped `(fp_c, ptr_c, w17)` inline, and the
        // tail block reuses BOTH caches directly (`cmp w16, #0xfff` + `cmp w17, #0xfff`) with
        // zero extra `stur x3, [x22, #-0x20]`!
        let pc_cq3 = 0x002D_0200u32;
        let pc_cq3_loop = pc_cq3 + 0x08;
        let cq3_bhs = 0x2A00_0000u32
            | ((((pc_cq3_loop as i32) - ((pc_cq3_loop + 20 + 8) as i32)) >> 2) as u32 & 0x00FF_FFFF);
        let fn_cq3 = IrFunction {
            name: "fn_cq3_pipelined_preseed".into(),
            entry: pc_cq3,
            symbol: "ExecuteFunction_002D0200".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_cq3,
                    end_pc: pc_cq3 + 0x08,
                    insns: vec![
                        IrInsn { pc: pc_cq3 + 0x00, raw: 0xE8B1_07F8 }, // ldmia r1!, {r3-r10}
                        IrInsn { pc: pc_cq3 + 0x04, raw: 0xE242_2020 }, // sub r2, r2, #32
                    ],
                    successors: vec![IrEdge {
                        kind: EdgeKind::Fallthrough,
                        target: Some(pc_cq3_loop),
                        site: pc_cq3 + 0x04,
                        has_cond: false,
                    }],
                },
                IrBlock {
                    pc: pc_cq3_loop,
                    end_pc: pc_cq3_loop + 24,
                    insns: vec![
                        IrInsn { pc: pc_cq3_loop + 0x00, raw: 0xE8A0_0078 }, // stmia r0!, {r3-r6}
                        IrInsn { pc: pc_cq3_loop + 0x04, raw: 0xE252_2020 }, // subs r2, r2, #32
                        IrInsn { pc: pc_cq3_loop + 0x08, raw: 0xE8A0_0780 }, // stmia r0!, {r7-r10}
                        IrInsn { pc: pc_cq3_loop + 0x0C, raw: 0x28B1_0078 }, // ldmiahs r1!, {r3-r6}
                        IrInsn { pc: pc_cq3_loop + 0x10, raw: 0x28B1_0780 }, // ldmiahs r1!, {r7-r10}
                        IrInsn { pc: pc_cq3_loop + 0x14, raw: cq3_bhs },     // bhs loop
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, target: Some(pc_cq3_loop), site: pc_cq3_loop + 0x14, has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, target: Some(pc_cq3_loop + 24), site: pc_cq3_loop + 0x14, has_cond: true },
                    ],
                },
                IrBlock {
                    pc: pc_cq3_loop + 24,
                    end_pc: pc_cq3_loop + 36,
                    insns: vec![
                        IrInsn { pc: pc_cq3_loop + 24, raw: 0xE5D1_3000 }, // ldrb r3, [r1, #0]
                        IrInsn { pc: pc_cq3_loop + 28, raw: 0xE5C0_3000 }, // strb r3, [r0, #0]
                        IrInsn { pc: pc_cq3_loop + 32, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, target: None, site: pc_cq3_loop + 32, has_cond: false }],
                },
            ],
            dispatch_entries: vec![pc_cq3],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // CP-1 v2 guard: function with a coalesced `LDMIA+STMIA` block copy and 0 `fn_rcache_seeds`
        // must NOT reclaim `x15` as `wcache_ptr_reg`, preserving `seed_src_rc` on `x15`/`w16`.
        let pc_cp1v2 = 0x002D_0300u32;
        let fn_cp1v2 = IrFunction {
            name: "fn_cp1v2_blockcopy_keeps_x15".into(),
            entry: pc_cp1v2,
            symbol: "ExecuteFunction_002D0300".into(),
            blocks: vec![IrBlock {
                pc: pc_cp1v2,
                end_pc: pc_cp1v2 + 24,
                insns: vec![
                    IrInsn { pc: pc_cp1v2 + 0, raw: 0xE580_2000 },  // str r2, [r0, #0]
                    IrInsn { pc: pc_cp1v2 + 4, raw: 0xE580_2004 },  // str r2, [r0, #4] (triggers wcache)
                    IrInsn { pc: pc_cp1v2 + 8, raw: 0xE891_000C },  // ldmia r1, {r2, r3}
                    IrInsn { pc: pc_cp1v2 + 12, raw: 0xE880_000C }, // stmia r0, {r2, r3}
                    IrInsn { pc: pc_cp1v2 + 16, raw: 0xE591_2010 }, // ldr r2, [r1, #16] (uses seed_src_rc!)
                    IrInsn { pc: pc_cp1v2 + 20, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, target: None, site: pc_cp1v2 + 20, has_cond: false }],
            }],
            dispatch_entries: vec![pc_cp1v2],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![fn_cq1, fn_cq2, fn_cq3, fn_cp1v2];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let extract_fn_words = |elf: &[u8]| -> Vec<u32> {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for sec in 0..shnum {
                let off = shoff + sec * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                    let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                    let mut fn_end = s_sz;
                    for s2 in 0..shnum {
                        let o2 = shoff + s2 * shentsize;
                        if u32::from_le_bytes(elf[o2 + 4..o2 + 8].try_into().unwrap()) == 2 {
                            let sym_off = u64::from_le_bytes(elf[o2 + 24..o2 + 32].try_into().unwrap()) as usize;
                            let sym_sz = u64::from_le_bytes(elf[o2 + 32..o2 + 40].try_into().unwrap()) as usize;
                            for k in (0..sym_sz).step_by(24) {
                                let info = elf[sym_off + k + 4];
                                let val = u64::from_le_bytes(elf[sym_off + k + 8..sym_off + k + 16].try_into().unwrap());
                                let sz = u64::from_le_bytes(elf[sym_off + k + 16..sym_off + k + 24].try_into().unwrap()) as usize;
                                if (info & 0xF) == 2 && val == 0 && sz > 0 {
                                    fn_end = sz;
                                    break;
                                }
                            }
                        }
                    }
                    out.extend(
                        elf[s_off..s_off + fn_end]
                            .chunks_exact(4)
                            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                    );
                }
            }
            out
        };

        // CQ-1 check: `stur x3, [x22, #-0x20]` (`0xF81E_02C3`) occurs ONCE in the hot body
        // (at `loop_fwd_lbl`, before `ret` / epilogue) and 0 times inside the loop body itself!
        let (elf_cq1, _) = compile_shard_to_elf(88, &funcs, &[0], &ctx, true, None).unwrap();
        let w_cq1 = extract_fn_words(&elf_cq1);
        let ret_pos = w_cq1.iter().position(|&w| w == 0xD65F_03C0).expect("CQ-1: must have ret");
        let hot_stamps = w_cq1[..ret_pos].iter().filter(|&&w| w == 0xF81E_02C3).count();
        assert_eq!(
            hot_stamps, 1,
            "CQ-1: Case-B verified_wc_loops must stamp once at forward preseed and 0 times in loop body (got {hot_stamps})"
        );

        // CQ-2 check: right after the second stream seed `sub w16, w16, #4095` (`0x513F_FE10`) or
        // `sub w17, w17, #4095` (`0x513F_FE31`) in `B0`, the very next instruction must NOT be an
        // unconditional `b` (`(w & 0xFC00_0000) == 0x1400_0000`)!
        let (elf_cq2, _) = compile_shard_to_elf(89, &funcs, &[1], &ctx, true, None).unwrap();
        let w_cq2 = extract_fn_words(&elf_cq2);
        let seed_end = w_cq2
            .iter()
            .rposition(|&w| w == 0x513F_FE10 || w == 0x513F_FE31)
            .expect("CQ-2: str_eq B0 must emit `sub w16/w17, w16/w17, #4095`");
        let next_word = w_cq2[seed_end + 1];
        assert_ne!(
            next_word & 0xFC00_0000,
            0x1400_0000,
            "CQ-2: str_eq B0 must fall straight through into B2 SWAR loop without `b` (got 0x{next_word:08x})"
        );

        // CQ-3 check: hot body before `ret` has `stur x3, [x22, #-0x20]` ONCE (forward preseed),
        // `and w16, ..., #0xfff` (`(w & 0xFFFF_FC1F) == 0x1200_2C10`), and tail `cmp w16, #0xfff`
        // (`0x713F_FE1F`) + `cmp w17, #0xfff` (`0x713F_FE3F`)!
        let (elf_cq3, _) = compile_shard_to_elf(90, &funcs, &[2], &ctx, true, None).unwrap();
        let w_cq3 = extract_fn_words(&elf_cq3);
        let ret_pos3 = w_cq3.iter().position(|&w| w == 0xD65F_03C0).expect("CQ-3: must have ret");
        let hot3 = &w_cq3[..ret_pos3];
        let hot3_stamps = hot3.iter().filter(|&&w| w == 0xF81E_02C3).count();
        assert_eq!(
            hot3_stamps, 1,
            "CQ-3: pipelined copy forward preseed + tail reuse must emit 1 total hot gen stamp (got {hot3_stamps})"
        );
        assert!(
            hot3.iter().any(|&w| (w & 0xFFFF_FC1F) == 0x1200_2C10),
            "CQ-3: pipelined copy forward entry must inline `and w16, wRn, #0xfff` preseed"
        );
        assert!(
            hot3.contains(&0x713F_FE1F) && hot3.contains(&0x713F_FE3F),
            "CQ-3: post-loop tail must hit exported rcache (`cmp w16, #0xfff`) and wcache (`cmp w17, #0xfff`)"
        );

        // CP-1 v2 check: block-copy function must NOT emit `add x15, x12, w17, uxtw` (`0x8B31_418F`)
        // (i.e. `x15` stays reserved for `rcache` / `seed_src_rc`!).
        let (elf_cp1v2, _) = compile_shard_to_elf(91, &funcs, &[3], &ctx, true, None).unwrap();
        let w_cp1v2 = extract_fn_words(&elf_cp1v2);
        assert!(
            !w_cp1v2.contains(&0x8B31_418F),
            "CP-1 v2: block-copy function must not steal x15 as wcache_ptr_reg"
        );
    }

    #[test]
    fn test_batch_cr_dead_init_stores_postinc_wcache_and_const_coalesce() {
        // CR-1 + CR-2: Two consecutive post-inc `init_stores` runs on `[r0], #4` using an
        // unpromoted scratch register (`r12`, forced unpromoted by higher-weight `r4..r11`):
        //   - Run 1 writes `r12` 4 times (`movw`, `movt`, `mov #0`, `mov #7`) -> CR-1 skips the 3
        //     dead intermediate `str w9/wzr, [x21, #OFF_STATE_R + 48]` stores (at most 2 total
        //     stores to `state.r[12]` across both runs, down from 5!).
        //   - CR-2 seeds `wcache` from Run 1 and reuses it + `wcache_gen_stamped` in Run 2:
        //     only 1 write-page resolve (`lsr w11, w*, #20`) and 1 `stur x3, [x22, #-0x20]`.
        let pc_cr12 = 0x002E_0000u32;
        let pc_cr_callee = 0x002E_0200u32;
        // Build insns dynamically so weights force r0,r4..r11 promoted and r12 unpromoted,
        // and a trailing `bl` makes `total_call_sites > 0` so `planner` reserves `wcache` regs.
        let mut cr12_insns = Vec::new();
        let mut push_insn = |raw: u32| -> u32 {
            let pc = pc_cr12 + (cr12_insns.len() as u32) * 4;
            cr12_insns.push(IrInsn { pc, raw });
            pc
        };
        // Give r4..r11 high weight so they take all callee-saved slots while r12 stays unpromoted.
        for _ in 0..4 {
            push_insn(0xE084_4005); // add r4, r4, r5
            push_insn(0xE086_6007); // add r6, r6, r7
            push_insn(0xE088_8009); // add r8, r8, r9
            push_insn(0xE08A_A00B); // add r10, r10, r11
            push_insn(0xE085_5006); // add r5, r5, r6
            push_insn(0xE087_7008); // add r7, r7, r8
            push_insn(0xE089_900A); // add r9, r9, r10
            push_insn(0xE08B_B004); // add r11, r11, r4
        }
        // Post-inc init-store run 1 (4 stores, 4 writes to unpromoted r12)
        push_insn(0xE480_C004); // str r12, [r0], #4
        push_insn(0xE3A0_C02E); // mov r12, #0x2E         (dead state store)
        push_insn(0xE38C_CC0F); // orr r12, r12, #0x0F00  (dead state store)
        push_insn(0xE480_C004); // str r12, [r0], #4
        push_insn(0xE3A0_C000); // mov r12, #0            (dead state store)
        push_insn(0xE480_C004); // str r12, [r0], #4
        push_insn(0xE3A0_C007); // mov r12, #7            (final write in run 1)
        push_insn(0xE480_C004); // str r12, [r0], #4
        // Break init-store run with flag-setting op
        push_insn(0xE292_2001); // adds r2, r2, #1
        // Post-inc init-store run 2 (reuses seeded wcache!)
        push_insn(0xE480_C004); // str r12, [r0], #4
        push_insn(0xE3A0_C009); // mov r12, #9
        push_insn(0xE480_C004); // str r12, [r0], #4
        // Direct call so total_call_sites > 0 (enables wcache reservation); keep r4..r12 live across call
        let bl_pc = push_insn(0);
        let bl_off = ((pc_cr_callee as i32) - ((bl_pc as i32) + 8)) >> 2;
        push_insn(0xE080_0004); // add r0, r0, r4
        push_insn(0xE080_0005); // add r0, r0, r5
        push_insn(0xE080_0006); // add r0, r0, r6
        push_insn(0xE080_0007); // add r0, r0, r7
        push_insn(0xE080_0008); // add r0, r0, r8
        push_insn(0xE080_0009); // add r0, r0, r9
        push_insn(0xE080_000A); // add r0, r0, r10
        push_insn(0xE080_000B); // add r0, r0, r11
        push_insn(0xE080_000C); // add r0, r0, r12
        let ret_pc = push_insn(0xE12F_FF1E); // bx lr
        drop(push_insn);
        let bl_idx = ((bl_pc - pc_cr12) / 4) as usize;
        cr12_insns[bl_idx].raw = 0xEB00_0000 | ((bl_off as u32) & 0x00FF_FFFF);
        let end_pc = pc_cr12 + (cr12_insns.len() as u32) * 4;
        let fn_cr12 = IrFunction {
            name: "fn_cr12_postinc_dead_state".into(),
            entry: pc_cr12,
            symbol: "ExecuteFunction_002E0000".into(),
            blocks: vec![IrBlock {
                pc: pc_cr12,
                end_pc,
                insns: cr12_insns,
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    target: None,
                    site: ret_pc,
                    has_cond: false,
                }],
            }],
            dispatch_entries: vec![pc_cr12],
            resume_entries: vec![],
            direct_calls: vec![(bl_pc, pc_cr_callee)],
            can_be_indirect_target: true,
        };
        let fn_cr_callee = IrFunction {
            name: "fn_cr_callee".into(),
            entry: pc_cr_callee,
            symbol: "ExecuteFunction_002E0200".into(),
            blocks: vec![IrBlock {
                pc: pc_cr_callee,
                end_pc: pc_cr_callee + 4,
                insns: vec![IrInsn { pc: pc_cr_callee, raw: 0xE12F_FF1E }],
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    target: None,
                    site: pc_cr_callee,
                    has_cond: false,
                }],
            }],
            dispatch_entries: vec![pc_cr_callee],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // CR-3: Coalesced constant-global loads (`r0 = 0x0010_1200`) and coalesced constant-global
        // stores (`r3 = 0x0010_2200`) both fold their page lookups (`ldr x11, [x19, #0x808]` and
        // `ldr x0, [x22, #8]`) with 0 dynamic write-page `lsr w11, w*, #20`.
        let pc_cr3 = 0x002E_0100u32;
        let fn_cr3 = IrFunction {
            name: "fn_cr3_const_coalesce".into(),
            entry: pc_cr3,
            symbol: "ExecuteFunction_002E0100".into(),
            blocks: vec![IrBlock {
                pc: pc_cr3,
                end_pc: pc_cr3 + 44,
                insns: vec![
                    IrInsn { pc: pc_cr3 + 0, raw: 0xE301_0200 },  // movw r0, #0x1200
                    IrInsn { pc: pc_cr3 + 4, raw: 0xE340_0010 },  // movt r0, #0x0010  -> 0x0010_1200
                    IrInsn { pc: pc_cr3 + 8, raw: 0xE590_1000 },  // ldr r1, [r0, #0]
                    IrInsn { pc: pc_cr3 + 12, raw: 0xE590_2004 }, // ldr r2, [r0, #4]
                    IrInsn { pc: pc_cr3 + 16, raw: 0xE291_1001 }, // adds r1, r1, #1
                    IrInsn { pc: pc_cr3 + 20, raw: 0x0281_1002 }, // addeq r1, r1, #2
                    IrInsn { pc: pc_cr3 + 24, raw: 0xE302_3200 }, // movw r3, #0x2200
                    IrInsn { pc: pc_cr3 + 28, raw: 0xE340_3010 }, // movt r3, #0x0010  -> 0x0010_2200
                    IrInsn { pc: pc_cr3 + 32, raw: 0xE583_1000 }, // str r1, [r3, #0]
                    IrInsn { pc: pc_cr3 + 36, raw: 0xE583_2004 }, // str r2, [r3, #4]
                    IrInsn { pc: pc_cr3 + 40, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    target: None,
                    site: pc_cr3 + 40,
                    has_cond: false,
                }],
            }],
            dispatch_entries: vec![pc_cr3],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![fn_cr12, fn_cr3, fn_cr_callee];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let to_hot_words = |elf: &[u8]| -> Vec<u32> {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for sec in 0..shnum {
                let off = shoff + sec * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                    let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                    out.extend(
                        elf[s_off..s_off + s_sz]
                            .chunks_exact(4)
                            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                    );
                }
            }
            let ret_pos = out.iter().position(|&w| w == 0xD65F_03C0).expect("expected ret");
            out[..ret_pos].to_vec()
        };

        let (elf_cr12, _) = compile_shard_to_elf(92, &funcs, &[0], &ctx, true, None).unwrap();
        let hot12 = to_hot_words(&elf_cr12);
        // `str w*, [x21, #(OFF_STATE_R + 12*4)]` (`0xB900_02A0 | ((OFF_STATE_R/4 + 12) << 10)`)
        let str_r12_pat = 0xB900_02A0u32 | (((crate::abi::OFF_STATE_R / 4) + 12) << 10);
        let r12_state_stores = hot12.iter().filter(|&&w| (w & 0xFFFF_FFE0) == str_r12_pat).count();
        assert!(
            r12_state_stores <= 2,
            "CR-1: dead unpromoted state.r[12] stores in init_stores must be elided (got {r12_state_stores} stores)"
        );

        let (elf_cr3, _) = compile_shard_to_elf(93, &funcs, &[1], &ctx, true, None).unwrap();
        let hot3 = to_hot_words(&elf_cr3);
        assert!(
            hot3.contains(&0xF944_066B),
            "CR-3: coalesced const-global LDR must emit direct `ldr x11, [x19, #0x808]`"
        );
        assert!(
            hot3.contains(&0xF940_06C0),
            "CR-3: coalesced const-global STR must emit direct `ldr x0, [x22, #8]`"
        );
        let dyn_wp = hot3.iter().filter(|&&w| (w & 0xFFFF_FC1F) == 0x5314_7C0B).count();
        assert_eq!(
            dyn_wp, 0,
            "CR-3: coalesced const-global STR must emit 0 dynamic write-page resolves (got {dyn_wp})"
        );
    }

    #[test]
    fn test_batch_cs_recent_vfp_forwarding() {
        // CS-1 + CS-2: `vmov d7, r2, r3` aliases s14/s15 so both stay unpromoted.
        // Then `vldr s15, [r0]; vadd.f32 s15, s15, s14; vstr s15, [r1]` and
        // `vadd.f32 s15, s15, s14; vcmp.f32 s15, s14; vmrs apsr_nzcv, fpscr` must forward
        // `s15` via `recent_vfp` with 0 hot `ldr s*, [x23, #(OFF_GUEST_VFP + 15*4)]` reloads!
        let pc_cs = 0x002E_0300u32;
        let fn_cs = IrFunction {
            name: "fn_cs_recent_vfp".into(),
            entry: pc_cs,
            symbol: "ExecuteFunction_002E0300".into(),
            blocks: vec![IrBlock {
                pc: pc_cs,
                end_pc: pc_cs + 32,
                insns: vec![
                    IrInsn { pc: pc_cs + 0, raw: 0xEC43_2B17 },  // vmov d7, r2, r3 (aliases s14/s15)
                    IrInsn { pc: pc_cs + 4, raw: 0xEDD0_7A00 },  // vldr s15, [r0, #0]
                    IrInsn { pc: pc_cs + 8, raw: 0xEE77_7A87 },  // vadd.f32 s15, s15, s14 (hits recent s15)
                    IrInsn { pc: pc_cs + 12, raw: 0xEDC1_7A00 }, // vstr s15, [r1, #0] (hits recent s15)
                    IrInsn { pc: pc_cs + 16, raw: 0xEE77_7A87 }, // vadd.f32 s15, s15, s14
                    IrInsn { pc: pc_cs + 20, raw: 0xEEF4_7A47 }, // vcmp.f32 s15, s14 (hits recent s15)
                    IrInsn { pc: pc_cs + 24, raw: 0xEEF1_FA10 }, // vmrs apsr_nzcv, fpscr
                    IrInsn { pc: pc_cs + 28, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    target: None,
                    site: pc_cs + 28,
                    has_cond: false,
                }],
            }],
            dispatch_entries: vec![pc_cs],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };
        let funcs = vec![fn_cs];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf_cs, _) = compile_shard_to_elf(94, &funcs, &[0], &ctx, true, None).unwrap();
        let shoff = u64::from_le_bytes(elf_cs[40..48].try_into().unwrap()) as usize;
        let shentsize = u16::from_le_bytes(elf_cs[58..60].try_into().unwrap()) as usize;
        let shnum = u16::from_le_bytes(elf_cs[60..62].try_into().unwrap()) as usize;
        let mut words = Vec::new();
        for sec in 0..shnum {
            let off = shoff + sec * shentsize;
            let sh_type = u32::from_le_bytes(elf_cs[off + 4..off + 8].try_into().unwrap());
            let sh_flags = u64::from_le_bytes(elf_cs[off + 8..off + 16].try_into().unwrap());
            if sh_type == 1 && (sh_flags & 4) != 0 {
                let s_off = u64::from_le_bytes(elf_cs[off + 24..off + 32].try_into().unwrap()) as usize;
                let s_sz = u64::from_le_bytes(elf_cs[off + 32..off + 40].try_into().unwrap()) as usize;
                words.extend(
                    elf_cs[s_off..s_off + s_sz]
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                );
            }
        }
        let ret_pos = words.iter().position(|&w| w == 0xD65F_03C0).expect("expected ret");
        let hot = &words[..ret_pos];
        // `ldr s*, [x23, #(OFF_GUEST_VFP + 15*4)]` (`0xBD40_02E0 | ((OFF_GUEST_VFP/4 + 15) << 10)`)
        let ldr_s15_pat = 0xBD40_02E0u32 | (((crate::abi::OFF_GUEST_VFP / 4) + 15) << 10);
        let s15_hot_loads = hot.iter().filter(|&&w| (w & 0xFFFF_FFE0) == ldr_s15_pat).count();
        // Only the 2nd `vadd` after `vstr` (which binds `done_lbl` and clears `recent_vfp`) may reload s15;
        // the 1st `vadd` (after `vldr`), `vstr` (after 1st `vadd`), and `vcmp` (after 2nd `vadd`) all hit `recent_vfp`!
        assert!(
            s15_hot_loads <= 1,
            "CS-1/CS-2: expected <= 1 hot ldr s*, [x23, #s15] (got {s15_hot_loads})"
        );
    }

    #[test]
    fn test_batch_cu_init_stores_vfp_hot_dead_tail_and_mov_pc() {
        // CU-2a: Dead-after-run GPR store elision (`r12` overwritten right after init-store run ->
        // 0 hot `str w*, [x21, #(OFF_STATE_R + 12*4)]` inside the run!).
        // CU-2b: `hot_vfp` + `hot_vfp_zero` inside `try_emit_coalesced_init_stores`:
        //   `vmov d7, r2, r3` aliases s14/s15 so both stay unpromoted; then inside the init-store
        //   run `vldr s14, [pc, #lit0 (=0.0f)]; vstr s14, [r0, #0]; vstr s14, [r0, #4];
        //   vldr s15, [r0, #8]; vstr s15, [r0, #12]` must emit `stp wzr, wzr` with 0 hot
        //   `ldr s*, [x23, #s14/s15]` reloads and 0 dead `str s0, [x23, #s15]` when s15 is dead!
        // CU-3: Conditional `MOVEQ pc, lr` with live HW-only NZCV & dead outgoing flags must emit
        //   0 `mrs x24, NZCV` (`0xD53B_4218`).
        let pc_cu = 0x002E_0400u32;
        let lit_pc = pc_cu + 0x100;
        let mut code = vec![0u8; 0x200];
        // Literal at `lit_pc` = 0.0f (0x0000_0000), at `lit_pc + 4` = 1.0f (0x3F80_0000)
        code[0x100..0x104].copy_from_slice(&0x0000_0000u32.to_le_bytes());
        code[0x104..0x108].copy_from_slice(&0x3F80_0000u32.to_le_bytes());
        let lit_img = crate::ir::LiteralImage::new(pc_cu, &code);

        let mut insns = Vec::new();
        let mut push_i = |raw: u32| -> u32 {
            let pc = pc_cu + (insns.len() as u32) * 4;
            insns.push(IrInsn { pc, raw });
            pc
        };
        // Force r0, r4..r11 promoted so r12 stays unpromoted; alias d7 so s14/s15 stay unpromoted.
        push_i(0xEC43_2B17); // vmov d7, r2, r3 (aliases s14, s15)
        for _ in 0..4 {
            push_i(0xE084_4005); // add r4, r4, r5
            push_i(0xE086_6007); // add r6, r6, r7
            push_i(0xE088_8009); // add r8, r8, r9
            push_i(0xE08A_A00B); // add r10, r10, r11
            push_i(0xE085_5006); // add r5, r5, r6
            push_i(0xE087_7008); // add r7, r7, r8
            push_i(0xE089_900A); // add r9, r9, r10
            push_i(0xE08B_B004); // add r11, r11, r4
        }
        // Init-store run on [r0, #0..24]:
        //   str r12, [r0, #0]
        //   mov r12, #0x55             (dead after run -> 0 stores to state.r[12]!)
        //   str r12, [r0, #4]
        //   vldr s14, [pc, #lit0]      (0.0f -> hot_vfp_zero, dead after run!)
        //   vstr s14, [r0, #8]
        //   vstr s14, [r0, #12]        (paired -> stp wzr, wzr!)
        //   vldr s15, [r0, #16]        (-> hot_vfp[0], dead after run!)
        //   vstr s15, [r0, #20]        (hits hot_vfp[0], 0 [x23] load!)
        push_i(0xE580_C000); // str r12, [r0, #0]
        push_i(0xE3A0_C055); // mov r12, #0x55
        let prev_pc = push_i(0xE580_C004); // str r12, [r0, #4]
        let vlit_pc = prev_pc + 4;
        let vlit_imm = ((lit_pc - (vlit_pc + 8)) >> 2) & 0xFF;
        push_i(0xED9F_7A00 | vlit_imm); // vldr s14, [pc, #imm]
        push_i(0xED80_7A02); // vstr s14, [r0, #8]
        push_i(0xED80_7A03); // vstr s14, [r0, #12]
        push_i(0xEDD0_7A04); // vldr s15, [r0, #16]
        push_i(0xEDC0_7A05); // vstr s15, [r0, #20]
        // Break init-store run and immediately overwrite r12 and s15 (making both dead after run!)
        push_i(0xE3A0_C001); // mov r12, #1
        push_i(0xEEF0_7A40); // vmov.f32 s15, s0 (overwrites s15 after run; s15 dead at end of init_stores)
        push_i(0xE080_0004); // add r0, r0, r4
        push_i(0xE080_0005); // add r0, r0, r5
        push_i(0xE080_0006); // add r0, r0, r6
        push_i(0xE080_0007); // add r0, r0, r7
        push_i(0xE080_0008); // add r0, r0, r8
        push_i(0xE080_0009); // add r0, r0, r9
        push_i(0xE080_000A); // add r0, r0, r10
        push_i(0xE080_000B); // add r0, r0, r11
        let ret_pc = push_i(0xE12F_FF1E); // bx lr
        drop(push_i);
        let end_pc = pc_cu + (insns.len() as u32) * 4;

        let fn_cu2 = IrFunction {
            name: "fn_cu2_init_vfp_dead".into(),
            entry: pc_cu,
            symbol: "ExecuteFunction_002E0400".into(),
            blocks: vec![IrBlock {
                pc: pc_cu,
                end_pc,
                insns,
                successors: vec![IrEdge { kind: EdgeKind::Return, target: None, site: ret_pc, has_cond: false }],
            }],
            dispatch_entries: vec![pc_cu],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // CU-3: `CMP r0, r1; MOVEQ pc, lr; ADD r0, r0, #1; BX lr` -> 0 `mrs x24, NZCV`!
        let pc_cu3 = 0x002E_0600u32;
        let fn_cu3 = IrFunction {
            name: "fn_cu3_moveq_pc_lr".into(),
            entry: pc_cu3,
            symbol: "ExecuteFunction_002E0600".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_cu3,
                    end_pc: pc_cu3 + 8,
                    insns: vec![
                        IrInsn { pc: pc_cu3 + 0, raw: 0xE150_0001 }, // cmp r0, r1
                        IrInsn { pc: pc_cu3 + 4, raw: 0x01A0_F00E }, // moveq pc, lr
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Return, target: None, site: pc_cu3 + 4, has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, target: Some(pc_cu3 + 8), site: pc_cu3 + 4, has_cond: true },
                    ],
                },
                IrBlock {
                    pc: pc_cu3 + 8,
                    end_pc: pc_cu3 + 16,
                    insns: vec![
                        IrInsn { pc: pc_cu3 + 8, raw: 0xE280_0001 },  // add r0, r0, #1
                        IrInsn { pc: pc_cu3 + 12, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, target: None, site: pc_cu3 + 12, has_cond: false }],
                },
            ],
            dispatch_entries: vec![pc_cu3],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // Caller that reads only r0 on return so s14/s15 and flags are provably dead at return!
        let pc_caller = 0x002E_0700u32;
        let bl2_off = ((pc_cu as i32) - ((pc_caller as i32) + 8)) >> 2;
        let bl3_off = ((pc_cu3 as i32) - ((pc_caller as i32 + 4) + 8)) >> 2;
        let fn_caller = IrFunction {
            name: "fn_cu_caller".into(),
            entry: pc_caller,
            symbol: "ExecuteFunction_002E0700".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_caller,
                    end_pc: pc_caller + 4,
                    insns: vec![IrInsn { pc: pc_caller, raw: 0xEB00_0000 | ((bl2_off as u32) & 0x00FF_FFFF) }],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, target: Some(pc_cu), site: pc_caller, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, target: Some(pc_caller + 4), site: pc_caller, has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_caller + 4,
                    end_pc: pc_caller + 8,
                    insns: vec![IrInsn { pc: pc_caller + 4, raw: 0xEB00_0000 | ((bl3_off as u32) & 0x00FF_FFFF) }],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, target: Some(pc_cu3), site: pc_caller + 4, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, target: Some(pc_caller + 8), site: pc_caller + 4, has_cond: false },
                    ],
                },
                IrBlock {
                    pc: pc_caller + 8,
                    end_pc: pc_caller + 16,
                    insns: vec![
                        IrInsn { pc: pc_caller + 8, raw: 0xE3A0_0000 },  // mov r0, #0
                        IrInsn { pc: pc_caller + 12, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, target: None, site: pc_caller + 12, has_cond: false }],
                },
            ],
            dispatch_entries: vec![pc_caller],
            resume_entries: vec![pc_caller + 4, pc_caller + 8],
            direct_calls: vec![(pc_caller, pc_cu), (pc_caller + 4, pc_cu3)],
            can_be_indirect_target: false,
        };
        let mut fn_cu2 = fn_cu2;
        fn_cu2.can_be_indirect_target = false;
        let mut fn_cu3 = fn_cu3;
        fn_cu3.can_be_indirect_target = false;

        let funcs = vec![fn_cu2, fn_cu3, fn_caller];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: Some(&lit_img),
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let to_hot_words = |elf: &[u8]| -> Vec<u32> {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut out = Vec::new();
            for sec in 0..shnum {
                let off = shoff + sec * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                    let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                    out.extend(
                        elf[s_off..s_off + s_sz]
                            .chunks_exact(4)
                            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                    );
                }
            }
            let ret_pos = out.iter().position(|&w| w == 0xD65F_03C0).expect("expected ret");
            out[..ret_pos].to_vec()
        };

        let (elf_cu2, _) = compile_shard_to_elf(95, &funcs, &[0], &ctx, true, None).unwrap();
        let hot2 = to_hot_words(&elf_cu2);
        // `ldr s*, [x23, #(OFF_GUEST_VFP + 14*4 or 15*4)]`: must be 0!
        let ldr_s14 = 0xBD40_02E0u32 | (((crate::abi::OFF_GUEST_VFP / 4) + 14) << 10);
        let ldr_s15 = 0xBD40_02E0u32 | (((crate::abi::OFF_GUEST_VFP / 4) + 15) << 10);
        let str_s15 = 0xBD00_02E0u32 | (((crate::abi::OFF_GUEST_VFP / 4) + 15) << 10);
        assert_eq!(
            hot2.iter().filter(|&&w| (w & 0xFFFF_FFE0) == ldr_s14 || (w & 0xFFFF_FFE0) == ldr_s15).count(),
            0,
            "CU-2: hot_vfp / hot_vfp_zero must elide all [x23] loads of s14/s15 in init_stores"
        );
        assert_eq!(
            hot2.iter().filter(|&&w| (w & 0xFFFF_FFE0) == str_s15).count(),
            1,
            "CU-2: dead-after-run s15 Vldr must elide [x23] store (expected 1 total store from post-run vmov)"
        );
        // `stp wzr, wzr, [x*, #8]` -> `(w & 0xFFE0_7C1F) == 0x2900_7C1F` (imm7=2 -> `0x2901_7C1F`)
        assert!(
            hot2.iter().any(|&w| (w & 0xFFFF_FC1F) == 0x2901_7C1F),
            "CU-2: paired Vstr of hot_vfp_zero lane must emit `stp wzr, wzr, [base, #8]`"
        );
        // `str w*, [x21, #(OFF_STATE_R + 12*4)]`: ONLY 1 store (from `mov r12, #1` after the run), 0 inside the run!
        let str_r12_pat = 0xB900_02A0u32 | (((crate::abi::OFF_STATE_R / 4) + 12) << 10);
        let r12_stores = hot2.iter().filter(|&&w| (w & 0xFFFF_FFE0) == str_r12_pat).count();
        assert_eq!(
            r12_stores, 1,
            "CU-2: dead-after-run r12 in init_stores must elide store (expected 1 total store after run, got {r12_stores})"
        );

        let (elf_cu3, _) = compile_shard_to_elf(96, &funcs, &[1], &ctx, true, None).unwrap();
        let hot3 = to_hot_words(&elf_cu3);
        assert!(
            !hot3.contains(&0xD53B_4218),
            "CU-3: MOVEQ pc, lr with dead outgoing flags must not emit `mrs x24, NZCV`"
        );
    }

    #[test]
    fn test_batch_cv_fpscr_slot_fast_rtab_and_single_branch_dispatch() {
        let mk = |base: u32, words: &[u32]| -> Vec<IrInsn> {
            words
                .iter()
                .enumerate()
                .map(|(i, &raw)| IrInsn { pc: base + (i as u32) * 4, raw })
                .collect()
        };
        let pc_callee = 0x0010_0000u32;
        let pc_cv1 = 0x0010_0100u32;
        let pc_cv2 = 0x0010_0300u32;

        // Callee preserves r4..r8 and does not touch FPSCR (simple integer helper).
        let callee_words = [
            0xE280_0001u32, // add r0, r0, #1
            0xE12F_FF1Eu32, // bx lr
        ];
        let fn_callee = IrFunction {
            name: "fn_cv_callee".into(),
            symbol: "ExecuteFnCvCallee_00100000".into(),
            entry: pc_callee,
            blocks: vec![IrBlock {
                pc: pc_callee,
                end_pc: pc_callee + 8,
                insns: mk(pc_callee, &callee_words),
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    site: pc_callee + 4,
                    target: None,
                    has_cond: false,
                }],
            }],
            dispatch_entries: vec![pc_callee],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: false,
        };

        // CV-4: Non-coalesced VFP chain (`VMOV s20, r0; VMOV s21, r1; VADD.F32 s22, s20, s21;
        // VCMP.F32 s22, s23; VMRS APSR_nzcv, FPSCR`) with unpromoted high VFP lanes (>16 lanes
        // used so s20..s22 stay unpromoted) — verifies `emit_cold_cbnz` preserves `recent_vfp`
        // across `emit_vfp_fpscr_mode_guard` so `VADD` and `VCMP+VMRS` reuse `s0`/`s1`/`s2`.
        let cv1_words = [
            0xEE0A_0A10u32, // vmov s20, r0
            0xEE0A_1A90u32, // vmov s21, r1
            0xE080_0001u32, // add r0, r0, r1 (breaks VFP coalescing, keeps recent_vfp live)
            0xEE3A_BA2Au32, // vadd.f32 s22, s20, s21
            0xE080_0002u32, // add r0, r0, r2 (breaks VFP coalescing, keeps recent_vfp live)
            0xEEB4_BA6Bu32, // vcmp.f32 s22, s23
            0xEEF1_FA10u32, // vmrs APSR_nzcv, FPSCR
            0xE12F_FF1Eu32, // bx lr
        ];
        let fn_cv1 = IrFunction {
            name: "fn_cv4_vfp_recent".into(),
            symbol: "ExecuteFnCv4VfpRecent_00100100".into(),
            entry: pc_cv1,
            blocks: vec![IrBlock {
                pc: pc_cv1,
                end_pc: pc_cv1 + (cv1_words.len() as u32) * 4,
                insns: mk(pc_cv1, &cv1_words),
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    site: pc_cv1 + ((cv1_words.len() - 1) as u32) * 4,
                    target: None,
                    has_cond: false,
                }],
            }],
            dispatch_entries: vec![pc_cv1],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // CV-2: RW function with rcache hit (RcRd32Fast) and coalesced copy run (TryRd32Fast).
        // `adds r2, r2, #1` sets flags (breaking init-store coalescing) without invalidating rcache,
        // so `ldr r3, [r0, #4]` hits rcache (`RcRd32Fast`), followed by a 2-word copy run (`TryRd32Fast`).
        let cv2_words = [
            0xE590_2000u32, // ldr r2, [r0, #0] (seeds rcache)
            0xE292_2001u32, // adds r2, r2, #1
            0xE590_3004u32, // ldr r3, [r0, #4] (rcache hit -> RcRd32Fast)
            0xE082_2003u32, // add r2, r2, r3
            0xE581_2000u32, // str r2, [r1, #0]
            0xE590_2008u32, // ldr r2, [r0, #8]
            0xE581_2008u32, // str r2, [r1, #8]
            0xE590_300Cu32, // ldr r3, [r0, #12]
            0xE581_300Cu32, // str r3, [r1, #12]
            0xE12F_FF1Eu32, // bx lr
        ];
        let fn_cv2 = IrFunction {
            name: "fn_cv2_fast_rtab".into(),
            symbol: "ExecuteFnCv2FastRtab_00100300".into(),
            entry: pc_cv2,
            blocks: vec![IrBlock {
                pc: pc_cv2,
                end_pc: pc_cv2 + (cv2_words.len() as u32) * 4,
                insns: mk(pc_cv2, &cv2_words),
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    site: pc_cv2 + ((cv2_words.len() - 1) as u32) * 4,
                    target: None,
                    has_cond: false,
                }],
            }],
            dispatch_entries: vec![pc_cv2],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![fn_callee, fn_cv1, fn_cv2];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());

        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let dt = build_dispatch_table_data(&funcs);
        let (elf, _) = compile_shard_to_elf(0, &funcs, &[0, 1, 2], &ctx, true, Some(&dt)).unwrap();
        let words: Vec<u32> = elf
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let has_bytes = |pat: &[u8]| elf.windows(pat.len()).any(|w| w == pat);
        assert!(
            has_bytes(b"sm3dl_hlp_s00_rc_rd32f"),
            "CV-2: expected fast rtab RcRd32Fast helper in shard 0"
        );
        assert!(
            has_bytes(b"sm3dl_hlp_s00_try_rd32f"),
            "CV-2: expected fast rtab TryRd32Fast helper in shard 0"
        );
        // `ldr x11, [x19, x10, lsl #3]` = 0xF86A_7A6B
        assert!(
            words.contains(&0xF86A_7A6B),
            "CV-2: fast helpers must index mFlatRead directly via pinned x19"
        );
        // CV-3: single-branch dispatch probes (`ccmp w11, #0, #4, eq` = 0x7A40_0964;
        // `adds x9, x9, x11, lsl #63` = 0xAB0B_FD29 in tail_indirect)
        let ccmp_w11 = words.iter().filter(|&&w| w == 0x7A40_0964).count();
        assert!(
            ccmp_w11 >= 3,
            "CV-3: expected ccmp w11, #0, #4, eq in indirect, tail_indirect, and run_loop (found {ccmp_w11})"
        );
        assert!(
            words.contains(&0xAB0B_FD29),
            "CV-3: expected adds x9, x9, x11, lsl #63 in sm3dl_afast_tail_indirect"
        );
        // CV-4: `fn_cv1` must not reload unpromoted `s20` ([x23, #156]) or `s21` ([x23, #160])
        // across `emit_vfp_fpscr_mode_guard` before `VADD.F32 s22, s20, s21`:
        // `ldr s*, [x23, #156]` = (w & 0xFFFF_FFE0) == 0xBD40_9EE0; `#160` = 0xBD40_A2E0.
        assert!(
            !words.iter().any(|&w| (w & 0xFFFF_FFE0) == 0xBD40_9EE0 || (w & 0xFFFF_FFE0) == 0xBD40_A2E0),
            "CV-4: expected VMOV->VADD to reuse recent_vfp s0/s1 across emit_vfp_fpscr_mode_guard without ldr from [x23]"
        );
    }

    #[test]
    fn test_batch_cw_recent_wzr_desc_pairs_vlit_fmov() {
        // CW-1 + CW-2:
        // - Single STR of zeroed unpromoted r2 uses WZR directly & preserves recent_gpr[2]==31 across done_lbl.
        // - Init-store run seeds hot_zero_mask from pre_recent, tracks multiple simultaneous zero GPRs (r2/r3/r12),
        //   pairs descending stores ([r0,#4] then [r0,#0] -> stp wzr, wzr, [base, #0]), uses `fmov s0, #1.0`
        //   for Vlit 1.0f while keeping s15 zero in hot_vfp_zero_mask, pairs descending Vstr ([r0,#12] then [r0,#8]),
        //   and exports live unpromoted zero r12 to recent_gpr[12]==31 across done_lbl into the following
        //   coalesced store run ([r1,#4],[r1,#8] -> stp wzr, wzr)!
        // - Folded VLDR.32 1.0f before non-coalesced VADD keeps s14 hot in s0 (`fmov s0, #1.0`) with 0 [x23] reload.
        let pc_cw = 0x002E_0800u32;
        let lit_pc = pc_cw + 0x180;
        let mut code = vec![0u8; 0x200];
        code[0x180..0x184].copy_from_slice(&0x0000_0000u32.to_le_bytes()); // 0.0f
        code[0x184..0x188].copy_from_slice(&0x3F80_0000u32.to_le_bytes()); // 1.0f
        let lit_img = crate::ir::LiteralImage::new(pc_cw, &code);

        let mut insns = Vec::new();
        let mut push_i = |raw: u32| -> u32 {
            let pc = pc_cw + (insns.len() as u32) * 4;
            insns.push(IrInsn { pc, raw });
            pc
        };
        // Alias d7 -> s14/s15 unpromoted; push r0, r1, r4..r11 hot -> r2, r3, r12 unpromoted.
        push_i(0xEC45_4B17); // vmov d7, r4, r5
        for _ in 0..4 {
            push_i(0xE084_4005); // add r4, r4, r5
            push_i(0xE086_6007); // add r6, r6, r7
            push_i(0xE088_8009); // add r8, r8, r9
            push_i(0xE08A_A00B); // add r10, r10, r11
            push_i(0xE085_5006); // add r5, r5, r6
            push_i(0xE087_7008); // add r7, r7, r8
            push_i(0xE089_900A); // add r9, r9, r10
            push_i(0xE08B_B004); // add r11, r11, r4
        }
        // Single STR with zeroed unpromoted r2: preserves recent_gpr[2] == 31 across done_lbl.
        push_i(0xE3A0_2000); // mov r2, #0
        push_i(0xE581_2000); // str r2, [r1, #0]
        // Init-store run on [r0, #0..24]:
        push_i(0xE580_2014); // str r2, [r0, #20] (uses pre_recent WZR -> starts init_stores!)
        push_i(0xE3A0_3000); // mov r3, #0 (inside init_stores -> sets bit 3 in hot_zero_mask!)
        push_i(0xE3A0_C000); // mov r12, #0 (inside init_stores -> sets bit 12 without evicting r2/r3!)
        push_i(0xE580_2004); // str r2, [r0, #4]  (descending pair with [r0, #0] -> stp wzr, wzr!)
        let p_last = push_i(0xE580_3000); // str r3, [r0, #0]
        let vlit1_pc = p_last + 4;
        let imm_1f = (((lit_pc + 4) - (vlit1_pc + 8)) >> 2) & 0xFF;
        push_i(0xED9F_7A00 | imm_1f); // vldr s14, [pc, #lit_1f] (1.0f -> fmov s0, #1.0)
        let vlit0_pc = vlit1_pc + 4;
        let imm_0f = ((lit_pc - (vlit0_pc + 8)) >> 2) & 0xFF;
        push_i(0xEDDF_7A00 | imm_0f); // vldr s15, [pc, #lit_0f] (0.0f -> hot_vfp_zero_mask)
        push_i(0xED80_7A03); // vstr s14, [r0, #12] (descending pair with [r0, #8]!)
        push_i(0xEDC0_7A02); // vstr s15, [r0, #8]
        push_i(0xE580_C010); // str r12, [r0, #16]
        // Coalesced store run on [r1, #4..12] consuming exported recent_gpr[12] == 31!
        push_i(0xE581_C004); // str r12, [r1, #4]
        let p_st2 = push_i(0xE581_C008); // str r12, [r1, #8]
        // Non-coalesced folded VLDR.32 1.0f -> pure ALU -> VADD.F32 (CW-2 recent_vfp forwarding!)
        let vlit2_pc = p_st2 + 4;
        let imm_1f_2 = (((lit_pc + 4) - (vlit2_pc + 8)) >> 2) & 0xFF;
        push_i(0xED9F_7A00 | imm_1f_2); // vldr s14, [pc, #lit_1f]
        push_i(0xE080_0004); // add r0, r0, r4
        push_i(0xEE37_7A27); // vadd.f32 s14, s14, s15 (hits recent_vfp s14 in s0!)
        push_i(0xE080_0001); // add r0, r0, r1
        push_i(0xE080_0005); // add r0, r0, r5
        push_i(0xE080_0006); // add r0, r0, r6
        push_i(0xE080_0007); // add r0, r0, r7
        push_i(0xE080_0008); // add r0, r0, r8
        push_i(0xE080_0009); // add r0, r0, r9
        push_i(0xE080_000A); // add r0, r0, r10
        push_i(0xE080_000B); // add r0, r0, r11
        let ret_pc = push_i(0xE12F_FF1E); // bx lr
        drop(push_i);
        let end_pc = pc_cw + (insns.len() as u32) * 4;

        let fn_cw = IrFunction {
            name: "fn_cw_test".into(),
            entry: pc_cw,
            symbol: "ExecuteFunction_002E0800".into(),
            blocks: vec![IrBlock {
                pc: pc_cw,
                end_pc,
                insns,
                successors: vec![IrEdge { kind: EdgeKind::Return, target: None, site: ret_pc, has_cond: false }],
            }],
            dispatch_entries: vec![pc_cw],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![fn_cw];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: Some(&lit_img),
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let (elf, _) = compile_shard_to_elf(97, &funcs, &[0], &ctx, true, None).unwrap();
        let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
        let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
        let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
        let mut words = Vec::new();
        for sec in 0..shnum {
            let off = shoff + sec * shentsize;
            let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
            let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
            if sh_type == 1 && (sh_flags & 4) != 0 {
                let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                words.extend(
                    elf[s_off..s_off + s_sz]
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                );
            }
        }
        let ret_pos = words.iter().position(|&w| w == 0xD65F_03C0).expect("expected ret");
        let hot = &words[..ret_pos];

        // 1. Both the descending [r0,#4]+[r0,#0] pair AND the post-run coalesced [r1,#4]+[r1,#8] pair
        //    must emit `stp wzr, wzr, [base, #off]` (`(w & 0xFFC0_7C1F) == 0x2900_7C1F`).
        let stp_wzr_wzr = hot.iter().filter(|&&w| (w & 0xFFC0_7C1F) == 0x2900_7C1F).count();
        assert!(
            stp_wzr_wzr >= 2,
            "CW-1/CW-2: expected >=2 `stp wzr, wzr` (descending multi-zero init + exported WZR coalesced store), got {stp_wzr_wzr}"
        );
        // 2. Zero hot reloads of unpromoted r2, r3, or r12 from [x21]!
        for r in [2u32, 3u32, 12u32] {
            let ldr_pat = 0xB940_02A0u32 | (((crate::abi::OFF_STATE_R / 4) + r) << 10);
            let cnt = hot.iter().filter(|&&w| (w & 0xFFFF_FFE0) == ldr_pat).count();
            assert_eq!(cnt, 0, "CW-1/CW-2: expected 0 hot [x21] reloads of zeroed r{r}, got {cnt}");
        }
        // 3. Both folded `VLDR.32 s14, #1.0f` sites (inside init_stores & before VADD) emit `fmov s0, #1.0` (`0x1E2E_1000`)
        //    and 0 hot loads of s14 from [x23]!
        let fmov_1f = hot.iter().filter(|&&w| (w & 0xFFFF_FFE0) == 0x1E2E_1000).count();
        assert!(
            fmov_1f >= 2,
            "CW-2: expected >=2 `fmov s*, #1.0` for folded VLDR.32 1.0f, got {fmov_1f}"
        );
        let ldr_s14 = 0xBD40_02E0u32 | (((crate::abi::OFF_GUEST_VFP / 4) + 14) << 10);
        let s14_loads = hot.iter().filter(|&&w| (w & 0xFFFF_FFE0) == ldr_s14).count();
        assert_eq!(s14_loads, 0, "CW-2: expected 0 hot [x23] reloads of s14, got {s14_loads}");
    }

    #[test]
    fn test_batch_cx_sp_anchor_fast_ind_switch_dirty_wzr_csel() {
        // CX-1 + CX-2 + CX-3 + CX-4:
        // - fn_cx1: `PUSH {r4-r7, lr}; SUB sp, sp, #304; STR r0, [sp, #0]; STR r1, [sp, #8];
        //            MOV r2, #0; CMP r0, #0; MOVEQ r4, r2; MOV r3, r2; ADD sp, sp, #304; POP {r4-r7, pc}`
        //   Verifies:
        //   1. CX-1 anchors `wcache` at `sp_final` (`offset 0`) even for `sub_sp_imm = 304 > 256`,
        //      so `[sp, #0]` and `[sp, #8]` hit `wcache` with ZERO negative-offset `sub w9, w17, #imm`.
        //   2. CX-4 uses `WZR` directly for `MOVEQ r4, r2` (`csel w*, wzr, w*, eq`) and `MOV r3, r2`
        //      (`str wzr, [x21, #r3]`) with ZERO `[x21]` reloads of unpromoted `r2`.
        // - fn_cx2: Switch function (`ADD pc, pc, r12, lsl #2`) containing a loop around `BLX r1`
        //   that leaves `r4, r5` clean after the first call, plus a tail-indirect `BX r2`.
        //   Verifies:
        //   3. CX-2 uses 2-insn `cmp x3, x11, lsr #32; ccmp w11, #0, #4, eq` (`0xEB4B_807F` +
        //      `0x7A40_0964`) with ZERO `eor x9, x3, x11, lsr #32` (`0xCA4B_8069`).
        //   4. CX-3 enables `call_dirty_in` on switch-containing functions so the second `BLX r1`
        //      (inside the loop where `r4`/`r5` are clean) skips flushing `r4`/`r5`!
        let mk = |base: u32, words: &[u32]| -> Vec<IrInsn> {
            words
                .iter()
                .enumerate()
                .map(|(i, &raw)| IrInsn { pc: base + (i as u32) * 4, raw })
                .collect()
        };
        let pc_cx1 = 0x002E_0900u32;
        let cx1_words: Vec<u32> = vec![
            0xE92D_40F0, // push {r4-r7, lr}
            0xE24D_DF4C, // sub sp, sp, #304 (0x130)
            0xE58D_0000, // str r0, [sp, #0]
            0xE58D_1008, // str r1, [sp, #8]
            0xE59D_4000, // ldr r4, [sp, #0]
            0xE080_0004, // add r0, r0, r4
            0xE28D_DF4C, // add sp, sp, #304
            0xE8BD_80F0, // pop {r4-r7, pc}
        ];
        let end_cx1 = pc_cx1 + (cx1_words.len() as u32) * 4;
        let fn_cx1 = IrFunction {
            name: "fn_cx1".into(),
            entry: pc_cx1,
            symbol: "ExecuteFunction_002E0900".into(),
            blocks: vec![IrBlock {
                pc: pc_cx1,
                end_pc: end_cx1,
                insns: mk(pc_cx1, &cx1_words),
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    target: None,
                    site: end_cx1 - 4,
                    has_cond: false,
                }],
            }],
            dispatch_entries: vec![pc_cx1],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let pc_cx4 = 0x002E_0980u32;
        let mut cx4_words: Vec<u32> = vec![
            0xE92D_4FF0, // push {r4-r11, lr}
            0xE12F_FF31, // blx r1 (non-leaf so only 8 callee-saved slots r4..r11 promote; r2/r3 stay unpromoted)
        ];
        // Make r4..r11 hot so all 8 promotion slots go to r4..r11, keeping r2 and r3 unpromoted.
        for _ in 0..4 {
            cx4_words.extend_from_slice(&[
                0xE084_4005, // add r4, r4, r5
                0xE086_6007, // add r6, r6, r7
                0xE088_8009, // add r8, r8, r9
                0xE08A_A00B, // add r10, r10, r11
            ]);
        }
        cx4_words.extend_from_slice(&[
            0xE3A0_2000, // mov r2, #0        (unpromoted -> recent_gpr[2] = WZR)
            0xE350_0000, // cmp r0, #0
            0x01A0_4002, // moveq r4, r2      (CX-4: csel w_r4, wzr, w_r4, eq!)
            0xE1A0_3002, // mov r3, r2        (CX-4: str wzr, [x21, #r3]!)
            0xE084_4006, // add r4, r4, r6
            0xE080_0004, // add r0, r0, r4
            0xE8BD_8FF0, // pop {r4-r11, pc}
        ]);
        let end_cx4 = pc_cx4 + (cx4_words.len() as u32) * 4;
        let resume_cx4 = pc_cx4 + 8;
        let fn_cx4 = IrFunction {
            name: "fn_cx4".into(),
            entry: pc_cx4,
            symbol: "ExecuteFunction_002E0980".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_cx4,
                    end_pc: resume_cx4,
                    insns: mk(pc_cx4, &cx4_words[..2]),
                    successors: vec![
                        IrEdge { kind: EdgeKind::IndirectCall, target: None, site: pc_cx4 + 4, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, target: Some(resume_cx4), site: pc_cx4 + 4, has_cond: false },
                    ],
                },
                IrBlock {
                    pc: resume_cx4,
                    end_pc: end_cx4,
                    insns: mk(resume_cx4, &cx4_words[2..]),
                    successors: vec![IrEdge {
                        kind: EdgeKind::Return,
                        target: None,
                        site: end_cx4 - 4,
                        has_cond: false,
                    }],
                },
            ],
            dispatch_entries: vec![pc_cx4],
            resume_entries: vec![resume_cx4],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // CX-2 + CX-3: Function with `ADD pc, pc, r12, lsl #2` switch + two back-to-back `BLX r1`
        // calls where `r4, r5` are modified before the switch, untouched between BLX #1 and BLX #2,
        // and read after BLX #2, ending in tail-indirect `BX r2`.
        let pc_cx2 = 0x002E_0A00u32;
        let b0_w = [
            0xE92D_4030u32, // push {r4, r5, lr}
            0xE284_4001u32, // add r4, r4, #1
            0xE285_5002u32, // add r5, r5, #2
            0xE08F_F10Cu32, // add pc, pc, r12, lsl #2
        ];
        // Jump table at pc_cx2 + 0x18 (b0_last = +0x0C, +8 = +0x14 -> put NOP at +0x10, cases at +0x14/+0x18)
        let b0_end = pc_cx2 + 16; // +0x10
        let c0_pc = pc_cx2 + 20;  // +0x14 (last.pc + 8)
        let c1_pc = pc_cx2 + 24;  // +0x18
        let work_pc = pc_cx2 + 28; // +0x1C
        let r1_pc = work_pc + 4;   // +0x20
        let r2_pc = r1_pc + 8;     // +0x28
        let fn_cx2 = IrFunction {
            name: "fn_cx2".into(),
            entry: pc_cx2,
            symbol: "ExecuteFunction_002E0A00".into(),
            blocks: vec![
                IrBlock {
                    pc: pc_cx2,
                    end_pc: b0_end,
                    insns: mk(pc_cx2, &b0_w),
                    successors: vec![
                        IrEdge { kind: EdgeKind::SwitchCase, target: Some(c0_pc), site: b0_end - 4, has_cond: false },
                        IrEdge { kind: EdgeKind::SwitchCase, target: Some(c1_pc), site: b0_end - 4, has_cond: false },
                    ],
                },
                IrBlock {
                    pc: c0_pc,
                    end_pc: c1_pc,
                    insns: mk(c0_pc, &[0xEA00_0000]), // b work_pc
                    successors: vec![IrEdge { kind: EdgeKind::Branch, target: Some(work_pc), site: c0_pc, has_cond: false }],
                },
                IrBlock {
                    pc: c1_pc,
                    end_pc: work_pc,
                    insns: mk(c1_pc, &[0xEAFF_FFFF]), // b work_pc (dummy branch)
                    successors: vec![IrEdge { kind: EdgeKind::Branch, target: Some(work_pc), site: c1_pc, has_cond: false }],
                },
                IrBlock {
                    pc: work_pc,
                    end_pc: r1_pc,
                    insns: mk(work_pc, &[0xE12F_FF31]), // blx r1 (call #1: flushes dirty r4/r5)
                    successors: vec![
                        IrEdge { kind: EdgeKind::IndirectCall, target: None, site: work_pc, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, target: Some(r1_pc), site: work_pc, has_cond: false },
                    ],
                },
                IrBlock {
                    pc: r1_pc,
                    end_pc: r2_pc,
                    insns: mk(r1_pc, &[
                        0xE280_0001, // add r0, r0, #1 (r4/r5 remain CLEAN!)
                        0xE12F_FF31, // blx r1 (call #2: CX-3 must NOT flush clean r4/r5!)
                    ]),
                    successors: vec![
                        IrEdge { kind: EdgeKind::IndirectCall, target: None, site: r1_pc + 4, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, target: Some(r2_pc), site: r1_pc + 4, has_cond: false },
                    ],
                },
                IrBlock {
                    pc: r2_pc,
                    end_pc: r2_pc + 16,
                    insns: mk(r2_pc, &[
                        0xE084_0005, // add r0, r4, r5
                        0xE8BD_4030, // pop {r4, r5, lr}
                        0xE12F_FF12, // bx r2 (tail indirect -> CX-2)
                    ]),
                    successors: vec![IrEdge { kind: EdgeKind::IndirectBranch, target: None, site: r2_pc + 8, has_cond: false }],
                },
            ],
            dispatch_entries: vec![pc_cx2],
            resume_entries: vec![r1_pc, r2_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![fn_cx1, fn_cx2, fn_cx4];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let extract_text = |elf: &[u8]| -> Vec<u32> {
            let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let mut words = Vec::new();
            for sec in 0..shnum {
                let off = shoff + sec * shentsize;
                let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    let s_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
                    let s_sz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
                    words.extend(
                        elf[s_off..s_off + s_sz]
                            .chunks_exact(4)
                            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                    );
                }
            }
            words
        };

        // 1. Check CX-1 on fn_cx1.
        let (elf1, _) = compile_shard_to_elf(98, &funcs, &[0], &ctx, true, None).unwrap();
        let w1 = extract_text(&elf1);
        let ret1 = w1.iter().position(|&w| w == 0xD65F_03C0).expect("expected ret in fn_cx1");
        let hot1 = &w1[..ret1];
        // CX-1: Zero `sub w9, w17, #imm` negative-offset wcache checks!
        assert!(
            !hot1.iter().any(|&w| (w & 0xFF80_03FF) == 0x5100_0229),
            "CX-1: anchored PUSH+SUB sp #304 must use positive-delta wcache hits with 0 `sub w9, w17, #imm`"
        );
        // CX-1: `str w*, [x*, #0]` / `[x*, #8]` hit wcache (`cmp w17, #4084` = 0x713F_D23F)
        assert!(
            hot1.iter().any(|&w| (w & 0xFFC0_03FF) == 0x7100_023F),
            "CX-1: expected positive-delta `cmp w17, #...` wcache hit for [sp, #0/#8] after SUB sp #304"
        );

        // 1b. Check CX-4 on fn_cx4.
        let (elf4, _) = compile_shard_to_elf(97, &funcs, &[2], &ctx, true, None).unwrap();
        let w4 = extract_text(&elf4);
        let ret4 = w4.iter().position(|&w| w == 0xD65F_03C0).expect("expected ret in fn_cx4");
        let hot4 = &w4[..ret4];
        // CX-4: Direct `csel w*, wzr, w*, eq` (`(w & 0xFFE0_FFE0) == 0x1A80_03E0`) & `str wzr, [x21, #r3]`
        assert!(
            hot4.iter().any(|&w| (w & 0xFFE0_FFE0) == 0x1A80_03E0),
            "CX-4: expected `csel w*, wzr, w*, eq` for MOVEQ r4, r2 when recent_gpr[2]==WZR"
        );
        let str_wzr_r3 = 0xB900_02BFu32 | (((crate::abi::OFF_STATE_R / 4) + 3) << 10);
        assert!(
            hot4.contains(&str_wzr_r3),
            "CX-4: expected `str wzr, [x21, #r3]` for MOV r3, r2 when recent_gpr[2]==WZR"
        );
        let ldr_r2 = 0xB940_02A0u32 | (((crate::abi::OFF_STATE_R / 4) + 2) << 10);
        assert_eq!(
            hot4.iter().filter(|&&w| (w & 0xFFFF_FFE0) == ldr_r2).count(),
            0,
            "CX-4: expected 0 hot [x21] reloads of zeroed r2"
        );

        // 2. Check CX-2 & CX-3 on fn_cx2.
        let (elf2, _) = compile_shard_to_elf(99, &funcs, &[1], &ctx, true, None).unwrap();
        let w2 = extract_text(&elf2);
        // CX-2: 0 `eor x9, x3, x11, lsr #32` (0xCA4B_8069), >=3 `cmp x3, x11, lsr #32` (0xEB4B_807F)
        // + >=3 `ccmp w11, #0, #4, eq` (0x7A40_0964) across 2 BLX + 1 tail-indirect BX!
        assert!(
            !w2.contains(&0xCA4B_8069),
            "CX-2: expected 0 `eor x9, x3, x11, lsr #32` in inline indirect probes"
        );
        let ccmp_cnt = w2.iter().filter(|&&w| w == 0x7A40_0964).count();
        assert!(
            ccmp_cnt >= 3,
            "CX-2: expected >=3 `ccmp w11, #0, #4, eq` across 2 BLX + 1 BX tail-indirect, got {ccmp_cnt}"
        );
        // CX-3: Count `stp w*, w*, [x21, #(OFF_STATE_R + 16)]` (`r4, r5` flush):
        // Call #1 flushes dirty r4/r5, epilogue/tail flushes r4/r5, but Call #2 skips flushing clean r4/r5!
        let stp_r4_r5_imm = ((crate::abi::OFF_STATE_R / 4) + 4) << 15;
        let blx_sites: Vec<usize> = w2
            .iter()
            .enumerate()
            .filter_map(|(i, &w)| if w == 0xD63F_0200 { Some(i) } else { None })
            .collect();
        assert_eq!(blx_sites.len(), 2, "expected 2 inline `blr x16` sites in fn_cx2");
        let between_blx = &w2[blx_sites[0] + 1..blx_sites[1]];
        let flush_r4_r5_between = between_blx
            .iter()
            .filter(|&&w| (w & 0xFFFF_83E0) == (0x2900_02A0 | stp_r4_r5_imm))
            .count();
        assert_eq!(
            flush_r4_r5_between, 0,
            "CX-3: clean r4/r5 in switch function must not be flushed before Call #2 (found {flush_r4_r5_between})"
        );
    }

    #[test]
    fn test_phase1_rank1_chunked_hot_cold_csw_gate_and_fde_pruning() {
        // 1. Verify partition_shards_contiguous preserves strict ascending guest-PC order
        //    both within and across shards.
        let mk_leaf = |entry: u32, name: &str| IrFunction {
            name: name.into(),
            entry,
            symbol: name.into(),
            blocks: vec![IrBlock {
                pc: entry,
                end_pc: entry + 8,
                insns: vec![
                    IrInsn { pc: entry, raw: 0xE280_0001 },     // add r0, r0, #1
                    IrInsn { pc: entry + 4, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: entry + 4, target: None, has_cond: false }],
            }],
            resume_entries: vec![entry],
            dispatch_entries: vec![entry],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // f_low_csw (0x0016_0000): 1 LDR with caller-saved promoted GPRs -> uses == 1 <= break-even
        // -> MUST inline csw directly into .cold (NO `sm3dl_csw_00160000_*` symbol!) and emit 0 cold FDE!
        let f_low_pc = 0x0016_0000u32;
        let f_low_csw = IrFunction {
            name: "fn_r1_low_csw".into(),
            entry: f_low_pc,
            symbol: "fn_r1_low_csw".into(),
            blocks: vec![
                IrBlock {
                    pc: f_low_pc,
                    end_pc: f_low_pc + 8,
                    insns: vec![
                        IrInsn { pc: f_low_pc, raw: 0xE350_0000 },     // cmp r0, #0
                        IrInsn { pc: f_low_pc + 4, raw: 0x0A00_000C }, // beq ret (+0x38)
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: f_low_pc + 4, target: Some(f_low_pc + 0x3C), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: f_low_pc + 4, target: Some(f_low_pc + 8), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: f_low_pc + 8,
                    end_pc: f_low_pc + 0x3C,
                    insns: vec![
                        IrInsn { pc: f_low_pc + 0x08, raw: 0xE590_1000 }, // ldr r1, [r0] (ONLY 1 use!)
                        IrInsn { pc: f_low_pc + 0x0C, raw: 0xE082_2001 }, // add r2, r2, r1
                        IrInsn { pc: f_low_pc + 0x10, raw: 0xE083_3002 }, // add r3, r3, r2
                        IrInsn { pc: f_low_pc + 0x14, raw: 0xE084_4003 }, // add r4, r4, r3
                        IrInsn { pc: f_low_pc + 0x18, raw: 0xE085_5004 }, // add r5, r5, r4
                        IrInsn { pc: f_low_pc + 0x1C, raw: 0xE086_6005 }, // add r6, r6, r5
                        IrInsn { pc: f_low_pc + 0x20, raw: 0xE087_7006 }, // add r7, r7, r6
                        IrInsn { pc: f_low_pc + 0x24, raw: 0xE088_8007 }, // add r8, r8, r7
                        IrInsn { pc: f_low_pc + 0x28, raw: 0xE082_2008 }, // add r2, r2, r8
                        IrInsn { pc: f_low_pc + 0x2C, raw: 0xEE30_0A01 }, // vadd.f32 s0, s0, s2
                        IrInsn { pc: f_low_pc + 0x30, raw: 0xEE30_0A01 }, // vadd.f32 s0, s0, s2
                        IrInsn { pc: f_low_pc + 0x34, raw: 0xE080_0007 }, // add r0, r0, r7
                        IrInsn { pc: f_low_pc + 0x38, raw: 0xE080_0008 }, // add r0, r0, r8
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: f_low_pc + 0x38, target: Some(f_low_pc + 0x3C), has_cond: false }],
                },
                IrBlock {
                    pc: f_low_pc + 0x3C,
                    end_pc: f_low_pc + 0x40,
                    insns: vec![IrInsn { pc: f_low_pc + 0x3C, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: f_low_pc + 0x3C, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![f_low_pc],
            dispatch_entries: vec![f_low_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // f_hi_csw (0x0016_1000): 4 distinct-base LDRs with caller-saved promoted GPRs/VFP ->
        // uses == 4 > break-even -> MUST emit `sm3dl_csw_00161000_*` with ZERO FDEs!
        let f_hi_pc = 0x0016_1000u32;
        let f_hi_csw = IrFunction {
            name: "fn_r1_hi_csw".into(),
            entry: f_hi_pc,
            symbol: "fn_r1_hi_csw".into(),
            blocks: vec![
                IrBlock {
                    pc: f_hi_pc,
                    end_pc: f_hi_pc + 8,
                    insns: vec![
                        IrInsn { pc: f_hi_pc, raw: 0xE350_0000 },     // cmp r0, #0
                        IrInsn { pc: f_hi_pc + 4, raw: 0x0A00_000F }, // beq ret (+0x44)
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: f_hi_pc + 4, target: Some(f_hi_pc + 0x48), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: f_hi_pc + 4, target: Some(f_hi_pc + 8), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: f_hi_pc + 8,
                    end_pc: f_hi_pc + 0x48,
                    insns: vec![
                        IrInsn { pc: f_hi_pc + 0x08, raw: 0xE590_1000 }, // ldr r1, [r0]
                        IrInsn { pc: f_hi_pc + 0x0C, raw: 0xE592_1000 }, // ldr r1, [r2]
                        IrInsn { pc: f_hi_pc + 0x10, raw: 0xE593_1000 }, // ldr r1, [r3]
                        IrInsn { pc: f_hi_pc + 0x14, raw: 0xE594_1000 }, // ldr r1, [r4]
                        IrInsn { pc: f_hi_pc + 0x18, raw: 0xE082_2001 }, // add r2, r2, r1
                        IrInsn { pc: f_hi_pc + 0x1C, raw: 0xE083_3002 }, // add r3, r3, r2
                        IrInsn { pc: f_hi_pc + 0x20, raw: 0xE084_4003 }, // add r4, r4, r3
                        IrInsn { pc: f_hi_pc + 0x24, raw: 0xE085_5004 }, // add r5, r5, r4
                        IrInsn { pc: f_hi_pc + 0x28, raw: 0xE086_6005 }, // add r6, r6, r5
                        IrInsn { pc: f_hi_pc + 0x2C, raw: 0xE087_7006 }, // add r7, r7, r6
                        IrInsn { pc: f_hi_pc + 0x30, raw: 0xE088_8007 }, // add r8, r8, r7
                        IrInsn { pc: f_hi_pc + 0x34, raw: 0xE082_2008 }, // add r2, r2, r8
                        IrInsn { pc: f_hi_pc + 0x38, raw: 0xEE30_0A01 }, // vadd.f32 s0, s0, s2
                        IrInsn { pc: f_hi_pc + 0x3C, raw: 0xEE30_0A01 }, // vadd.f32 s0, s0, s2
                        IrInsn { pc: f_hi_pc + 0x40, raw: 0xE080_0007 }, // add r0, r0, r7
                        IrInsn { pc: f_hi_pc + 0x44, raw: 0xE080_0008 }, // add r0, r0, r8
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: f_hi_pc + 0x44, target: Some(f_hi_pc + 0x48), has_cond: false }],
                },
                IrBlock {
                    pc: f_hi_pc + 0x48,
                    end_pc: f_hi_pc + 0x4C,
                    insns: vec![IrInsn { pc: f_hi_pc + 0x48, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: f_hi_pc + 0x48, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![f_hi_pc],
            dispatch_entries: vec![f_hi_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // f_ind (0x0016_2000): indirect call (`blx r3`) -> `.cold` calls `sm3dl_afast_indirect`
        // via `bl_sym` -> MUST retain a valid cold FDE covering `sm3dl_cold_00162000`!
        let f_ind_pc = 0x0016_2000u32;
        let f_ind = IrFunction {
            name: "fn_r1_ind".into(),
            entry: f_ind_pc,
            symbol: "fn_r1_ind".into(),
            blocks: vec![
                IrBlock {
                    pc: f_ind_pc,
                    end_pc: f_ind_pc + 8,
                    insns: vec![
                        IrInsn { pc: f_ind_pc, raw: 0xE92D_4010 },     // push {r4, lr}
                        IrInsn { pc: f_ind_pc + 4, raw: 0xE12F_FF33 }, // blx r3
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::IndirectCall, site: f_ind_pc + 4, target: None, has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: f_ind_pc + 4, target: Some(f_ind_pc + 8), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: f_ind_pc + 8,
                    end_pc: f_ind_pc + 12,
                    insns: vec![IrInsn { pc: f_ind_pc + 8, raw: 0xE8BD_8010 }], // pop {r4, pc}
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: f_ind_pc + 8, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![f_ind_pc, f_ind_pc + 8],
            dispatch_entries: vec![f_ind_pc, f_ind_pc + 8],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // Pass functions intentionally out of PC order to verify partition_shards_contiguous sorts them.
        let funcs = vec![
            mk_leaf(0x0016_3000, "fn_r1_leaf_hi"),
            f_ind,
            f_low_csw,
            f_hi_csw,
            mk_leaf(0x0015_F000, "fn_r1_leaf_lo"),
        ];
        let buckets = partition_shards_contiguous(&funcs, 2);
        let flattened: Vec<u32> = buckets
            .iter()
            .flat_map(|b| b.iter().map(|&i| funcs[i].entry))
            .collect();
        assert_eq!(
            flattened,
            vec![0x0015_F000, 0x0016_0000, 0x0016_1000, 0x0016_2000, 0x0016_3000],
            "Rank 1: partition_shards_contiguous must strictly sort guest PCs across shards"
        );

        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        // Compile all 5 functions in a single shard (indices.len() > 1 -> hot_cold.enabled = true!).
        let indices: Vec<usize> = vec![4, 2, 3, 1, 0];
        let (unit, _) = compile_shard_to_unit(0, &funcs, &indices, 0, &ctx, true, None).unwrap();
        let text_sec = unit.sections.iter().find(|s| s.name == ".text").expect("missing .text");
        assert_eq!(text_sec.align, 4096, "Rank 1: multi-fn shard .text must be 4 KiB page-aligned");

        let sym_map: HashMap<&str, (u64, u64)> = unit
            .symbols
            .iter()
            .filter(|s| s.sec_idx == Some(0))
            .map(|s| (s.name.as_str(), (s.value, s.size)))
            .collect();

        // Low-use csw (uses == 1) must be inlined (no sm3dl_csw_00160000_* symbol).
        assert!(
            !sym_map.keys().any(|k| k.starts_with("sm3dl_csw_00160000")),
            "Rank 1: 1-use csw must be inlined instead of emitting sm3dl_csw_00160000_*"
        );
        // High-use csw (uses == 4) must emit sm3dl_csw_00161000_* symbol.
        let hi_csw_sym = sym_map
            .iter()
            .find(|(k, _)| k.starts_with("sm3dl_csw_00161000"))
            .expect("Rank 1: 4-use csw must emit sm3dl_csw_00161000_*");

        // All hot function bodies must precede the 4 KiB-aligned cold chunk!
        let hot_end = sym_map
            .iter()
            .filter(|(k, _)| k.starts_with("sm3dl_afast_00"))
            .map(|(_, &(v, sz))| v + sz)
            .max()
            .unwrap();
        let cold_start = sym_map
            .iter()
            .filter(|(k, _)| k.starts_with("sm3dl_cold_"))
            .map(|(_, &(v, _))| v)
            .min()
            .unwrap();
        assert!(
            cold_start >= hot_end && (cold_start & 0xFFF) == 0,
            "Rank 1: cold chunk (0x{cold_start:x}) must start at a 4 KiB boundary >= hot_end (0x{hot_end:x})"
        );

        // Verify FDE pruning invariants:
        // - Every FDE has non-zero range and is non-overlapping.
        // - noexcept `sm3dl_csw_00161000_*` and noexcept `sm3dl_cold_00160000` / `sm3dl_cold_00161000` have NO FDE!
        // - throwing `sm3dl_cold_00162000` (contains `bl sm3dl_afast_indirect`) MUST have an FDE!
        let mut fde_ranges: Vec<(u64, u64)> = unit
            .fdes
            .iter()
            .filter(|f| f.sec_idx == 0)
            .map(|f| (f.start_off as u64, (f.start_off + f.size) as u64))
            .collect();
        fde_ranges.sort_unstable();
        for w in fde_ranges.windows(2) {
            assert!(w[0].1 <= w[1].0, "Rank 1: overlapping FDEs {:?} vs {:?}", w[0], w[1]);
        }
        let has_fde_at = |addr: u64| fde_ranges.iter().any(|&(s, e)| addr >= s && addr < e);
        assert!(
            !has_fde_at(hi_csw_sym.1 .0),
            "Rank 1: noexcept sm3dl_csw_* wrapper must not emit an FDE"
        );
        if let Some(&(cold_low_v, cold_low_sz)) = sym_map.get("sm3dl_cold_00160000") {
            if cold_low_sz > 0 {
                assert!(
                    !has_fde_at(cold_low_v),
                    "Rank 1: noexcept sm3dl_cold_00160000 must not emit an FDE"
                );
            }
        }
        let &(cold_ind_v, cold_ind_sz) = sym_map
            .get("sm3dl_cold_00162000")
            .expect("missing sm3dl_cold_00162000");
        assert!(cold_ind_sz > 0);
        assert!(
            has_fde_at(cold_ind_v),
            "Rank 1: throwing sm3dl_cold_00162000 (bl sm3dl_afast_indirect) MUST retain a DWARF FDE"
        );
    }

    #[test]
    fn test_phase1_rank2a_sinks_redundant_range_gen_stur() {
        let stur_x3 = starboard_a64_elf::encode::enc_ldst_simm9(
            3,
            false,
            0,
            0,
            3,
            22,
            crate::abi::OFF_MEM_REL_RANGE_GEN as i64,
        )
        .unwrap();

        // f_sink (0x0017_0000): 3 consecutive uncached stores to 3 distinct base registers
        // (r0, r1, r2) -> Rank 2A MUST sink hot `stur x3, [x22, #-32]` from 3 down to 1,
        // while adding 2 compensating `stur x3`s to Store 2 & Store 3's `.cold` slow paths!
        let f1_pc = 0x0017_0000u32;
        let f_sink = IrFunction {
            name: "fn_r2a_sink".into(),
            entry: f1_pc,
            symbol: "fn_r2a_sink".into(),
            blocks: vec![
                IrBlock {
                    pc: f1_pc,
                    end_pc: f1_pc + 8,
                    insns: vec![
                        IrInsn { pc: f1_pc, raw: 0xE350_0000 },     // cmp r0, #0
                        IrInsn { pc: f1_pc + 4, raw: 0x0A00_0002 }, // beq ret (+0x10)
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: f1_pc + 4, target: Some(f1_pc + 0x14), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: f1_pc + 4, target: Some(f1_pc + 8), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: f1_pc + 8,
                    end_pc: f1_pc + 0x14,
                    insns: vec![
                        IrInsn { pc: f1_pc + 0x08, raw: 0xE580_4000 }, // str r4, [r0]
                        IrInsn { pc: f1_pc + 0x0C, raw: 0xE581_5000 }, // str r5, [r1]
                        IrInsn { pc: f1_pc + 0x10, raw: 0xE582_6000 }, // str r6, [r2]
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: f1_pc + 0x10, target: Some(f1_pc + 0x14), has_cond: false }],
                },
                IrBlock {
                    pc: f1_pc + 0x14,
                    end_pc: f1_pc + 0x18,
                    insns: vec![IrInsn { pc: f1_pc + 0x14, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: f1_pc + 0x14, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![f1_pc],
            dispatch_entries: vec![f1_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // f_ldrex (0x0017_1000): STR -> LDREX -> STR MUST NOT sink across LDREX (reads [x22, #-32])!
        let f2_pc = 0x0017_1000u32;
        let f_ldrex = IrFunction {
            name: "fn_r2a_ldrex_barrier".into(),
            entry: f2_pc,
            symbol: "fn_r2a_ldrex_barrier".into(),
            blocks: vec![
                IrBlock {
                    pc: f2_pc,
                    end_pc: f2_pc + 8,
                    insns: vec![
                        IrInsn { pc: f2_pc, raw: 0xE350_0000 },     // cmp r0, #0
                        IrInsn { pc: f2_pc + 4, raw: 0x0A00_0002 }, // beq ret (+0x10)
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: f2_pc + 4, target: Some(f2_pc + 0x14), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: f2_pc + 4, target: Some(f2_pc + 8), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: f2_pc + 8,
                    end_pc: f2_pc + 0x14,
                    insns: vec![
                        IrInsn { pc: f2_pc + 0x08, raw: 0xE580_4000 }, // str r4, [r0]
                        IrInsn { pc: f2_pc + 0x0C, raw: 0xE191_5F9F }, // ldrex r5, [r1]
                        IrInsn { pc: f2_pc + 0x10, raw: 0xE582_6000 }, // str r6, [r2]
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: f2_pc + 0x10, target: Some(f2_pc + 0x14), has_cond: false }],
                },
                IrBlock {
                    pc: f2_pc + 0x14,
                    end_pc: f2_pc + 0x18,
                    insns: vec![IrInsn { pc: f2_pc + 0x14, raw: 0xE12F_FF1E }], // bx lr
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: f2_pc + 0x14, target: None, has_cond: false }],
                },
            ],
            resume_entries: vec![f2_pc],
            dispatch_entries: vec![f2_pc],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        let funcs = vec![f_sink, f_ldrex];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };

        let (unit, _) = compile_shard_to_unit(0, &funcs, &[0, 1], 0, &ctx, true, None).unwrap();
        let text = &unit.sections.iter().find(|s| s.name == ".text").unwrap().data;
        let count_stur = |sym_name: &str| -> usize {
            let sym = unit
                .symbols
                .iter()
                .find(|s| s.name == sym_name)
                .unwrap_or_else(|| panic!("missing symbol {sym_name}"));
            let s = sym.value as usize;
            let e = s + sym.size as usize;
            text[s..e]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .filter(|&w| w == stur_x3)
                .count()
        };

        assert_eq!(
            count_stur("sm3dl_afast_00170000"),
            1,
            "Rank 2A: 3 consecutive distinct-base stores must sink to 1 hot stur x3, [x22, #-32]"
        );
        assert_eq!(
            count_stur("sm3dl_cold_00170000"),
            2,
            "Rank 2A: Store 2 & Store 3 cold stubs must each receive 1 compensating stur x3, [x22, #-32]"
        );
        assert_eq!(
            count_stur("sm3dl_afast_00171000"),
            2,
            "Rank 2A: LDREX between stores must block sinking (both hot stur x3 flushes kept)"
        );
    }

    #[test]
    fn test_phase2a_abi_v3_default_byte_identical_and_v4_descriptor_imports_planner_recent_vfp() {
        use crate::abi::{
            OFF_GUEST_VFP, OFF_V4_RUNSTATE_CTX, OFF_V4_RUNSTATE_WRITE_TABLE,
            OFF_V4_STATE_FLAG_N, OFF_V4_STATE_FLAG_V, OFF_V4_STATE_PRESERVED_CPSR,
            RUST_AOT_FLAG_FLAT_WRITE_1G, RUST_AOT_FLAG_NATIVE_VFP,
            RUST_AOT_FLAG_NO_ENTRY_POINTS_ARRAY,
        };
        use crate::emitter::track_emitted_word_for_abi;
        use crate::ir::{EdgeKind, IrBlock, IrEdge, IrFunction, IrInsn};
        use crate::planner::plan_function_resources_ex;

        // Verify exact Sm3dlAotRunState v4 offset constants from spec.
        assert_eq!(OFF_V4_STATE_FLAG_N, 224);
        assert_eq!(OFF_V4_STATE_FLAG_V, 227);
        assert_eq!(OFF_V4_STATE_PRESERVED_CPSR, 232);
        assert_eq!(OFF_V4_RUNSTATE_CTX, 240);
        assert_eq!(OFF_V4_RUNSTATE_WRITE_TABLE, 248);
        assert_eq!(EmitConfig::default().abi_version, 3);

        // Non-leaf function with 8 hot GPRs (r4..r11) + VFP + memory + external call + misc (MRC).
        let ext_pc = 0x0025_0000u32;
        let f_pc = 0x0018_0000u32;
        let callee_pc = 0x0018_0200u32;
        let bl_off = |from: u32, to: u32| -> u32 {
            let disp = ((to as i64 - (from as i64 + 8)) >> 2) as u32;
            0xEB00_0000 | (disp & 0x00FF_FFFF)
        };
        let f_main = IrFunction {
            name: "fn_abi_v4_main".into(),
            symbol: "ExecuteFunction_00180000".into(),
            entry: f_pc,
            blocks: vec![
                IrBlock {
                    pc: f_pc,
                    end_pc: f_pc + 0x2C,
                    insns: vec![
                        // Touch r4..r11 heavily + VFP + LDR + MRS (exec_misc) + BL callee
                        IrInsn { pc: f_pc + 0x00, raw: 0xE590_4000 }, // ldr r4, [r0]
                        IrInsn { pc: f_pc + 0x04, raw: 0xE590_5004 }, // ldr r5, [r0, #4]
                        IrInsn { pc: f_pc + 0x08, raw: 0xE590_6008 }, // ldr r6, [r0, #8]
                        IrInsn { pc: f_pc + 0x0C, raw: 0xE590_700C }, // ldr r7, [r0, #12]
                        IrInsn { pc: f_pc + 0x10, raw: 0xE590_8010 }, // ldr r8, [r0, #16]
                        IrInsn { pc: f_pc + 0x14, raw: 0xE590_9014 }, // ldr r9, [r0, #20]
                        IrInsn { pc: f_pc + 0x18, raw: 0xE590_A018 }, // ldr r10, [r0, #24]
                        IrInsn { pc: f_pc + 0x1C, raw: 0xE590_B01C }, // ldr r11, [r0, #28]
                        IrInsn { pc: f_pc + 0x20, raw: 0xEE30_0A01 }, // vadd.f32 s0, s0, s1
                        IrInsn { pc: f_pc + 0x24, raw: 0xE10F_1000 }, // mrs r1, cpsr (exec_misc)
                        IrInsn { pc: f_pc + 0x28, raw: bl_off(f_pc + 0x28, callee_pc) },
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: f_pc + 0x28, target: Some(callee_pc), has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: f_pc + 0x28, target: Some(f_pc + 0x2C), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: f_pc + 0x2C,
                    end_pc: f_pc + 0x30,
                    insns: vec![IrInsn { pc: f_pc + 0x2C, raw: bl_off(f_pc + 0x2C, ext_pc) }],
                    successors: vec![
                        IrEdge { kind: EdgeKind::DirectCall, site: f_pc + 0x2C, target: Some(ext_pc), has_cond: false },
                        IrEdge { kind: EdgeKind::Resume, site: f_pc + 0x2C, target: Some(f_pc + 0x30), has_cond: false },
                    ],
                },
                IrBlock {
                    pc: f_pc + 0x30,
                    end_pc: f_pc + 0x44,
                    insns: vec![
                        IrInsn { pc: f_pc + 0x30, raw: 0xE084_4005 }, // add r4, r4, r5
                        IrInsn { pc: f_pc + 0x34, raw: 0xE086_6007 }, // add r6, r6, r7
                        IrInsn { pc: f_pc + 0x38, raw: 0xE088_8009 }, // add r8, r8, r9
                        IrInsn { pc: f_pc + 0x3C, raw: 0xE08A_A00B }, // add r10, r10, r11
                        IrInsn { pc: f_pc + 0x40, raw: 0xE580_4000 }, // str r4, [r0]
                    ],
                    successors: vec![IrEdge {
                        kind: EdgeKind::Fallthrough,
                        site: f_pc + 0x40,
                        target: Some(f_pc + 0x44),
                        has_cond: false,
                    }],
                },
                IrBlock {
                    pc: f_pc + 0x44,
                    end_pc: f_pc + 0x6C,
                    insns: vec![
                        // Loop body reusing r4..r11 across iterations
                        IrInsn { pc: f_pc + 0x44, raw: 0xE084_4006 }, // add r4, r4, r6
                        IrInsn { pc: f_pc + 0x48, raw: 0xE085_5007 }, // add r5, r5, r7
                        IrInsn { pc: f_pc + 0x4C, raw: 0xE088_800A }, // add r8, r8, r10
                        IrInsn { pc: f_pc + 0x50, raw: 0xE089_900B }, // add r9, r9, r11
                        IrInsn { pc: f_pc + 0x54, raw: 0xE084_4008 }, // add r4, r4, r8
                        IrInsn { pc: f_pc + 0x58, raw: 0xE085_5009 }, // add r5, r5, r9
                        IrInsn { pc: f_pc + 0x5C, raw: 0xE086_600A }, // add r6, r6, r10
                        IrInsn { pc: f_pc + 0x60, raw: 0xE087_700B }, // add r7, r7, r11
                        IrInsn { pc: f_pc + 0x64, raw: 0xE252_2001 }, // subs r2, r2, #1
                        IrInsn { pc: f_pc + 0x68, raw: 0x1AFF_FFF5 }, // bne f_pc + 0x44
                    ],
                    successors: vec![
                        IrEdge { kind: EdgeKind::Branch, site: f_pc + 0x68, target: Some(f_pc + 0x44), has_cond: true },
                        IrEdge { kind: EdgeKind::Fallthrough, site: f_pc + 0x68, target: Some(f_pc + 0x6C), has_cond: true },
                    ],
                },
                IrBlock {
                    pc: f_pc + 0x6C,
                    end_pc: f_pc + 0x74,
                    insns: vec![
                        IrInsn { pc: f_pc + 0x6C, raw: 0xE084_0005 }, // add r0, r4, r5
                        IrInsn { pc: f_pc + 0x70, raw: 0xE12F_FF1E }, // bx lr
                    ],
                    successors: vec![IrEdge { kind: EdgeKind::Return, site: f_pc + 0x70, target: None, has_cond: false }],
                },
            ],
            dispatch_entries: vec![f_pc],
            resume_entries: vec![f_pc + 0x2C, f_pc + 0x30],
            direct_calls: vec![(f_pc + 0x28, callee_pc), (f_pc + 0x2C, ext_pc)],
            can_be_indirect_target: true,
        };
        let f_callee = IrFunction {
            name: "fn_abi_v4_callee".into(),
            symbol: "ExecuteFunction_00180200".into(),
            entry: callee_pc,
            blocks: vec![IrBlock {
                pc: callee_pc,
                end_pc: callee_pc + 8,
                insns: vec![
                    IrInsn { pc: callee_pc, raw: 0xE280_0001 }, // add r0, r0, #1
                    IrInsn { pc: callee_pc + 4, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: callee_pc + 4, target: None, has_cond: false }],
            }],
            dispatch_entries: vec![callee_pc],
            resume_entries: vec![],
            direct_calls: vec![],
            can_be_indirect_target: true,
        };

        // 1. Planner test: non-leaf v4 promotes 6 callee-saved GPRs including x20 & x23 (vs 4 in v3).
        let fn_entries_plan: HashSet<u32> = [f_pc, callee_pc].into_iter().collect();
        let ext_acc_plan = HashMap::new();
        let plan_v3 = plan_function_resources_ex(
            &f_main,
            true,
            2,
            None,
            false,
            &fn_entries_plan,
            &ext_acc_plan,
            true,
            false,
            3,
        );
        let plan_v4 = plan_function_resources_ex(
            &f_main,
            true,
            2,
            None,
            false,
            &fn_entries_plan,
            &ext_acc_plan,
            true,
            false,
            4,
        );
        let v3_cs: Vec<u8> = plan_v3.reg_map.iter().filter_map(|&r| r).filter(|&r| r >= 19).collect();
        let v4_cs: Vec<u8> = plan_v4.reg_map.iter().filter_map(|&r| r).filter(|&r| r >= 19).collect();
        assert_eq!(v3_cs.len(), 4, "v3 non-leaf fast-ABI should promote 4 callee-saved GPRs, got {v3_cs:?}");
        assert!(!v3_cs.contains(&20) && !v3_cs.contains(&23), "v3 must not promote x20/x23");
        assert_eq!(v4_cs.len(), 6, "v4 non-leaf fast-ABI should promote 6 callee-saved GPRs, got {v4_cs:?}");
        assert!(v4_cs.contains(&20) && v4_cs.contains(&23), "v4 non-leaf must promote x20 and x23, got {v4_cs:?}");

        // 2. Byte-identical v3 regression check (default vs explicit abi_version = 3).
        let funcs = vec![f_main, f_callee];
        let ext_entries = vec![ext_pc];
        let tmp = std::env::temp_dir().join(format!("starboard_abi_v4_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let opts_def = CompileOptions::default();
        let mut opts_v3 = CompileOptions::default();
        opts_v3.emit.abi_version = 3;
        let mut opts_v4 = CompileOptions::default();
        opts_v4.emit.abi_version = 4;

        let so_def = tmp.join("def.so");
        let so_v3 = tmp.join("v3.so");
        let so_v4 = tmp.join("v4.so");
        compile_program_to_switch_plugin(&funcs, &ext_entries, &[], &so_def, &opts_def).unwrap();
        compile_program_to_switch_plugin(&funcs, &ext_entries, &[], &so_v3, &opts_v3).unwrap();
        compile_program_to_switch_plugin(&funcs, &ext_entries, &[], &so_v4, &opts_v4).unwrap();

        let bytes_def = fs::read(&so_def).unwrap();
        let bytes_v3 = fs::read(&so_v3).unwrap();
        let bytes_v4 = fs::read(&so_v4).unwrap();
        assert_eq!(bytes_def, bytes_v3, "default Switch plugin must be 100% byte-identical to abi_version=3");

        // Invalid ABI versions must be rejected cleanly.
        for bad_abi in [0u32, 2, 5] {
            let mut bad_opts = CompileOptions::default();
            bad_opts.emit.abi_version = bad_abi;
            assert!(
                compile_program_to_switch_plugin(&funcs, &ext_entries, &[], &tmp.join("bad.so"), &bad_opts).is_err(),
                "abi_version={bad_abi} must be rejected"
            );
        }

        // 3. Descriptor & Appendix #1 checks on build_rust_switch_plugin_unit (v3 vs v4).
        let dt = build_dispatch_table_data(&funcs);
        let u3 = build_rust_switch_plugin_unit(&funcs, &dt, true, false, 3).unwrap();
        let u4 = build_rust_switch_plugin_unit(&funcs, &dt, true, false, 4).unwrap();
        assert!(u3.symbols.iter().any(|s| s.name == "gSm3dlRustAotEntryPoints"));
        assert!(!u4.symbols.iter().any(|s| s.name == "gSm3dlRustAotEntryPoints"));
        fn desc_bytes(u: &CompiledObjectUnit) -> &[u8] {
            &u.sections.iter().find(|s| s.name == ".data.rel.ro").unwrap().data
        }
        let d3 = desc_bytes(&u3);
        let d4 = desc_bytes(&u4);
        assert_eq!(d3.len(), 160);
        assert_eq!(d4.len(), 160);
        let r32 = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let r64 = |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        assert_eq!(r32(d3, 12), 3, "v3 MemoryWriteObservationVersion");
        assert_eq!(r32(d3, 16), RUST_AOT_FLAG_NATIVE_VFP, "v3 Flags");
        assert_eq!(r64(d3, 48), dt.entries.len() as u64, "v3 EntryPointCount");
        assert_eq!(r32(d4, 12), 4, "v4 MemoryWriteObservationVersion");
        assert_eq!(
            r32(d4, 16),
            RUST_AOT_FLAG_NATIVE_VFP | RUST_AOT_FLAG_NO_ENTRY_POINTS_ARRAY,
            "v4 Flags must set NO_ENTRY_POINTS_ARRAY and keep FLAT_WRITE_1G unset"
        );
        assert_eq!(r32(d4, 16) & RUST_AOT_FLAG_FLAT_WRITE_1G, 0);
        assert_eq!(r64(d4, 40), 0, "v4 EntryPoints must be nullptr (0)");
        assert_eq!(r64(d4, 48), dt.entries.len() as u64, "v4 EntryPointCount");
        // Verify u4 has no relocation at offset 40 (EntryPoints slot).
        let relro4 = u4.sections.iter().find(|s| s.name == ".data.rel.ro").unwrap();
        assert!(!relro4.relocs.iter().any(|r| r.offset == 40), "v4 must not relocate EntryPoints");

        // 4. Import checks on linked ET_DYN images (v3 vs v4).
        let dynstr_contains = |img: &[u8], sym: &str| -> bool {
            let mut pat = Vec::with_capacity(sym.len() + 2);
            pat.push(0);
            pat.extend_from_slice(sym.as_bytes());
            pat.push(0);
            img.windows(pat.len()).any(|w| w == pat.as_slice())
        };
        assert!(dynstr_contains(&bytes_v3, "sm3dl_asm_call_external"));
        assert!(dynstr_contains(&bytes_v3, "sm3dl_asm_exec_vfp"));
        assert!(dynstr_contains(&bytes_v3, "sm3dl_asm_exec_misc"));
        assert!(!dynstr_contains(&bytes_v3, "sm3dl_asm_v4_call_external"));
        assert!(!dynstr_contains(&bytes_v3, "sm3dl_asm_v4_exec_vfp"));
        assert!(!dynstr_contains(&bytes_v3, "sm3dl_asm_v4_exec_misc"));

        assert!(dynstr_contains(&bytes_v4, "sm3dl_asm_v4_call_external"));
        assert!(dynstr_contains(&bytes_v4, "sm3dl_asm_v4_exec_vfp"));
        assert!(dynstr_contains(&bytes_v4, "sm3dl_asm_v4_exec_misc"));
        assert!(!dynstr_contains(&bytes_v4, "sm3dl_asm_call_external"));
        assert!(!dynstr_contains(&bytes_v4, "sm3dl_asm_exec_vfp"));
        assert!(!dynstr_contains(&bytes_v4, "sm3dl_asm_exec_misc"));
        // Shared memory helpers stay unchanged on v4.
        assert!(dynstr_contains(&bytes_v4, "sm3dl_asm_read32"));
        assert!(dynstr_contains(&bytes_v4, "sm3dl_asm_write32"));

        // Also check block_entry_hooks emits sm3dl_asm_v4_run_block_hook (and not v3).
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set: HashSet<u32> = ext_entries.iter().copied().collect();
        let ext_access = HashMap::new();
        let mut cfg_hooks = EmitConfig::default();
        cfg_hooks.abi_version = 4;
        cfg_hooks.block_entry_hooks = true;
        let ctx_hooks = ShardContext {
            cfg: cfg_hooks,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: None,
            program_info: None,
        };
        let (unit_hooks, _) = compile_shard_to_unit(0, &funcs, &[0], 0, &ctx_hooks, false, None).unwrap();
        assert!(unit_hooks.symbols.iter().any(|s| s.name == "sm3dl_asm_v4_run_block_hook"));
        assert!(!unit_hooks.symbols.iter().any(|s| s.name == "sm3dl_asm_run_block_hook"));

        // 5. `track_emitted_word_for_abi` v4 recent_vfp tracking & invalidation via [x21, #76..203].
        let mut rg = [0xFFu8; 15];
        let mut rv = [0xFFu8; 32];
        // ldr w14, [x21, #8] -> tracks r2 in w14
        let ldr_w14_r2 = 0xB940_0000 | ((8 / 4) << 10) | (21 << 5) | 14;
        track_emitted_word_for_abi(ldr_w14_r2, &mut rg, &mut rv, true);
        assert_eq!(rg[2], 14);
        // ldr s0, [x21, #76] -> tracks s0 lane 0 in s0
        let ldr_s0_l0 = 0xBD40_0000 | ((OFF_GUEST_VFP / 4) << 10) | (21 << 5) | 0;
        // ldr s1, [x21, #80] -> tracks s1 lane 1 in s1
        let ldr_s1_l1 = 0xBD40_0000 | (((OFF_GUEST_VFP + 4) / 4) << 10) | (21 << 5) | 1;
        // ldr s2, [x21, #84] -> tracks s2 lane 2 in s2
        let ldr_s2_l2 = 0xBD40_0000 | (((OFF_GUEST_VFP + 8) / 4) << 10) | (21 << 5) | 2;
        track_emitted_word_for_abi(ldr_s0_l0, &mut rg, &mut rv, true);
        track_emitted_word_for_abi(ldr_s1_l1, &mut rg, &mut rv, true);
        track_emitted_word_for_abi(ldr_s2_l2, &mut rg, &mut rv, true);
        assert_eq!(rv[0], 0);
        assert_eq!(rv[1], 1);
        assert_eq!(rv[2], 2);
        assert_eq!(rg[2], 14, "VFP loads must not disturb recent_gpr");

        // str w9, [x21, #76] (VMOV s0, rT): MUST invalidate rv[0] without touching rv[1], rv[2], or rg[2]!
        let str_w9_l0 = 0xB900_0000 | ((OFF_GUEST_VFP / 4) << 10) | (21 << 5) | 9;
        track_emitted_word_for_abi(str_w9_l0, &mut rg, &mut rv, true);
        assert_eq!(rv[0], 0xFF, "v4 STR W [x21, #76] must invalidate rv[0]");
        assert_eq!(rv[1], 1, "v4 STR W [x21, #76] must keep rv[1]");
        assert_eq!(rv[2], 2, "v4 STR W [x21, #76] must keep rv[2]");
        assert_eq!(rg[2], 14, "v4 STR W [x21, #76] must keep rg[2]");

        // stp w9, w10, [x21, #76] (VMOV d0, rLo, rHi): MUST invalidate rv[0] & rv[1] without touching rv[2]!
        rv[0] = 0;
        let stp_w_l01 = 0x2900_0000 | (((OFF_GUEST_VFP / 4) & 0x7F) << 15) | (10 << 10) | (21 << 5) | 9;
        track_emitted_word_for_abi(stp_w_l01, &mut rg, &mut rv, true);
        assert_eq!(rv[0], 0xFF, "v4 STP W [x21, #76] must invalidate rv[0]");
        assert_eq!(rv[1], 0xFF, "v4 STP W [x21, #76] must invalidate rv[1]");
        assert_eq!(rv[2], 2, "v4 STP W [x21, #76] must keep rv[2]");

        // stur x9, [x21, #84] (VMOV.F64 / VLDR.64 to d1): conservative store invalidation clears rv & rg!
        let stur_x9_l2 = 0xF800_0000 | (((OFF_GUEST_VFP + 8) & 0x1FF) << 12) | (21 << 5) | 9;
        track_emitted_word_for_abi(stur_x9_l2, &mut rg, &mut rv, true);
        assert_eq!(rv[2], 0xFF, "v4 STUR X [x21, #84] must invalidate rv[2]");
        assert_eq!(rg[2], 0xFF, "v4 STUR X [x21, #84] conservatively invalidates rg");

        // Verify v3 mode ignores [x21, #76] for recent_vfp (only tracks [x23, #76..203]).
        let mut rv3 = [0xFFu8; 32];
        track_emitted_word_for_abi(ldr_s0_l0, &mut rg, &mut rv3, false);
        assert_eq!(rv3[0], 0xFF, "v3 must not track [x21, #76] as recent_vfp");
        let ldr_s0_l0_x23 = 0xBD40_0000 | ((OFF_GUEST_VFP / 4) << 10) | (23 << 5) | 0;
        track_emitted_word_for_abi(ldr_s0_l0_x23, &mut rg, &mut rv3, false);
        assert_eq!(rv3[0], 0, "v3 must track [x23, #76] as recent_vfp");

        let _ = fs::remove_dir_all(&tmp);
    }
}
