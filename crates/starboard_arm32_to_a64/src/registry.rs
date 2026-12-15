//! C++ dispatch registry, header, internal header, and manifest generation
//! matching `whole_aot_cpp.py` 100% for both `fast_dispatch=true` (release /
//! no-hooks / lean-stats) and `fast_dispatch=false` (hooks-enabled / C++ wrapper).

use std::collections::BTreeMap;
use std::fmt::Write;

use starboard_a64_elf::builder::{A64ObjectBuilder, SymId};
use starboard_a64_elf::fxhash::{fx_map_cap, fx_set, FxHashMap, FxHashSet};

use crate::abi::{fast_execute_symbol, mangle_execute_symbol};
use crate::ir::IrFunction;

pub const HEADER_NAME: &str = "sm3dl_whole_aot_generated.h";
pub const INTERNAL_HEADER_NAME: &str = "sm3dl_whole_aot_generated_internal.h";
pub const SOURCE_NAME: &str = "sm3dl_whole_aot_generated.cpp";
pub const MANIFEST_NAME: &str = "whole_aot_cpp_manifest.json";

/// Precomputed sorted dispatch table & 4 KiB page index shared between
/// `emit_dispatch_tables_elf` (binary `.data.rel.ro`/`.rodata` emission)
/// and `render_registry_source` (constant-size ~4 KB C++ wrapper).
#[derive(Debug, Clone)]
pub struct DispatchTableData {
    pub entries: Vec<(u32, u32)>,
    pub indirect_reject: FxHashSet<u32>,
    pub page_shift: u32,
    pub base_page: u32,
    pub last_page: u32,
    pub page_offsets: Vec<u32>,
}

impl DispatchTableData {
    /// CY-1: For indirect-rejected main entries (`pc == owner`), tag `OwnerEntry` with
    /// `owner ^ 1` so fast indirect dispatch rejects them via `FlowKind::Branch` while
    /// `sm3dl_afast_run_loop`/`sm3dl_afast_call_one` invoke them with `w0 = 1`.
    #[inline]
    pub fn effective_owner(&self, pc: u32, owner: u32) -> u32 {
        if pc == owner && self.indirect_reject.contains(&owner) {
            owner ^ 1
        } else {
            owner
        }
    }
}

/// Compute deterministic `entry_pc -> owner_fn_entry` map matching
/// `whole_aot_cpp.py::_entry_owners`.
pub fn compute_entry_owners(functions: &[IrFunction]) -> BTreeMap<u32, u32> {
    let mut owners: BTreeMap<u32, u32> = BTreeMap::new();
    for f in functions {
        owners.insert(f.entry, f.entry);
    }
    for f in functions {
        for &e in f.effective_dispatch_entries() {
            owners.entry(e).or_insert(f.entry);
        }
    }
    owners
}

/// Build the sorted dispatch table & 4 KiB page directory once per program.
pub fn build_dispatch_table_data(functions: &[IrFunction]) -> DispatchTableData {
    build_dispatch_table_data_with_reject(functions, &fx_set())
}

/// Compute deterministic sorted `(entry_pc, owner_fn_entry)` pairs matching
/// `compute_entry_owners`, avoiding `BTreeMap` node allocations.
fn compute_entry_owners_sorted(functions: &[IrFunction]) -> Vec<(u32, u32)> {
    let mut cap = functions.len();
    for f in functions {
        cap += f.effective_dispatch_entries().len();
    }
    let mut owners = starboard_a64_elf::fxhash::fx_map_cap(cap);
    for f in functions {
        owners.insert(f.entry, f.entry);
    }
    for f in functions {
        for &e in f.effective_dispatch_entries() {
            owners.entry(e).or_insert(f.entry);
        }
    }
    let mut entries: Vec<(u32, u32)> = owners.into_iter().collect();
    entries.sort_unstable_by_key(|&(pc, _)| pc);
    entries
}

/// Build the sorted dispatch table & 4 KiB page directory with CY-1 indirect-rejected entries.
pub fn build_dispatch_table_data_with_reject(
    functions: &[IrFunction],
    indirect_reject: &FxHashSet<u32>,
) -> DispatchTableData {
    let entries = compute_entry_owners_sorted(functions);
    let page_shift: u32 = 12;
    let base_page = entries.first().map(|&(pc, _)| pc >> page_shift).unwrap_or(0);
    let last_page = entries.last().map(|&(pc, _)| pc >> page_shift).unwrap_or(0);

    let mut page_offsets: Vec<u32> = Vec::with_capacity((last_page - base_page + 2) as usize);
    let mut cursor = 0usize;
    for page in base_page..=last_page + 1 {
        let page_start = page << page_shift;
        while cursor < entries.len() && entries[cursor].0 < page_start {
            cursor += 1;
        }
        page_offsets.push(cursor as u32);
    }

    DispatchTableData {
        entries,
        indirect_reject: indirect_reject.clone(),
        page_shift,
        base_page,
        last_page,
        page_offsets,
    }
}

/// Emit `gSm3dlAotDispatchEntries` (`.data.rel.ro`, PIC-safe `R_AARCH64_ABS64`),
/// `gSm3dlAotDispatchPageOffsets` (`.rodata`), and `gSm3dlAotEntryPoints` (`.rodata`)
/// directly into an ELF64 object builder (`sm3dl_whole_aot_shard_00.o`).
///
/// This eliminates compiling a multi-megabyte C++ initializer table in
/// `sm3dl_whole_aot_generated.cpp`, cutting C++ compilation from 2–5 s to ~0.15 s
/// regardless of program size.
pub fn emit_dispatch_tables_elf(
    obj: &mut A64ObjectBuilder,
    functions: &[IrFunction],
    data: &DispatchTableData,
    fast_dispatch: bool,
) {
    let fn_symbols: FxHashMap<u32, &str> = functions
        .iter()
        .map(|f| (f.entry, f.symbol.as_str()))
        .collect();

    // 1. gSm3dlAotDispatchEntries: 16 bytes/entry in .data.rel.ro (STV_HIDDEN).
    //    struct DispatchEntry { uint32_t Pc; uint32_t OwnerEntry; Function Execute; };
    obj.switch_data_rel_ro();
    obj.align(8);
    let sym_entries = obj.define_object_sym("gSm3dlAotDispatchEntries", true);
    if data.entries.is_empty() {
        obj.emit_u64(0);
        obj.emit_u64(0);
    } else {
        let mut owner_syms: FxHashMap<u32, SymId> = fx_map_cap(functions.len());
        for &(pc, owner) in &data.entries {
            let target_sym = *owner_syms.entry(owner).or_insert_with(|| {
                let name = if fast_dispatch {
                    fast_execute_symbol(owner)
                } else {
                    mangle_execute_symbol(fn_symbols[&owner])
                };
                obj.intern_sym(&name)
            });
            let eff_owner = if fast_dispatch {
                data.effective_owner(pc, owner)
            } else {
                owner
            };
            obj.emit_data_u32(pc);
            obj.emit_data_u32(eff_owner);
            obj.emit_abs64_sym(target_sym, 0);
        }
    }
    obj.end_sym_size(sym_entries);

    // 2. gSm3dlAotDispatchPageOffsets: u32[page_count + 1] in .rodata (STV_HIDDEN).
    obj.switch_rodata();
    obj.align(4);
    let sym_pages = obj.define_object_sym("gSm3dlAotDispatchPageOffsets", true);
    for &off in &data.page_offsets {
        obj.emit_data_u32(off);
    }
    obj.end_sym_size(sym_pages);

    // 3. gSm3dlAotEntryPoints: u32[entry_count] in .rodata (STV_HIDDEN).
    obj.align(4);
    let sym_ep = obj.define_object_sym("gSm3dlAotEntryPoints", true);
    if data.entries.is_empty() {
        obj.emit_data_u32(0);
    } else {
        for &(pc, _owner) in &data.entries {
            obj.emit_data_u32(pc);
        }
    }
    obj.end_sym_size(sym_ep);

    obj.switch_text();
}

pub fn render_header() -> String {
    r#"#pragma once

#include "sm3dl_native_whole_aot_runtime.h"

#include <cstdint>
#include <span>

namespace Sm3dlNativeGame {

std::span<const uint32_t> Sm3dlWholeAotEntryPoints() noexcept;
bool ExecuteSm3dlWholeAotFunction(
    uint32_t pc,
    sm3dl::recomp::a32::GuestState& state,
    NativeA32Memory& memory,
    sm3dl::recomp::a32::ExecutionResult* result,
    Sm3dlWholeAotStats* stats,
    Sm3dlWholeAotExternalCall externalCall,
    uint32_t blockBudget,
    uint32_t* blocksConsumed,
    sm3dl::recomp::a32::BlockEntryCallback blockEntry,
    void* blockEntryUser,
    const uint32_t* blockEntryPcs,
    size_t blockEntryPcCount,
    const Sm3dlAotBlockEntryFilter* blockEntryFilter,
    bool skipFirstBlockEntry,
    uint32_t stopPc);

} // namespace Sm3dlNativeGame
"#
    .to_string()
}

pub fn render_internal_header() -> String {
    r#"#pragma once

#include "sm3dl_whole_aot_generated.h"

namespace Sm3dlNativeGame::GeneratedWholeAot {

inline thread_local uint32_t gSm3dlWholeAotTailCallDepth = 0U;
struct Sm3dlAotTailCallScope final {
    Sm3dlAotTailCallScope() noexcept { ++gSm3dlWholeAotTailCallDepth; }
    ~Sm3dlAotTailCallScope() noexcept { --gSm3dlWholeAotTailCallDepth; }
    Sm3dlAotTailCallScope(const Sm3dlAotTailCallScope&) = delete;
    Sm3dlAotTailCallScope& operator=(const Sm3dlAotTailCallScope&) = delete;
};
SM3DL_AOT_HOT bool Sm3dlAotCanTailCall() noexcept {
    return gSm3dlWholeAotTailCallDepth < 32U;
}
SM3DL_AOT_HOT uint32_t Sm3dlAotClz(uint32_t value) noexcept {
    return static_cast<uint32_t>(std::countl_zero(value));
}
SM3DL_AOT_HOT uint32_t Sm3dlAotRev32(uint32_t source) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap32(source);
#else
    return ((source & 0x000000FFU) << 24U) | ((source & 0x0000FF00U) << 8U) |
           ((source & 0x00FF0000U) >> 8U) | ((source & 0xFF000000U) >> 24U);
#endif
}
SM3DL_AOT_HOT uint32_t Sm3dlAotRev16(uint32_t source) noexcept {
    return ((source & 0x00FF00FFU) << 8U) | ((source & 0xFF00FF00U) >> 8U);
}
SM3DL_AOT_HOT uint32_t Sm3dlAotRevSh(uint32_t source) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(static_cast<int32_t>(
        static_cast<int16_t>(__builtin_bswap16(static_cast<uint16_t>(source)))));
#else
    const uint32_t half = ((source & 0xFFU) << 8U) | ((source >> 8U) & 0xFFU);
    return (half & 0x8000U) != 0U ? half | 0xFFFF0000U : half;
#endif
}

Sm3dlWholeAotFlow ExecuteSm3dlWholeAotIndirect(
    uint32_t pc, Sm3dlWholeAotFrame& frame,
    Sm3dlWholeAotContext& context, Sm3dlAotArchitecturalState& state);
Sm3dlWholeAotFlow ExecuteSm3dlWholeAotTailIndirect(
    uint32_t pc, Sm3dlWholeAotFrame& frame,
    Sm3dlWholeAotContext& context, Sm3dlAotArchitecturalState& state);

} // namespace Sm3dlNativeGame::GeneratedWholeAot
"#
    .to_string()
}

pub fn render_registry_source(
    functions: &[IrFunction],
    data: &DispatchTableData,
    fast_dispatch: bool,
    native_vfp: bool,
    sample_profile: bool,
) -> String {
    let mut out = String::with_capacity(if sample_profile {
        functions.len() * 48 + 16384
    } else {
        6144
    });
    out.push_str("#include \"sm3dl_whole_aot_generated.h\"\n");
    out.push_str("#include \"sm3dl_whole_aot_generated_internal.h\"\n");
    out.push_str("#include \"sm3dl_native_a32_memory.h\"\n\n");
    out.push_str("#include <algorithm>\n#include <atomic>\n#include <cstddef>\n#include <cstdint>\n");
    if sample_profile {
        out.push_str("#include <array>\n#include <chrono>\n#include <cstdio>\n#include <cstdlib>\n#include <inttypes.h>\n#include <mutex>\n#include <thread>\n#include <vector>\n");
    }
    out.push('\n');

    if fast_dispatch {
        out.push_str(
            r#"extern "C" {
__attribute__((visibility("hidden")))
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_afast_run_loop(
    Sm3dlNativeGame::Sm3dlWholeAotFrame* frame,
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state,
    uint32_t pc,
    uint32_t stopPc,
    const void* initialEntry);
__attribute__((visibility("hidden")))
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_afast_call_one(
    Sm3dlNativeGame::Sm3dlWholeAotFrame* frame,
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state,
    uint32_t pc,
    const void* entry);
}

"#,
        );
    }

    out.push_str("namespace Sm3dlNativeGame {\nnamespace a32 = sm3dl::recomp::a32;\n\nnamespace GeneratedWholeAot {\n\n");

    if fast_dispatch {
        out.push_str("using Function = void (*)();\n");
    } else {
        out.push_str(
            r#"using Function = Sm3dlWholeAotFlow (*)(
    Sm3dlWholeAotFrame&, Sm3dlWholeAotContext&,
    Sm3dlAotArchitecturalState&, uint32_t);
"#,
        );
    }

    let _ = writeln!(
        out,
        r#"struct DispatchEntry {{
    uint32_t Pc;
    uint32_t OwnerEntry;
    Function Execute;
}};
static_assert(sizeof(DispatchEntry) == 16U);
static_assert(offsetof(DispatchEntry, Pc) == 0U);
static_assert(offsetof(DispatchEntry, OwnerEntry) == 4U);
static_assert(offsetof(DispatchEntry, Execute) == 8U);

// Binary dispatch tables emitted directly into sm3dl_whole_aot_shard_00.o
// (.data.rel.ro for gSm3dlAotDispatchEntries; .rodata for page offsets & entry points).
extern "C" {{
__attribute__((visibility("hidden")))
extern const DispatchEntry gSm3dlAotDispatchEntries[];
__attribute__((visibility("hidden")))
extern const uint32_t gSm3dlAotDispatchPageOffsets[];
__attribute__((visibility("hidden")))
extern const uint32_t gSm3dlAotEntryPoints[];
}}

constexpr size_t kDispatchEntryCount = {n}U;
constexpr uint32_t kDispatchPageShift = {shift}U;
constexpr uint32_t kDispatchBasePage = 0x{base:08X}U;
constexpr uint32_t kDispatchLastPage = 0x{last:08X}U;

const DispatchEntry* SearchDispatchEntry(uint32_t pc) noexcept {{
    if (kDispatchEntryCount == 0U) {{
        return nullptr;
    }}
    const uint32_t page = pc >> kDispatchPageShift;
    if (page < kDispatchBasePage || page > kDispatchLastPage) {{
        return nullptr;
    }}
    const size_t pageIndex = page - kDispatchBasePage;
    const DispatchEntry* const begin =
        gSm3dlAotDispatchEntries + gSm3dlAotDispatchPageOffsets[pageIndex];
    const DispatchEntry* const end =
        gSm3dlAotDispatchEntries + gSm3dlAotDispatchPageOffsets[pageIndex + 1U];
    const auto found = std::lower_bound(
        begin, end, pc,
        [](const DispatchEntry& entry, uint32_t target) {{
            return entry.Pc < target;
        }});
    return found != end && found->Pc == pc
               ? found
               : nullptr;
}}

constexpr uint32_t kDispatchCacheSetBits = 11U;
struct alignas(16) DispatchCacheSet {{
    std::atomic<uint64_t> Way[2];
}};
static_assert(sizeof(DispatchCacheSet) == 16U);
extern "C" __attribute__((visibility("hidden")))
DispatchCacheSet gSm3dlAotDispatchCache[size_t{{1}} << kDispatchCacheSetBits]{{}};

const DispatchEntry* FindDispatchEntry(uint32_t pc) noexcept {{
    DispatchCacheSet& set = gSm3dlAotDispatchCache[
        static_cast<uint32_t>(pc * 0x9E3779B1U) >> (32U - kDispatchCacheSetBits)];
    const uint64_t first = set.Way[0].load(std::memory_order_relaxed);
    if (pc != 0U && static_cast<uint32_t>(first >> 32U) == pc) {{
        const uint32_t index = static_cast<uint32_t>(first);
        return index != 0U ? &gSm3dlAotDispatchEntries[index - 1U] : nullptr;
    }}
    const uint64_t second = set.Way[1].load(std::memory_order_relaxed);
    if (pc != 0U && static_cast<uint32_t>(second >> 32U) == pc) {{
        const uint32_t index = static_cast<uint32_t>(second);
        return index != 0U ? &gSm3dlAotDispatchEntries[index - 1U] : nullptr;
    }}
    const DispatchEntry* entry = SearchDispatchEntry(pc);
    const uint64_t index = entry != nullptr
        ? static_cast<uint64_t>(entry - gSm3dlAotDispatchEntries) + 1U
        : 0U;
    set.Way[1].store(first, std::memory_order_relaxed);
    set.Way[0].store((static_cast<uint64_t>(pc) << 32U) | index,
                     std::memory_order_relaxed);
    return entry;
}}
"#,
        n = data.entries.len(),
        shift = data.page_shift,
        base = data.base_page,
        last = data.last_page,
    );

    if fast_dispatch {
        out.push_str(
            r#"extern "C" __attribute__((visibility("hidden")))
alignas(4096) DispatchCacheSet gSm3dlAotFastEntryCache[size_t{1} << kDispatchCacheSetBits]{};

extern "C" __attribute__((visibility("hidden")))
const DispatchEntry* sm3dl_afast_find_entry(uint32_t pc) noexcept {
    const DispatchEntry* const entry = FindDispatchEntry(pc);
    if (pc != 0U) {
        uint32_t lo = 0U;
        bool ok = true;
        if (entry != nullptr) {
            // BY4: Only cache main function entries (`OwnerEntry == pc`) in the 2-way fast
            // cache so mid-function `block_limit` resumes stay in `gSm3dlAotDispatchCache`
            // without evicting hot virtual methods, and the inline probe skips bit-0 masking.
            if (entry->OwnerEntry != pc) {
                ok = false;
            } else {
                const intptr_t delta =
                    reinterpret_cast<intptr_t>(entry->Execute) -
                    reinterpret_cast<intptr_t>(gSm3dlAotFastEntryCache);
                if (delta == 0 || (delta & 3) != 0 ||
                    delta < static_cast<intptr_t>(INT32_MIN) ||
                    delta > static_cast<intptr_t>(INT32_MAX)) {
                    ok = false;
                } else {
                    lo = static_cast<uint32_t>(static_cast<int32_t>(delta));
                }
            }
        }
        if (ok) {
            DispatchCacheSet& fset = gSm3dlAotFastEntryCache[
                ((pc ^ (pc >> 11U)) >> 2U) & ((1U << kDispatchCacheSetBits) - 1U)];
            const uint64_t f0 = fset.Way[0].load(std::memory_order_relaxed);
            const uint64_t packed = (static_cast<uint64_t>(pc) << 32U) | lo;
            if (f0 != packed) {
                fset.Way[1].store(f0, std::memory_order_relaxed);
                fset.Way[0].store(packed, std::memory_order_relaxed);
            }
        }
    }
    return entry;
}

Sm3dlWholeAotFlow ExecuteSm3dlWholeAotIndirect(
    uint32_t pc, Sm3dlWholeAotFrame& frame,
    Sm3dlWholeAotContext& context, Sm3dlAotArchitecturalState& state) {
    const DispatchEntry* entry = FindDispatchEntry(pc);
    if (entry == nullptr) {
        return Sm3dlAotCallExternal(context, pc, frame, state);
    }
    SM3DL_AOT_STAT(context.Stats.ResolvedIndirectCalls);
    return sm3dl_afast_call_one(&frame, &context, &state, pc, entry);
}

Sm3dlWholeAotFlow ExecuteSm3dlWholeAotTailIndirect(
    uint32_t pc, Sm3dlWholeAotFrame& frame,
    Sm3dlWholeAotContext& context, Sm3dlAotArchitecturalState& state) {
    const DispatchEntry* entry = FindDispatchEntry(pc);
    if (entry == nullptr || entry->OwnerEntry != pc) {
        return Sm3dlAotBranch(pc);
    }
    SM3DL_AOT_STAT(context.Stats.ResolvedIndirectCalls);
    return sm3dl_afast_call_one(&frame, &context, &state, pc, entry);
}

"#,
        );
    } else {
        out.push_str(
            r#"Sm3dlWholeAotFlow ExecuteSm3dlWholeAotIndirect(
    uint32_t pc, Sm3dlWholeAotFrame& frame,
    Sm3dlWholeAotContext& context, Sm3dlAotArchitecturalState& state) {
    const DispatchEntry* entry = FindDispatchEntry(pc);
    if (entry == nullptr) {
        return Sm3dlAotCallExternal(context, pc, frame, state);
    }
    SM3DL_AOT_STAT(context.Stats.ResolvedIndirectCalls);
    return entry->Execute(frame, context, state, pc);
}

Sm3dlWholeAotFlow ExecuteSm3dlWholeAotTailIndirect(
    uint32_t pc, Sm3dlWholeAotFrame& frame,
    Sm3dlWholeAotContext& context, Sm3dlAotArchitecturalState& state) {
    const DispatchEntry* entry = FindDispatchEntry(pc);
    if (entry == nullptr || entry->OwnerEntry != pc) {
        return Sm3dlAotBranch(pc);
    }
    SM3DL_AOT_STAT(context.Stats.ResolvedIndirectCalls);
    return entry->Execute(frame, context, state, pc);
}

"#,
        );
    }

    out.push_str(
        r#"} // namespace GeneratedWholeAot

"#,
    );
    if sample_profile {
        let mut sorted_fns: Vec<(u32, &str)> =
            functions.iter().map(|f| (f.entry, f.name.as_str())).collect();
        sorted_fns.sort_unstable_by_key(|&(e, _)| e);
        out.push_str(
            r#"struct Sm3dlAotFnSlowEntry {
    uint32_t Pc;
    uint32_t Pad;
    uint64_t Counts[7]; // 0=rd, 1=wr, 2=ldm, 3=stm, 4=vfp, 5=rc, 6=blim
};
static_assert(sizeof(Sm3dlAotFnSlowEntry) == 64U);
extern "C" {
__attribute__((visibility("hidden"))) volatile uint32_t gSm3dlAotSamplePc = 0U;
__attribute__((visibility("hidden"))) uint64_t gSm3dlAotHelperCounts[16]{};
__attribute__((visibility("hidden"))) Sm3dlAotFnSlowEntry gSm3dlAotFnSlow[16384]{};
}

namespace {
struct Sm3dlAotSampleGuard {
    uint32_t Prev;
    explicit Sm3dlAotSampleGuard(uint32_t pc) noexcept : Prev(gSm3dlAotSamplePc) {
        gSm3dlAotSamplePc = pc;
    }
    ~Sm3dlAotSampleGuard() noexcept { gSm3dlAotSamplePc = Prev; }
    Sm3dlAotSampleGuard(const Sm3dlAotSampleGuard&) = delete;
    Sm3dlAotSampleGuard& operator=(const Sm3dlAotSampleGuard&) = delete;
};

struct AotSampleFnInfo {
    uint32_t Entry;
    const char* Name;
};
"#,
        );
        let _ = writeln!(
            out,
            "constexpr std::array<AotSampleFnInfo, {}> kAotSampleFns{{{{",
            sorted_fns.len()
        );
        for (entry, name) in &sorted_fns {
            let escaped = name.replace('\\', "\\\\").replace('"', "\\\"");
            let _ = writeln!(out, "    {{0x{entry:08X}U, \"{escaped}\"}},");
        }
        out.push_str(
            r##"}};
constexpr std::array<const char*, 16> kAotSampleHelperNames{{
    "vfp_slow", "za_hit", "rd_slow", "wr_slow",
    "rc_miss", "ldm_slow", "stm_slow", "indirect",
    "tail_ind", "exec_misc", "shift_reg", "block_limit",
    "external", "outer_loop", "exec_vfp_dir", "aot_calls",
}};
std::atomic<uint64_t> gAotSampleActiveNs{0U};
std::atomic<uint64_t> gAotSampleBlocks{0U};

inline void AotSampleRecordFnSlow(uint32_t entryPc, size_t slot) noexcept {
    auto& e = gSm3dlAotFnSlow[(entryPc >> 2U) & 0x3FFFU];
    if (e.Pc == 0U || e.Pc == entryPc) {
        e.Pc = entryPc;
        ++e.Counts[slot];
    }
}

const char* AotSampleLogPath() noexcept {
    if (const char* env = std::getenv("SM3DL_AOT_SAMPLE_LOG"); env != nullptr && env[0] != '\0') {
        return env;
    }
#if defined(__SWITCH__)
    return "sdmc:/switch/sm3dl/logs/aot_sample_profile.txt";
#else
    return "aot_sample_profile.txt";
#endif
}

struct AotSamplerState {
    std::atomic<bool> Stop{false};
    std::atomic<bool> Started{false};
    std::mutex StartMu;
    std::thread Thread;
    std::vector<uint64_t> FnSamples;
    std::array<uint64_t, 16> HelperSamples{};
    uint64_t ActiveSamples = 0U;
    uint64_t IdleSamples = 0U;
    uint64_t UnknownSamples = 0U;

    void WriteReport() const {
        if (ActiveSamples == 0U) return;
        FILE* fp = std::fopen(AotSampleLogPath(), "wb");
        if (fp == nullptr) return;
        const uint64_t activeNs = gAotSampleActiveNs.load(std::memory_order_relaxed);
        const uint64_t blocks = gAotSampleBlocks.load(std::memory_order_relaxed);
        const double activeMs = static_cast<double>(activeNs) / 1e6;
        const double nsPerBlock = blocks ? static_cast<double>(activeNs) / static_cast<double>(blocks) : 0.0;
        std::fprintf(fp, "# aot_sample_profile v1 mode=all active_samples=%" PRIu64 " idle_samples=%" PRIu64 " unknown=%" PRIu64 " active_ms=%.2f blocks=%" PRIu64 " ns_per_block=%.2f\n",
                     ActiveSamples, IdleSamples, UnknownSamples, activeMs, blocks, nsPerBlock);
        std::fprintf(fp, "# helpers: name calls samples pct%% est_ms\n");
        for (size_t i = 0; i < 16U; ++i) {
            const uint64_t calls = gSm3dlAotHelperCounts[i];
            const uint64_t hs = HelperSamples[i];
            if (calls == 0U && hs == 0U) continue;
            const double pct = 100.0 * static_cast<double>(hs) / static_cast<double>(ActiveSamples);
            const double estMs = activeMs * static_cast<double>(hs) / static_cast<double>(ActiveSamples);
            std::fprintf(fp, "HELPER %-14s calls=%12" PRIu64 " samples=%8" PRIu64 " pct=%6.2f%% est_ms=%8.2f\n",
                         kAotSampleHelperNames[i], calls, hs, pct, estMs);
        }
        std::fprintf(fp, "# top_functions: rank pct%% samples est_ms pc name [slow[rd wr ldm stm vfp rc blim]]\n");
        std::vector<size_t> order;
        order.reserve(FnSamples.size());
        for (size_t i = 0; i < FnSamples.size(); ++i) {
            if (FnSamples[i] != 0U) order.push_back(i);
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return FnSamples[a] != FnSamples[b] ? FnSamples[a] > FnSamples[b] : a < b;
        });
        auto printSlow = [&](uint32_t entryPc) {
            const auto& e = gSm3dlAotFnSlow[(entryPc >> 2U) & 0x3FFFU];
            if (e.Pc != entryPc) return;
            const uint64_t tot = e.Counts[0] + e.Counts[1] + e.Counts[2] + e.Counts[3] + e.Counts[4] + e.Counts[5] + e.Counts[6];
            if (tot == 0U) return;
            static constexpr const char* kSlowLbl[7] = {"rd", "wr", "ldm", "stm", "vfp", "rc", "blim"};
            std::fputs(" slow[", fp);
            bool first = true;
            for (size_t k = 0; k < 7U; ++k) {
                if (e.Counts[k] == 0U) continue;
                std::fprintf(fp, "%s%s=%" PRIu64, first ? "" : " ", kSlowLbl[k], e.Counts[k]);
                first = false;
            }
            std::fputc(']', fp);
        };
        const size_t limit = std::min<size_t>(order.size(), 80U);
        for (size_t r = 0; r < limit; ++r) {
            const size_t idx = order[r];
            const uint64_t s = FnSamples[idx];
            const double pct = 100.0 * static_cast<double>(s) / static_cast<double>(ActiveSamples);
            const double estMs = activeMs * static_cast<double>(s) / static_cast<double>(ActiveSamples);
            std::fprintf(fp, "%3zu %6.2f%% %8" PRIu64 " %8.2f 0x%08X %s",
                         r + 1U, pct, s, estMs, kAotSampleFns[idx].Entry, kAotSampleFns[idx].Name);
            printSlow(kAotSampleFns[idx].Entry);
            std::fputc('\n', fp);
        }
        std::fprintf(fp, "# top_slow_functions: rank total pc rd wr ldm stm vfp rc blim\n");
        std::vector<std::pair<uint64_t, size_t>> slowOrder;
        for (size_t i = 0; i < 16384U; ++i) {
            const auto& e = gSm3dlAotFnSlow[i];
            if (e.Pc == 0U) continue;
            const uint64_t tot = e.Counts[0] + e.Counts[1] + e.Counts[2] + e.Counts[3] + e.Counts[4] + e.Counts[5] + e.Counts[6];
            if (tot != 0U) slowOrder.emplace_back(tot, i);
        }
        std::sort(slowOrder.begin(), slowOrder.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        const size_t slowLim = std::min<size_t>(slowOrder.size(), 25U);
        for (size_t r = 0; r < slowLim; ++r) {
            const auto& e = gSm3dlAotFnSlow[slowOrder[r].second];
            std::fprintf(fp, "SLOW %2zu %10" PRIu64 " 0x%08X rd=%" PRIu64 " wr=%" PRIu64 " ldm=%" PRIu64 " stm=%" PRIu64 " vfp=%" PRIu64 " rc=%" PRIu64 " blim=%" PRIu64 "\n",
                         r + 1U, slowOrder[r].first, e.Pc, e.Counts[0], e.Counts[1], e.Counts[2], e.Counts[3], e.Counts[4], e.Counts[5], e.Counts[6]);
        }
        std::fclose(fp);
    }

    void Loop() {
        FnSamples.assign(kAotSampleFns.size(), 0U);
        auto lastFlush = std::chrono::steady_clock::now();
        uint64_t lastFlushedSamples = 0U;
        bool wroteInitial = false;
        while (!Stop.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::microseconds(500));
            const uint32_t pc = gSm3dlAotSamplePc;
            if (pc == 0U) {
                ++IdleSamples;
            } else {
                ++ActiveSamples;
                if ((pc & 0xFFFFFFF0U) == 0xF0000000U) {
                    const uint32_t slot = (pc & 0xFU) - 1U;
                    if (slot < 16U) ++HelperSamples[slot];
                    else ++UnknownSamples;
                } else {
                    const auto it = std::lower_bound(
                        kAotSampleFns.begin(), kAotSampleFns.end(), pc,
                        [](const AotSampleFnInfo& info, uint32_t target) {
                            return info.Entry < target;
                        });
                    if (it != kAotSampleFns.end() && it->Entry == pc) {
                        ++FnSamples[static_cast<size_t>(it - kAotSampleFns.begin())];
                    } else {
                        ++UnknownSamples;
                    }
                }
            }
            const auto now = std::chrono::steady_clock::now();
            const bool due = (!wroteInitial && ActiveSamples >= 100U) ||
                (ActiveSamples > lastFlushedSamples &&
                 (now - lastFlush) >= std::chrono::seconds(2));
            if (due) {
                WriteReport();
                lastFlushedSamples = ActiveSamples;
                lastFlush = now;
                wroteInitial = true;
            }
        }
        if (ActiveSamples > lastFlushedSamples) {
            WriteReport();
        }
    }

    void EnsureStarted() {
        if (Started.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lock(StartMu);
        if (Started.load(std::memory_order_relaxed)) return;
        Thread = std::thread([this]() { Loop(); });
        Started.store(true, std::memory_order_release);
    }

    ~AotSamplerState() {
        Stop.store(true, std::memory_order_relaxed);
        if (Thread.joinable()) Thread.join();
    }
};

AotSamplerState gAotSampler{};
} // namespace

"##,
        );
    }
    out.push_str(
        r#"std::span<const uint32_t> Sm3dlWholeAotEntryPoints() noexcept {
    return std::span<const uint32_t>(
        GeneratedWholeAot::gSm3dlAotEntryPoints,
        GeneratedWholeAot::kDispatchEntryCount);
}

bool ExecuteSm3dlWholeAotFunction(
    uint32_t pc, a32::GuestState& state, NativeA32Memory& memory,
    a32::ExecutionResult* result, Sm3dlWholeAotStats* stats,
    Sm3dlWholeAotExternalCall externalCall, uint32_t blockBudget,
    uint32_t* blocksConsumed, a32::BlockEntryCallback blockEntry,
    void* blockEntryUser, const uint32_t* blockEntryPcs,
    size_t blockEntryPcCount,
    const Sm3dlAotBlockEntryFilter* blockEntryFilter,
    bool skipFirstBlockEntry, uint32_t stopPc) {
    if (result == nullptr || stats == nullptr || blockBudget == 0U) return false;
    if (blocksConsumed != nullptr) *blocksConsumed = 0U;
"#,
    );
    if sample_profile {
        out.push_str(
            "    gAotSampler.EnsureStarted();\n    ++gSm3dlAotHelperCounts[15];\n",
        );
    }
    out.push_str(
        r#"    const GeneratedWholeAot::DispatchEntry* entry =
        GeneratedWholeAot::FindDispatchEntry(pc);
    if (entry == nullptr) return false;
"#,
    );
    if sample_profile {
        out.push_str("    const auto _sampleStart = std::chrono::steady_clock::now();\n");
    }
    out.push_str(
        r#"    Sm3dlWholeAotFrame frame(state);
    Sm3dlAotArchitecturalState promotedState(state);
    Sm3dlWholeAotContext context{
        memory, memory, *stats, externalCall, blockEntry, blockEntryUser,
        blockEntryPcs, blockEntryPcCount, blockEntryFilter,
        skipFirstBlockEntry,
        blockBudget};
    Sm3dlWholeAotFlow flow{};
    a32::GuestState observableExitState{};
    bool restoreObservableExitState = false;
    try {
        Sm3dlWholeAotExecutionScope executionScope;
"#,
    );
    if native_vfp {
        out.push_str("        Sm3dlGuestFpScope guestFpScope(state.fpscr);\n");
    }
    if fast_dispatch {
        if sample_profile {
            out.push_str("        Sm3dlAotSampleGuard _sg_top(entry->OwnerEntry);\n");
        }
        out.push_str("        flow = sm3dl_afast_run_loop(&frame, &context, &promotedState, pc, stopPc, entry);\n");
    } else if sample_profile {
        out.push_str(
            r#"        Sm3dlAotSampleGuard _sg_top(entry->OwnerEntry);
        flow = entry->Execute(frame, context, promotedState, pc);
        while ((flow.Kind == Sm3dlWholeAotFlowKind::Returned ||
                flow.Kind == Sm3dlWholeAotFlowKind::Branch) &&
               flow.Pc != stopPc && context.BlocksRemaining != 0U) {
            ++gSm3dlAotHelperCounts[13];
            gSm3dlAotSamplePc = 0xF000000EU;
            entry = GeneratedWholeAot::FindDispatchEntry(flow.Pc);
            if (entry == nullptr) break;
            gSm3dlAotSamplePc = entry->OwnerEntry;
            flow = entry->Execute(
                frame, context, promotedState, flow.Pc);
        }
"#,
        );
    } else {
        out.push_str(
            r#"        flow = entry->Execute(frame, context, promotedState, pc);
        while ((flow.Kind == Sm3dlWholeAotFlowKind::Returned ||
                flow.Kind == Sm3dlWholeAotFlowKind::Branch) &&
               flow.Pc != stopPc && context.BlocksRemaining != 0U) {
            entry = GeneratedWholeAot::FindDispatchEntry(flow.Pc);
            if (entry == nullptr) break;
            flow = entry->Execute(
                frame, context, promotedState, flow.Pc);
        }
"#,
        );
    }
    out.push_str(
        r#"    } catch (const Sm3dlWholeAotObservableExit& exit) {
        restoreObservableExitState =
            Sm3dlWholeAotTakeObservableExitSnapshot(
                exit.Pc, &observableExitState);
        flow = Sm3dlAotBranch(exit.Pc);
    }
    promotedState.Flush(0x7FFFU, true);
    if (restoreObservableExitState) state = observableExitState;
    ++stats->Calls;
    state.r[15] = flow.Pc;
    if (blocksConsumed != nullptr) {
        *blocksConsumed = context.BlocksConsumed() != 0U
                              ? context.BlocksConsumed() : 1U;
    }
"#,
    );
    if sample_profile {
        out.push_str(
            r#"    const auto _sampleElapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - _sampleStart).count();
    if (_sampleElapsed > 0) {
        gAotSampleActiveNs.fetch_add(static_cast<uint64_t>(_sampleElapsed), std::memory_order_relaxed);
    }
    gAotSampleBlocks.fetch_add(
        context.BlocksConsumed() != 0U ? context.BlocksConsumed() : 1U,
        std::memory_order_relaxed);
    if (flow.Kind == Sm3dlWholeAotFlowKind::BlockLimit) {
        ++gSm3dlAotHelperCounts[11];
        const auto it = std::upper_bound(kAotSampleFns.begin(), kAotSampleFns.end(), flow.Pc,
            [](uint32_t target, const AotSampleFnInfo& info) { return target < info.Entry; });
        const uint32_t ownerPc = (it != kAotSampleFns.begin()) ? (it - 1)->Entry : flow.Pc;
        AotSampleRecordFnSlow(ownerPc, 6U);
    }
"#,
        );
    }
    out.push_str(
        r#"    switch (flow.Kind) {
    case Sm3dlWholeAotFlowKind::Returned:
    case Sm3dlWholeAotFlowKind::Branch:
        *result = {a32::ExitKind::Branch, flow.Pc,
                   a32::FallbackReason::None, 0U};
        return true;
    case Sm3dlWholeAotFlowKind::Svc:
        *result = {a32::ExitKind::Svc, flow.Pc,
                   a32::FallbackReason::None, flow.Detail};
        return true;
    case Sm3dlWholeAotFlowKind::BlockLimit:
        *result = {a32::ExitKind::BlockLimit, flow.Pc,
                   a32::FallbackReason::None, context.BlocksConsumed()};
        return true;
    case Sm3dlWholeAotFlowKind::MemoryFault:
        *result = {a32::ExitKind::MemoryFault, flow.Pc,
                   a32::FallbackReason::None, flow.Detail};
        return true;
    case Sm3dlWholeAotFlowKind::Unsupported:
        ++stats->UnsupportedExits;
        *result = {a32::ExitKind::Unsupported, flow.Pc,
                   a32::FallbackReason::Unsupported, flow.Detail};
        return true;
    }
    return false;
}

} // namespace Sm3dlNativeGame
"#,
    );
    out
}

pub struct ShardManifestRecord {
    pub file: String,
    pub entries: Vec<u32>,
    pub instructions: usize,
}

pub fn render_manifest_json(
    program_sha256: &str,
    selection_sha256: &str,
    code_sha256: &str,
    shard_count: usize,
    shards: &[ShardManifestRecord],
    functions: &[IrFunction],
    external_entries: &[u32],
    file_hashes: &BTreeMap<String, String>,
    direct_elf_objects: bool,
    sample_profile: bool,
) -> String {
    let mut s = String::with_capacity(functions.len() * 96 + 4096);
    s.push_str("{\n");
    let asm_mode = if direct_elf_objects { "all" } else { "none" };
    let _ = writeln!(s, "  \"aarch64_asm_mode\": \"{asm_mode}\",");
    if sample_profile {
        let _ = writeln!(s, "  \"aot_sample_profile\": true,");
    }
    let _ = writeln!(s, "  \"code_sha256\": \"{code_sha256}\",");
    if direct_elf_objects {
        let _ = writeln!(s, "  \"direct_elf_objects\": true,");
    }
    s.push_str("  \"external_functions\": [");
    for (i, &e) in external_entries.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "{e}");
    }
    s.push_str("],\n");
    s.push_str("  \"files\": {\n");
    for (i, (k, v)) in file_hashes.iter().enumerate() {
        let comma = if i + 1 < file_hashes.len() { "," } else { "" };
        let _ = writeln!(s, "    \"{k}\": \"{v}\"{comma}");
    }
    s.push_str("  },\n");
    let _ = writeln!(s, "  \"format\": \"sm3dl_whole_aot_cpp_v1\",");
    let _ = writeln!(s, "  \"functions\": [");
    for (i, f) in functions.iter().enumerate() {
        let comma = if i + 1 < functions.len() { "," } else { "" };
        let _ = write!(
            s,
            "    {{\"blocks\": {}, \"direct_calls\": {}, \"dispatch_entries\": [",
            f.blocks.len(),
            f.direct_calls.len()
        );
        for (j, &e) in f.effective_dispatch_entries().iter().enumerate() {
            if j > 0 { s.push_str(", "); }
            let _ = write!(s, "{e}");
        }
        let _ = write!(
            s,
            "], \"entry\": {}, \"instructions\": {}, \"name\": \"{}\", \"resume_entries\": [",
            f.entry,
            f.insn_count(),
            f.name
        );
        for (j, &e) in f.resume_entries.iter().enumerate() {
            if j > 0 { s.push_str(", "); }
            let _ = write!(s, "{e}");
        }
        let _ = writeln!(s, "]}}{comma}");
    }
    s.push_str("  ],\n");
    let _ = writeln!(s, "  \"generator\": \"starboard-arm32-to-a64\",");
    let _ = writeln!(s, "  \"literal_folding\": true,");
    let _ = writeln!(s, "  \"native_vfp_aarch64\": true,");
    let _ = writeln!(s, "  \"program_sha256\": \"{program_sha256}\",");
    let _ = writeln!(s, "  \"register_promotion\": true,");
    let _ = writeln!(s, "  \"selection_sha256\": \"{selection_sha256}\",");
    let _ = writeln!(s, "  \"shard_count\": {shard_count},");
    let _ = writeln!(s, "  \"shard_strategy\": \"stable\",");
    s.push_str("  \"shards\": [\n");
    for (i, sh) in shards.iter().enumerate() {
        let comma = if i + 1 < shards.len() { "," } else { "" };
        let _ = write!(s, "    {{\"entries\": [");
        for (j, &e) in sh.entries.iter().enumerate() {
            if j > 0 { s.push_str(", "); }
            let _ = write!(s, "{e}");
        }
        let _ = writeln!(
            s,
            "], \"file\": \"{}\", \"functions\": {}, \"instructions\": {}}}{comma}",
            sh.file,
            sh.entries.len(),
            sh.instructions
        );
    }
    s.push_str("  ]\n");
    s.push_str("}\n");
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_render_manifest_json_asm_modes() {
        let hashes = BTreeMap::new();
        let elf_manifest = render_manifest_json(
            "prog", "sel", "code", 1, &[], &[], &[], &hashes, true, false,
        );
        assert!(elf_manifest.contains("\"aarch64_asm_mode\": \"all\""));
        assert!(elf_manifest.contains("\"direct_elf_objects\": true"));

        let cpp_manifest = render_manifest_json(
            "prog", "sel", "code", 1, &[], &[], &[], &hashes, false, false,
        );
        assert!(cpp_manifest.contains("\"aarch64_asm_mode\": \"none\""));
        assert!(!cpp_manifest.contains("\"direct_elf_objects\""));
    }
}

