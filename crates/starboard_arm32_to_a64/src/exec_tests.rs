//! Runs translated guest code on an AArch64 host and checks it against reference
//! models: every result the native VFP fast path keeps against the model the
//! runtime must match bit for bit (starboard-ctr `upstream/recomp/a32_vfp_scalar.cpp`
//! / `a32_vfp_binary64.cpp`: with FPSCR.FZ=1, denormal operands and tiny results
//! become +0; ARMv8 keeps the sign), and ARM data-processing instructions (result
//! and NZCV) against the ARM ARM pseudocode. A VFP result handed to
//! `sm3dl_asm_exec_vfp` (the runtime's software model) is not checked: the stub
//! below only counts those calls.
//!
//! Runs where the tests run on AArch64: natively on an Apple Silicon Mac, or with
//! `qemu-aarch64` and `cargo test --target aarch64-unknown-linux-musl` (linker
//! `rust-lld`, `-C link-self-contained=yes -C linker-flavor=ld.lld`).

use super::*;
use crate::program_info::compute_asm_program_info_with_ext;
use crate::abi::{
    OFF_CTX_BLOCK_GATE, OFF_CTX_BLOCKS_REM, OFF_CTX_STATS, OFF_GUEST_EXCL_ADDR, OFF_GUEST_FPSCR,
    OFF_GUEST_TPIDR, OFF_GUEST_VFP, OFF_MEM_FAST_GROUPS, OFF_MEM_FLAT_READ, OFF_MEM_RANGE_GEN,
    OFF_V4_RUNSTATE_CTX, OFF_V4_RUNSTATE_WRITE_TABLE, OFF_V4_STATE_FLAG_N,
    OFF_V4_STATE_PRESERVED_CPSR,
};
use crate::ir::{EdgeKind, IrBlock, IrEdge, IrInsn};
use starboard_a64_elf::elf64::{STB_GLOBAL, STV_DEFAULT};
use std::collections::BTreeSet;
use std::sync::atomic::AtomicU64;

#[cfg(target_os = "macos")]
const MAP_FLAGS: i32 = 0x0002 | 0x1000 | 0x0800; // MAP_PRIVATE | MAP_ANON | MAP_JIT
#[cfg(not(target_os = "macos"))]
const MAP_FLAGS: i32 = 0x02 | 0x20; // MAP_PRIVATE | MAP_ANONYMOUS

extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
}
#[cfg(target_os = "macos")]
extern "C" {
    fn pthread_jit_write_protect_np(enabled: i32);
    fn sys_icache_invalidate(start: *mut u8, len: usize);
}

/// What the trampoline loads before `blr`: the fast-ABI registers and FPCR.
#[repr(C)]
struct CallArgs {
    target: u64,
    x19: u64,
    x20: u64,
    x21: u64,
    x22: u64,
    x23: u64,
    w4: u64,
    fpcr: u64,
    /// x0 at entry: 1 resumes the function at guest pc `w3` (as the run loop does).
    x0: u64,
    w3: u64,
    /// Captured post-call `x20` and `x23` (used to assert callee-saved preservation in ABI-v4).
    out_x20: u64,
    out_x23: u64,
}

/// C-ABI call frame for exercising `sm3dl_afast_run_loop` / `sm3dl_afast_call_one`
/// while verifying caller `x20` and `x23` remain bit-for-bit preserved.
#[repr(C)]
struct CAbiCallArgs {
    target: u64,
    x0: u64,
    x1: u64,
    x2: u64,
    x3: u64,
    x4: u64,
    x5: u64,
    fpcr: u64,
    poison_x20: u64,
    poison_x23: u64,
    out_x0: u64,
    out_x1: u64,
    out_x20: u64,
    out_x23: u64,
}

macro_rules! trampoline {
    ($name:literal, $cname:literal) => {
        core::arch::global_asm!(concat!(
            ".text\n.p2align 2\n.globl ", $name, "\n", $name, ":\n",
            "stp x29, x30, [sp, #-112]!\n",
            "mov x29, sp\n",
            "stp x19, x20, [sp, #16]\n",
            "stp x21, x22, [sp, #32]\n",
            "stp x23, x24, [sp, #48]\n",
            "stp x25, x26, [sp, #64]\n",
            "stp x27, x28, [sp, #80]\n",
            "mrs x9, fpcr\n",
            "str x9, [sp, #96]\n",
            "str x0, [sp, #104]\n",
            "ldr x9, [x0, #56]\n",
            "msr fpcr, x9\n",
            "ldr x16, [x0, #0]\n",
            "ldr x19, [x0, #8]\n",
            "ldr x20, [x0, #16]\n",
            "ldr x21, [x0, #24]\n",
            "ldr x22, [x0, #32]\n",
            "ldr x23, [x0, #40]\n",
            "ldr w4, [x0, #48]\n",
            "ldr w3, [x0, #72]\n",
            "ldr x0, [x0, #64]\n",
            "blr x16\n",
            "ldr x10, [sp, #104]\n",
            "stp x20, x23, [x10, #80]\n",
            "ldr x9, [sp, #96]\n",
            "msr fpcr, x9\n",
            "ldp x19, x20, [sp, #16]\n",
            "ldp x21, x22, [sp, #32]\n",
            "ldp x23, x24, [sp, #48]\n",
            "ldp x25, x26, [sp, #64]\n",
            "ldp x27, x28, [sp, #80]\n",
            "ldp x29, x30, [sp], #112\n",
            "ret\n",
            ".p2align 2\n.globl ", $cname, "\n", $cname, ":\n",
            "stp x29, x30, [sp, #-112]!\n",
            "mov x29, sp\n",
            "stp x19, x20, [sp, #16]\n",
            "stp x21, x22, [sp, #32]\n",
            "stp x23, x24, [sp, #48]\n",
            "stp x25, x26, [sp, #64]\n",
            "stp x27, x28, [sp, #80]\n",
            "mrs x9, fpcr\n",
            "str x9, [sp, #96]\n",
            "str x0, [sp, #104]\n",
            "ldr x9, [x0, #56]\n",
            "msr fpcr, x9\n",
            "ldr x16, [x0, #0]\n",
            "ldr x20, [x0, #64]\n",
            "ldr x23, [x0, #72]\n",
            "ldr x1, [x0, #16]\n",
            "ldr x2, [x0, #24]\n",
            "ldr x3, [x0, #32]\n",
            "ldr x4, [x0, #40]\n",
            "ldr x5, [x0, #48]\n",
            "ldr x0, [x0, #8]\n",
            "blr x16\n",
            "ldr x10, [sp, #104]\n",
            "stp x0, x1, [x10, #80]\n",
            "stp x20, x23, [x10, #96]\n",
            "ldr x9, [sp, #96]\n",
            "msr fpcr, x9\n",
            "ldp x19, x20, [sp, #16]\n",
            "ldp x21, x22, [sp, #32]\n",
            "ldp x23, x24, [sp, #48]\n",
            "ldp x25, x26, [sp, #64]\n",
            "ldp x27, x28, [sp, #80]\n",
            "ldp x29, x30, [sp], #112\n",
            "ret\n"
        ));
    };
}
#[cfg(target_os = "macos")]
trampoline!("_sm3dl_vfp_exec_call", "_sm3dl_v4_c_abi_call");
#[cfg(not(target_os = "macos"))]
trampoline!("sm3dl_vfp_exec_call", "sm3dl_v4_c_abi_call");

extern "C" {
    fn sm3dl_vfp_exec_call(args: *mut CallArgs) -> u64;
    fn sm3dl_v4_c_abi_call(args: *mut CAbiCallArgs);
}

const V4_POISON_X20: u64 = 0xDEAD_BEEF_CAFE_2020;
const V4_POISON_X23: u64 = 0xFEED_FACE_BABE_2323;

static SLOW_CALLS: AtomicU64 = AtomicU64::new(0);
/// The runtime stubs share counters and the mapped region: one execution test at a time.
static EXEC_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn exclusive() -> std::sync::MutexGuard<'static, ()> {
    EXEC_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[repr(C)]
struct Flow {
    kind_and_pc: u64,
    detail: u64,
}

/// `sm3dl_asm_exec_vfp(raw, pc, frame, context, state, mode)`: counts the call and
/// returns `Sm3dlWholeAotFlowKind::Returned` (continue). Runs under the guest FPCR,
/// so it does no floating-point work.
extern "C" fn exec_vfp_stub(_raw: u32, _pc: u32, _f: *mut u8, _c: *mut u8, _s: *mut u8, _m: u32) -> Flow {
    SLOW_CALLS.fetch_add(1, Ordering::Relaxed);
    SKIPPED_WORK.fetch_add(1, Ordering::Relaxed);
    Flow { kind_and_pc: 0, detail: 0 }
}

static MISC_CALLS: AtomicU64 = AtomicU64::new(0);

/// `(guest pc, owner entry, host entry)` of the running machine's dispatch entries, for
/// `sm3dl_afast_find_entry` (the runtime's Sm3dlHostRustAotFindEntry).
static DISPATCH_ENTRIES: std::sync::Mutex<Vec<(u32, u32, u64)>> = std::sync::Mutex::new(Vec::new());
/// The resolved entry it returns: `{u32 pc, u32 owner}` then the host entry.
static RESOLVED_ENTRY: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

extern "C" fn find_entry_stub(pc: u32) -> *const u8 {
    let entries = DISPATCH_ENTRIES.lock().unwrap_or_else(|e| e.into_inner());
    match entries.iter().find(|&&(p, _, _)| p == pc) {
        Some(&(p, owner, execute)) => {
            RESOLVED_ENTRY[0].store(p as u64 | (owner as u64) << 32, Ordering::Relaxed);
            RESOLVED_ENTRY[1].store(execute, Ordering::Relaxed);
            RESOLVED_ENTRY.as_ptr() as *const u8
        }
        None => std::ptr::null(),
    }
}
static MISC_LAST_RAW: AtomicU64 = AtomicU64::new(0);

/// `sm3dl_asm_exec_misc(raw, pc, frame, context, state)`: an instruction the
/// translator leaves to the runtime. Counted and left undone (that case is skipped).
extern "C" fn exec_misc_stub(raw: u32, _pc: u32, _f: *mut u8, _c: *mut u8, _s: *mut u8) -> Flow {
    MISC_CALLS.fetch_add(1, Ordering::Relaxed);
    SKIPPED_WORK.fetch_add(1, Ordering::Relaxed);
    MISC_LAST_RAW.store(raw as u64, Ordering::Relaxed);
    Flow { kind_and_pc: 0, detail: 0 }
}

// ABI-v4 dedicated runtime import stubs & telemetry (verifying exact Sm3dlAotRunState* args).
static V4_LAST_RUN_STATE: AtomicU64 = AtomicU64::new(0);
static V4_LAST_VFP_MODE: AtomicU64 = AtomicU64::new(0);
static V4_EXT_CALLS: AtomicU64 = AtomicU64::new(0);
static V4_EXT_LAST_TARGET: AtomicU64 = AtomicU64::new(0);
static V4_HOOK_CALLS: AtomicU64 = AtomicU64::new(0);
static V4_HOOK_LAST_PC: AtomicU64 = AtomicU64::new(0);
static V4_STUB_MODE_LIVE: AtomicU64 = AtomicU64::new(0);

extern "C" fn exec_vfp_v4_stub(raw: u32, _pc: u32, run_state: *mut u8, mode: u32) -> Flow {
    V4_LAST_RUN_STATE.store(run_state as usize as u64, Ordering::Relaxed);
    V4_LAST_VFP_MODE.store(mode as u64, Ordering::Relaxed);
    MISC_LAST_RAW.store(raw as u64, Ordering::Relaxed);
    if V4_STUB_MODE_LIVE.load(Ordering::Relaxed) == 0 {
        SLOW_CALLS.fetch_add(1, Ordering::Relaxed);
        SKIPPED_WORK.fetch_add(1, Ordering::Relaxed);
    } else {
        // Live ABI-v4 test mode: add +100 to guest r0 via run_state so caller observes live update.
        unsafe {
            let r0 = run_state as *mut u32;
            *r0 = (*r0).wrapping_add(100);
        }
    }
    Flow { kind_and_pc: 0, detail: 0 }
}

extern "C" fn exec_misc_v4_stub(raw: u32, _pc: u32, run_state: *mut u8) -> Flow {
    V4_LAST_RUN_STATE.store(run_state as usize as u64, Ordering::Relaxed);
    MISC_LAST_RAW.store(raw as u64, Ordering::Relaxed);
    if V4_STUB_MODE_LIVE.load(Ordering::Relaxed) == 0 {
        MISC_CALLS.fetch_add(1, Ordering::Relaxed);
        SKIPPED_WORK.fetch_add(1, Ordering::Relaxed);
    } else {
        // Live ABI-v4 test mode: write sentinel 0x1234_5678 into guest r1 via run_state.
        unsafe {
            let r1 = (run_state as *mut u32).add(1);
            *r1 = 0x1234_5678;
        }
    }
    Flow { kind_and_pc: 0, detail: 0 }
}

extern "C" fn call_external_v4_stub(run_state: *mut u8, target: u32) -> Flow {
    V4_LAST_RUN_STATE.store(run_state as usize as u64, Ordering::Relaxed);
    V4_EXT_CALLS.fetch_add(1, Ordering::Relaxed);
    V4_EXT_LAST_TARGET.store(target as u64, Ordering::Relaxed);
    if V4_STUB_MODE_LIVE.load(Ordering::Relaxed) == 0 {
        MISC_CALLS.fetch_add(1, Ordering::Relaxed);
        SKIPPED_WORK.fetch_add(1, Ordering::Relaxed);
        Flow { kind_and_pc: 0, detail: 0 }
    } else {
        // Live ABI-v4 external call: add +7 to guest r0 and return to guest LR (kind=0, pc=r[14]).
        let ret_pc = unsafe {
            let regs = run_state as *mut u32;
            *regs = (*regs).wrapping_add(7);
            *regs.add(14)
        };
        Flow { kind_and_pc: (ret_pc as u64) << 32, detail: 0 }
    }
}

extern "C" fn run_block_hook_v4_stub(run_state: *mut u8, pc: u32) {
    V4_LAST_RUN_STATE.store(run_state as usize as u64, Ordering::Relaxed);
    V4_HOOK_CALLS.fetch_add(1, Ordering::Relaxed);
    V4_HOOK_LAST_PC.store(pc as u64, Ordering::Relaxed);
}

// The guest region the load/store test maps (`[REGION_GUEST, +REGION_LEN)` at host
// `REGION_HOST`): the runtime's memory helpers below access it like
// NativeA32Memory::ReadFast/WriteFast; any other address only counts (that case
// is skipped) and reads zero.
static REGION_GUEST: AtomicU64 = AtomicU64::new(0);
static REGION_HOST: AtomicU64 = AtomicU64::new(0);
static REGION_LEN: AtomicU64 = AtomicU64::new(0);
/// Accesses the runtime's memory helpers made inside the region.
static REGION_ACCESSES: AtomicU64 = AtomicU64::new(0);
/// Accesses outside it, the last such address, and how many instructions the stubs above
/// had left undone by then (after one, the native state is no longer the program's).
static REGION_WILD: AtomicU64 = AtomicU64::new(0);
static REGION_WILD_ADDRESS: AtomicU64 = AtomicU64::new(0);
static REGION_WILD_SKIPPED: AtomicU64 = AtomicU64::new(0);
/// Instructions the VFP and misc stubs left undone (they only count the call).
static SKIPPED_WORK: AtomicU64 = AtomicU64::new(0);

fn region_ptr(address: u32, size: u32) -> Option<*mut u8> {
    let (g, h, n) = (
        REGION_GUEST.load(Ordering::Relaxed),
        REGION_HOST.load(Ordering::Relaxed),
        REGION_LEN.load(Ordering::Relaxed),
    );
    let a = address as u64;
    if n != 0 && a >= g && a + size as u64 <= g + n {
        REGION_ACCESSES.fetch_add(1, Ordering::Relaxed);
        Some((h + (a - g)) as *mut u8)
    } else {
        MISC_CALLS.fetch_add(1, Ordering::Relaxed);
        REGION_WILD.fetch_add(1, Ordering::Relaxed);
        REGION_WILD_ADDRESS.store(address as u64, Ordering::Relaxed);
        REGION_WILD_SKIPPED.store(SKIPPED_WORK.load(Ordering::Relaxed), Ordering::Relaxed);
        None
    }
}

/// Whether native code reached an address outside the region (and the program's code page)
/// since `before` = (wild accesses, skipped work) at the start of the run, with no stub having
/// left an instruction undone first: in a run the interpreter finished inside them, a
/// miscompiled address.
fn went_wild(before: (u64, u64)) -> Option<u32> {
    let wild = REGION_WILD_ADDRESS.load(Ordering::Relaxed) as u32;
    (REGION_WILD.load(Ordering::Relaxed) != before.0
        && REGION_WILD_SKIPPED.load(Ordering::Relaxed) == before.1
        && !(PROGRAM_BASE..PROGRAM_BASE + 4096).contains(&wild))
    .then_some(wild)
}
fn wild_mark() -> (u64, u64) {
    (REGION_WILD.load(Ordering::Relaxed), SKIPPED_WORK.load(Ordering::Relaxed))
}
fn region_read(address: u32, size: u32) -> u64 {
    region_ptr(address, size).map_or(0, |p| {
        let mut v = 0u64;
        for i in 0..size as usize {
            v |= (unsafe { *p.add(i) } as u64) << (8 * i);
        }
        v
    })
}
fn region_write(address: u32, size: u32, v: u64) {
    if let Some(p) = region_ptr(address, size) {
        for i in 0..size as usize {
            unsafe { *p.add(i) = (v >> (8 * i)) as u8 };
        }
    }
}
/// The runtime's writes advance the memory's range generation (the LDREX token, among others).
fn bump_range_generation(memory: *mut u8) {
    unsafe {
        let gen = memory.add(OFF_MEM_RANGE_GEN as usize) as *mut u64;
        *gen = (*gen).wrapping_add(1);
    }
}
extern "C" fn read8_stub(_m: *const u8, a: u32) -> u64 {
    (1 << 32) | region_read(a, 1)
}
extern "C" fn read16_stub(_m: *const u8, a: u32) -> u64 {
    (1 << 32) | region_read(a, 2)
}
extern "C" fn read32_stub(_m: *const u8, a: u32) -> u64 {
    (1 << 32) | region_read(a, 4)
}
#[repr(C)]
struct Read64 {
    value: u64,
    ok: u32,
    fault: u32,
}
extern "C" fn read64_stub(_m: *const u8, a: u32) -> Read64 {
    Read64 { value: region_read(a, 8), ok: 1, fault: a }
}
extern "C" fn write8_stub(m: *mut u8, a: u32, v: u32) -> u32 {
    bump_range_generation(m);
    region_write(a, 1, v as u64);
    1
}
extern "C" fn write16_stub(m: *mut u8, a: u32, v: u32) -> u32 {
    bump_range_generation(m);
    region_write(a, 2, v as u64);
    1
}
extern "C" fn write32_stub(m: *mut u8, a: u32, v: u32) -> u32 {
    bump_range_generation(m);
    region_write(a, 4, v as u64);
    1
}
extern "C" fn write64_stub(m: *mut u8, a: u32, v: u64) -> u64 {
    bump_range_generation(m);
    region_write(a, 8, v);
    1 << 32
}
extern "C" fn ldm_stub(_m: *const u8, first: u32, mask: u32, regs: *mut u32) -> u64 {
    let mut addr = first;
    let mut pc = 0u32;
    for r in 0..16 {
        if mask & (1 << r) != 0 {
            let v = region_read(addr, 4) as u32;
            if r == 15 { pc = v } else { unsafe { *regs.add(r) = v } }
            addr = addr.wrapping_add(4);
        }
    }
    (1 << 32) | pc as u64
}
extern "C" fn stm_stub(m: *mut u8, first: u32, mask: u32, pc8: u32, regs: *const u32) -> u64 {
    bump_range_generation(m);
    let mut addr = first;
    for r in 0..16 {
        if mask & (1 << r) != 0 {
            region_write(addr, 4, if r == 15 { pc8 } else { unsafe { *regs.add(r) } } as u64);
            addr = addr.wrapping_add(4);
        }
    }
    1 << 32
}

extern "C" fn unexpected_import() {
    eprintln!("exec_tests: translated code called an unexpected runtime import");
    std::process::abort();
}

fn le16(b: &[u8], o: usize) -> u64 {
    u16::from_le_bytes([b[o], b[o + 1]]) as u64
}
fn le32(b: &[u8], o: usize) -> u64 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as u64
}
fn le64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

/// Maps the linked `ET_DYN` image, applies its relocations and returns its exports
/// (`None` when this host refuses executable memory: the test then says so and passes).
fn load_et_dyn(img: &[u8], data_import: u64) -> Option<HashMap<String, u64>> {
    let (phoff, phent, phnum) = (le64(img, 32) as usize, le16(img, 54) as usize, le16(img, 56) as usize);
    let mut span = 0u64;
    for i in 0..phnum {
        let p = phoff + i * phent;
        if le32(img, p) == 1 {
            span = span.max(le64(img, p + 16) + le64(img, p + 40));
        }
    }
    let span = ((span + 0xFFFF) & !0xFFFF) as usize;
    let base = unsafe { mmap(std::ptr::null_mut(), span, 7, MAP_FLAGS, -1, 0) };
    if base.is_null() || base as isize == -1 {
        eprintln!("exec_tests: no executable memory on this host (mmap of {span} bytes failed); skipped");
        return None;
    }
    #[cfg(target_os = "macos")]
    unsafe {
        pthread_jit_write_protect_np(0)
    };
    let mem = unsafe { std::slice::from_raw_parts_mut(base, span) };
    let mut dynamic = 0usize;
    for i in 0..phnum {
        let p = phoff + i * phent;
        let (kind, off, vaddr, filesz) =
            (le32(img, p), le64(img, p + 8) as usize, le64(img, p + 16) as usize, le64(img, p + 32) as usize);
        if kind == 1 {
            mem[vaddr..vaddr + filesz].copy_from_slice(&img[off..off + filesz]);
        } else if kind == 2 {
            dynamic = vaddr;
        }
    }
    assert!(dynamic != 0, "no PT_DYNAMIC");
    let (mut symtab, mut strtab, mut rela, mut relasz, mut jmprel, mut pltrelsz) = (0, 0, 0, 0, 0, 0);
    let mut d = dynamic;
    loop {
        let (tag, val) = (le64(mem, d), le64(mem, d + 8) as usize);
        match tag {
            0 => break,
            2 => pltrelsz = val,
            5 => strtab = val,
            6 => symtab = val,
            7 => rela = val,
            8 => relasz = val,
            23 => jmprel = val,
            _ => {}
        }
        d += 16;
    }
    let nsyms = (strtab - symtab) / 24;
    let name = |mem: &[u8], i: usize| -> String {
        let start = strtab + le32(mem, symtab + i * 24) as usize;
        let end = start + mem[start..].iter().position(|&c| c == 0).unwrap();
        String::from_utf8_lossy(&mem[start..end]).into_owned()
    };
    let resolve = |n: &str| -> u64 {
        if n == "sm3dl_asm_exec_vfp" {
            exec_vfp_stub as *const () as usize as u64
        } else if n == "sm3dl_asm_exec_misc" {
            exec_misc_stub as *const () as usize as u64
        } else if n == "sm3dl_asm_v4_exec_vfp" {
            exec_vfp_v4_stub as *const () as usize as u64
        } else if n == "sm3dl_asm_v4_exec_misc" {
            exec_misc_v4_stub as *const () as usize as u64
        } else if n == "sm3dl_asm_v4_call_external" {
            call_external_v4_stub as *const () as usize as u64
        } else if n == "sm3dl_asm_v4_run_block_hook" {
            run_block_hook_v4_stub as *const () as usize as u64
        } else if let Some(f) = match n {
            "sm3dl_asm_read8" => Some(read8_stub as *const ()),
            "sm3dl_asm_read16" => Some(read16_stub as *const ()),
            "sm3dl_asm_read32" => Some(read32_stub as *const ()),
            "sm3dl_asm_read64" => Some(read64_stub as *const ()),
            "sm3dl_asm_write8" => Some(write8_stub as *const ()),
            "sm3dl_asm_write16" => Some(write16_stub as *const ()),
            "sm3dl_asm_write32" => Some(write32_stub as *const ()),
            "sm3dl_asm_write64" => Some(write64_stub as *const ()),
            "sm3dl_asm_ldm" => Some(ldm_stub as *const ()),
            "sm3dl_asm_call_external" => Some(exec_misc_stub as *const ()),
            "sm3dl_afast_find_entry" => Some(find_entry_stub as *const ()),
            "sm3dl_asm_stm" => Some(stm_stub as *const ()),
            _ => None,
        } {
            f as usize as u64
        } else if n.starts_with('g') {
            data_import
        } else {
            eprintln!("exec_tests: import {n} has no stub");
            unexpected_import as *const () as usize as u64
        }
    };
    let mut relocs: Vec<(usize, u64, usize, i64)> = Vec::new();
    for (start, size) in [(rela, relasz), (jmprel, pltrelsz)] {
        for r in (start..start + size).step_by(24) {
            let info = le64(mem, r + 8);
            relocs.push((le64(mem, r) as usize, info & 0xFFFF_FFFF, (info >> 32) as usize, le64(mem, r + 16) as i64));
        }
    }
    for (off, kind, sym, addend) in relocs {
        let value = match kind {
            1027 => base as u64, // R_AARCH64_RELATIVE
            257 | 1025 | 1026 => {
                // R_AARCH64_ABS64 / GLOB_DAT / JUMP_SLOT
                let shndx = le16(mem, symtab + sym * 24 + 6);
                if shndx != 0 {
                    base as u64 + le64(mem, symtab + sym * 24 + 8)
                } else {
                    resolve(&name(mem, sym))
                }
            }
            other => panic!("unexpected dynamic relocation type {other}"),
        };
        mem[off..off + 8].copy_from_slice(&(value.wrapping_add(addend as u64)).to_le_bytes());
    }
    let mut exports = HashMap::new();
    for i in 1..nsyms {
        if le16(mem, symtab + i * 24 + 6) != 0 {
            exports.insert(name(mem, i), base as u64 + le64(mem, symtab + i * 24 + 8));
        }
    }
    #[cfg(target_os = "macos")]
    unsafe {
        pthread_jit_write_protect_np(1);
        sys_icache_invalidate(base, span);
    }
    #[cfg(not(target_os = "macos"))]
    for line in (0..span).step_by(64) {
        let a = base as usize + line;
        unsafe { core::arch::asm!("dc cvau, {0}", "dsb ish", "ic ivau, {0}", "dsb ish", in(reg) a) };
    }
    unsafe { core::arch::asm!("isb") };
    Some(exports)
}

fn leaf(entry: u32, op: &[u32]) -> IrFunction {
    let mut insns: Vec<IrInsn> = op.iter().enumerate().map(|(i, &raw)| IrInsn { pc: entry + 4 * i as u32, raw }).collect();
    let ret_pc = entry + 4 * op.len() as u32;
    insns.push(IrInsn { pc: ret_pc, raw: 0xE12F_FF1E }); // bx lr
    IrFunction {
        name: format!("vfp_exec_{entry:08x}"),
        symbol: format!("ExecuteFunction_{entry:08X}"),
        entry,
        blocks: vec![IrBlock {
            pc: entry,
            end_pc: ret_pc + 4,
            insns,
            successors: vec![IrEdge { kind: EdgeKind::Return, site: ret_pc, target: None, has_cond: false }],
        }],
        dispatch_entries: vec![entry],
        resume_entries: vec![],
        direct_calls: vec![],
        can_be_indirect_target: true,
    }
}

/// The same op inside a loop that runs once (`subs r0, r0, #1; bne`, r0 = 1): the
/// planner keeps the loop's VFP registers in host registers, a different code path.
fn looped(entry: u32, raw: u32) -> IrFunction {
    IrFunction {
        name: format!("vfp_exec_loop_{entry:08x}"),
        symbol: format!("ExecuteFunction_{entry:08X}"),
        entry,
        blocks: vec![
            IrBlock {
                pc: entry,
                end_pc: entry + 0x0C,
                insns: vec![
                    IrInsn { pc: entry, raw },
                    IrInsn { pc: entry + 4, raw: 0xE250_0001 }, // subs r0, r0, #1
                    IrInsn { pc: entry + 8, raw: 0x1AFF_FFFC }, // bne entry
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::Branch, target: Some(entry), site: entry + 8, has_cond: true },
                    IrEdge { kind: EdgeKind::Fallthrough, target: Some(entry + 0x0C), site: entry + 8, has_cond: true },
                ],
            },
            IrBlock {
                pc: entry + 0x0C,
                end_pc: entry + 0x10,
                insns: vec![IrInsn { pc: entry + 0x0C, raw: 0xE12F_FF1E }], // bx lr
                successors: vec![IrEdge { kind: EdgeKind::Return, target: None, site: entry + 0x0C, has_cond: false }],
            },
        ],
        dispatch_entries: vec![entry],
        resume_entries: vec![],
        direct_calls: vec![],
        can_be_indirect_target: true,
    }
}

/// Translated functions, loaded, with the guest structures the fast ABI points at.
struct Machine {
    abi_version: u32,
    exports: HashMap<String, u64>,
    /// `(start, end, entry)` of every block: the function that resumes a guest pc.
    owners: Vec<(u32, u32, u32)>,
    /// `(guest pc, owner entry, host entry)` for indirect calls through the dispatcher.
    dispatch_entries: Vec<(u32, u32, u64)>,
    guest: Vec<u64>,
    /// In ABI-v3: `Sm3dlAotArchitecturalState`. In ABI-v4: unified 256-byte `Sm3dlAotRunState`.
    state: Vec<u64>,
    ctx: Vec<u64>,
    stats: Vec<u64>,
    memory: Vec<u64>,
    flat: Vec<u64>,
    /// The flow the last run ended with (kind in the low byte, guest pc above bit 32).
    last_flow: u64,
    _data: Vec<u64>,
}

impl Machine {
    fn new(funcs: &[IrFunction], za_outline: bool) -> Option<Self> {
        Self::new_with_code_and_abi(funcs, za_outline, None, 3, &HashSet::new(), false)
    }

    /// As `new`, with the program bytes at `code.0` for folding PC-relative literals.
    fn new_with_code(funcs: &[IrFunction], za_outline: bool, code: Option<(u32, &[u8])>) -> Option<Self> {
        Self::new_with_code_and_abi(funcs, za_outline, code, 3, &HashSet::new(), false)
    }

    fn new_with_code_and_abi(
        funcs: &[IrFunction],
        za_outline: bool,
        code: Option<(u32, &[u8])>,
        abi_version: u32,
        external_entries: &HashSet<u32>,
        block_entry_hooks: bool,
    ) -> Option<Self> {
        let literals = code.map(|(base, bytes)| crate::ir::LiteralImage::new(base, bytes));
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_access = HashMap::new();
        // The harness calls the program's entry from outside, as the runtime calls an entry
        // point: what it returns is live, whatever the program's own indirect call sites need.
        let mut called_from_outside: HashSet<u32> =
            if code.is_some() { [PROGRAM_BASE].into_iter().collect() } else { HashSet::new() };
        called_from_outside.extend(external_entries.iter().copied());
        let cf = compute_interprocedural_flags_with_ext(funcs, &called_from_outside, &ext_access, block_entry_hooks);
        let pinfo = compute_asm_program_info_with_ext(funcs, &called_from_outside, &ext_access, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.abi_version = abi_version;
        cfg.block_entry_hooks = block_entry_hooks;
        cfg.omit_cpp_wrapper = !block_entry_hooks;
        cfg.enable_za_outline = za_outline;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries,
            external_access: &ext_access,
            literal_image: literals.as_ref(),
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let indices: Vec<usize> = (0..funcs.len()).collect();
        // Shard 0 with the fast dispatcher (`sm3dl_afast_indirect`) and its tables, as the
        // game build has them: indirect calls and branches find translated entries.
        let dispatch = crate::registry::build_dispatch_table_data_with_reject(
            funcs,
            &pinfo.indirect_reject_entries,
        );
        let emit_fast = !block_entry_hooks;
        let (mut unit, _) = compile_shard_to_unit(0, funcs, &indices, 0, &ctx, emit_fast, Some(&dispatch)).unwrap();
        for s in &mut unit.symbols {
            if (s.name.starts_with("sm3dl_afast_") || s.name.contains("ExecuteFunction_")) && s.sec_idx.is_some() {
                s.binding = STB_GLOBAL;
                s.visibility = STV_DEFAULT;
            }
        }
        // The runtime owns the dispatcher's entry cache; here it is a zeroed section of the unit,
        // page-aligned like the runtime's (the probe indexes the ADRP page without a :lo12: add).
        if let Some(sym) = unit.symbols.iter_mut().find(|s| s.name == "gSm3dlAotFastEntryCache" && s.sec_idx.is_none()) {
            sym.sec_idx = Some(unit.sections.len());
            sym.value = 0;
            sym.size = 1 << 16;
            unit.sections.push(starboard_a64_elf::elf64::ElfSection {
                name: ".data.exec_tests_entry_cache".into(),
                sh_type: 1,    // SHT_PROGBITS
                sh_flags: 3,   // SHF_WRITE | SHF_ALLOC
                align: 4096,
                data: vec![0; 1 << 16],
                relocs: Vec::new(),
            });
        }
        let (img, _) = link_aarch64_et_dyn(&[unit]).unwrap();
        let data = vec![0u64; 1 << 17];
        let exports = load_et_dyn(&img, data.as_ptr() as u64)?;
        let owners = funcs.iter().flat_map(|f| f.blocks.iter().map(move |b| (b.pc, b.end_pc, f.entry))).collect();
        let dispatch_entries = dispatch
            .entries
            .iter()
            .filter_map(|&(pc, owner)| {
                exports
                    .get(&format!("sm3dl_afast_{owner:08x}"))
                    .map(|&e| (pc, dispatch.effective_owner(pc, owner), e))
            })
            .collect();
        let flat_init = if abi_version >= 4 { 1u64 } else { 0u64 };
        let mut m = Machine {
            abi_version,
            dispatch_entries,
            exports,
            owners,
            guest: vec![0; 64],
            state: vec![0; 32],
            ctx: vec![0; 32],
            memory: vec![0; 11 + 4096 + 8],
            flat: vec![flat_init; 1 << 20],
            stats: vec![0; 64],
            last_flow: 0,
            _data: data,
        };
        let memory_ptr = m.memory.as_ptr() as u64;
        m.ctx[0] = memory_ptr; // OFF_CTX_MEMORY
        // The block-limit exit counts itself in the stats block.
        m.ctx[(OFF_CTX_STATS / 8) as usize] = m.stats.as_ptr() as u64;
        m.memory[(OFF_MEM_FLAT_READ / 8) as usize] = m.flat.as_ptr() as u64;
        if abi_version >= 4 {
            m.state[(OFF_V4_RUNSTATE_CTX / 8) as usize] = m.ctx.as_ptr() as u64;
            m.state[(OFF_V4_RUNSTATE_WRITE_TABLE / 8) as usize] = memory_ptr + OFF_MEM_FAST_GROUPS as u64;
        }
        Some(m)
    }

    fn guest_words(&mut self) -> &mut [u32] {
        let buf = if self.abi_version >= 4 { &mut self.state } else { &mut self.guest };
        unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u32, buf.len() * 2) }
    }

    /// Re-tags a range of pages `[first_page .. first_page + count)` in `self.flat` according to
    /// ABI-v4 Rank 3 rules (`1` = unmapped/slow, `biased` = interior contiguous with `p+1`,
    /// `biased | 1` = valid boundary page). No-op in ABI-v3.
    fn retag_v4_flat_range(&mut self, first_page: usize, count: usize) {
        if self.abi_version < 4 || count == 0 {
            return;
        }
        let lo = first_page.saturating_sub(1);
        let hi = (first_page + count).min(1 << 20);
        for p in lo..hi {
            let cur = self.flat[p];
            if cur <= 1 {
                self.flat[p] = 1;
                continue;
            }
            let cur_bias = cur & !1u64;
            let next_contiguous = if p + 1 < (1 << 20) {
                let nxt = self.flat[p + 1];
                nxt > 1 && (nxt & !1u64) == cur_bias
            } else {
                false
            };
            self.flat[p] = if next_contiguous { cur_bias } else { cur_bias | 1 };
        }
    }

    /// Calls `entry` with guest FPSCR `fpscr` (its DN/FZ/RMode also in FPCR) and
    /// returns whether the code stayed on the native path (no runtime call).
    fn run(&mut self, entry: u32, fpscr: u32) -> bool {
        self.run_with_budget(entry, fpscr, 1_000_000)
    }

    /// As `run`, with at most `budget` blocks per entry: a block-limit exit (or a branch
    /// to another guest address of the program) re-enters the function that owns that pc
    /// through its resume switch, as the run loop does, until the program returns.
    fn run_with_budget(&mut self, entry: u32, fpscr: u32, budget: u32) -> bool {
        *DISPATCH_ENTRIES.lock().unwrap_or_else(|e| e.into_inner()) = self.dispatch_entries.clone();
        self.guest_words()[(OFF_GUEST_FPSCR / 4) as usize] = fpscr;
        {
            let state = unsafe { std::slice::from_raw_parts_mut(self.state.as_mut_ptr() as *mut u32, 64) };
            state[14] = 0x00C0_FFEE; // lr: where `bx lr` goes
        }
        let blocks_rem = (OFF_CTX_BLOCKS_REM / 4) as usize;
        let before = SLOW_CALLS.load(Ordering::Relaxed);
        let misc_before = MISC_CALLS.load(Ordering::Relaxed);
        let (mut func, mut pc, mut resume) = (entry, entry, 0u64);
        let mut flow = 0u64;
        for _ in 0..200_000 {
            let Some(&target) = self.exports.get(&format!("sm3dl_afast_{func:08x}")) else {
                MISC_CALLS.fetch_add(1, Ordering::Relaxed);
                break;
            };
            unsafe { std::slice::from_raw_parts_mut(self.ctx.as_mut_ptr() as *mut u32, 64)[blocks_rem] = budget };
            let mut args = CallArgs {
                target,
                x19: self.flat.as_ptr() as u64,
                x20: if self.abi_version >= 4 { V4_POISON_X20 } else { self.ctx.as_ptr() as u64 },
                x21: self.state.as_ptr() as u64,
                x22: self.memory.as_ptr() as u64 + OFF_MEM_FAST_GROUPS as u64,
                x23: if self.abi_version >= 4 { V4_POISON_X23 } else { self.guest.as_ptr() as u64 },
                w4: budget as u64,
                fpcr: (fpscr & 0x03C0_0000) as u64,
                x0: resume,
                w3: pc as u64,
                out_x20: 0,
                out_x23: 0,
            };
            flow = unsafe { sm3dl_vfp_exec_call(&mut args) };
            if self.abi_version >= 4 {
                assert_eq!(args.out_x20, V4_POISON_X20, "ABI-v4 callee clobbered caller x20 at {func:#x}");
                assert_eq!(args.out_x23, V4_POISON_X23, "ABI-v4 callee clobbered caller x23 at {func:#x}");
            }
            pc = (flow >> 32) as u32;
            let kind = flow & 0xFF;
            if kind == 0 && pc == 0 {
                // A return without a target (`bx lr`): the run loop continues at the guest lr.
                pc = unsafe { std::slice::from_raw_parts(self.state.as_ptr() as *const u32, 64)[14] };
                flow |= (pc as u64) << 32;
            }
            if pc == 0x00C0_FFEE || MISC_CALLS.load(Ordering::Relaxed) != misc_before
                || SLOW_CALLS.load(Ordering::Relaxed) != before
            {
                break;
            }
            if kind == 5 {
                // An instruction left to the runtime at `pc` (a BLX to Thumb code, say): stubbed.
                MISC_CALLS.fetch_add(1, Ordering::Relaxed);
                break;
            }
            if !matches!(kind, 0 | 1 | 3) {
                break;
            }
            // Resume the function that owns pc (a block limit, or a return or branch to a
            // caller's resume point); nothing resumes there: the runtime would interpret it.
            match self.owners.iter().find(|&&(start, end, _)| start <= pc && pc < end) {
                Some(&(_, _, owner)) => {
                    func = owner;
                    let eff_owner = self
                        .dispatch_entries
                        .iter()
                        .find(|&&(epc, _, _)| epc == pc)
                        .map_or(owner, |&(_, eo, _)| eo);
                    resume = (pc != eff_owner) as u64;
                }
                None => {
                    MISC_CALLS.fetch_add(1, Ordering::Relaxed);
                    break;
                }
            }
        }
        self.last_flow = flow;
        // Returned, or a branch to the guest lr (how a function that called the runtime
        // returns). After a stubbed runtime call (a skipped case) any flow is accepted: the
        // code may leave for the runtime to resume after it.
        assert!(
            MISC_CALLS.load(Ordering::Relaxed) != misc_before
                || SLOW_CALLS.load(Ordering::Relaxed) != before
                || flow & 0xFF == 0
                || (flow & 0xFF == 1 && flow >> 32 == 0x00C0_FFEE),
            "translated {entry:#x} left with flow {flow:#x}"
        );
        SLOW_CALLS.load(Ordering::Relaxed) == before
    }

    /// Maps guest `[guest, guest + host.len())` (whole 4 KiB pages inside one
    /// 1 MiB group) the way NativeA32Memory does: flat read entries
    /// (`Read - page << 12`) and FastPage {Read, Write, WriteGeneration, Bytes}.
    fn map_region(&mut self, guest: u32, host: &mut [u8], pages: &mut Vec<[u64; 4]>) {
        assert!(guest & 0xFFF == 0 && host.len() % 4096 == 0 && (guest as usize & 0xFFFFF) + host.len() <= 1 << 20);
        pages.clear();
        pages.resize(256, [0; 4]);
        let n_pages = host.len() / 4096;
        for i in 0..n_pages {
            let page = (guest >> 12) as usize + i;
            let h = host.as_mut_ptr() as u64 + 4096 * i as u64;
            self.flat[page] = h.wrapping_sub((page as u64) << 12);
            pages[page & 0xFF] = [h, h, 0, h];
        }
        self.retag_v4_flat_range((guest >> 12) as usize, n_pages);
        self.memory[(OFF_MEM_FAST_GROUPS / 8) as usize + (guest >> 20) as usize] = pages.as_ptr() as u64;
        REGION_GUEST.store(guest as u64, Ordering::Relaxed);
        REGION_HOST.store(host.as_ptr() as u64, Ordering::Relaxed);
        REGION_LEN.store(host.len() as u64, Ordering::Relaxed);
    }

    /// Makes pages of a region mapped by `map_region` slow, as the runtime leaves observed
    /// (write) or trapped (read and write) pages: bit i of `slow_write` / `slow_read` is the
    /// region's page i, and the translated code then calls the runtime's helpers for them.
    fn set_slow_pages(&mut self, guest: u32, host: &mut [u8], pages: &mut [[u64; 4]], slow_read: u32, slow_write: u32) {
        let n_pages = host.len() / 4096;
        let sentinel = if self.abi_version >= 4 { 1u64 } else { 0u64 };
        for i in 0..n_pages {
            let page = (guest >> 12) as usize + i;
            let h = host.as_mut_ptr() as u64 + 4096 * i as u64;
            let (read, write) = (slow_read & (1 << i) == 0, slow_write & (1 << i) == 0);
            self.flat[page] = if read { h.wrapping_sub((page as u64) << 12) } else { sentinel };
            pages[page & 0xFF] = [if read { h } else { 0 }, if write { h } else { 0 }, 0, h];
        }
        self.retag_v4_flat_range((guest >> 12) as usize, n_pages);
    }

    /// Maps guest `[guest, guest + host.len())` for fast reads only (the program's code,
    /// for PC-relative literals that are not folded). The runtime stubs keep `map_region`'s.
    fn map_read_only(&mut self, guest: u32, host: &mut [u8], pages: &mut Vec<[u64; 4]>) {
        assert!(guest & 0xFFF == 0 && host.len() % 4096 == 0 && (guest as usize & 0xFFFFF) + host.len() <= 1 << 20);
        pages.clear();
        pages.resize(256, [0; 4]);
        let n_pages = host.len() / 4096;
        for i in 0..n_pages {
            let page = (guest >> 12) as usize + i;
            let h = host.as_mut_ptr() as u64 + 4096 * i as u64;
            self.flat[page] = h.wrapping_sub((page as u64) << 12);
            pages[page & 0xFF] = [h, 0, 0, h];
        }
        self.retag_v4_flat_range((guest >> 12) as usize, n_pages);
        self.memory[(OFF_MEM_FAST_GROUPS / 8) as usize + (guest >> 20) as usize] = pages.as_ptr() as u64;
    }

    fn set_r(&mut self, i: usize, v: u32) {
        unsafe { std::slice::from_raw_parts_mut(self.state.as_mut_ptr() as *mut u32, 64)[i] = v };
    }
    /// Guest r0-r15, the flag bytes and s0-s15 before a run.
    fn set_start(&mut self, r: &[u32; 16], flags: [bool; 4], s: &[u32; 32]) {
        let s32 = unsafe { std::slice::from_raw_parts_mut(self.state.as_mut_ptr() as *mut u32, 64) };
        s32[..16].copy_from_slice(r);
        let flag_off = if self.abi_version >= 4 { OFF_V4_STATE_FLAG_N as usize } else { 60usize };
        let fb = unsafe { std::slice::from_raw_parts_mut(self.state.as_mut_ptr() as *mut u8, 256) };
        for (j, &f) in flags.iter().enumerate() {
            fb[flag_off + j] = f as u8;
        }
        for (i, &v) in s.iter().enumerate() {
            self.set_s(i, v);
        }
        // No LDREX monitor from an earlier run: address, token, size and valid.
        let excl_buf = if self.abi_version >= 4 { &mut self.state } else { &mut self.guest };
        let excl = unsafe { std::slice::from_raw_parts_mut(excl_buf.as_mut_ptr() as *mut u8, 256) };
        excl[OFF_GUEST_EXCL_ADDR as usize..OFF_GUEST_EXCL_ADDR as usize + 14].fill(0);
    }
    /// s0-s15 after a run that differ from `want`, as text. FPSCR.NZCV is not
    /// compared: a fused `vcmp; vmrs APSR_nzcv` skips it when nothing reads it later.
    fn vfp_differences(&mut self, want: &Vfp) -> String {
        let got: Vec<u32> = (0..32).map(|i| self.s(i)).collect();
        let out: Vec<String> = (0..32)
            .filter(|&i| got[i] != want.s[i])
            .map(|i| format!("s{i} native {:#010x} reference {:#010x}", got[i], want.s[i]))
            .collect();
        out.join(", ")
    }
    fn s(&mut self, i: usize) -> u32 {
        self.guest_words()[(OFF_GUEST_VFP / 4) as usize + i]
    }
    fn set_s(&mut self, i: usize, v: u32) {
        self.guest_words()[(OFF_GUEST_VFP / 4) as usize + i] = v;
    }
    fn d(&mut self, i: usize) -> u64 {
        (self.s(2 * i) as u64) | ((self.s(2 * i + 1) as u64) << 32)
    }
    fn set_d(&mut self, i: usize, v: u64) {
        self.set_s(2 * i, v as u32);
        self.set_s(2 * i + 1, (v >> 32) as u32);
    }
}

// ---- the reference model (FPSCR.FZ=1, round to nearest) ----

fn rf32(x: f32) -> f32 {
    if x.is_subnormal() { 0.0 } else { x }
}
/// Rounded `r` of exact value `exact`: tiny before rounding (or denormal) is +0.
fn res32(r: f32, exact: f64) -> f32 {
    if r.is_finite() && (r.is_subnormal() || (exact != 0.0 && exact.abs() < f32::MIN_POSITIVE as f64)) {
        0.0
    } else {
        r
    }
}
fn ref_add(a: f32, b: f32) -> f32 {
    let (a, b) = (rf32(a), rf32(b));
    res32(a + b, a as f64 + b as f64)
}
fn ref_mul(a: f32, b: f32) -> f32 {
    let (a, b) = (rf32(a), rf32(b));
    res32(a * b, a as f64 * b as f64)
}
fn ref_div(a: f32, b: f32) -> f32 {
    let (a, b) = (rf32(a), rf32(b));
    res32(a / b, a as f64 / b as f64)
}

fn ref_sub(a: f32, b: f32) -> f32 {
    let (a, b) = (rf32(a), rf32(b));
    res32(a - b, a as f64 - b as f64)
}
fn rf64(x: f64) -> f64 {
    if x.is_subnormal() { 0.0 } else { x }
}
/// A binary64 result under the +0 model; `None` for a result that rounded to the
/// smallest normal (it may have been tiny before rounding: not modelled here).
fn res64(r: f64) -> Option<f64> {
    if r.is_finite() && r.is_subnormal() {
        Some(0.0)
    } else if r.abs() == f64::MIN_POSITIVE {
        None
    } else {
        Some(r)
    }
}

fn values32() -> Vec<u32> {
    let mut v: Vec<u32> = vec![
        0x0000_0000, 0x0000_0001, 0x0000_0002, 0x0040_0000, 0x007F_FFFF, 0x0080_0000, 0x0080_0001, 0x00C0_0000,
        0x0100_0000, 0x0180_0000, 0x1E3C_E508, 0x0DA2_4260, 0x3F00_0000, 0x3F80_0000, 0x3FC0_0000, 0x4040_0000,
        0x4B80_0000, 0x7F00_0000, 0x7F7F_FFFF, 0x7F80_0000, 0x7FC0_0000, 0x7F80_0001, 0x2000_0000, 0x1F80_0000,
    ];
    for i in 0..v.len() {
        v.push(v[i] | 0x8000_0000);
    }
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..48 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        v.push(state as u32);
        // small exponents: products and differences near the denormal range
        v.push(((state >> 32) as u32 & 0x80FF_FFFF) | (((state >> 40) as u32 % 40) << 23));
    }
    v
}

const FZ: u32 = 1 << 24;
const DN: u32 = 1 << 25;

struct Report {
    checked: usize,
    zeros: usize,
    slow: usize,
    bad: Vec<String>,
}

impl Report {
    fn new() -> Self {
        Report { checked: 0, zeros: 0, slow: 0, bad: Vec::new() }
    }
    fn check(&mut self, what: &str, fast: bool, got: u64, want: u64, zero_mask: u64) {
        if !fast {
            self.slow += 1;
            return;
        }
        self.checked += 1;
        if got & zero_mask == 0 {
            self.zeros += 1;
        }
        if got != want && self.bad.len() < 40 {
            self.bad.push(format!("{what}: native {got:#x}, reference {want:#x}"));
        }
    }
}

#[test]
fn translated_vfp_results_match_the_reference_model() {
    let _exclusive = exclusive();
    let ops32: [(u32, &str); 10] = [
        (0xEE30_0A81, "vadd"),
        (0xEE30_0AC1, "vsub"),
        (0xEE20_0A81, "vmul"),
        (0xEE20_0AC1, "vnmul"),
        (0xEE80_0A81, "vdiv"),
        (0xEEB1_0AE0, "vsqrt"),
        (0xEE00_0A81, "vmla"),
        (0xEE00_0AC1, "vmls"),
        (0xEE10_0AC1, "vnmla"),
        (0xEE10_0A81, "vnmls"),
    ];
    let extra: [(u32, &[u32]); 9] = [
        (0x0010_1000, &[0xEEF4_0A41]), // vcmp.f32 s1, s2
        (0x0010_1100, &[0xEEF4_0AC1]), // vcmpe.f32 s1, s2
        (0x0010_1200, &[0xEEBD_0AE0]), // vcvt.s32.f32 s0, s1
        (0x0010_1300, &[0xEEBC_0AE0]), // vcvt.u32.f32 s0, s1
        (0x0010_1400, &[0xEEB8_0AE0]), // vcvt.f32.s32 s0, s1
        (0x0010_1500, &[0xEEB8_0A60]), // vcvt.f32.u32 s0, s1
        (0x0010_1600, &[0xEEB7_0AC1]), // vcvt.f64.f32 d0, s2
        (0x0010_1700, &[0xEEB7_0BC1]), // vcvt.f32.f64 s0, d1
        (0x0010_1800, &[0xEE31_0B02]), // vadd.f64 d0, d1, d2
    ];
    let more64: [(u32, u32); 4] = [
        (0x0010_1900, 0xEE31_0B42), // vsub.f64 d0, d1, d2
        (0x0010_1A00, 0xEE21_0B02), // vmul.f64
        (0x0010_1B00, 0xEE81_0B02), // vdiv.f64
        (0x0010_1C00, 0xEEB1_0BC1), // vsqrt.f64 d0, d1
    ];
    let mut funcs: Vec<IrFunction> =
        ops32.iter().enumerate().map(|(i, &(raw, _))| leaf(0x0010_0000 + 0x100 * i as u32, &[raw])).collect();
    funcs.extend(extra.iter().map(|&(pc, ops)| leaf(pc, ops)));
    funcs.extend(more64.iter().map(|&(pc, raw)| leaf(pc, &[raw])));
    funcs.extend(ops32.iter().enumerate().map(|(i, &(raw, _))| looped(0x0011_0000 + 0x100 * i as u32, raw)));

    let vals = values32();
    let mut report = Report::new();
    for za_outline in [true, false] {
        let Some(mut m) = Machine::new(&funcs, za_outline) else {
            return;
        };
        for fpscr in [FZ, FZ | DN] {
            for (i, &(_, name), base) in ops32
                .iter()
                .enumerate()
                .flat_map(|(i, op)| [(i, op, 0x0010_0000u32), (i, op, 0x0011_0000u32)])
            {
                let entry = base + 0x100 * i as u32;
                for (ai, &a) in vals.iter().enumerate() {
                    for &b in vals.iter().skip(ai % 3).step_by(3) {
                        let d0 = vals[(ai * 7 + b as usize) % vals.len()];
                        m.set_s(0, d0);
                        m.set_s(1, a);
                        m.set_s(2, b);
                        m.set_r(0, 1); // the looped variants run their loop once
                        let fast = m.run(entry, fpscr);
                        let (fa, fb, fd) = (f32::from_bits(a), f32::from_bits(b), f32::from_bits(d0));
                        let want = match name {
                            "vadd" => ref_add(fa, fb),
                            "vsub" => ref_add(fa, -fb),
                            "vmul" => ref_mul(fa, fb),
                            "vnmul" => -ref_mul(fa, fb),
                            "vdiv" => ref_div(fa, fb),
                            "vsqrt" => rf32(fa).sqrt(),
                            "vmla" => ref_add(fd, ref_mul(fa, fb)),
                            "vmls" => ref_add(fd, -ref_mul(fa, fb)),
                            "vnmla" => ref_add(-fd, -ref_mul(fa, fb)),
                            _ => ref_add(-fd, ref_mul(fa, fb)), // vnmls
                        };
                        let got = m.s(0);
                        // NaNs never stay on the native path; flag one if it does.
                        let want_bits = if want.is_nan() { 0xFFFF_FFFF } else { want.to_bits() };
                        let what = format!("{name}@{entry:#x}(d={d0:#010x}, {a:#010x}, {b:#010x}) fpscr={fpscr:#x}");
                        report.check(&what, fast, got as u64, want_bits as u64, 0x7FFF_FFFF);
                    }
                }
            }
            for &a in &vals {
                for &b in vals.iter().step_by(2) {
                    let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
                    // VCMP/VCMPE: no operand flush in the reference; FPSCR.NZCV.
                    let nzcv = if fa.is_nan() || fb.is_nan() {
                        0x3
                    } else if fa == fb {
                        0x6
                    } else if fa < fb {
                        0x8
                    } else {
                        0x2
                    };
                    for pc in [0x0010_1000, 0x0010_1100] {
                        m.set_s(1, a);
                        m.set_s(2, b);
                        let fast = m.run(pc, fpscr);
                        let got = m.guest_words()[(OFF_GUEST_FPSCR / 4) as usize] >> 28;
                        report.check(&format!("vcmp@{pc:#x}({a:#010x}, {b:#010x})"), fast, got as u64, nzcv, u64::MAX);
                    }
                }
                let fa = f32::from_bits(a);
                let conv: [(u32, u32); 4] = [
                    (0x0010_1200, rf32(fa) as i32 as u32),
                    (0x0010_1300, rf32(fa) as u32),
                    (0x0010_1400, ((a as i32) as f32).to_bits()),
                    (0x0010_1500, (a as f32).to_bits()),
                ];
                for (pc, want) in conv {
                    m.set_s(1, a);
                    let fast = m.run(pc, fpscr);
                    let got = m.s(0);
                    report.check(&format!("vcvt@{pc:#x}({a:#010x})"), fast, got as u64, want as u64, u64::MAX);
                }
                m.set_s(2, a);
                let fast = m.run(0x0010_1600, fpscr);
                let want = if fa.is_nan() { u64::MAX } else { (rf32(fa) as f64).to_bits() };
                let got = m.d(0);
                report.check(&format!("vcvt.f64.f32({a:#010x})"), fast, got, want, 0x7FFF_FFFF_FFFF_FFFF);
            }
            // Binary64: VADD/VSUB/VMUL/VDIV/VSQRT and VCVT.F32.F64.
            let dvals: Vec<u64> = {
                let mut v: Vec<u64> = vec![
                    0, 1, 0x000F_FFFF_FFFF_FFFF, 0x0010_0000_0000_0000, 0x0010_0000_0000_0001, 0x0018_0000_0000_0000,
                    0x3FF0_0000_0000_0000, 0x4008_0000_0000_0000, 0x3800_0000_0000_0000, 0x3810_0000_0000_0000,
                    0x380F_FFFF_FFFF_FFFF, 0x47EF_FFFF_E000_0000, 0x47F0_0000_0000_0000, 0x7FF0_0000_0000_0000,
                    0x7FF8_0000_0000_0000, 0x2000_0000_0000_0000,
                ];
                for i in 0..v.len() {
                    v.push(v[i] | (1u64 << 63));
                }
                let mut st = 0x2545_F491_4F6C_DD1Du64;
                for _ in 0..24 {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    v.push(st);
                }
                v
            };
            let rf64 = |x: f64| if x.is_subnormal() { 0.0 } else { x };
            let res64 = |r: f64| if r.is_finite() && r.is_subnormal() { 0.0 } else { r };
            for &a in &dvals {
                for &b in &dvals {
                    let (fa, fb) = (rf64(f64::from_bits(a)), rf64(f64::from_bits(b)));
                    let cases: [(u32, f64); 5] = [
                        (0x0010_1800, fa + fb),
                        (0x0010_1900, fa - fb),
                        (0x0010_1A00, fa * fb),
                        (0x0010_1B00, fa / fb),
                        (0x0010_1C00, fa.sqrt()),
                    ];
                    for (pc, r) in cases {
                        m.set_d(1, a);
                        m.set_d(2, b);
                        let fast = m.run(pc, fpscr);
                        let r = res64(r);
                        // A result that rounded up to the smallest normal may be tiny before rounding.
                        if r.abs() == f64::MIN_POSITIVE {
                            continue;
                        }
                        let want = if r.is_nan() { u64::MAX } else { r.to_bits() };
                        let got = m.d(0);
                        report.check(&format!("f64@{pc:#x}({a:#018x}, {b:#018x})"), fast, got, want, 0x7FFF_FFFF_FFFF_FFFF);
                    }
                }
                m.set_d(1, a);
                let fast = m.run(0x0010_1700, fpscr);
                let fa = rf64(f64::from_bits(a));
                let r = fa as f32;
                let tiny = fa != 0.0 && fa.abs() < f32::MIN_POSITIVE as f64;
                let want = if r.is_nan() { u32::MAX } else if tiny || r.is_subnormal() { 0 } else { r.to_bits() };
                let got = m.s(0);
                report.check(&format!("vcvt.f32.f64({a:#018x})"), fast, got as u64, want as u64, 0x7FFF_FFFF);
            }
        }
    }
    eprintln!(
        "vfp_exec: {} native results checked ({} zeros), {} went to the runtime",
        report.checked, report.zeros, report.slow
    );
    assert!(report.bad.is_empty(), "native results differ from the reference:\n{}", report.bad.join("\n"));
    assert!(report.checked > 100_000 && report.zeros > 1_000, "too few native results checked");
}

// ---- ARM data processing (ARM ARM A5.1 shifter operands, A4 instructions) ----

/// The shifter operand and its carry out, for `raw` with registers `r` and carry in `c`.
fn shifter(raw: u32, r: &[u32; 16], c: bool) -> (u32, bool) {
    if raw & (1 << 25) != 0 {
        let rot = ((raw >> 8) & 0xF) * 2;
        let v = (raw & 0xFF).rotate_right(rot);
        return (v, if rot == 0 { c } else { v >> 31 != 0 });
    }
    let rm = r[(raw & 0xF) as usize];
    let kind = (raw >> 5) & 3;
    let bit = |n: u32| (rm >> n) & 1 != 0;
    if raw & (1 << 4) == 0 {
        let n = (raw >> 7) & 31;
        return match (kind, n) {
            (0, 0) => (rm, c),
            (0, n) => (rm << n, bit(32 - n)),
            (1, 0) => (0, bit(31)),
            (1, n) => (rm >> n, bit(n - 1)),
            (2, 0) => (if bit(31) { u32::MAX } else { 0 }, bit(31)),
            (2, n) => (((rm as i32) >> n) as u32, bit(n - 1)),
            (_, 0) => (((c as u32) << 31) | (rm >> 1), bit(0)), // RRX
            (_, n) => (rm.rotate_right(n), bit(n - 1)),
        };
    }
    let s = r[((raw >> 8) & 0xF) as usize] & 0xFF;
    match kind {
        0 => match s {
            0 => (rm, c),
            1..=31 => (rm << s, bit(32 - s)),
            32 => (0, bit(0)),
            _ => (0, false),
        },
        1 => match s {
            0 => (rm, c),
            1..=31 => (rm >> s, bit(s - 1)),
            32 => (0, bit(31)),
            _ => (0, false),
        },
        2 => match s {
            0 => (rm, c),
            1..=31 => (((rm as i32) >> s) as u32, bit(s - 1)),
            _ => (if bit(31) { u32::MAX } else { 0 }, bit(31)),
        },
        _ => {
            if s == 0 {
                (rm, c)
            } else if s & 31 == 0 {
                (rm, bit(31))
            } else {
                (rm.rotate_right(s & 31), bit((s & 31) - 1))
            }
        }
    }
}

fn add_with_carry(x: u32, y: u32, carry: bool) -> (u32, bool, bool) {
    let wide = x as u64 + y as u64 + carry as u64;
    let res = wide as u32;
    let v = ((x ^ res) & (y ^ res)) >> 31 != 0;
    (res, wide >> 32 != 0, v)
}

/// `(Rd written?, Rd, N, Z, C, V)` after the data-processing instruction `raw`.
fn data_processing(raw: u32, r: &[u32; 16], flags: [bool; 4]) -> (bool, u32, [bool; 4]) {
    let [n0, z0, c0, v0] = flags;
    let (op2, sc) = shifter(raw, r, c0);
    let rn = r[((raw >> 16) & 0xF) as usize];
    let opcode = (raw >> 21) & 0xF;
    let set = raw & (1 << 20) != 0;
    let (res, c, v) = match opcode {
        0 | 8 => (rn & op2, sc, v0),
        1 | 9 => (rn ^ op2, sc, v0),
        2 | 10 => add_with_carry(rn, !op2, true),
        3 => add_with_carry(op2, !rn, true),
        4 | 11 => add_with_carry(rn, op2, false),
        5 => add_with_carry(rn, op2, c0),
        6 => add_with_carry(rn, !op2, c0),
        7 => add_with_carry(op2, !rn, c0),
        12 => (rn | op2, sc, v0),
        13 => (op2, sc, v0),
        14 => (rn & !op2, sc, v0),
        _ => (!op2, sc, v0),
    };
    let writes = !(8..=11).contains(&opcode);
    let flags = if set { [res >> 31 != 0, res == 0, c, v] } else { [n0, z0, c0, v0] };
    (writes, res, flags)
}

#[test]
fn translated_data_processing_matches_the_arm_pseudocode() {
    let _exclusive = exclusive();
    // dp r0, r2, <op2 with r3 / r12>; then r1 = Z | N<<1 | C<<2 | V<<3 from the flags.
    let capture: [u32; 5] = [0xE3A0_1000, 0x0381_1001, 0x4381_1002, 0x2381_1004, 0x6381_1008];
    let mut forms: Vec<u32> = Vec::new();
    for rot_imm in [0x000u32, 0x0FF, 0x480, 0x4FF, 0xF01, 0x2C3] {
        forms.push((1 << 25) | rot_imm);
    }
    for kind in 0..4u32 {
        for n in [0u32, 1, 4, 15, 31] {
            forms.push((n << 7) | (kind << 5) | 3); // Rm = r3
        }
        forms.push((12 << 8) | (kind << 5) | (1 << 4) | 3); // shift by r12
    }
    let mut funcs = Vec::new();
    let mut cases: Vec<(u32, u32)> = Vec::new(); // (entry, raw)
    for opcode in 0..16u32 {
        for set in [false, true] {
            if (8..=11).contains(&opcode) && !set {
                continue;
            }
            for &form in &forms {
                let raw = 0xE000_0000 | (opcode << 21) | ((set as u32) << 20) | (2 << 16) | form;
                let entry = 0x0020_0000 + 0x40 * cases.len() as u32;
                let mut ops = vec![raw];
                ops.extend_from_slice(&capture);
                funcs.push(leaf(entry, &ops));
                cases.push((entry, raw));
            }
        }
    }
    let Some(mut m) = Machine::new(&funcs, true) else {
        return;
    };
    let mut state = 0x1234_5678_9ABC_DEF1u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let interesting = [0u32, 1, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF, 0x8000_0001, 31, 32, 33, 0x100, 0x120];
    let (mut checked, mut bad) = (0usize, Vec::<String>::new());
    let mut failing: BTreeMap<u32, usize> = BTreeMap::new();
    for &(entry, raw) in &cases {
        for k in 0..160u32 {
            let x = next();
            let pick = |v: u64, i: u32| if v % 5 == 0 { interesting[(i as usize + v as usize) % interesting.len()] } else { v as u32 };
            let mut r = [0u32; 16];
            r[0] = 0xDEAD_BEEF;
            r[2] = pick(x, k);
            r[3] = pick(x >> 13, k + 3);
            r[12] = if k % 3 == 0 { (x >> 40) as u32 & 0x3F } else { pick(x >> 27, k + 7) };
            let flags = [x & 1 != 0, x & 2 != 0, x & 4 != 0, x & 8 != 0];
            {
                let st = unsafe { std::slice::from_raw_parts_mut(m.state.as_mut_ptr() as *mut u32, 64) };
                st[..16].copy_from_slice(&r);
                let fb = unsafe { std::slice::from_raw_parts_mut(m.state.as_mut_ptr() as *mut u8, 256) };
                for (i, &f) in flags.iter().enumerate() {
                    fb[60 + i] = f as u8;
                }
            }
            m.run(entry, FZ);
            let st = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 64) };
            let (writes, res, f) = data_processing(raw, &r, flags);
            let want_r0 = if writes { res } else { r[0] };
            let want_r1 = (f[1] as u32) | ((f[0] as u32) << 1) | ((f[2] as u32) << 2) | ((f[3] as u32) << 3);
            checked += 1;
            if st[0] != want_r0 || st[1] != want_r1 {
                *failing.entry(raw).or_insert(0usize) += 1;
            }
            if (st[0] != want_r0 || st[1] != want_r1) && bad.iter().filter(|b| b.starts_with(&format!("{raw:#010x}"))).count() < 2 {
                bad.push(format!(
                    "{raw:#010x} r2={:#x} r3={:#x} r12={:#x} nzcv_in={:?}: native r0={:#x} flags={:#x}, reference r0={want_r0:#x} flags={want_r1:#x}",
                    r[2], r[3], r[12], flags, st[0], st[1]
                ));
            }
        }
    }
    eprintln!("exec_tests: {checked} data-processing results checked over {} encodings", cases.len());
    for (raw, n) in &failing {
        eprintln!("exec_tests: {raw:#010x} differs in {n} of 160 cases");
    }
    assert!(bad.is_empty(), "native data processing differs from the ARM pseudocode:\n{}", bad.join("\n"));
}

// ---- ARMv6 multiplies and media instructions ----

fn h(v: u32, top: bool) -> i32 {
    (if top { v >> 16 } else { v }) as u16 as i16 as i32
}
fn sat(v: i64, bits: u32) -> u32 {
    let (lo, hi) = (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1);
    v.clamp(lo, hi) as i32 as u32
}
fn usat(v: i64, bits: u32) -> u32 {
    v.clamp(0, (1i64 << bits) - 1) as u32
}
/// Per halfword: `f(a_half, b_half)` (signed or unsigned as `signed`) packed back.
fn lanes16(a: u32, b: u32, signed: bool, f: impl Fn(i64, i64) -> i64) -> (u32, u32) {
    let mut out = 0u32;
    let mut ge = 0u32;
    for (i, sh) in [0u32, 16].iter().enumerate() {
        let (x, y) = if signed {
            (((a >> sh) as u16 as i16) as i64, ((b >> sh) as u16 as i16) as i64)
        } else {
            (((a >> sh) & 0xFFFF) as i64, ((b >> sh) & 0xFFFF) as i64)
        };
        let r = f(x, y);
        out |= ((r as u32) & 0xFFFF) << sh;
        let set = if signed { r >= 0 } else { r >= 0x1_0000 || r < 0 };
        if set {
            ge |= 0xFFFF << (16 * i as u32);
        }
    }
    (out, ge)
}
fn lanes8(a: u32, b: u32, f: impl Fn(i64, i64) -> i64, ge_rule: impl Fn(i64) -> bool) -> (u32, u32) {
    let (mut out, mut ge) = (0u32, 0u32);
    for i in 0..4u32 {
        let (x, y) = (((a >> (8 * i)) & 0xFF) as i64, ((b >> (8 * i)) & 0xFF) as i64);
        let r = f(x, y);
        out |= ((r as u32) & 0xFF) << (8 * i);
        if ge_rule(r) {
            ge |= 0xFF << (8 * i);
        }
    }
    (out, ge)
}

/// Every ARMv6 parallel add/subtract form (S, Q, SH, U, UQ, UH by ADD16, ASX, SAX, SUB16,
/// ADD8, SUB8), Rd also the same as Rn or Rm: the native result and, for the S and U forms,
/// the GE bits in the preserved CPSR. Only SEL reads GE, and SEL runs in the runtime, so the
/// media test above never saw them.
#[test]
fn translated_parallel_add_subtract_match_the_arm_pseudocode() {
    let _exclusive = exclusive();
    let mut ops = Vec::new();
    for op1 in [1u32, 2, 3, 5, 6, 7] {
        for op2 in [0u32, 1, 2, 3, 4, 7] {
            for (rd, rn, rm) in [(0u32, 2u32, 3u32), (2, 2, 3), (3, 2, 3), (0, 2, 2)] {
                ops.push(0xE600_0F10 | (op1 << 20) | (rn << 16) | (rd << 12) | (op2 << 5) | rm);
            }
        }
    }
    let funcs: Vec<IrFunction> =
        ops.iter().enumerate().map(|(i, &raw)| leaf(0x0030_0000 + 0x80 * i as u32, &[raw])).collect();
    let Some(mut m) = Machine::new(&funcs, true) else {
        return;
    };
    let mut st = 0x5EED_0A11_D00D_F00Du64;
    let mut next = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let edges = [0u32, 1, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF, 0x7FFF_8000, 0x8000_7FFF, 0xFFFF_FFFF, 0x7F80_FF01];
    let (mut checked, mut bad) = (0usize, Vec::<String>::new());
    let mut runtime: BTreeSet<u32> = BTreeSet::new();
    for (i, &raw) in ops.iter().enumerate() {
        let entry = 0x0030_0000 + 0x80 * i as u32;
        let (rd, rn, rm) = (((raw >> 12) & 0xF) as usize, ((raw >> 16) & 0xF) as usize, (raw & 0xF) as usize);
        for k in 0..200u32 {
            let x = next();
            let mut r = [0u32; 8];
            for (j, v) in r.iter_mut().enumerate() {
                let y = x.rotate_left(11 * j as u32);
                *v = if y % 3 == 0 { edges[(y >> 8) as usize % edges.len()] } else { y as u32 };
            }
            let ge_in = ((x >> 40) & 0xF) as u32;
            {
                let s32 = unsafe { std::slice::from_raw_parts_mut(m.state.as_mut_ptr() as *mut u32, 64) };
                s32[..16].fill(0);
                s32[..8].copy_from_slice(&r);
                s32[18] = ge_in << 16;
            }
            let misc_before = MISC_CALLS.load(Ordering::Relaxed);
            m.run(entry, FZ);
            if MISC_CALLS.load(Ordering::Relaxed) != misc_before {
                runtime.insert(raw);
                continue;
            }
            let s32 = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 64) };
            let got: [u32; 8] = s32[..8].try_into().unwrap();
            let got_ge = (s32[18] >> 16) & 0xF;
            let (res, ge) = parallel_add_sub(raw, r[rn], r[rm]).unwrap();
            let mut want = r;
            want[rd] = res;
            let want_ge = ge.unwrap_or(ge_in);
            checked += 1;
            if (got != want || got_ge != want_ge) && bad.len() < 8 {
                bad.push(format!(
                    "{raw:08x} (case {k}) in {r:08x?} ge {ge_in:x}: native {got:08x?} ge {got_ge:x}, reference {want:08x?} ge {want_ge:x}"
                ));
            }
        }
    }
    eprintln!("exec_tests: {checked} parallel add/subtract results checked over {} instructions", ops.len());
    assert!(bad.is_empty(), "native parallel add/subtract differs from the ARM pseudocode:\n{}", bad.join("\n"));
    // The emitter translates all but the S and U byte forms (SADD8, SSUB8, UADD8, USUB8).
    let native: Vec<u32> = ops
        .iter()
        .copied()
        .filter(|raw| !(matches!((raw >> 20) & 7, 1 | 5) && matches!((raw >> 5) & 7, 4 | 7)))
        .filter(|raw| runtime.contains(raw))
        .collect();
    assert!(native.is_empty(), "left to the runtime: {native:08x?}");
}

#[test]
fn translated_multiply_and_media_match_the_arm_pseudocode() {
    let _exclusive = exclusive();
    // Inputs r0..r7 (r5 = all ones, r6 = 0 for SEL); every case returns the expected r0..r7.
    type Model = fn(&[u32; 8]) -> [u32; 8];
    const SEL: u32 = 0xE685_1FB6; // sel r1, r5, r6: r1 = the GE mask as bytes
    const FLAGS: [u32; 5] = [0xE3A0_7000, 0x0387_7001, 0x4387_7002, 0x2387_7004, 0x6387_7008]; // r7 = Z|N<<1|C<<2|V<<3
    fn with(r: &[u32; 8], f: impl FnOnce(&mut [u32; 8])) -> [u32; 8] {
        let mut o = *r;
        f(&mut o);
        o
    }
    fn nz_flags(r: &[u32; 8], n: bool, z: bool) -> u32 {
        // r7 holds the incoming C and V (bits 2, 3) for the model: see the loop below.
        (z as u32) | ((n as u32) << 1) | (r[7] & 0xC)
    }
    let cases: Vec<(&str, Vec<u32>, Model)> = vec![
        ("mul", vec![0xE000_0493], |r| with(r, |o| o[0] = r[3].wrapping_mul(r[4]))),
        ("muls", [&[0xE010_0493u32][..], &FLAGS].concat(), |r| {
            with(r, |o| {
                o[0] = r[3].wrapping_mul(r[4]);
                o[7] = nz_flags(r, o[0] >> 31 != 0, o[0] == 0);
            })
        }),
        ("mla", vec![0xE020_2493], |r| with(r, |o| o[0] = r[3].wrapping_mul(r[4]).wrapping_add(r[2]))),
        ("umull", vec![0xE081_0493], |r| {
            with(r, |o| {
                let p = r[3] as u64 * r[4] as u64;
                (o[0], o[1]) = (p as u32, (p >> 32) as u32);
            })
        }),
        ("umlal", vec![0xE0A1_0493], |r| {
            with(r, |o| {
                let p = (r[3] as u64 * r[4] as u64).wrapping_add(((r[1] as u64) << 32) | r[0] as u64);
                (o[0], o[1]) = (p as u32, (p >> 32) as u32);
            })
        }),
        ("smull", vec![0xE0C1_0493], |r| {
            with(r, |o| {
                let p = (r[3] as i32 as i64 * r[4] as i32 as i64) as u64;
                (o[0], o[1]) = (p as u32, (p >> 32) as u32);
            })
        }),
        ("smlals", [&[0xE0F1_0493u32][..], &FLAGS].concat(), |r| {
            with(r, |o| {
                let acc = ((r[1] as u64) << 32) | r[0] as u64;
                let p = ((r[3] as i32 as i64 * r[4] as i32 as i64) as u64).wrapping_add(acc);
                (o[0], o[1]) = (p as u32, (p >> 32) as u32);
                o[7] = nz_flags(r, p >> 63 != 0, p == 0);
            })
        }),
        ("smulbb", vec![0xE160_0483], |r| with(r, |o| o[0] = (h(r[3], false) * h(r[4], false)) as u32)),
        ("smultb", vec![0xE160_04A3], |r| with(r, |o| o[0] = (h(r[3], true) * h(r[4], false)) as u32)),
        ("smulbt", vec![0xE160_04C3], |r| with(r, |o| o[0] = (h(r[3], false) * h(r[4], true)) as u32)),
        ("smultt", vec![0xE160_04E3], |r| with(r, |o| o[0] = (h(r[3], true) * h(r[4], true)) as u32)),
        ("smlabb", vec![0xE100_2483], |r| {
            with(r, |o| o[0] = ((h(r[3], false) * h(r[4], false)) as u32).wrapping_add(r[2]))
        }),
        ("smlatt", vec![0xE100_24E3], |r| {
            with(r, |o| o[0] = ((h(r[3], true) * h(r[4], true)) as u32).wrapping_add(r[2]))
        }),
        ("smulwb", vec![0xE120_04A3], |r| {
            with(r, |o| o[0] = ((r[3] as i32 as i64 * h(r[4], false) as i64) >> 16) as u32)
        }),
        ("smulwt", vec![0xE120_04E3], |r| {
            with(r, |o| o[0] = ((r[3] as i32 as i64 * h(r[4], true) as i64) >> 16) as u32)
        }),
        ("smlawb", vec![0xE120_2483], |r| {
            with(r, |o| o[0] = (((r[3] as i32 as i64 * h(r[4], false) as i64) >> 16) as u32).wrapping_add(r[2]))
        }),
        ("clz", vec![0xE16F_0F13], |r| with(r, |o| o[0] = r[3].leading_zeros())),
        ("sxtb", vec![0xE6AF_0073], |r| with(r, |o| o[0] = r[3] as u8 as i8 as i32 as u32)),
        ("sxtb ror8", vec![0xE6AF_0473], |r| with(r, |o| o[0] = r[3].rotate_right(8) as u8 as i8 as i32 as u32)),
        ("sxth ror16", vec![0xE6BF_0873], |r| with(r, |o| o[0] = r[3].rotate_right(16) as u16 as i16 as i32 as u32)),
        ("uxtb ror24", vec![0xE6EF_0C73], |r| with(r, |o| o[0] = r[3].rotate_right(24) & 0xFF)),
        ("uxth", vec![0xE6FF_0073], |r| with(r, |o| o[0] = r[3] & 0xFFFF)),
        ("sxtab ror8", vec![0xE6A2_0473], |r| {
            with(r, |o| o[0] = r[2].wrapping_add(r[3].rotate_right(8) as u8 as i8 as i32 as u32))
        }),
        ("uxtah", vec![0xE6F2_0073], |r| with(r, |o| o[0] = r[2].wrapping_add(r[3] & 0xFFFF))),
        ("uxtb16 ror8", vec![0xE6CF_0473], |r| with(r, |o| o[0] = r[3].rotate_right(8) & 0x00FF_00FF)),
        ("sxtb16", vec![0xE68F_0073], |r| {
            with(r, |o| {
                o[0] = (r[3] as u8 as i8 as i16 as u16 as u32) | (((r[3] >> 16) as u8 as i8 as i16 as u16 as u32) << 16)
            })
        }),
        ("rev", vec![0xE6BF_0F33], |r| with(r, |o| o[0] = r[3].swap_bytes())),
        ("rev16", vec![0xE6BF_0FB3], |r| with(r, |o| o[0] = ((r[3] & 0x00FF_00FF) << 8) | ((r[3] >> 8) & 0x00FF_00FF))),
        ("revsh", vec![0xE6FF_0FB3], |r| {
            with(r, |o| o[0] = ((((r[3] & 0xFF) << 8) | ((r[3] >> 8) & 0xFF)) as u16 as i16 as i32) as u32)
        }),
        ("pkhbt lsl8", vec![0xE682_0413], |r| with(r, |o| o[0] = (r[2] & 0xFFFF) | ((r[3] << 8) & 0xFFFF_0000))),
        ("pkhtb asr16", vec![0xE682_0853], |r| {
            with(r, |o| o[0] = (r[2] & 0xFFFF_0000) | (((r[3] as i32) >> 16) as u32 & 0xFFFF))
        }),
        ("pkhtb asr32", vec![0xE682_0053], |r| {
            with(r, |o| o[0] = (r[2] & 0xFFFF_0000) | (((r[3] as i32) >> 31) as u32 & 0xFFFF))
        }),
        ("ssat 8", vec![0xE6A7_0013], |r| with(r, |o| o[0] = sat(r[3] as i32 as i64, 8))),
        ("ssat 16 asr4", vec![0xE6AF_0253], |r| with(r, |o| o[0] = sat((r[3] as i32 >> 4) as i64, 16))),
        ("usat 8", vec![0xE6E8_0013], |r| with(r, |o| o[0] = usat(r[3] as i32 as i64, 8))),
        ("usat 15 lsl2", vec![0xE6EF_0113], |r| with(r, |o| o[0] = usat((r[3] << 2) as i32 as i64, 15))),
        ("sadd16", vec![0xE612_0F13, SEL], |r| {
            with(r, |o| (o[0], o[1]) = lanes16(r[2], r[3], true, |x, y| x + y))
        }),
        ("ssub16", vec![0xE612_0F73, SEL], |r| {
            with(r, |o| (o[0], o[1]) = lanes16(r[2], r[3], true, |x, y| x - y))
        }),
        ("qadd16", vec![0xE622_0F13], |r| {
            with(r, |o| o[0] = lanes16(r[2], r[3], true, |x, y| (x + y).clamp(-32768, 32767)).0)
        }),
        ("qsub16", vec![0xE622_0F73], |r| {
            with(r, |o| o[0] = lanes16(r[2], r[3], true, |x, y| (x - y).clamp(-32768, 32767)).0)
        }),
        ("shadd16", vec![0xE632_0F13], |r| with(r, |o| o[0] = lanes16(r[2], r[3], true, |x, y| (x + y) >> 1).0)),
        ("qasx", vec![0xE622_0F33], |r| {
            with(r, |o| {
                let (alo, ahi, blo, bhi) = (h(r[2], false) as i64, h(r[2], true) as i64, h(r[3], false) as i64, h(r[3], true) as i64);
                let lo = (alo - bhi).clamp(-32768, 32767) as u32 & 0xFFFF;
                let hi = (ahi + blo).clamp(-32768, 32767) as u32 & 0xFFFF;
                o[0] = lo | (hi << 16);
            })
        }),
        ("uadd8", vec![0xE652_0F93, SEL], |r| {
            with(r, |o| (o[0], o[1]) = lanes8(r[2], r[3], |x, y| x + y, |s| s >= 0x100))
        }),
        ("usub8", vec![0xE652_0FF3, SEL], |r| {
            with(r, |o| (o[0], o[1]) = lanes8(r[2], r[3], |x, y| x - y, |s| s >= 0))
        }),
        ("uhadd8", vec![0xE672_0F93], |r| with(r, |o| o[0] = lanes8(r[2], r[3], |x, y| (x + y) >> 1, |_| false).0)),
        ("smlad", vec![0xE700_2413], |r| {
            with(r, |o| {
                let p = h(r[3], false) as i64 * h(r[4], false) as i64 + h(r[3], true) as i64 * h(r[4], true) as i64;
                o[0] = (p as u32).wrapping_add(r[2]);
            })
        }),
        ("smuad", vec![0xE700_F413], |r| {
            with(r, |o| {
                o[0] = (h(r[3], false) as i64 * h(r[4], false) as i64 + h(r[3], true) as i64 * h(r[4], true) as i64) as u32
            })
        }),
        ("smusd", vec![0xE700_F453], |r| {
            with(r, |o| {
                o[0] = (h(r[3], false) as i64 * h(r[4], false) as i64 - h(r[3], true) as i64 * h(r[4], true) as i64) as u32
            })
        }),
        ("qadd", vec![0xE102_0053], |r| with(r, |o| o[0] = sat(r[3] as i32 as i64 + r[2] as i32 as i64, 32))),
        // SMMUL / SMMLA / SMMLS and USAD8 / USADA8 (once compiled as loads: a media-space
        // instruction that the emitter did not name fell through to emit_single_memory).
        ("smmul", vec![0xE750_F413], |r| with(r, |o| o[0] = ((r[3] as i32 as i64 * r[4] as i32 as i64) >> 32) as u32)),
        ("smmulr", vec![0xE750_F433], |r| {
            with(r, |o| o[0] = ((r[3] as i32 as i64 * r[4] as i32 as i64 + 0x8000_0000) >> 32) as u32)
        }),
        ("smmla", vec![0xE750_2413], |r| {
            with(r, |o| o[0] = (((r[2] as i64) << 32).wrapping_add(r[3] as i32 as i64 * r[4] as i32 as i64) >> 32) as u32)
        }),
        ("smmlsr", vec![0xE750_24F3], |r| {
            with(r, |o| {
                let x = ((r[2] as i64) << 32).wrapping_sub(r[3] as i32 as i64 * r[4] as i32 as i64).wrapping_add(0x8000_0000);
                o[0] = (x >> 32) as u32
            })
        }),
        ("usad8", vec![0xE780_F413], |r| {
            with(r, |o| o[0] = (0..4).map(|i| ((r[3] >> (8 * i)) as u8).abs_diff((r[4] >> (8 * i)) as u8) as u32).sum())
        }),
        ("usada8", vec![0xE780_2413], |r| {
            with(r, |o| {
                let sum: u32 = (0..4).map(|i| ((r[3] >> (8 * i)) as u8).abs_diff((r[4] >> (8 * i)) as u8) as u32).sum();
                o[0] = sum.wrapping_add(r[2])
            })
        }),
        ("qsub", vec![0xE122_0053], |r| with(r, |o| o[0] = sat(r[3] as i32 as i64 - r[2] as i32 as i64, 32))),
    ];
    let funcs: Vec<IrFunction> =
        cases.iter().enumerate().map(|(i, (_, ops, _))| leaf(0x0030_0000 + 0x80 * i as u32, ops)).collect();
    let Some(mut m) = Machine::new(&funcs, true) else {
        return;
    };
    let mut st = 0xC0FF_EE12_3456_789Bu64;
    let mut next = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let edges = [0u32, 1, 0x7FFF, 0x8000, 0xFFFF, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF, 0x0080_0080, 0x7F7F_8080, 0xFF00_FF00];
    let (mut checked, mut bad) = (0usize, Vec::<String>::new());
    let mut runtime: BTreeSet<&str> = BTreeSet::new();
    for (i, (name, _, model)) in cases.iter().enumerate() {
        let entry = 0x0030_0000 + 0x80 * i as u32;
        for k in 0..400u32 {
            let x = next();
            let mut r = [0u32; 8];
            for (j, v) in r.iter_mut().enumerate() {
                let y = x.rotate_left(9 * j as u32);
                *v = if y % 4 == 0 { edges[(y >> 8) as usize % edges.len()] } else { y as u32 };
            }
            r[5] = u32::MAX;
            r[6] = 0;
            let flags = [x & 1 != 0, x & 2 != 0, x & 4 != 0, x & 8 != 0];
            r[7] = ((flags[2] as u32) << 2) | ((flags[3] as u32) << 3); // incoming C, V for the model
            let mut full = [0u32; 16];
            full[..8].copy_from_slice(&r);
            {
                let s32 = unsafe { std::slice::from_raw_parts_mut(m.state.as_mut_ptr() as *mut u32, 64) };
                s32[..16].copy_from_slice(&full);
                let fb = unsafe { std::slice::from_raw_parts_mut(m.state.as_mut_ptr() as *mut u8, 256) };
                for (j, &f) in flags.iter().enumerate() {
                    fb[60 + j] = f as u8;
                }
            }
            let misc_before = MISC_CALLS.load(Ordering::Relaxed);
            m.run(entry, FZ);
            if MISC_CALLS.load(Ordering::Relaxed) != misc_before {
                runtime.insert(*name);
                continue;
            }
            let got: [u32; 8] = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 8) }.try_into().unwrap();
            let want = model(&r);
            checked += 1;
            if got != want && bad.iter().filter(|b| b.starts_with(name)).count() < 3 {
                bad.push(format!("{name} (case {k}) in {r:08x?}: native {got:08x?}, reference {want:08x?}"));
            }
        }
    }
    eprintln!("exec_tests: {checked} multiply/media results checked over {} instructions", cases.len());
    if !runtime.is_empty() {
        eprintln!("exec_tests: left to the runtime (not checked): {runtime:?}");
    }
    assert!(bad.is_empty(), "native multiply/media results differ from the ARM pseudocode:\n{}", bad.join("\n"));
    // These run natively; the old emitter compiled them as loads (whose addresses left the region).
    for name in ["smmul", "smmulr", "smmla", "smmlsr", "usad8", "usada8"] {
        assert!(!runtime.contains(name), "{name} did not run natively");
    }
}

// ---- loads and stores (ARM ARM addressing modes 2, 3 and 4) ----

struct Guest<'a> {
    base: u32,
    bytes: &'a mut [u8],
    /// Accesses at or above this address are refused unless `stack_ok` (sp-based).
    stack_from: u32,
    stack_ok: bool,
    /// Read-only bytes at `PROGRAM_BASE` (the program, for PC-relative literals).
    code: &'a [u8],
    /// Stores so far, and the LDREX monitor: address, size and the store count it saw. As the
    /// translator and the runtime do, any store in between makes the STREX fail.
    stores: u64,
    exclusive: Option<(u32, u32, u64)>,
    /// A store hit the read-only program (a pc-derived base, ADR or MOV from pc): the native
    /// code faults there, so the run is outside the model.
    stored_to_code: bool,
}
impl<'a> Guest<'a> {
    fn new(base: u32, bytes: &'a mut [u8]) -> Self {
        Guest { base, bytes, stack_from: u32::MAX, stack_ok: true, code: &[], stores: 0, exclusive: None, stored_to_code: false }
    }
    fn in_code(&self, a: u32, n: u32) -> bool {
        a >= PROGRAM_BASE && (a as u64 + n as u64) <= PROGRAM_BASE as u64 + self.code.len() as u64
    }
    fn inside(&self, a: u32, n: u32) -> bool {
        let end = a as u64 + n as u64;
        self.in_code(a, n)
            || (a >= self.base
                && end <= self.base as u64 + self.bytes.len() as u64
                && (self.stack_ok || end <= self.stack_from as u64))
    }
    fn read(&self, a: u32, n: u32) -> u32 {
        if self.in_code(a, n) {
            return (0..n).fold(0u32, |v, i| v | (self.code[(a - PROGRAM_BASE + i) as usize] as u32) << (8 * i));
        }
        (0..n).fold(0u32, |v, i| v | (self.bytes[(a - self.base + i) as usize] as u32) << (8 * i))
    }
    fn write(&mut self, a: u32, n: u32, v: u32) {
        self.stores += 1;
        if a < self.base || (a - self.base) as u64 + n as u64 > self.bytes.len() as u64 {
            self.stored_to_code = true;
            return;
        }
        for i in 0..n {
            self.bytes[(a - self.base + i) as usize] = (v >> (8 * i)) as u8;
        }
    }
}

/// Applies the load/store `raw` to `r` and `mem`; `None` when an access leaves
/// the region or breaks the alignment the instruction needs (case skipped).
fn load_store(raw: u32, r: &mut [u32; 16], mem: &mut Guest, carry: bool) -> Option<()> {
    let rn = ((raw >> 16) & 0xF) as usize;
    let rd = ((raw >> 12) & 0xF) as usize;
    let (p, u, w, l) = (raw >> 24 & 1 != 0, raw >> 23 & 1 != 0, raw >> 21 & 1 != 0, raw >> 20 & 1 != 0);
    if raw & 0x0E00_0000 == 0x0800_0000 {
        // LDM / STM
        let list = raw & 0xFFFF;
        let n = list.count_ones();
        let start = match (p, u) {
            (false, true) => r[rn],
            (true, true) => r[rn].wrapping_add(4),
            (false, false) => r[rn].wrapping_sub(4 * n).wrapping_add(4),
            (true, false) => r[rn].wrapping_sub(4 * n),
        };
        if start & 3 != 0 || !mem.inside(start, 4 * n) {
            return None;
        }
        let mut a = start;
        let before = *r;
        for i in 0..16 {
            if list & (1 << i) != 0 {
                if l { r[i] = mem.read(a, 4) } else { mem.write(a, 4, before[i]) }
                a += 4;
            }
        }
        if w {
            r[rn] = if u { before[rn].wrapping_add(4 * n) } else { before[rn].wrapping_sub(4 * n) };
        }
        return Some(());
    }
    let mode3 = raw & 0x0E00_0090 == 0x0000_0090;
    let off = if mode3 {
        if raw & (1 << 22) != 0 { ((raw >> 4) & 0xF0) | (raw & 0xF) } else { r[(raw & 0xF) as usize] }
    } else if raw & (1 << 25) == 0 {
        raw & 0xFFF
    } else {
        shifter(raw & 0xFEF, r, carry).0 // shift_imm, type, Rm (bit 4 clear); RRX reads C
    };
    let indexed = if u { r[rn].wrapping_add(off) } else { r[rn].wrapping_sub(off) };
    let a = if p { indexed } else { r[rn] };
    let (size, signed, store, pair) = if mode3 {
        match (l, (raw >> 5) & 3) {
            (true, 1) => (2, false, false, false),  // LDRH
            (true, 2) => (1, true, false, false),   // LDRSB
            (true, 3) => (2, true, false, false),   // LDRSH
            (false, 1) => (2, false, true, false),  // STRH
            (false, 2) => (4, false, false, true),  // LDRD
            _ => (4, false, true, true),            // STRD
        }
    } else {
        (if raw & (1 << 22) != 0 { 1 } else { 4 }, false, !l, false)
    };
    let span = if pair { 8 } else { size };
    if !mem.inside(a, span) || (pair && a & 3 != 0) {
        return None;
    }
    let old = *r;
    if store {
        mem.write(a, size, old[rd]);
        if pair {
            mem.write(a + 4, 4, old[rd + 1]);
        }
    } else {
        let v = mem.read(a, size);
        r[rd] = match (size, signed) {
            (1, true) => v as u8 as i8 as i32 as u32,
            (2, true) => v as u16 as i16 as i32 as u32,
            _ => v,
        };
        if pair {
            r[rd + 1] = mem.read(a + 4, 4);
        }
    }
    if !p || w {
        r[rn] = indexed;
    }
    Some(())
}

#[test]
fn translated_loads_and_stores_match_the_arm_pseudocode() {
    let _exclusive = exclusive();
    const GUEST: u32 = 0x0810_0000;
    let mut forms: Vec<u32> = Vec::new();
    // Mode 2: LDR/STR/LDRB/STRB r0, [r2, ...], offset / pre-indexed / post-indexed.
    for (p, w) in [(1u32, 0u32), (1, 1), (0, 0)] {
        for u in 0..2u32 {
            for (l, b) in [(1u32, 0u32), (1, 1), (0, 0), (0, 1)] {
                let head = 0xE400_0000 | (p << 24) | (u << 23) | (b << 22) | (w << 21) | (l << 20) | (2 << 16);
                forms.push(head | 0x024); // #0x24
                forms.push(head | 0x7FD); // #0x7fd
                // (3, 0) is RRX: the address reads the guest carry.
                for (kind, n) in [(0u32, 2u32), (0, 0), (1, 1), (2, 4), (3, 8), (3, 0)] {
                    forms.push(head | (1 << 25) | (n << 7) | (kind << 5) | 3); // r3, <shift>
                }
            }
        }
    }
    // Mode 3: LDRH / LDRSB / LDRSH / STRH / LDRD / STRD r0, [r2, ...].
    for (p, w) in [(1u32, 0u32), (1, 1), (0, 0)] {
        for u in 0..2u32 {
            for (l, sh) in [(1u32, 1u32), (1, 2), (1, 3), (0, 1), (0, 2), (0, 3)] {
                let head = 0xE000_0090 | (p << 24) | (u << 23) | (w << 21) | (l << 20) | (2 << 16) | (sh << 5);
                forms.push(head | (1 << 22) | 0x308); // #0x38
                forms.push(head | (1 << 22));         // #0
                forms.push(head | 3);                 // r3
            }
        }
    }
    // Mode 4: LDM/STM r2{!}, lists without r2.
    for (p, u) in [(0u32, 1u32), (1, 1), (0, 0), (1, 0)] {
        for w in 0..2u32 {
            for l in 0..2u32 {
                for list in [0x0003u32, 0x00B1, 0x0002, 0x00FB] {
                    forms.push(0xE800_0000 | (p << 24) | (u << 23) | (w << 21) | (l << 20) | (2 << 16) | list);
                }
            }
        }
    }
    let funcs: Vec<IrFunction> =
        forms.iter().enumerate().map(|(i, &raw)| leaf(0x0040_0000 + 0x10 * i as u32, &[raw])).collect();
    let Some(mut m) = Machine::new(&funcs, true) else {
        return;
    };
    let mut host = vec![0u8; 0x8000];
    let mut pages = Vec::new();
    m.map_region(GUEST, &mut host, &mut pages);
    let mut st = 0x5EED_1234_ABCD_9876u64;
    let mut next = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let (mut checked, mut skipped, mut bad) = (0usize, 0usize, Vec::<String>::new());
    for (i, &raw) in forms.iter().enumerate() {
        let entry = 0x0040_0000 + 0x10 * i as u32;
        for k in 0..48u32 {
            let x = next();
            for (j, byte) in host.iter_mut().enumerate() {
                *byte = (x.rotate_left(j as u32 % 64) as u8) ^ (j as u8).wrapping_mul(37);
            }
            let mut r = [0u32; 16];
            for (j, v) in r.iter_mut().take(8).enumerate() {
                *v = (x.rotate_left(7 * j as u32 + 3) as u32) ^ 0x0101_0101 * j as u32;
            }
            // Base inside the region (sometimes not word-aligned), small index.
            r[2] = GUEST + 0x2000 + ((x >> 8) as u32 & 0x1FF8) + if k % 4 == 3 { (x >> 30) as u32 & 3 } else { 0 };
            r[3] = if k % 5 == 4 { (x >> 20) as u32 } else { (x >> 40) as u32 & 0x3FC };
            let mut want_r = r;
            let mut want_mem = host.clone();
            let carry = (x >> 33) & 1 != 0;
            let model = load_store(raw, &mut want_r, &mut Guest::new(GUEST, &mut want_mem), carry);
            {
                let s32 = unsafe { std::slice::from_raw_parts_mut(m.state.as_mut_ptr() as *mut u32, 64) };
                s32[..16].copy_from_slice(&r);
                let fb = unsafe { std::slice::from_raw_parts_mut(m.state.as_mut_ptr() as *mut u8, 256) };
                fb[60..64].copy_from_slice(&[(x >> 34) as u8 & 1, (x >> 35) as u8 & 1, carry as u8, (x >> 36) as u8 & 1]);
            }
            let misc_before = MISC_CALLS.load(Ordering::Relaxed);
            m.run(entry, FZ);
            if model.is_none() || MISC_CALLS.load(Ordering::Relaxed) != misc_before {
                skipped += 1;
                continue;
            }
            checked += 1;
            let got: [u32; 8] = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 8) }.try_into().unwrap();
            let mem_ok = host == want_mem;
            if (got[..] != want_r[..8] || !mem_ok) && bad.iter().filter(|b| b.starts_with(&format!("{raw:#010x}"))).count() < 2 {
                let first_diff = host.iter().zip(&want_mem).position(|(a, b)| a != b);
                bad.push(format!(
                    "{raw:#010x} C={} r2={:#x} r3={:#x}: native {got:08x?}, reference {:08x?}, memory differs at {first_diff:?}",
                    carry as u8, r[2], r[3], &want_r[..8]
                ));
            }
        }
    }
    REGION_LEN.store(0, Ordering::Relaxed);
    eprintln!("exec_tests: {checked} load/store results checked over {} encodings ({skipped} skipped)", forms.len());
    assert!(bad.is_empty(), "native loads/stores differ from the ARM pseudocode:\n{}", bad.join("\n"));
    assert!(checked > forms.len() * 20, "too few load/store cases stayed inside the region");
}

/// `body` then `subs r0, r0, #1; bne entry`, then `bx lr`: a loop run r0 times.
fn counted_loop(entry: u32, body: &[u32]) -> IrFunction {
    let mut insns: Vec<IrInsn> = body.iter().enumerate().map(|(i, &raw)| IrInsn { pc: entry + 4 * i as u32, raw }).collect();
    let subs_pc = entry + 4 * body.len() as u32;
    let bne_pc = subs_pc + 4;
    let back = (entry.wrapping_sub(bne_pc + 8) as i32 >> 2) as u32 & 0x00FF_FFFF;
    insns.push(IrInsn { pc: subs_pc, raw: 0xE250_0001 });
    insns.push(IrInsn { pc: bne_pc, raw: 0x1A00_0000 | back });
    let exit = bne_pc + 4;
    IrFunction {
        name: format!("exec_loop_{entry:08x}"),
        symbol: format!("ExecuteFunction_{entry:08X}"),
        entry,
        blocks: vec![
            IrBlock {
                pc: entry,
                end_pc: exit,
                insns,
                successors: vec![
                    IrEdge { kind: EdgeKind::Branch, target: Some(entry), site: bne_pc, has_cond: true },
                    IrEdge { kind: EdgeKind::Fallthrough, target: Some(exit), site: bne_pc, has_cond: true },
                ],
            },
            IrBlock {
                pc: exit,
                end_pc: exit + 4,
                insns: vec![IrInsn { pc: exit, raw: 0xE12F_FF1E }],
                successors: vec![IrEdge { kind: EdgeKind::Return, target: None, site: exit, has_cond: false }],
            },
        ],
        dispatch_entries: vec![entry],
        resume_entries: vec![],
        direct_calls: vec![],
        can_be_indirect_target: true,
    }
}

#[test]
fn translated_memory_loops_match_the_arm_pseudocode() {
    let _exclusive = exclusive();
    const GUEST: u32 = 0x0810_0000;
    // (name, body, r5 relative to r2: None = a separate buffer)
    let bodies: [(&str, &[u32], Option<i32>); 11] = [
        ("sum words", &[0xE492_4004, 0xE086_6004], None),
        ("copy words", &[0xE492_4004, 0xE485_4004], None),
        ("copy bytes", &[0xE4D2_4001, 0xE4C5_4001], None),
        ("copy halves", &[0xE0D2_40B2, 0xE0C5_40B2], None),
        ("indexed sum", &[0xE792_4103, 0xE283_3001, 0xE086_6004], None),
        ("ldm sum", &[0xE8B2_0030, 0xE086_6004], None),
        ("stmdb", &[0xE922_0030], None),
        ("signed bytes", &[0xE0D2_40D1, 0xE086_6004], None),
        ("pre-indexed", &[0xE532_4004, 0xE5A5_6004], None),
        ("read own write", &[0xE492_4004, 0xE582_4000], None), // ldr r4, [r2], #4; str r4, [r2]
        ("overlapping bytes", &[0xE4D5_4001, 0xE4C2_4001], Some(-1)), // r2 = r5 + 1
    ];
    let funcs: Vec<IrFunction> =
        bodies.iter().enumerate().map(|(i, (_, body, _))| counted_loop(0x0050_0000 + 0x40 * i as u32, body)).collect();
    let Some(mut m) = Machine::new(&funcs, true) else {
        return;
    };
    let mut host = vec![0u8; 0x8000];
    let mut pages = Vec::new();
    m.map_region(GUEST, &mut host, &mut pages);
    let mut st = 0x0BAD_F00D_1357_9BDFu64;
    let mut next = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let (mut checked, mut bad) = (0usize, Vec::<String>::new());
    for (i, (name, body, r5_rel)) in bodies.iter().enumerate() {
        let entry = 0x0050_0000 + 0x40 * i as u32;
        for k in 0..64u32 {
            let x = next();
            for (j, byte) in host.iter_mut().enumerate() {
                *byte = (x.rotate_left(j as u32 % 61) as u8) ^ (j as u8).wrapping_mul(29);
            }
            let mut r = [0u32; 16];
            for (j, v) in r.iter_mut().take(8).enumerate() {
                *v = (x.rotate_left(5 * j as u32 + 1) as u32) ^ 0x0303_0303 * j as u32;
            }
            r[0] = 1 + (k % 9); // iterations
            r[2] = GUEST + 0x2000 + ((x >> 8) as u32 & 0x0FFC) + if k % 3 == 2 { (x >> 20) as u32 & 3 } else { 0 };
            r[3] = 0;
            r[5] = match r5_rel {
                Some(rel) => (r[2] as i64 - *rel as i64) as u32,
                None => GUEST + 0x5000 + ((x >> 24) as u32 & 0x0FFC),
            };
            let mut want_r = r;
            let mut want_mem = host.clone();
            let mut ok = true;
            {
                let mut g = Guest::new(GUEST, &mut want_mem);
                while ok && want_r[0] != 0 {
                    for &raw in body.iter() {
                        if raw & 0x0E00_0000 == 0x0200_0000 || (raw & 0x0C00_0000 == 0 && raw & 0x90 != 0x90) {
                            let (_, res, _) = data_processing(raw, &want_r, [false; 4]);
                            want_r[((raw >> 12) & 0xF) as usize] = res;
                        } else if load_store(raw, &mut want_r, &mut g, false).is_none() {
                            ok = false;
                            break;
                        }
                    }
                    want_r[0] = want_r[0].wrapping_sub(1);
                }
            }
            {
                let s32 = unsafe { std::slice::from_raw_parts_mut(m.state.as_mut_ptr() as *mut u32, 64) };
                s32[..16].copy_from_slice(&r);
            }
            let misc_before = MISC_CALLS.load(Ordering::Relaxed);
            m.run(entry, FZ);
            if !ok || MISC_CALLS.load(Ordering::Relaxed) != misc_before {
                continue;
            }
            checked += 1;
            let got: [u32; 8] = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 8) }.try_into().unwrap();
            if (got[..] != want_r[..8] || host != want_mem) && bad.iter().filter(|b| b.starts_with(name)).count() < 3 {
                let first_diff = host.iter().zip(&want_mem).position(|(a, b)| a != b);
                bad.push(format!(
                    "{name} x{} r2={:#x} r5={:#x}: native {got:08x?}, reference {:08x?}, memory differs at {first_diff:?}",
                    r[0], r[2], r[5], &want_r[..8]
                ));
            }
        }
    }
    REGION_LEN.store(0, Ordering::Relaxed);
    eprintln!("exec_tests: {checked} memory loop results checked over {} loops", bodies.len());
    assert!(bad.is_empty(), "native memory loops differ from the ARM pseudocode:\n{}", bad.join("\n"));
    assert!(checked > bodies.len() * 40, "too few memory loop cases stayed inside the region");
}

// ---- conditional execution (ARM ARM A3.2 condition codes) ----

fn condition_holds(cond: u32, [n, z, c, v]: [bool; 4]) -> bool {
    let base = match cond >> 1 {
        0 => z,
        1 => c,
        2 => n,
        3 => v,
        4 => c && !z,
        5 => n == v,
        6 => !z && n == v,
        _ => true,
    };
    if cond == 14 { true } else if cond & 1 != 0 { !base } else { base }
}

#[test]
fn translated_conditional_runs_match_the_arm_pseudocode() {
    let _exclusive = exclusive();
    // cmp r2, r3 (or cmn / tst / teq), then conditional data processing on r1, r4..r7.
    let compares = [0xE152_0003u32, 0xE172_0003, 0xE112_0003, 0xE132_0003, 0xE152_0000 /* cmp r2, r0 */];
    let mut runs: Vec<Vec<u32>> = Vec::new();
    for cond in 0..14u32 {
        let c = cond << 28;
        let inv = (cond ^ 1) << 28;
        runs.push(vec![c | 0x03A0_1001]); // movCC r1, #1
        runs.push(vec![c | 0x03A0_1001, inv | 0x03A0_1002]); // movCC r1, #1; mov!CC r1, #2
        runs.push(vec![c | 0x0284_4001, inv | 0x0244_4001, c | 0x0185_5006]); // addCC r4,#1; sub!CC r4,#1; orrCC r5,r5,r6
        runs.push(vec![c | 0x0087_7004, c | 0x0287_7003, inv | 0x01A0_7006]); // addCC r7,r7,r4; addCC r7,#3; mov!CC r7,r6
        runs.push(vec![c | 0x0291_1005, c | 0x0246_6001]); // addsCC r1,r1,#5; subCC r6,r6,#1 (flags change mid-run)
    }
    let mut funcs = Vec::new();
    let mut cases: Vec<(u32, Vec<u32>)> = Vec::new();
    for &cmp in &compares {
        for run in &runs {
            let mut body = vec![cmp];
            body.extend(run);
            let entry = 0x0060_0000 + 0x20 * cases.len() as u32;
            funcs.push(leaf(entry, &body));
            cases.push((entry, body));
        }
    }
    let Some(mut m) = Machine::new(&funcs, true) else {
        return;
    };
    let mut st = 0x7777_1234_DEAD_0001u64;
    let mut next = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let small = [0u32, 1, 2, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF];
    let (mut checked, mut bad) = (0usize, Vec::<String>::new());
    for (entry, body) in &cases {
        for k in 0..48u32 {
            let x = next();
            let mut r = [0u32; 16];
            for (j, v) in r.iter_mut().take(8).enumerate() {
                *v = x.rotate_left(11 * j as u32 + 2) as u32;
            }
            if k % 3 == 0 {
                r[3] = r[2]; // equal operands
            } else if k % 3 == 1 {
                r[2] = small[(x >> 5) as usize % small.len()];
                r[3] = small[(x >> 9) as usize % small.len()];
            }
            let flags_in = [x & 1 != 0, x & 2 != 0, x & 4 != 0, x & 8 != 0];
            // The model.
            let mut want = r;
            let mut f = flags_in;
            for &raw in body {
                if !condition_holds(raw >> 28, f) {
                    continue;
                }
                let (writes, res, nf) = data_processing(raw, &want, f);
                if writes {
                    want[((raw >> 12) & 0xF) as usize] = res;
                }
                f = nf;
            }
            {
                let s32 = unsafe { std::slice::from_raw_parts_mut(m.state.as_mut_ptr() as *mut u32, 64) };
                s32[..16].copy_from_slice(&r);
                let fb = unsafe { std::slice::from_raw_parts_mut(m.state.as_mut_ptr() as *mut u8, 256) };
                for (j, &fl) in flags_in.iter().enumerate() {
                    fb[60 + j] = fl as u8;
                }
            }
            m.run(*entry, FZ);
            checked += 1;
            let got: [u32; 8] = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 8) }.try_into().unwrap();
            if got[..] != want[..8] && bad.iter().filter(|b| b.starts_with(&format!("{:08x?}", body))).count() < 2 {
                bad.push(format!("{:08x?} r2={:#x} r3={:#x}: native {got:08x?}, reference {:08x?}", body, r[2], r[3], &want[..8]));
            }
        }
    }
    eprintln!("exec_tests: {checked} conditional-run results checked over {} sequences", cases.len());
    assert!(bad.is_empty(), "native conditional runs differ from the ARM pseudocode:\n{}", bad.join("\n"));
}

// ---- random programs: discovery + translation against an ARM interpreter ----

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u32) -> u32 {
        (self.next() % n as u64) as u32
    }
}

const PROGRAM_BASE: u32 = 0x0010_0000;
const FUZZ_GUEST: u32 = 0x0810_0000; // r9 points here; the stack sits at its end
const RETURN_PC: u32 = 0x00C0_FFEE;

/// The fuzz region as the interpreter sees it: only sp-based accesses reach the
/// stack at its top, so a wandering pointer never overwrites a saved lr.
fn fuzz_guest<'a>(bytes: &'a mut [u8], code: &'a [u8]) -> Guest<'a> {
    Guest { stack_from: FUZZ_GUEST + 0x7C00, stack_ok: false, code, ..Guest::new(FUZZ_GUEST, bytes) }
}

#[derive(Clone, Copy)]
enum Op {
    Raw(u32),
    /// `bl<cond>` to function `t`.
    Call(usize, u32),
    /// `b<cond>` over the next `n` ops of the same straight run.
    Skip(u32, u32),
    /// `bne` back to op `to` of the same function (the end of a counted loop).
    Back(usize),
    /// A load with `cond` from the function's literal pool: `(cond, kind, reg, literal, byte)`.
    Lit(u32, u32, u32, u32, u32),
    /// `ldr r12, =f_t` from an address literal after the pool (for an indirect call).
    FnLit(usize),
    /// `b<cond>` to function `t` (a tail call: `t` returns to this function's caller).
    Tail(usize, u32),
}

/// The words of each function's literal pool (after its return).
const LITERALS: usize = 4;

/// One random non-branch instruction group (1 or 2 words, all with `cond`): data
/// processing, multiply, extend, or a load or store through r9 (the region start)
/// or r11 (a pointer near the region middle that loads, stores, LDM and STM move).
fn random_instructions(rng: &mut Rng, cond: u32) -> Vec<u32> {
    let dst = [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 12];
    let src = [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12];
    let d = |rng: &mut Rng| dst[rng.below(dst.len() as u32) as usize];
    let s = |rng: &mut Rng| src[rng.below(src.len() as u32) as usize];
    let c = cond << 28;
    match rng.below(17) {
        16 => {
            // pc as a value: add rD, pc, #imm (ADR), mov rD, pc, or str pc, [r9, #imm] (each
            // reads its address + 8; a block can end at any of them)
            vec![match rng.below(3) {
                0 => c | 0x028F_0000 | (d(rng) << 12) | rng.below(256),
                1 => c | 0x01A0_000F | (d(rng) << 12),
                _ => c | 0x0589_F000 | (rng.below(0x100) * 4),
            }]
        }
        15 => random_exclusive(rng, c),
        14 => vec![random_media(rng, c)],
        12..=13 => random_vfp(rng, c),
        0..=4 => {
            let opcode = rng.below(16);
            let set = (8..=11).contains(&opcode) || rng.below(3) == 0;
            let rd = if (8..=11).contains(&opcode) { 0 } else { d(rng) };
            let rn = s(rng);
            let op2 = match rng.below(3) {
                0 => (1 << 25) | (rng.below(16) << 8) | rng.below(256),
                1 => (rng.below(32) << 7) | (rng.below(4) << 5) | s(rng),
                _ => (s(rng) << 8) | (rng.below(4) << 5) | (1 << 4) | s(rng),
            };
            vec![c | (opcode << 21) | ((set as u32) << 20) | (rn << 16) | (rd << 12) | op2]
        }
        5 => {
            let set = (rng.below(3) == 0) as u32;
            vec![match rng.below(4) {
                // mul / mla
                0 => {
                    let acc = rng.below(2);
                    let rn = if acc == 1 { s(rng) } else { 0 };
                    c | (acc << 21) | (set << 20) | (d(rng) << 16) | (rn << 12) | (s(rng) << 8) | 0x90 | s(rng)
                }
                // umull / umlal / smull / smlal (RdHi != RdLo)
                1 => {
                    let lo = d(rng);
                    let mut hi = d(rng);
                    while hi == lo {
                        hi = d(rng);
                    }
                    c | 0x0080_0090 | (rng.below(4) << 21) | (set << 20) | (hi << 16) | (lo << 12) | (s(rng) << 8) | s(rng)
                }
                // clz
                2 => c | 0x016F_0F10 | (d(rng) << 12) | s(rng),
                // sxtb / sxth / uxtb / uxth, rotated, with or without an added register
                _ => {
                    let op = [0x06A0_0070u32, 0x06B0_0070, 0x06E0_0070, 0x06F0_0070][rng.below(4) as usize];
                    let rn = if rng.below(2) == 0 { 15 } else { s(rng) };
                    c | op | (rn << 16) | (d(rng) << 12) | (rng.below(4) << 10) | s(rng)
                }
            }]
        }
        6..=7 => {
            // [r9, #imm]: word / byte / halfword loads and stores.
            let rd = d(rng);
            let load = rng.below(2);
            vec![c | match rng.below(3) {
                0 => 0x0580_0000 | (load << 20) | (9 << 16) | (rd << 12) | (rng.below(0x400) * 4),
                1 => 0x05C0_0000 | (load << 20) | (9 << 16) | (rd << 12) | rng.below(0x1000),
                _ => {
                    let off = rng.below(0x80) * 2;
                    0x01C0_00B0 | (load << 20) | (9 << 16) | (rd << 12) | ((off & 0xF0) << 4) | (off & 0xF)
                }
            }]
        }
        8 => {
            // and r12, rX, #mask; then [r9, r12] (byte, halfword, word or word with lsl #2).
            let rd = d(rng);
            let load = rng.below(2);
            let x = s(rng);
            let and = |mask: u32| c | 0x0200_0000 | (x << 16) | (12 << 12) | mask;
            match rng.below(4) {
                0 => vec![and(0xEFF), c | 0x07C0_000C | (load << 20) | (9 << 16) | (rd << 12)], // & 0xFF0: byte
                1 => vec![and(0xF7F), c | 0x0180_00BC | (load << 20) | (9 << 16) | (rd << 12)], // & 0x1FC: halfword
                2 => vec![and(0xEFF), c | 0x0780_000C | (load << 20) | (9 << 16) | (rd << 12)], // word
                _ => vec![and(0xFFF), c | 0x0780_010C | (load << 20) | (9 << 16) | (rd << 12)], // & 0x3FC, lsl #2
            }
        }
        9 => {
            // [r11, #+-imm] pre-indexed with writeback, or post-indexed: word, byte, halfword, signed.
            let rd = d(rng);
            let load = rng.below(2);
            let u = rng.below(2);
            let (p, w) = [(1u32, 1u32), (0, 0), (1, 0)][rng.below(3) as usize];
            vec![c | match rng.below(3) {
                0 => 0x0400_0000 | (p << 24) | (u << 23) | (w << 21) | (load << 20) | (11 << 16) | (rd << 12) | (rng.below(16) * 4),
                1 => 0x0440_0000 | (p << 24) | (u << 23) | (w << 21) | (load << 20) | (11 << 16) | (rd << 12) | (rng.below(16) * 4),
                _ => {
                    let off = rng.below(16) * 4; // r11 stays word-aligned
                    let sh = if load == 1 { 1 + rng.below(3) } else { 1 }; // ldrh / ldrsb / ldrsh, strh
                    0x0040_0090 | (p << 24) | (u << 23) | (w << 21) | (load << 20) | (11 << 16) | (rd << 12)
                        | ((off & 0xF0) << 4) | (sh << 5) | (off & 0xF)
                }
            }]
        }
        10 => {
            // ldrd / strd through r11 (even register pair below r8, word-aligned offset).
            let rd = [0u32, 2, 4, 6][rng.below(4) as usize];
            let store = rng.below(2);
            let u = rng.below(2);
            let (p, w) = [(1u32, 1u32), (0, 0), (1, 0)][rng.below(3) as usize];
            let off = rng.below(16) * 4;
            vec![c | 0x0040_00D0 | (p << 24) | (u << 23) | (w << 21) | (11 << 16) | (rd << 12) | ((off & 0xF0) << 4)
                | (store << 5) | (off & 0xF)]
        }
        _ => {
            // ldm / stm r11{!}, up to four of r0-r8, r12, in any of the four modes.
            let mut list = 0u32;
            for _ in 0..1 + rng.below(4) {
                list |= 1 << d(rng);
            }
            vec![c | 0x0800_0000 | (rng.below(4) << 23) | (rng.below(2) << 21) | (rng.below(2) << 20) | (11 << 16) | list]
        }
    }
}

/// `add r12, r9, #off; ldrex(b/h) rT, [r12]; <op>; strex(b/h) rS, rV, [r12]` on a word of
/// page 0: sometimes a store between them, a STREX of another size or to the next word, or no
/// LDREX at all (the STREX then fails, as after any store).
fn random_exclusive(rng: &mut Rng, c: u32) -> Vec<u32> {
    let regs = [0u32, 1, 2, 3, 4, 5, 6, 7, 8];
    let pick = |rng: &mut Rng| regs[rng.below(regs.len() as u32) as usize];
    let sizes = [(0x0190_0F9Fu32, 0x0180_0F90u32), (0x01D0_0F9F, 0x01C0_0F90), (0x01F0_0F9F, 0x01E0_0F90)];
    let (ld, st) = sizes[rng.below(3) as usize];
    let t = pick(rng);
    let v = pick(rng);
    let mut s = pick(rng);
    while s == v {
        s = pick(rng);
    }
    let mut out = vec![0xE289_C000 | (4 * rng.below(64))]; // add r12, r9, #off
    if rng.below(8) != 0 {
        out.push(c | ld | (12 << 16) | (t << 12));
    }
    if rng.below(2) == 0 {
        out.push(c | 0x0280_0001 | (t << 16) | (t << 12)); // add rT, rT, #1
    }
    match rng.below(6) {
        0 => out.push(c | 0x0580_0000 | (9 << 16) | (pick(rng) << 12) | (4 * rng.below(0x100))), // str rX, [r9, #imm]
        1 => out.push(0xE28C_C004), // add r12, r12, #4: the STREX goes to another word
        _ => {}
    }
    let st = if rng.below(8) == 0 { sizes[rng.below(3) as usize].1 } else { st };
    out.push(c | st | (12 << 16) | (s << 12) | v);
    out
}

/// One random ARMv5TE / ARMv6 media or halfword multiply instruction (`c` = condition bits)
/// on random registers, any of them the same: pkhbt / pkhtb, ssat / usat (16), rev / rev16 /
/// revsh, sxtab16 / uxtab16 (sxtb16 / uxtb16), smulxy / smlaxy / smlalxy, smulwy / smlawy,
/// qadd / qsub / qdadd / qdsub, smuad / smusd / smlad / smlsd / smlald / smlsld, smmul /
/// smmla / smmls (rounded or not), umaal, usad8 / usada8 and the parallel add/subtract forms
/// (SM3DL runs QADD16 at 148 sites).
fn random_media(rng: &mut Rng, c: u32) -> u32 {
    let dst = [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 12];
    let src = [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12];
    let d = |rng: &mut Rng| dst[rng.below(dst.len() as u32) as usize];
    let s = |rng: &mut Rng| src[rng.below(src.len() as u32) as usize];
    // Two different destination registers (the long forms).
    let pair = |rng: &mut Rng| {
        let lo = d(rng);
        let mut hi = d(rng);
        while hi == lo {
            hi = d(rng);
        }
        (lo, hi)
    };
    c | match rng.below(16) {
        14 | 15 => {
            let op1 = [1u32, 2, 3, 5, 6, 7][rng.below(6) as usize];
            let op2 = [0u32, 1, 2, 3, 4, 7][rng.below(6) as usize];
            0x0600_0F10 | (op1 << 20) | (s(rng) << 16) | (d(rng) << 12) | (op2 << 5) | s(rng) // sadd16 .. uhsub8
        }
        0 => 0x0680_0010 | (s(rng) << 16) | (d(rng) << 12) | (rng.below(32) << 7) | (rng.below(2) << 6) | s(rng), // pkh
        1 => 0x06A0_0010 | (rng.below(2) << 22) | (rng.below(32) << 16) | (d(rng) << 12) | (rng.below(32) << 7) | (rng.below(2) << 6) | s(rng), // ssat / usat
        2 => [0x06A0_0F30u32, 0x06E0_0F30][rng.below(2) as usize] | (rng.below(16) << 16) | (d(rng) << 12) | s(rng), // ssat16 / usat16
        3 => [0x06BF_0F30u32, 0x06BF_0FB0, 0x06FF_0FB0][rng.below(3) as usize] | (d(rng) << 12) | s(rng), // rev, rev16, revsh
        4 => {
            let rn = if rng.below(2) == 0 { 15 } else { s(rng) };
            [0x0680_0070u32, 0x06C0_0070][rng.below(2) as usize] | (rn << 16) | (d(rng) << 12) | (rng.below(4) << 10) | s(rng) // sxtab16 / uxtab16
        }
        5 => 0x0100_0080 | [0x0000_0000u32, 0x0060_0000][rng.below(2) as usize] | (d(rng) << 16) | (s(rng) << 12) | (s(rng) << 8) | (rng.below(4) << 5) | s(rng), // smlaxy / smulxy
        6 => {
            let (lo, hi) = pair(rng);
            0x0140_0080 | (hi << 16) | (lo << 12) | (s(rng) << 8) | (rng.below(4) << 5) | s(rng) // smlalxy
        }
        7 => 0x0120_0080 | (d(rng) << 16) | (s(rng) << 12) | (s(rng) << 8) | (rng.below(2) << 6) | (rng.below(2) << 5) | s(rng), // smlawy / smulwy
        8 => 0x0100_0050 | (rng.below(4) << 21) | (s(rng) << 16) | (d(rng) << 12) | s(rng), // qadd, qsub, qdadd, qdsub
        9 => {
            let ra = if rng.below(2) == 0 { 15 } else { s(rng) };
            0x0700_0010 | (rng.below(2) << 6) | (d(rng) << 16) | (ra << 12) | (s(rng) << 8) | (rng.below(2) << 5) | s(rng) // smlad / smlsd
        }
        10 => {
            let (lo, hi) = pair(rng);
            0x0740_0010 | (rng.below(2) << 6) | (hi << 16) | (lo << 12) | (s(rng) << 8) | (rng.below(2) << 5) | s(rng) // smlald / smlsld
        }
        11 => {
            let ra = if rng.below(2) == 0 { 15 } else { s(rng) };
            let sub = if ra != 15 && rng.below(2) == 0 { 0xC0 } else { 0 };
            0x0750_0010 | sub | (d(rng) << 16) | (ra << 12) | (s(rng) << 8) | (rng.below(2) << 5) | s(rng) // smmul / smmla / smmls
        }
        12 => {
            let (lo, hi) = pair(rng);
            0x0040_0090 | (hi << 16) | (lo << 12) | (s(rng) << 8) | s(rng) // umaal
        }
        _ => {
            let ra = if rng.below(2) == 0 { 15 } else { s(rng) };
            0x0780_0010 | (d(rng) << 16) | (ra << 12) | (s(rng) << 8) | s(rng) // usad8 / usada8
        }
    }
}

/// One random single-precision VFP instruction group on s0-s31 (`c` = condition bits).
fn random_vfp(rng: &mut Rng, c: u32) -> Vec<u32> {
    let dst = [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 12];
    let src = [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12];
    let sd = |d: u32| ((d >> 1) << 12) | ((d & 1) << 22);
    let sn = |n: u32| ((n >> 1) << 16) | ((n & 1) << 7);
    let sm = |m: u32| (m >> 1) | ((m & 1) << 5);
    let (d, n, m) = (rng.below(32), rng.below(32), rng.below(32));
    match rng.below(17) {
        15 => {
            // vmov sN, rX; vcvt.f32.s32 / .u32 sD, sN (often D = N): an int-to-float pair, the
            // shape Batch CO fuses (scvtf / ucvtf from a general register)
            let d = if rng.below(2) == 0 { n } else { d };
            vec![
                c | 0x0E00_0A10 | sn(n) | (src[rng.below(src.len() as u32) as usize] << 12),
                c | [0x0EB8_0AC0, 0x0EB8_0A40][rng.below(2) as usize] | sd(d) | sm(n),
            ]
        }
        16 => {
            // vcvt.s32 / .u32.f32 sD, sM (often D = M); vmov rY, sD: a float-to-int pair
            // (SM3DL has 598 of them and no VCVTR)
            let d = if rng.below(2) == 0 { m } else { d };
            vec![
                c | [0x0EBD_0AC0, 0x0EBC_0AC0][rng.below(2) as usize] | sd(d) | sm(m),
                c | 0x0E10_0A10 | sn(d) | (dst[rng.below(dst.len() as u32) as usize] << 12),
            ]
        }
        10..=12 => random_vfp64(rng, c),
        13 => vec![c | [0x0EB0_0A40, 0x0EB0_0AC0, 0x0EB1_0A40, 0x0EB1_0AC0][rng.below(4) as usize] | sd(d) | sm(m)], // vmov, vabs, vneg, vsqrt
        14 => {
            // vldr / vstr [r11, #+-imm]: r11 points into the middle of the region
            let (load, up) = (rng.below(2), rng.below(2));
            vec![c | 0x0D00_0A00 | (up << 23) | (load << 20) | (11 << 16) | sd(d) | rng.below(64)]
        }
        9 => {
            // vldm / vstm of 1-4 of s0-s31: IA on r9, or IA, IA! or DB! on r11.
            let count = 1 + rng.below(4.min(32 - d));
            let (base, p, u, w) = if rng.below(2) == 0 {
                (9u32, 0u32, 1u32, 0u32)
            } else {
                [(11, 0, 1, 0), (11, 0, 1, 1), (11, 1, 0, 1)][rng.below(3) as usize]
            };
            vec![c | 0x0C00_0A00 | (p << 24) | (u << 23) | (w << 21) | (rng.below(2) << 20) | (base << 16) | sd(d) | count]
        }
        0 => vec![c | 0x0E00_0A10 | sn(n) | (src[rng.below(src.len() as u32) as usize] << 12)], // vmov sN, rX
        1 => vec![c | 0x0E10_0A10 | sn(n) | (dst[rng.below(dst.len() as u32) as usize] << 12)], // vmov rX, sN
        // vcvt.f32.s32, vcvt.s32.f32, vcvt.f32.u32, vcvt.u32.f32
        2 => vec![c | [0x0EB8_0AC0, 0x0EBD_0AC0, 0x0EB8_0A40, 0x0EBC_0AC0][rng.below(4) as usize] | sd(d) | sm(m)],
        3 => vec![c | [0x0D90_0A00, 0x0D80_0A00][rng.below(2) as usize] | sd(d) | (9 << 16) | rng.below(256)], // vldr / vstr [r9]
        4 => vec![c | [0x0EB4_0A40, 0x0EB4_0AC0][rng.below(2) as usize] | sd(d) | sm(m), c | 0x0EF1_FA10], // vcmp(e); vmrs APSR_nzcv
        _ => {
            // vmla, vmls, vnmls, vnmla, vmul, vnmul, vadd, vsub, vdiv
            let op = [
                0x0E00_0A00u32, 0x0E00_0A40, 0x0E10_0A00, 0x0E10_0A40, 0x0E20_0A00, 0x0E20_0A40, 0x0E30_0A00, 0x0E30_0A40,
                0x0E80_0A00,
            ][rng.below(9) as usize];
            vec![c | op | sd(d) | sn(n) | sm(m)]
        }
    }
}

/// One random double-precision VFP instruction group on d0-d15 (s0-s31 in pairs): the
/// operations of the C++ binary64 model (`a32_vfp_binary64.cpp`) and the transfers.
fn random_vfp64(rng: &mut Rng, c: u32) -> Vec<u32> {
    let src = [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12];
    let dst = [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 12];
    let sd = |d: u32| ((d >> 1) << 12) | ((d & 1) << 22);
    let sm = |m: u32| (m >> 1) | ((m & 1) << 5);
    let (d, n, m) = (rng.below(16), rng.below(16), rng.below(16));
    let (dd, dn, dm) = (d << 12, n << 16, m);
    let s = rng.below(32);
    match rng.below(12) {
        0 => vec![c | 0x0EB7_0AC0 | dd | sm(s)], // vcvt.f64.f32 dD, sM
        1 => vec![c | 0x0EB7_0BC0 | sd(s) | dm], // vcvt.f32.f64 sD, dM
        2 => vec![c | [0x0EB8_0B40, 0x0EB8_0BC0][rng.below(2) as usize] | dd | sm(s)], // vcvt.f64.{u32,s32} dD, sM
        3 => vec![c | [0x0EBD_0BC0, 0x0EBC_0BC0][rng.below(2) as usize] | sd(s) | dm], // vcvt.s32 / .u32.f64
        4 => vec![c | [0x0D90_0B00, 0x0D80_0B00][rng.below(2) as usize] | dd | (9 << 16) | rng.below(255)], // vldr / vstr.64 [r9]
        5 => vec![c | [0x0EB4_0B40, 0x0EB4_0BC0][rng.below(2) as usize] | dd | dm, c | 0x0EF1_FA10], // vcmp(e).f64; vmrs
        6 => {
            // vmov dM, rX, rY / vmov rX, rY, dM (two different registers)
            if rng.below(2) == 0 {
                let (x, y) = (src[rng.below(src.len() as u32) as usize], src[rng.below(src.len() as u32) as usize]);
                vec![c | 0x0C40_0B10 | (y << 16) | (x << 12) | dm]
            } else {
                let x = rng.below(dst.len() as u32) as usize;
                let y = (x + 1 + rng.below(dst.len() as u32 - 1) as usize) % dst.len();
                vec![c | 0x0C50_0B10 | (dst[y] << 16) | (dst[x] << 12) | dm]
            }
        }
        7 => vec![c | [0x0EB0_0BC0, 0x0EB1_0B40, 0x0EB1_0BC0][rng.below(3) as usize] | dd | dm], // vabs / vneg / vsqrt
        8 => {
            // vldm / vstm of 1-2 of d0-d15: IA on r9, or IA, IA! or DB! on r11.
            let count = 1 + rng.below(2.min(16 - d));
            let (base, p, u, w) = if rng.below(2) == 0 {
                (9u32, 0u32, 1u32, 0u32)
            } else {
                [(11, 0, 1, 0), (11, 0, 1, 1), (11, 1, 0, 1)][rng.below(3) as usize]
            };
            vec![c | 0x0C00_0B00 | (p << 24) | (u << 23) | (w << 21) | (rng.below(2) << 20) | (base << 16) | dd | (2 * count)]
        }
        _ => {
            // vmla, vmls, vnmls, vnmla, vmul, vnmul, vadd, vsub, vdiv
            let op = [
                0x0E00_0B00u32, 0x0E00_0B40, 0x0E10_0B00, 0x0E10_0B40,
                0x0E20_0B00, 0x0E20_0B40, 0x0E30_0B00, 0x0E30_0B40, 0x0E80_0B00,
            ][rng.below(9) as usize];
            vec![c | op | dd | dn | dm]
        }
    }
}

/// Finite starting values for s0-s31 (integers of varied size as floats, some zeros).
fn start_vfp(rng: &mut Rng) -> Vfp {
    let mut v = Vfp { s: [0; 32], nzcv: 0 };
    for x in v.s.iter_mut() {
        *x = match rng.below(5) {
            0 => [0x0000_0000, 0x8000_0000, 0x3F80_0000, 0xBF00_0000][rng.below(4) as usize],
            _ => (((rng.next() as u32 as i32) >> rng.below(31)) as f32 / (1u32 << rng.below(20)) as f32).to_bits(),
        };
    }
    v
}

/// The interpreter's VFP state: single-precision registers and FPSCR.NZCV (bits 31..28).
struct Vfp {
    s: [u32; 32],
    nzcv: u32,
}

/// The VFP instructions `random_vfp` makes (FPSCR.FZ=1, round to nearest, the +0 model).
/// `None`: not one of them.
fn vfp_step(raw: u32, r: &mut [u32; 16], flags: &mut [bool; 4], mem: &mut Guest, v: &mut Vfp) -> Option<Option<()>> {
    let d = (((raw >> 12) & 0xF) << 1 | ((raw >> 22) & 1)) as usize;
    let n = (((raw >> 16) & 0xF) << 1 | ((raw >> 7) & 1)) as usize;
    let m = ((raw & 0xF) << 1 | ((raw >> 5) & 1)) as usize;
    let f = |x: u32| f32::from_bits(x);
    if raw & 0x0C00_0F00 == 0x0C00_0B00 {
        return vfp64_step(raw, r, mem, v);
    }
    match raw & 0x0FFF_0FFF {
        0x0EF1_0A10 if raw & 0xF000 == 0xF000 => {
            let x = v.nzcv;
            *flags = [x >> 31 & 1 != 0, x >> 30 & 1 != 0, x >> 29 & 1 != 0, x >> 28 & 1 != 0];
            return Some(Some(()));
        }
        _ => {}
    }
    if raw & 0x0FE0_0F7F == 0x0E00_0A10 {
        let t = ((raw >> 12) & 0xF) as usize;
        if raw & (1 << 20) != 0 { r[t] = v.s[n] } else { v.s[n] = r[t] }
        return Some(Some(()));
    }
    if raw & 0x0E00_0F00 == 0x0C00_0A00 && raw & 0x0120_0000 != 0x0100_0000 {
        // vldm / vstm (single precision): IA, IA! or DB!.
        let rn = ((raw >> 16) & 0xF) as usize;
        let count = raw & 0xFF;
        let (p, u, w) = (raw >> 24 & 1, raw >> 23 & 1, raw >> 21 & 1);
        let start = match (p, u) {
            (0, 1) => r[rn],
            (1, 0) if w == 1 => r[rn].wrapping_sub(4 * count),
            _ => return Some(None),
        };
        if count == 0 || d + count as usize > 32 || start & 3 != 0 || !mem.inside(start, 4 * count) {
            return Some(None);
        }
        for i in 0..count as usize {
            let a = start + 4 * i as u32;
            if raw & (1 << 20) != 0 { v.s[d + i] = mem.read(a, 4) } else { mem.write(a, 4, v.s[d + i]) }
        }
        if w == 1 {
            r[rn] = if u == 1 { r[rn].wrapping_add(4 * count) } else { r[rn].wrapping_sub(4 * count) };
        }
        return Some(Some(()));
    }
    if raw & 0x0F20_0F00 == 0x0D00_0A00 {
        let base = r[((raw >> 16) & 0xF) as usize];
        let off = (raw & 0xFF) * 4;
        let a = if raw & (1 << 23) != 0 { base.wrapping_add(off) } else { base.wrapping_sub(off) };
        if a & 3 != 0 || !mem.inside(a, 4) {
            return Some(None);
        }
        if raw & (1 << 20) != 0 { v.s[d] = mem.read(a, 4) } else { mem.write(a, 4, v.s[d]) }
        return Some(Some(()));
    }
    if raw & 0x0F00_0E10 != 0x0E00_0A00 {
        return None;
    }
    let (a, b, acc) = (f(v.s[n]), f(v.s[m]), f(v.s[d]));
    let neg = raw & (1 << 6) != 0;
    let res = match raw & 0x00B0_0000 {
        0x0000_0000 => if neg { ref_add(acc, -ref_mul(a, b)) } else { ref_add(acc, ref_mul(a, b)) }, // vmls / vmla
        0x0010_0000 => if neg { ref_add(-acc, -ref_mul(a, b)) } else { ref_add(-acc, ref_mul(a, b)) }, // vnmla / vnmls
        0x0020_0000 => if neg { -ref_mul(a, b) } else { ref_mul(a, b) },                           // vnmul / vmul
        0x0030_0000 => if neg { ref_sub(a, b) } else { ref_add(a, b) },                            // vsub / vadd
        0x0080_0000 if !neg => ref_div(a, b),                                                    // vdiv
        0x00B0_0000 => {
            match (raw >> 16) & 0xF {
                0x4 => {
                    // vcmp / vcmpe: no operand flush
                    let (x, y) = (f(v.s[d]), b);
                    v.nzcv = if x.is_nan() || y.is_nan() { 0x3 } else if x == y { 0x6 } else if x < y { 0x8 } else { 0x2 } << 28;
                    return Some(Some(()));
                }
                0x7 if raw & 0xC0 == 0xC0 => {
                    // vcvt.f64.f32 dD, sM: the operand flushed, then exact
                    let dd = (((raw >> 22) & 1) << 4 | ((raw >> 12) & 0xF)) as usize;
                    if dd >= 16 {
                        return Some(None);
                    }
                    let x = (rf32(b) as f64).to_bits();
                    (v.s[2 * dd], v.s[2 * dd + 1]) = (x as u32, (x >> 32) as u32);
                    return Some(Some(()));
                }
                0x0 | 0x1 if raw & 0x40 != 0 => {
                    // vmov, vabs, vneg (bit operations, no flush); vsqrt (operand flushed)
                    v.s[d] = match ((raw >> 16) & 1, raw & 0x80 != 0) {
                        (0, false) => v.s[m],
                        (0, true) => v.s[m] & 0x7FFF_FFFF,
                        (_, false) => v.s[m] ^ 0x8000_0000,
                        (_, true) => rf32(b).sqrt().to_bits(),
                    };
                    return Some(Some(()));
                }
                0x8 => {
                    // vcvt.f32.s32 / vcvt.f32.u32: round to nearest
                    v.s[d] = if raw & 0x80 != 0 { (v.s[m] as i32) as f32 } else { v.s[m] as f32 }.to_bits();
                    return Some(Some(()));
                }
                0xC | 0xD if raw & 0x80 != 0 => {
                    // vcvt.u32.f32 / vcvt.s32.f32: round toward zero, saturating, NaN is 0
                    v.s[d] = if raw & 0x0001_0000 != 0 { rf32(b) as i32 as u32 } else { rf32(b) as u32 };
                    return Some(Some(()));
                }
                _ => return Some(None),
            }
        }
        _ => return Some(None),
    };
    v.s[d] = res.to_bits();
    Some(Some(()))
}

/// The double-precision VFP instructions `random_vfp64` makes, on d0-d15 (s0-s31).
fn vfp64_step(raw: u32, r: &mut [u32; 16], mem: &mut Guest, v: &mut Vfp) -> Option<Option<()>> {
    let dd = (((raw >> 22) & 1) << 4 | ((raw >> 12) & 0xF)) as usize;
    let dn = (((raw >> 7) & 1) << 4 | ((raw >> 16) & 0xF)) as usize;
    let dm = (((raw >> 5) & 1) << 4 | (raw & 0xF)) as usize;
    let get = |v: &Vfp, i: usize| f64::from_bits(v.s[2 * i] as u64 | (v.s[2 * i + 1] as u64) << 32);
    let put = |v: &mut Vfp, i: usize, x: f64| {
        let b = x.to_bits();
        (v.s[2 * i], v.s[2 * i + 1]) = (b as u32, (b >> 32) as u32);
    };
    if raw & 0x0FE0_0FD0 == 0x0C40_0B10 {
        // vmov dM, rT, rT2 / vmov rT, rT2, dM
        let (t, t2) = (((raw >> 12) & 0xF) as usize, ((raw >> 16) & 0xF) as usize);
        if dm >= 16 || t == 15 || t2 == 15 {
            return Some(None);
        }
        if raw & (1 << 20) != 0 {
            if t == t2 {
                return Some(None);
            }
            (r[t], r[t2]) = (v.s[2 * dm], v.s[2 * dm + 1]);
        } else {
            (v.s[2 * dm], v.s[2 * dm + 1]) = (r[t], r[t2]);
        }
        return Some(Some(()));
    }
    if raw & 0x0F20_0F00 == 0x0D00_0B00 {
        // vldr / vstr.64
        let base = r[((raw >> 16) & 0xF) as usize];
        let off = (raw & 0xFF) * 4;
        let a = if raw & (1 << 23) != 0 { base.wrapping_add(off) } else { base.wrapping_sub(off) };
        if dd >= 16 || a & 3 != 0 || !mem.inside(a, 8) {
            return Some(None);
        }
        if raw & (1 << 20) != 0 {
            (v.s[2 * dd], v.s[2 * dd + 1]) = (mem.read(a, 4), mem.read(a + 4, 4));
        } else {
            mem.write(a, 4, v.s[2 * dd]);
            mem.write(a + 4, 4, v.s[2 * dd + 1]);
        }
        return Some(Some(()));
    }
    if raw & 0x0E00_0F00 == 0x0C00_0B00 {
        // vldm / vstm.64: IA, IA! or DB!
        let rn = ((raw >> 16) & 0xF) as usize;
        let words = raw & 0xFF;
        let (p, u, w) = (raw >> 24 & 1, raw >> 23 & 1, raw >> 21 & 1);
        let start = match (p, u) {
            (0, 1) => r[rn],
            (1, 0) if w == 1 => r[rn].wrapping_sub(4 * words),
            _ => return Some(None),
        };
        if words == 0 || words & 1 != 0 || dd + words as usize / 2 > 16 || start & 3 != 0 || !mem.inside(start, 4 * words) {
            return Some(None);
        }
        for i in 0..words as usize {
            let a = start + 4 * i as u32;
            if raw & (1 << 20) != 0 { v.s[2 * dd + i] = mem.read(a, 4) } else { mem.write(a, 4, v.s[2 * dd + i]) }
        }
        if w == 1 {
            r[rn] = if u == 1 { r[rn].wrapping_add(4 * words) } else { r[rn].wrapping_sub(4 * words) };
        }
        return Some(Some(()));
    }
    if raw & 0x0F00_0F10 != 0x0E00_0B00 || dd >= 16 || dn >= 16 || dm >= 16 {
        return Some(None);
    }
    let (a, b, acc) = (rf64(get(v, dn)), rf64(get(v, dm)), rf64(get(v, dd)));
    let neg = raw & (1 << 6) != 0;
    let res = match raw & 0x00B0_0000 {
        // vmla / vmls / vnmls / vnmla: the product rounded (and flushed), then the sum
        0x0000_0000 => res64(a * b).and_then(|p| res64(acc + if neg { -p } else { p })),
        0x0010_0000 => res64(a * b).and_then(|p| res64(-acc + if neg { -p } else { p })),
        0x0020_0000 => res64(if neg { -(a * b) } else { a * b }),
        0x0030_0000 => res64(if neg { a - b } else { a + b }),
        0x0080_0000 if !neg => res64(a / b),
        0x00B0_0000 => match ((raw >> 16) & 0xF, (raw >> 6) & 3) {
            (0x0, 3) => Some(f64::from_bits(get(v, dm).to_bits() & 0x7FFF_FFFF_FFFF_FFFF)), // vabs: no flush
            (0x1, 1) => Some(-get(v, dm)), // vneg: no flush
            (0x1, 3) => res64(b.sqrt()),
            (0x4, _) => {
                // vcmp / vcmpe: no operand flush
                let (x, y) = (get(v, dd), get(v, dm));
                v.nzcv = if x.is_nan() || y.is_nan() { 0x3 } else if x == y { 0x6 } else if x < y { 0x8 } else { 0x2 } << 28;
                return Some(Some(()));
            }
            (0x7, 3) => {
                // vcvt.f32.f64 sD, dM: tiny (before rounding) or denormal is +0
                let sd = (((raw >> 12) & 0xF) << 1 | ((raw >> 22) & 1)) as usize;
                let x = b as f32;
                let tiny = b != 0.0 && b.abs() < f32::MIN_POSITIVE as f64;
                v.s[sd] = if tiny || x.is_subnormal() { 0 } else { x.to_bits() };
                return Some(Some(()));
            }
            (0x8, 1) => {
                // vcvt.f64.u32 dD, sM
                let sm = ((raw & 0xF) << 1 | ((raw >> 5) & 1)) as usize;
                put(v, dd, v.s[sm] as f64);
                return Some(Some(()));
            }
            (0x8, 3) => {
                // vcvt.f64.s32 dD, sM
                let sm = ((raw & 0xF) << 1 | ((raw >> 5) & 1)) as usize;
                put(v, dd, v.s[sm] as i32 as f64);
                return Some(Some(()));
            }
            (0xC | 0xD, 3) => {
                // vcvt.u32 / .s32.f64 sD, dM: toward zero, saturating, NaN is 0
                let sd = (((raw >> 12) & 0xF) << 1 | ((raw >> 22) & 1)) as usize;
                v.s[sd] = if (raw >> 16) & 1 != 0 { b as i32 as u32 } else { b as u32 };
                return Some(Some(()));
            }
            _ => return Some(None),
        },
        _ => return Some(None),
    };
    let Some(res) = res else {
        return Some(None); // a result at the smallest normal
    };
    put(v, dd, res);
    Some(Some(()))
}

/// An ARMCC jump table: `and r12, rX, #(n-1); add pc, pc, r12, lsl #2; nop; b case0; ...`,
/// each case a short group ending with a branch to the common end (the last falls through).
fn random_switch(rng: &mut Rng) -> Vec<Op> {
    let src = [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 12];
    let n = [2usize, 4][rng.below(2) as usize];
    let cases: Vec<Vec<u32>> = (0..n)
        .map(|_| {
            let mut v = random_instructions(rng, 14);
            if rng.below(2) == 0 {
                let c = if rng.below(3) == 0 { rng.below(14) } else { 14 };
                v.extend(random_instructions(rng, c));
            }
            v
        })
        .collect();
    let x = src[rng.below(src.len() as u32) as usize];
    let mut out = vec![
        Op::Raw(0xE200_C000 | (x << 16) | (n as u32 - 1)), // and r12, rX, #(n-1)
        Op::Raw(0xE08F_F10C),                              // add pc, pc, r12, lsl #2
        Op::Raw(0xE1A0_0000),                              // nop
    ];
    // Op positions relative to the first table entry.
    let mut case_start = Vec::with_capacity(n);
    let mut at = n;
    for (i, c) in cases.iter().enumerate() {
        case_start.push(at);
        at += c.len() + usize::from(i + 1 < n);
    }
    let end = at;
    for (k, &cs) in case_start.iter().enumerate() {
        out.push(Op::Skip(14, (cs - k - 1) as u32));
    }
    for (i, c) in cases.iter().enumerate() {
        out.extend(c.iter().map(|&w| Op::Raw(w)));
        if i + 1 < n {
            let here = case_start[i] + c.len();
            out.push(Op::Skip(14, (end - here - 1) as u32));
        }
    }
    out
}

/// A straight run of `len` slots of function `k`: instruction groups, forward calls
/// (from functions that saved lr, some conditional), conditional returns (`ret` with
/// a condition) and conditional skips over whole slots inside the run.
fn random_run(rng: &mut Rng, body: &mut Vec<Op>, len: u32, k: usize, helpers: usize, saves: bool, ret: &[u32]) {
    let mut slots: Vec<Vec<Op>> = Vec::new();
    for _ in 0..len {
        let cond = if rng.below(10) < 7 { 14 } else { rng.below(14) };
        slots.push(match rng.below(16) {
            10..=11 if saves && k < helpers => {
                let call_cond = if rng.below(4) == 0 { rng.below(14) } else { 14 };
                vec![Op::Call(k + 1 + rng.below((helpers - k) as u32) as usize, call_cond)]
            }
            12 if rng.below(3) == 0 => {
                let c = rng.below(14) << 28;
                ret.iter().map(|&w| Op::Raw(c | (w & 0x0FFF_FFFF))).collect()
            }
            13 => {
                // A diamond: a group under a condition, then one under the opposite condition.
                let c = rng.below(14);
                let mut v: Vec<Op> = random_instructions(rng, c).into_iter().map(Op::Raw).collect();
                let other = random_instructions(rng, c ^ 1);
                v.extend(other.into_iter().map(Op::Raw));
                v
            }
            14 => random_switch(rng),
            15 if saves && k < helpers => {
                // An indirect call through the dispatcher: ldr r12, =f_t; blx<cond> r12.
                let target = k + 1 + rng.below((helpers - k) as u32) as usize;
                let call_cond = if rng.below(4) == 0 { rng.below(14) } else { 14 };
                vec![Op::FnLit(target), Op::Raw((call_cond << 28) | 0x012F_FF3C)]
            }
            _ => random_instructions(rng, cond).into_iter().map(Op::Raw).collect(),
        });
    }
    // Some instruction slots become PC-relative loads from the function's literal pool.
    for slot in slots.iter_mut() {
        if matches!(slot.as_slice(), [Op::Raw(_)]) && rng.below(8) == 0 {
            let cond = if rng.below(10) < 7 { 14 } else { rng.below(14) };
            let kind = rng.below(7);
            let reg = match kind {
                5 => [0u32, 2, 4, 6][rng.below(4) as usize],                         // ldrd: an even pair
                6 => rng.below(16),                                                  // vldr: s0-s15
                _ => [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 12][rng.below(10) as usize],
            };
            let lit = rng.below(if kind == 5 { LITERALS as u32 - 1 } else { LITERALS as u32 });
            *slot = vec![Op::Lit(cond, kind, reg, lit, rng.below(4))];
        }
    }
    for i in 0..slots.len() {
        if rng.below(5) == 0 {
            let n = 1 + rng.below((slots.len() - i).min(3) as u32) as usize;
            let words: usize = slots[i..i + n].iter().map(Vec::len).sum();
            body.push(Op::Skip(rng.below(15), words as u32));
        }
        body.extend_from_slice(&slots[i]);
    }
}

/// `add rD, r9, #page * 0x1000; sub rD, rD, #back`: a pointer `back` bytes below the start
/// of the region's page `page` (1-7).
fn pointer_below_page(rd: u32, page: u32, back: u32) -> [u32; 2] {
    [0xE289_0A00 | (rd << 12) | page, 0xE240_0000 | (rd << 16) | (rd << 12) | back]
}

/// A loop counted down in r10 (4-40 iterations) that streams through memory: one or two
/// read pointers (r4, r5) and one or two write pointers (r6, r7), post-indexed by the
/// element size, each starting a few elements below a page boundary so that the loop's
/// read cache and write-page TLB change page mid-loop. Between them, ALU ops on r0-r3 and
/// r12, a compare with a predicated store behind a write pointer, and sometimes a VLDR
/// through a read pointer. The function saved r4-r7 and r10; `at` is where the ops go in
/// its body (the loop branches back to an op index of the body).
fn stream_loop(rng: &mut Rng, at: usize) -> Vec<Op> {
    let mut out = Vec::new();
    let n = 4 + rng.below(37);
    let size = [1u32, 2, 4][rng.below(3) as usize];
    let (reads, writes) = (1 + rng.below(2), 1 + rng.below(2));
    let mut ptrs = vec![4u32];
    if reads == 2 {
        ptrs.push(5);
    }
    ptrs.push(6);
    if writes == 2 {
        ptrs.push(7);
    }
    for &rd in &ptrs {
        // A few elements below a page (crossing it mid-loop), or below a later one.
        let back = size * rng.below(n.min(255 / size) + 1);
        out.extend(pointer_below_page(rd, 1 + rng.below(7), back).map(Op::Raw));
    }
    out.push(Op::Raw(0xE3A0_A000 | n)); // mov r10, #n
    let start = out.len();
    let regs = [0u32, 1, 2, 3, 12];
    let pick = |rng: &mut Rng| regs[rng.below(regs.len() as u32) as usize];
    // ldr / ldrb / ldrh rT, [rN], #size and the matching stores
    let access = |load: bool, rn: u32, rt: u32| match size {
        4 => 0xE480_0000 | ((load as u32) << 20) | (rn << 16) | (rt << 12) | 4,
        1 => 0xE4C0_0000 | ((load as u32) << 20) | (rn << 16) | (rt << 12) | 1,
        _ => 0xE0C0_00B2 | ((load as u32) << 20) | (rn << 16) | (rt << 12),
    };
    let mut body = Vec::new();
    for &rn in ptrs.iter().filter(|&&r| r < 6) {
        body.push(access(true, rn, pick(rng)));
    }
    for _ in 0..rng.below(3) {
        // add, eor, orr, sub rD, rN, rM
        let op = [0xE080_0000u32, 0xE020_0000, 0xE180_0000, 0xE040_0000][rng.below(4) as usize];
        body.push(op | (pick(rng) << 16) | (pick(rng) << 12) | pick(rng));
    }
    if size == 4 && rng.below(3) == 0 {
        // vldr sD, [r4, #-4]: the word just read
        body.push(0xED14_0A01 | ((rng.below(16) >> 1) << 12) | ((rng.below(2)) << 22));
    }
    for &rn in ptrs.iter().filter(|&&r| r >= 6) {
        body.push(access(false, rn, pick(rng)));
    }
    if rng.below(2) == 0 {
        // cmp rA, rB; str<cond> rT, [r6, #-size] (the element just written; word or byte)
        body.push(0xE150_0000 | (pick(rng) << 16) | pick(rng));
        let cond = rng.below(14);
        let (st, off) = if size == 4 { (0x0500_0000u32, 4) } else { (0x0540_0000, size) };
        body.push((cond << 28) | st | (6 << 16) | (pick(rng) << 12) | off);
    }
    // Shuffle the body a little: the order of independent accesses varies in real loops.
    if body.len() > 2 && rng.below(2) == 0 {
        let i = rng.below(body.len() as u32 - 1) as usize;
        if body[i] >> 28 == 0xE && body[i + 1] >> 28 == 0xE && body[i] & 0x0FF0_0000 != 0x0150_0000 {
            body.swap(i, i + 1);
        }
    }
    out.extend(body.into_iter().map(Op::Raw));
    out.push(Op::Raw(0xE25A_A001)); // subs r10, r10, #1
    out.push(Op::Back(at + start)); // bne start
    out
}

/// The shape of loop the write-page TLB (`wtlb`) takes: only unconditional ALU ops and
/// accesses without writeback, `ldr`/`ldrb rD, [r4, r5{, lsl #2}]` and `str`/`strb rT, [r6,
/// r5{, lsl #2}]` (index r5 counting up from 0) and `str`/`strh rT, [r7, #off]` (r7 advanced
/// by an `add` each iteration), r4/r6/r7 a few elements below page boundaries, r10 = 4-40.
/// `at` is where the ops go in the function body.
fn indexed_loop(rng: &mut Rng, at: usize) -> Vec<Op> {
    let mut out = Vec::new();
    let n = 4 + rng.below(37);
    let word = rng.below(2) == 0;
    let size = if word { 4 } else { 1 };
    for rd in [4u32, 6, 7] {
        let back = size * rng.below(n.min(255 / size) + 1);
        out.extend(pointer_below_page(rd, 1 + rng.below(7), back).map(Op::Raw));
    }
    out.push(Op::Raw(0xE3A0_5000)); // mov r5, #0
    out.push(Op::Raw(0xE3A0_A000 | n)); // mov r10, #n
    let start = out.len();
    let regs = [0u32, 1, 2, 3, 12];
    let pick = |rng: &mut Rng| regs[rng.below(regs.len() as u32) as usize];
    let scaled = if word { 2 << 7 } else { 0 }; // lsl #2 for words
    let byte = if word { 0 } else { 1 << 22 };
    let mut body = vec![0xE794_0005 | byte | scaled | (pick(rng) << 12)]; // ldr(b) rD, [r4, r5{, lsl #2}]
    for _ in 0..rng.below(3) {
        let op = [0xE080_0000u32, 0xE020_0000, 0xE180_0000, 0xE040_0000][rng.below(4) as usize];
        body.push(op | (pick(rng) << 16) | (pick(rng) << 12) | pick(rng));
    }
    body.push(0xE786_0005 | byte | scaled | (pick(rng) << 12)); // str(b) rT, [r6, r5{, lsl #2}]
    if rng.below(3) != 0 {
        // str rT, [r7, #0-12] or strh rT, [r7, #0-6], r7 advanced by 4 (or 2) below
        let (store, step) = if rng.below(2) == 0 {
            (0xE587_0000 | (4 * rng.below(4)), 4)
        } else {
            let off = 2 * rng.below(4);
            (0xE1C7_00B0 | (off & 0xF), 2)
        };
        body.push(store | (pick(rng) << 12));
        body.push(0xE287_7000 | step); // add r7, r7, #step
    }
    if body.len() > 2 && rng.below(2) == 0 {
        let i = rng.below(body.len() as u32 - 1) as usize;
        body.swap(i, i + 1);
    }
    out.extend(body.into_iter().map(Op::Raw));
    out.push(Op::Raw(0xE285_5001)); // add r5, r5, #1
    out.push(Op::Raw(0xE25A_A001)); // subs r10, r10, #1
    out.push(Op::Back(at + start)); // bne start
    out
}

/// A leaf's 3x4 / 4x4 matrix: `add r12, r9, #off; vldmia r12, {s0-s(n-1)}` (12-16 words,
/// sometimes across a page), ops on them, and the same pointer again with `vstmia r12,
/// {...}` (the leaf VLDM promotion keeps the lanes in host registers).
fn leaf_matrix(rng: &mut Rng) -> (Vec<Op>, Vec<Op>) {
    let n = 12 + rng.below(5);
    let mut pointer = Vec::new();
    if rng.below(2) == 0 {
        pointer.extend(pointer_below_page(12, 1 + rng.below(7), 4 * rng.below(n + 1)).map(Op::Raw));
    } else {
        pointer.push(Op::Raw(0xE289_C000 | (4 * rng.below(40)))); // add r12, r9, #off
    }
    let mut load = pointer.clone();
    load.push(Op::Raw(0xEC9C_0A00 | n)); // vldmia r12, {s0-s(n-1)}
    let mut store = pointer;
    store.push(Op::Raw(0xEC8C_0A00 | n)); // vstmia r12, {s0-s(n-1)}
    (load, store)
}

/// A random program: function 0 is the entry (saves r4-r11, lr; points r11 at the
/// region middle); the others are called forward only (no recursion), some saving
/// r4-r7, r10 and lr, some leaves that clobber what they like and return with
/// `bx lr`. Functions that save r10 may run part of their body in a loop counted
/// down in r10.
fn random_program(rng: &mut Rng) -> Vec<u32> {
    let helpers = 1 + rng.below(4) as usize;
    let mut funcs: Vec<Vec<Op>> = Vec::new();
    for k in 0..=helpers {
        let saves = k == 0 || rng.below(2) == 0;
        let ret: &[u32] = if k == 0 {
            &[0xE8BD_8FF0] // pop {r4-r11, pc}
        } else if saves {
            &[0xECBD_8B04, 0xE8BD_84F0] // vpop {d8-d9}; pop {r4-r7, r10, pc}
        } else {
            &[0xE12F_FF1E] // bx lr
        };
        let mut body = Vec::new();
        if k == 0 {
            body.push(Op::Raw(0xE92D_4FF0)); // push {r4-r11, lr}
            body.push(Op::Raw(0xE289_B901)); // add r11, r9, #0x4000
        } else if saves {
            body.push(Op::Raw(0xE92D_44F0)); // push {r4-r7, r10, lr}
            body.push(Op::Raw(0xED2D_8B04)); // vpush {d8-d9}
        } else {
            // Discovery takes a literal-pool code pointer as a function only when the code
            // there starts unconditionally (pointer_entry_roots), as real functions do.
            body.push(Op::Raw(0xE320_F000)); // nop
        }
        let matrix = if !saves && k != 0 && rng.below(3) == 0 { Some(leaf_matrix(rng)) } else { None };
        if let Some((load, _)) = &matrix {
            body.extend(load.iter().cloned());
        }
        let len = 2 + rng.below(8);
        random_run(rng, &mut body, len, k, helpers, saves, ret);
        if saves && rng.below(3) == 0 {
            let ops = if rng.below(2) == 0 { stream_loop(rng, body.len()) } else { indexed_loop(rng, body.len()) };
            body.extend(ops);
        }
        if saves && rng.below(3) == 0 {
            body.push(Op::Raw(0xE3A0_A001 + rng.below(3))); // mov r10, #1..3
            let start = body.len();
            let len = 2 + rng.below(6);
            random_run(rng, &mut body, len, k, helpers, saves, ret);
            body.push(Op::Raw(0xE25A_A001)); // subs r10, r10, #1
            body.push(Op::Back(start)); // bne start
        }
        let len = 1 + rng.below(6);
        random_run(rng, &mut body, len, k, helpers, saves, ret);
        if let Some((_, store)) = matrix {
            body.extend(store);
        }
        // A helper that saved nothing may end in a tail call to a later one, sometimes only on
        // a condition (then it returns itself otherwise).
        if !saves && k != 0 && k < helpers && rng.below(3) == 0 {
            let t = k + 1 + rng.below((helpers - k) as u32) as usize;
            let cond = if rng.below(2) == 0 { 14 } else { rng.below(14) };
            body.push(Op::Tail(t, cond)); // then its own `bx lr` (reached when the condition fails)
        }
        body.extend(ret.iter().map(|&w| Op::Raw(w)));
        funcs.push(body);
    }
    let mut starts = Vec::new();
    let mut pc = PROGRAM_BASE;
    let fn_lits = |f: &Vec<Op>| f.iter().filter(|op| matches!(op, Op::FnLit(_))).count();
    for f in &funcs {
        starts.push(pc);
        pc += 4 * (f.len() + LITERALS + fn_lits(f)) as u32;
    }
    let branch = |cond: u32, from: u32, to: u32| (cond << 28) | 0x0A00_0000 | ((to.wrapping_sub(from + 8) as i32 >> 2) as u32 & 0x00FF_FFFF);
    let mut code = Vec::new();
    for (k, f) in funcs.iter().enumerate() {
        let mut addr_lits = Vec::new();
        for (i, op) in f.iter().enumerate() {
            let at = starts[k] + 4 * i as u32;
            code.push(match *op {
                Op::Raw(raw) => raw,
                Op::Call(t, cond) => branch(cond, at, starts[t]) | (1 << 24),
                Op::Tail(t, cond) => branch(cond, at, starts[t]),
                Op::Skip(cond, n) => branch(cond, at, at + 4 + 4 * n),
                Op::Back(to) => branch(1, at, starts[k] + 4 * to as u32),
                Op::FnLit(t) => {
                    let off = starts[k] + 4 * (f.len() + LITERALS + addr_lits.len()) as u32 - (at + 8);
                    addr_lits.push(starts[t]);
                    0xE59F_C000 | off // ldr r12, [pc, #off]
                }
                Op::Lit(cond, kind, reg, lit, byte) => {
                    let off = starts[k] + 4 * (f.len() as u32 + lit) - (at + 8);
                    let mode3 = |o: u32, bits: u32| 0x01DF_0000 | (reg << 12) | ((o & 0xF0) << 4) | bits | (o & 0xF);
                    (cond << 28)
                        | match kind {
                            1 => 0x05DF_0000 | (reg << 12) | (off + byte),            // ldrb rd, [pc, #off]
                            2 if off + 2 < 256 => mode3(off + (byte & 2), 0xB0),  // ldrh
                            3 if off + 2 < 256 => mode3(off + (byte & 2), 0xF0),  // ldrsh
                            4 if off + 3 < 256 => mode3(off + byte, 0xD0),        // ldrsb
                            5 if off < 256 => mode3(off, 0xD0) & !(1 << 20),      // ldrd rd, [pc, #off]
                            6 if off < 1024 => 0x0D9F_0A00 | ((reg >> 1) << 12) | ((reg & 1) << 22) | (off / 4), // vldr
                            5 => 0x059F_0000 | (reg << 12) | off,        // out of reach: ldr
                            6 => 0x059F_0000 | ((reg & 7) << 12) | off,
                            _ => 0x059F_0000 | (reg << 12) | off,                // ldr rd, [pc, #off]
                        }
                }
            });
        }
        for _ in 0..LITERALS {
            code.push(match rng.below(5) {
                0 => [0u32, 1, 0xFFFF_FFFF, 0x8000_0000, 0x3F80_0000, 0xC020_0000][rng.below(6) as usize],
                1 => (((rng.next() as u32 as i32) >> rng.below(31)) as f32).to_bits(),
                _ => rng.next() as u32,
            });
        }
        code.extend(addr_lits);
    }
    code
}

/// MUL, MLA and the long multiplies (ARMv6: S sets N and Z, C and V stay).
fn multiply(raw: u32, r: &mut [u32; 16], flags: &mut [bool; 4]) {
    let (rm, rs) = (r[(raw & 0xF) as usize], r[((raw >> 8) & 0xF) as usize]);
    let (hi, lo) = (((raw >> 16) & 0xF) as usize, ((raw >> 12) & 0xF) as usize);
    let set = raw & (1 << 20) != 0;
    if raw & (1 << 23) == 0 {
        let mut v = rm.wrapping_mul(rs);
        if raw & (1 << 21) != 0 {
            v = v.wrapping_add(r[lo]);
        }
        r[hi] = v;
        if set {
            (flags[0], flags[1]) = (v >> 31 != 0, v == 0);
        }
    } else {
        let mut v = if raw & (1 << 22) != 0 { (rm as i32 as i64 * rs as i32 as i64) as u64 } else { rm as u64 * rs as u64 };
        if raw & (1 << 21) != 0 {
            v = v.wrapping_add(((r[hi] as u64) << 32) | r[lo] as u64);
        }
        (r[lo], r[hi]) = (v as u32, (v >> 32) as u32);
        if set {
            (flags[0], flags[1]) = (v >> 63 != 0, v == 0);
        }
    }
}

/// `v` saturated to a signed `bits`-bit value (1-32), as its 32-bit pattern.
fn sat_signed(v: i64, bits: u32) -> u32 {
    let (lo, hi) = (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1);
    v.clamp(lo, hi) as u32
}
/// `v` saturated to an unsigned `bits`-bit value (0-31).
fn sat_unsigned(v: i64, bits: u32) -> u32 {
    v.clamp(0, (1i64 << bits) - 1) as u32
}
fn half(x: u32, top: bool) -> i64 {
    (if top { x >> 16 } else { x & 0xFFFF }) as u16 as i16 as i64
}

/// The ARMv5TE / ARMv6 media and halfword multiply instructions `random_media` makes
/// (no GE or Q flag effects are modelled: they set none of N, Z, C, V). `None`: not one
/// of them; `Some(None)`: an UNPREDICTABLE register choice.
/// ARMv6 parallel add/subtract (SADD16 .. UHSUB8): `(Rd, GE)` for Rn = `n`, Rm = `m`, the GE
/// nibble only for the S and U forms (the others leave it). `None` when `raw` is not one.
fn parallel_add_sub(raw: u32, n: u32, m: u32) -> Option<(u32, Option<u32>)> {
    if (raw & 0x0F80_0F10) != 0x0600_0F10 {
        return None;
    }
    let (op1, op2) = ((raw >> 20) & 7, (raw >> 5) & 7);
    let (signed, kind) = match op1 {
        1 => (true, 'g'),  // S: wraps, sets GE
        2 => (true, 'q'),  // Q: saturates
        3 => (true, 'h'),  // SH: halves
        5 => (false, 'g'), // U
        6 => (false, 'q'), // UQ
        7 => (false, 'h'), // UH
        _ => return None,
    };
    let bits: u32 = if op2 >= 4 { 8 } else { 16 };
    let lane = |v: u32, i: u32| {
        let x = (v >> (bits * i)) & ((1 << bits) - 1);
        if signed { ((x << (32 - bits)) as i32 >> (32 - bits)) as i64 } else { x as i64 }
    };
    // Per lane i of the result: (Rn lane, Rm lane, subtract)
    let ops: Vec<(i64, i64, bool)> = match op2 {
        0 => vec![(lane(n, 0), lane(m, 0), false), (lane(n, 1), lane(m, 1), false)], // add16
        1 => vec![(lane(n, 0), lane(m, 1), true), (lane(n, 1), lane(m, 0), false)],  // asx
        2 => vec![(lane(n, 0), lane(m, 1), false), (lane(n, 1), lane(m, 0), true)],  // sax
        3 => vec![(lane(n, 0), lane(m, 0), true), (lane(n, 1), lane(m, 1), true)],   // sub16
        4 => (0..4).map(|i| (lane(n, i), lane(m, i), false)).collect(),             // add8
        7 => (0..4).map(|i| (lane(n, i), lane(m, i), true)).collect(),              // sub8
        _ => return None,
    };
    let (lo, hi) = if signed { (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1) } else { (0, (1i64 << bits) - 1) };
    let (mut out, mut ge) = (0u32, 0u32);
    for (i, &(x, y, sub)) in ops.iter().enumerate() {
        let r = if sub { x - y } else { x + y };
        let v = match kind {
            'q' => r.clamp(lo, hi),
            'h' => r >> 1,
            _ => r,
        };
        out |= ((v as u32) & ((1u32 << bits) - 1)) << (bits * i as u32);
        let set = if signed { r >= 0 } else if sub { r >= 0 } else { r > hi };
        if set {
            ge |= (if bits == 16 { 3 } else { 1 }) << ((bits / 8) * i as u32);
        }
    }
    Some((out, (kind == 'g').then_some(ge)))
}

fn media_step(raw: u32, r: &mut [u32; 16]) -> Option<Option<()>> {
    let reg = |shift: u32| ((raw >> shift) & 0xF) as usize;
    let (r16, r12, r8, r0) = (reg(16), reg(12), reg(8), reg(0));
    let v = *r;
    let long = |r: &mut [u32; 16], lo: usize, hi: usize, x: i64| {
        (r[lo], r[hi]) = (x as u32, (x as u64 >> 32) as u32);
    };
    let acc64 = |lo: usize, hi: usize| (((v[hi] as u64) << 32) | v[lo] as u64) as i64;
    if let Some((x, _)) = parallel_add_sub(raw, v[r16], v[r0]) {
        r[r12] = x;
        return Some(Some(()));
    }
    match raw & 0x0FF0_00F0 {
        0x0040_0090 => {
            // umaal rdlo, rdhi, rn, rm
            if r12 == r16 {
                return Some(None);
            }
            let x = v[r0] as u64 * v[r8] as u64 + v[r12] as u64 + v[r16] as u64;
            long(r, r12, r16, x as i64);
            return Some(Some(()));
        }
        0x0780_0010 => {
            // usad8 / usada8 rd, rn, rm, ra
            let sum: u32 = (0..4).map(|i| ((v[r0] >> (8 * i)) as u8).abs_diff((v[r8] >> (8 * i)) as u8) as u32).sum();
            r[r16] = if r12 == 15 { sum } else { sum.wrapping_add(v[r12]) };
            return Some(Some(()));
        }
        _ => {}
    }
    match raw & 0x0FF0_0090 {
        0x0100_0080 | 0x0140_0080 | 0x0160_0080 => {
            let p = half(v[r0], raw & 0x20 != 0) * half(v[r8], raw & 0x40 != 0);
            match raw & 0x0FF0_0000 {
                0x0100_0000 => r[r16] = (p as u32).wrapping_add(v[r12]), // smlaxy
                0x0160_0000 => r[r16] = p as u32,                         // smulxy
                _ => {
                    // smlalxy
                    if r12 == r16 {
                        return Some(None);
                    }
                    long(r, r12, r16, acc64(r12, r16).wrapping_add(p));
                }
            }
            return Some(Some(()));
        }
        0x0120_0080 => {
            // smlawy (bit 5 clear) / smulwy (bit 5 set)
            let p = ((v[r0] as i32 as i64 * half(v[r8], raw & 0x40 != 0)) >> 16) as u32;
            r[r16] = if raw & 0x20 != 0 { p } else { p.wrapping_add(v[r12]) };
            return Some(Some(()));
        }
        _ => {}
    }
    match raw & 0x0FF0_0FF0 {
        0x0100_0050 | 0x0120_0050 | 0x0140_0050 | 0x0160_0050 => {
            // qadd / qsub / qdadd / qdsub rd, rm, rn
            let (m, n) = (v[r0] as i32 as i64, v[r16] as i32 as i64);
            let n = if raw & 0x0040_0000 != 0 { sat_signed(2 * n, 32) as i32 as i64 } else { n };
            r[r12] = sat_signed(if raw & 0x0020_0000 != 0 { m - n } else { m + n }, 32);
            return Some(Some(()));
        }
        0x06A0_0F30 | 0x06E0_0F30 => {
            // ssat16 / usat16 rd, #sat, rn
            let bits = (raw >> 16) & 0xF;
            let one = |h: i64| if raw & 0x0040_0000 != 0 { sat_unsigned(h, bits) } else { sat_signed(h, bits + 1) } & 0xFFFF;
            r[r12] = one(half(v[r0], false)) | (one(half(v[r0], true)) << 16);
            return Some(Some(()));
        }
        _ => {}
    }
    match raw & 0x0FFF_0FF0 {
        0x06BF_0F30 => r[r12] = v[r0].swap_bytes(),                                          // rev
        0x06BF_0FB0 => r[r12] = ((v[r0] & 0x00FF_00FF) << 8) | ((v[r0] >> 8) & 0x00FF_00FF), // rev16
        0x06FF_0FB0 => r[r12] = ((((v[r0] & 0xFF) << 8) | ((v[r0] >> 8) & 0xFF)) as u16 as i16 as i32) as u32, // revsh
        _ => match raw & 0x0FF0_0030 {
            0x0680_0010 => {
                // pkhbt / pkhtb rd, rn, rm, shift
                let imm = (raw >> 7) & 31;
                r[r12] = if raw & 0x40 == 0 {
                    (v[r16] & 0xFFFF) | ((v[r0] << imm) & 0xFFFF_0000)
                } else {
                    (v[r16] & 0xFFFF_0000) | (((v[r0] as i32) >> if imm == 0 { 31 } else { imm }) as u32 & 0xFFFF)
                };
            }
            0x06A0_0010 | 0x06B0_0010 | 0x06E0_0010 | 0x06F0_0010 => {
                // ssat / usat rd, #sat, rn{, shift}
                let imm = (raw >> 7) & 31;
                let operand = if raw & 0x40 != 0 {
                    (v[r0] as i32 >> if imm == 0 { 31 } else { imm }) as i64
                } else {
                    (v[r0] << imm) as i32 as i64
                };
                let bits = (raw >> 16) & 31;
                r[r12] = if raw & 0x0040_0000 != 0 { sat_unsigned(operand, bits) } else { sat_signed(operand, bits + 1) };
            }
            _ => match raw & 0x0FF0_03F0 {
                0x0680_0070 | 0x06C0_0070 => {
                    // sxtab16 / uxtab16 (sxtb16 / uxtb16 with rn = pc)
                    let x = v[r0].rotate_right(((raw >> 10) & 3) * 8);
                    let ext = |b: u32| if raw & 0x0040_0000 != 0 { b & 0xFF } else { (b as u8 as i8 as i16 as u16) as u32 };
                    let (mut lo, mut hi) = (ext(x & 0xFF), ext((x >> 16) & 0xFF));
                    if r16 != 15 {
                        lo = lo.wrapping_add(v[r16]) & 0xFFFF;
                        hi = hi.wrapping_add(v[r16] >> 16) & 0xFFFF;
                    }
                    r[r12] = lo | (hi << 16);
                }
                _ => match raw & 0x0FF0_00D0 {
                    0x0700_0010 | 0x0700_0050 | 0x0740_0010 | 0x0740_0050 => {
                        // smlad / smlsd (smuad / smusd with ra = pc), smlald / smlsld
                        let m = if raw & 0x20 != 0 { v[r8].rotate_right(16) } else { v[r8] };
                        let (p1, p2) = (half(v[r0], false) * half(m, false), half(v[r0], true) * half(m, true));
                        let p = if raw & 0x40 != 0 { p1 - p2 } else { p1 + p2 };
                        if raw & 0x0040_0000 != 0 {
                            if r12 == r16 {
                                return Some(None);
                            }
                            long(r, r12, r16, acc64(r12, r16).wrapping_add(p));
                        } else {
                            r[r16] = if r12 == 15 { p as u32 } else { (p as u32).wrapping_add(v[r12]) };
                        }
                    }
                    0x0750_0010 | 0x0750_00D0 => {
                        // smmla / smmls (smmul with ra = pc), R rounds
                        let p = v[r0] as i32 as i64 * v[r8] as i32 as i64;
                        let a = if r12 == 15 { 0 } else { (v[r12] as i64) << 32 };
                        let mut x = if raw & 0xC0 == 0xC0 { a.wrapping_sub(p) } else { a.wrapping_add(p) };
                        if raw & 0x20 != 0 {
                            x = x.wrapping_add(0x8000_0000);
                        }
                        r[r16] = (x >> 32) as u32;
                    }
                    _ => return None,
                },
            },
        },
    }
    Some(Some(()))
}

/// LDREX / LDREXB / LDREXH and STREX / STREXB / STREXH (`None`: outside the region, an
/// unaligned address, or a register choice the architecture leaves UNPREDICTABLE).
fn exclusive_step(raw: u32, r: &mut [u32; 16], mem: &mut Guest) -> Option<()> {
    let size = match (raw >> 21) & 3 {
        0 => 4,
        2 => 1,
        3 => 2,
        _ => return None, // LDREXD / STREXD
    };
    let rn = ((raw >> 16) & 0xF) as usize;
    let a = r[rn];
    if rn == 15 || a % size != 0 || !mem.inside(a, size) {
        return None;
    }
    if raw & (1 << 20) != 0 {
        let rt = ((raw >> 12) & 0xF) as usize;
        if rt == 15 {
            return None;
        }
        r[rt] = mem.read(a, size);
        mem.exclusive = Some((a, size, mem.stores));
    } else {
        let (rd, rt) = (((raw >> 12) & 0xF) as usize, (raw & 0xF) as usize);
        if rd == 15 || rt == 15 || rd == rn || rd == rt {
            return None;
        }
        let ok = mem.exclusive == Some((a, size, mem.stores));
        if ok {
            mem.write(a, size, r[rt]);
        }
        mem.exclusive = None;
        r[rd] = (!ok) as u32;
    }
    Some(())
}

fn interpret(code: &[u32], r: &mut [u32; 16], flags: &mut [bool; 4], mem: &mut Guest, vfp: &mut Vfp) -> Option<()> {
    r[15] = PROGRAM_BASE;
    for _ in 0..20_000 {
        if mem.stored_to_code {
            return None;
        }
        let pc = r[15];
        if pc == RETURN_PC {
            return Some(());
        }
        let raw = *code.get(((pc.wrapping_sub(PROGRAM_BASE)) / 4) as usize)?;
        r[15] = pc + 4;
        if !condition_holds(raw >> 28, *flags) {
            continue;
        }
        r[15] = pc + 8; // as a base, pc reads 8 ahead
        mem.stack_ok = (raw >> 16) & 0xF == 13;
        let vfp_done = vfp_step(raw, r, flags, mem, vfp);
        r[15] = pc + 4;
        if let Some(done) = vfp_done {
            done?;
        } else if raw & 0x0E00_0000 == 0x0A00_0000 {
            if raw & (1 << 24) != 0 {
                r[14] = pc + 4;
            }
            r[15] = pc.wrapping_add(8).wrapping_add(((raw << 8) as i32 >> 6) as u32);
        } else if raw & 0x0FFF_FFF0 == 0x012F_FF10 {
            r[15] = r[(raw & 0xF) as usize] & !1;
        } else if raw & 0x0FFF_FFF0 == 0x012F_FF30 {
            // blx rm (ARM targets only)
            let target = r[(raw & 0xF) as usize];
            if target & 1 != 0 {
                return None;
            }
            r[14] = pc + 4;
            r[15] = target;
        } else if raw & 0x0F90_0FFF == 0x0190_0F9F || raw & 0x0F90_0FF0 == 0x0180_0F90 {
            exclusive_step(raw, r, mem)?;
        } else if let Some(done) = media_step(raw, r) {
            done?;
        } else if raw & 0x0F00_00F0 == 0x0000_0090 {
            multiply(raw, r, flags);
        } else if raw & 0x0FFF_0FF0 == 0x016F_0F10 {
            r[((raw >> 12) & 0xF) as usize] = r[(raw & 0xF) as usize].leading_zeros();
        } else if matches!(raw & 0x0FF0_03F0, 0x06A0_0070 | 0x06B0_0070 | 0x06E0_0070 | 0x06F0_0070) {
            let v = r[(raw & 0xF) as usize].rotate_right(((raw >> 10) & 3) * 8);
            let ext = match (raw >> 20) & 0xFF {
                0x6A => v as u8 as i8 as i32 as u32,
                0x6B => v as u16 as i16 as i32 as u32,
                0x6E => v & 0xFF,
                _ => v & 0xFFFF,
            };
            let rn = ((raw >> 16) & 0xF) as usize;
            r[((raw >> 12) & 0xF) as usize] = if rn == 15 { ext } else { r[rn].wrapping_add(ext) };
        } else if raw & 0x0C00_0000 == 0 && raw & 0x0E00_0090 != 0x0000_0090 {
            r[15] = pc + 8; // as an operand, pc reads 8 ahead
            let (writes, res, f) = data_processing(raw, r, *flags);
            r[15] = pc + 4;
            if writes {
                r[((raw >> 12) & 0xF) as usize] = res;
            }
            *flags = f;
        } else {
            let before15 = r[15];
            mem.stack_ok = (raw >> 16) & 0xF == 13;
            r[15] = pc + 8; // as a base, pc reads 8 ahead
            load_store(raw, r, mem, flags[2])?;
            if raw & 0x0E10_8000 == 0x0810_8000 {
                r[15] &= !1; // ldm with pc: a return
            } else {
                r[15] = before15;
            }
        }
    }
    None
}

/// `FUZZ_N` (program count) and `FUZZ_SEED` change the run for longer local fuzzing;
/// `FUZZ_TRACE` prints each program before it runs (to find one that crashes).
#[test]
fn translated_random_programs_match_an_arm_interpreter() {
    let _exclusive = exclusive();
    use starboard_ctr_discover::discover::discover_program;
    let mut rng = Rng(std::env::var("FUZZ_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(0xFACE_B00C_0123_4567));
    let (mut checked, mut programs, mut bad) = (0usize, 0usize, Vec::<String>::new());
    let mut checked_f64 = 0usize; // runs of programs with double-precision VFP instructions
    let mut checked_slow = 0usize; // runs with slow pages
    let accesses_before = REGION_ACCESSES.load(Ordering::Relaxed);
    let (mut skipped_model, mut skipped_runtime) = (0usize, 0usize);
    let (mut functions, mut calls) = (0usize, 0usize);
    let trace = std::env::var_os("FUZZ_TRACE").is_some();
    for _ in 0..std::env::var("FUZZ_N").ok().and_then(|v| v.parse().ok()).unwrap_or(160) {
        let code = random_program(&mut rng);
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut exheader = vec![0u8; 0x400];
        exheader[0x10..0x14].copy_from_slice(&PROGRAM_BASE.to_le_bytes());
        exheader[0x14..0x18].copy_from_slice(&((bytes.len() as u32).div_ceil(4096)).to_le_bytes());
        exheader[0x18..0x1C].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
        let Ok((program, _)) = discover_program(&bytes, &exheader, "title") else {
            continue;
        };
        let funcs = crate::ir::build_ir_from_program(&program, &bytes, None, &HashSet::new());
        functions += funcs.len();
        calls += funcs.iter().map(|f| f.direct_calls.len()).sum::<usize>();
        if !funcs.iter().any(|f| f.entry == PROGRAM_BASE) {
            continue;
        }
        if bytes.len() > 4096 {
            continue;
        }
        let Some(mut m) = Machine::new_with_code(&funcs, true, Some((PROGRAM_BASE, &bytes))) else {
            return;
        };
        programs += 1;
        let mut host = vec![0u8; 0x8000];
        let mut pages = Vec::new();
        m.map_region(FUZZ_GUEST, &mut host, &mut pages);
        let (mut code_page, mut code_pages) = (vec![0u8; 4096], Vec::new());
        code_page[..bytes.len()].copy_from_slice(&bytes);
        m.map_read_only(PROGRAM_BASE, &mut code_page, &mut code_pages);
        for run in 0..6 {
            let x = rng.next();
            for (j, byte) in host.iter_mut().enumerate() {
                *byte = (x.rotate_left(j as u32 % 59) as u8) ^ (j as u8).wrapping_mul(13);
            }
            let mut r = [0u32; 16];
            for (j, v) in r.iter_mut().enumerate().take(13) {
                *v = match (rng.next() % 4, j) {
                    (0, _) => [0, 1, 31, 32, 0x8000_0000, 0xFFFF_FFFF][rng.below(6) as usize],
                    _ => rng.next() as u32,
                };
            }
            r[9] = FUZZ_GUEST;
            r[13] = FUZZ_GUEST + 0x7F00;
            r[14] = RETURN_PC;
            let mut flags = [x & 1 != 0, x & 2 != 0, x & 4 != 0, x & 8 != 0];
            let start = r;
            let start_flags = flags;
            let mut vfp = start_vfp(&mut rng);
            let start_s = vfp.s;
            let mut want_mem = host.clone();
            let ok = interpret(&code, &mut r, &mut flags, &mut fuzz_guest(&mut want_mem, &bytes), &mut vfp);
            if ok.is_none() {
                skipped_model += 1;
                continue; // outside what the interpreter models
            }
            m.set_start(&start, start_flags, &start_s);
            if trace {
                eprintln!("program {programs} run {run} code {code:08x?} start {start:08x?} flags {start_flags:?}");
            }
            // A third of the runs make some pages write-slow, some of those also read-slow (a page
            // is never read-slow but write-fast in the runtime): the cold paths and the runtime's
            // memory helpers (stubbed over the same region) do those accesses.
            let (slow_read, slow_write) = if rng.below(3) == 0 {
                let w = 1 + rng.below(255);
                (w & rng.below(256), w)
            } else {
                (0, 0)
            };
            m.set_slow_pages(FUZZ_GUEST, &mut host, &mut pages, slow_read, slow_write);
            let misc_before = MISC_CALLS.load(Ordering::Relaxed);
            let wild_before = wild_mark();
            // Odd runs give each entry only 1-5 blocks: block-limit exits and resumes everywhere.
            let budget = if run % 2 == 1 { 1 + rng.below(5) } else { 1_000_000 };
            let fast = m.run_with_budget(PROGRAM_BASE, FZ, budget);
            // Not a runtime path to skip: media instructions compiled as loads did this.
            if let Some(wild) = went_wild(wild_before) {
                if bad.len() < 6 {
                    bad.push(format!(
                        "program {programs} run {run} code {code:08x?}\n  start {start:08x?} flags {start_flags:?} slow pages r{slow_read:02x} w{slow_write:02x}: native code accessed {wild:#010x}, outside the region"
                    ));
                }
                continue;
            }
            if !fast || MISC_CALLS.load(Ordering::Relaxed) != misc_before {
                skipped_runtime += 1;
                continue; // the runtime ran (stubbed here)
            }
            checked += 1;
            checked_slow += usize::from(slow_write != 0);
            // (not counting the helpers' vpush / vpop of d8-d9)
            checked_f64 += usize::from(
                code.iter().any(|&w| w & 0x0C00_0F00 == 0x0C00_0B00 && !matches!(w, 0xED2D_8B04 | 0xECBD_8B04)),
            );
            let got: [u32; 15] = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 15) }.try_into().unwrap();
            let vfp_diff = m.vfp_differences(&vfp);
            if (got[..] != r[..15] || host != want_mem || !vfp_diff.is_empty()) && bad.len() < 6 {
                let first_diff = host.iter().zip(&want_mem).position(|(a, b)| a != b);
                bad.push(format!(
                    "program {programs} run {run} code {code:08x?}\n  start {start:08x?} flags {start_flags:?} slow pages r{slow_read:02x} w{slow_write:02x} s {:08x?}\n  native    {got:08x?}\n  reference {:08x?} memory differs at {first_diff:?} vfp {vfp_diff}",
                    &start_s[..16],
                    &r[..15]
                ));
            }
        }
    }
    REGION_LEN.store(0, Ordering::Relaxed);
    eprintln!(
        "exec_tests: {checked} random-program runs checked over {programs} programs ({functions} functions, {calls} direct calls, {checked_f64} runs with f64, {checked_slow} with slow pages, {} runtime memory accesses; skipped: {skipped_model} outside the model, {skipped_runtime} runtime)",
        REGION_ACCESSES.load(Ordering::Relaxed) - accesses_before
    );
    assert!(bad.is_empty(), "translated random programs differ from the interpreter:\n{}", bad.join("\n"));
    assert!(programs > 100 && checked > programs * 3, "too few random programs ran");
}

/// Discovers and translates `code` (at PROGRAM_BASE), then runs it from `start`
/// and from the interpreter; `None` when the case left the region or the runtime ran.
/// The flag says whether memory and s0-s15 also match.
fn run_program(code: &[u32], start: &[u32; 16], flags: [bool; 4], host: &mut Vec<u8>) -> Option<([u32; 15], [u32; 15], bool)> {
    use starboard_ctr_discover::discover::discover_program;
    let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut exheader = vec![0u8; 0x400];
    exheader[0x10..0x14].copy_from_slice(&PROGRAM_BASE.to_le_bytes());
    exheader[0x14..0x18].copy_from_slice(&((bytes.len() as u32).div_ceil(4096)).to_le_bytes());
    exheader[0x18..0x1C].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
    let (program, _) = discover_program(&bytes, &exheader, "title").ok()?;
    let funcs = crate::ir::build_ir_from_program(&program, &bytes, None, &HashSet::new());
    if bytes.len() > 4096 {
        return None;
    }
    let mut m = Machine::new_with_code(&funcs, true, Some((PROGRAM_BASE, &bytes)))?;
    let (mut code_page, mut code_pages) = (vec![0u8; 4096], Vec::new());
    code_page[..bytes.len()].copy_from_slice(&bytes);
    m.map_read_only(PROGRAM_BASE, &mut code_page, &mut code_pages);
    let mut r = *start;
    let mut f = flags;
    let mut want_mem = host.clone();
    let mut vfp = start_vfp(&mut Rng(start.iter().fold(0x9E37_79B9_7F4A_7C15, |h, &v| (h ^ v as u64).wrapping_mul(0x100_0000_01B3))));
    let start_s = vfp.s;
    interpret(code, &mut r, &mut f, &mut fuzz_guest(&mut want_mem, &bytes), &mut vfp)?;
    let mut pages = Vec::new();
    m.map_region(FUZZ_GUEST, host, &mut pages);
    m.set_start(start, flags, &start_s);
    let misc_before = MISC_CALLS.load(Ordering::Relaxed);
    let wild_before = wild_mark();
    let fast = m.run(PROGRAM_BASE, FZ);
    REGION_LEN.store(0, Ordering::Relaxed);
    let got: [u32; 15] = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 15) }.try_into().unwrap();
    if went_wild(wild_before).is_some() {
        return Some((got, r[..15].try_into().unwrap(), false)); // a failure, not a skip
    }
    if !fast || MISC_CALLS.load(Ordering::Relaxed) != misc_before {
        return None;
    }
    Some((got, r[..15].try_into().unwrap(), *host == want_mem && m.vfp_differences(&vfp).is_empty()))
}

/// STR pc ending a block (the next word is a branch target) stores and falls through: the
/// terminal emitter took any Rt = 15 single transfer for LDR pc, which leaves its block.
#[test]
fn translated_str_pc_at_a_block_end_falls_through() {
    let _exclusive = exclusive();
    // push; cmp r0, #0; beq L; str pc, [r9]; L: add r1, r1, #1; pop
    let code = [0xE92D_4FF0, 0xE350_0000, 0x0A00_0000, 0xE589_F000, 0xE281_1001, 0xE8BD_8FF0];
    for r0 in [0u32, 1] {
        let mut host = vec![0u8; 0x8000];
        let mut start = [0u32; 16];
        start[0] = r0;
        start[1] = 7;
        start[9] = FUZZ_GUEST;
        start[13] = FUZZ_GUEST + 0x7F00;
        start[14] = RETURN_PC;
        let (got, want, mem_ok) = run_program(&code, &start, [false; 4], &mut host)
            .unwrap_or_else(|| panic!("r0={r0}: the run left native code"));
        assert!(got == want && mem_ok && got[1] == 8, "r0={r0}: native {got:08x?}, reference {want:08x?}, memory {mem_ok}");
        let stored = u32::from_le_bytes(host[..4].try_into().unwrap());
        assert_eq!(stored, if r0 == 0 { 0 } else { PROGRAM_BASE + 12 + 8 }, "r0={r0}: STR pc stores its address + 8");
    }
}

/// A call to a helper that reads the word after its call site (`LDR Rt, [LR], #4`, the
/// RVCT floating-point compare helpers) continues after that word: the helper returns to
/// the call + 8, where discovery has the caller's next block.
#[test]
fn translated_inline_argument_call_resumes_past_the_word() {
    let _exclusive = exclusive();
    use starboard_ctr_discover::discover::discover_program;
    // push {r4, lr}; bl H; .word 0x806DB6DB; mov r0, #7; pop {r4, pc}; nop
    // H: ldr r1, [lr], #4; bx lr
    let code: [u32; 8] = [0xE92D_4010, 0xEB00_0003, 0x806D_B6DB, 0xE3A0_0007, 0xE8BD_8010, 0xE1A0_0000, 0xE49E_1004, 0xE12F_FF1E];
    let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut exheader = vec![0u8; 0x400];
    exheader[0x10..0x14].copy_from_slice(&PROGRAM_BASE.to_le_bytes());
    exheader[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
    exheader[0x18..0x1C].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
    let (program, _) = discover_program(&bytes, &exheader, "title").unwrap();
    let funcs = crate::ir::build_ir_from_program(&program, &bytes, None, &HashSet::new());
    let mut m = Machine::new_with_code(&funcs, true, Some((PROGRAM_BASE, &bytes))).expect("the program compiles");
    let (mut code_page, mut code_pages) = (vec![0u8; 4096], Vec::new());
    code_page[..bytes.len()].copy_from_slice(&bytes);
    m.map_read_only(PROGRAM_BASE, &mut code_page, &mut code_pages);
    let mut host = vec![0u8; 0x8000];
    let mut pages = Vec::new();
    m.map_region(FUZZ_GUEST, &mut host, &mut pages);
    let mut start = [0u32; 16];
    start[13] = FUZZ_GUEST + 0x7F00;
    m.set_start(&start, [false; 4], &[0u32; 32]);
    let misc_before = MISC_CALLS.load(Ordering::Relaxed);
    m.run(PROGRAM_BASE, FZ);
    REGION_LEN.store(0, Ordering::Relaxed);
    let got: [u32; 15] = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 15) }.try_into().unwrap();
    assert_eq!(MISC_CALLS.load(Ordering::Relaxed), misc_before, "the run stopped at an address without code");
    assert_eq!((got[0], got[1]), (7, 0x806D_B6DB), "registers {got:08x?}");
}

/// Runs `code` natively only (no reference model): whether it called the runtime's misc
/// helper (the stub, which leaves the instruction undone).
fn asks_the_runtime(code: &[u32], start: &[u32; 16], host: &mut Vec<u8>) -> bool {
    use starboard_ctr_discover::discover::discover_program;
    let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut exheader = vec![0u8; 0x400];
    exheader[0x10..0x14].copy_from_slice(&PROGRAM_BASE.to_le_bytes());
    exheader[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
    exheader[0x18..0x1C].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
    let (program, _) = discover_program(&bytes, &exheader, "title").unwrap();
    let funcs = crate::ir::build_ir_from_program(&program, &bytes, None, &HashSet::new());
    let Some(mut m) = Machine::new_with_code(&funcs, true, Some((PROGRAM_BASE, &bytes))) else { return true };
    let (mut code_page, mut code_pages) = (vec![0u8; 4096], Vec::new());
    code_page[..bytes.len()].copy_from_slice(&bytes);
    m.map_read_only(PROGRAM_BASE, &mut code_page, &mut code_pages);
    let mut pages = Vec::new();
    m.map_region(FUZZ_GUEST, host, &mut pages);
    m.set_start(start, [false; 4], &[0u32; 32]);
    let misc_before = MISC_CALLS.load(Ordering::Relaxed);
    m.run(PROGRAM_BASE, FZ);
    REGION_LEN.store(0, Ordering::Relaxed);
    MISC_CALLS.load(Ordering::Relaxed) != misc_before
}

#[test]
fn translated_flags_cross_calls() {
    let _exclusive = exclusive();
    // f0: push {r4-r11, lr} ... pop {r4-r11, pc}; f1 after it.
    let programs: [(&str, Vec<u32>); 11] = [
        // cmn r2, r3; bl f1 | f1: push {r4-r7, lr}; adc r0, r0, #0; pop {r4-r7, pc}
        ("flags into a callee", vec![0xE92D_4FF0, 0xE172_0003, 0xEB00_0000, 0xE8BD_8FF0, 0xE92D_40F0, 0xE2A0_0000, 0xE8BD_80F0]),
        // cmn r2, r3; cmnlt r6, r7, ror #13; bl f1 | the same f1
        ("conditional flags into a callee", vec![
            0xE92D_4FF0, 0xE172_0003, 0xB176_06E7, 0xEB00_0000, 0xE8BD_8FF0, 0xE92D_40F0, 0xE2A0_0000, 0xE8BD_80F0,
        ]),
        // bl f1; adc r0, r0, #0 | f1: push {r4-r7, lr}; cmp r2, r3; pop {r4-r7, pc}
        ("flags out of a callee", vec![0xE92D_4FF0, 0xEB00_0001, 0xE2A0_0000, 0xE8BD_8FF0, 0xE92D_40F0, 0xE152_0003, 0xE8BD_80F0]),
        // cmn r2, r3; bl f1 | f1: adc r0, r0, #0; bx lr
        ("flags into a leaf", vec![0xE92D_4FF0, 0xE172_0003, 0xEB00_0000, 0xE8BD_8FF0, 0xE2A0_0000, 0xE12F_FF1E]),
        // cmn r2, r3; str r1, [r9, #0xac0]; bl f1 | f1: push; adc r0, r0, #0; pop
        ("flags over a store into a callee", vec![
            0xE92D_4FF0, 0xE172_0003, 0xE589_1AC0, 0xEB00_0000, 0xE8BD_8FF0, 0xE92D_40F0, 0xE2A0_0000, 0xE8BD_80F0,
        ]),
        // cmn r2, r3; ldr r5, [r9, #0x40]; bl f1 | the same f1
        ("flags over a load into a callee", vec![
            0xE92D_4FF0, 0xE172_0003, 0xE599_5040, 0xEB00_0000, 0xE8BD_8FF0, 0xE92D_40F0, 0xE2A0_0000, 0xE8BD_80F0,
        ]),
        // cmn r2, r3; cmnlt r6, r7, ror #13; str r1, [r9, #0xac0]; bl f1 | the same f1
        ("conditional flags over a store into a callee", vec![
            0xE92D_4FF0, 0xE172_0003, 0xB176_06E7, 0xE589_1AC0, 0xEB00_0000, 0xE8BD_8FF0, 0xE92D_40F0, 0xE2A0_0000,
            0xE8BD_80F0,
        ]),
        // cmn r2, r3; str r1, [r9, #0xac0]; adc r4, r4, #0 (flags still read here)
        ("flags over a store", vec![0xE92D_4FF0, 0xE172_0003, 0xE589_1AC0, 0xE2A0_0000, 0xE8BD_8FF0]),
        // bl f2; bl f1 | f1: push; adc r0, r0, #0; pop | f2: push; cmp r2, r3; pop
        ("flags from one callee into the next", vec![
            0xE92D_4FF0, 0xEB00_0004, 0xEB00_0000, 0xE8BD_8FF0, 0xE92D_40F0, 0xE2A0_0000, 0xE8BD_80F0, 0xE92D_40F0,
            0xE152_0003, 0xE8BD_80F0,
        ]),
        // bl f2; bl f1 | f1: adc r0, r0, #0; bx lr | f2: cmp r2, r3; bx lr (leaves)
        ("flags from one leaf into the next", vec![
            0xE92D_4FF0, 0xEB00_0003, 0xEB00_0000, 0xE8BD_8FF0, 0xE2A0_0000, 0xE12F_FF1E, 0xE152_0003, 0xE12F_FF1E,
        ]),
        // cmn r2, r3; bl f1; bl f2 | f1: teq r3, #0x6d; bx lr (writes N and Z only) | f2: adc r0, r0, #0; bx lr
        ("flags through a leaf that writes only N and Z", vec![
            0xE92D_4FF0, 0xE172_0003, 0xEB00_0001, 0xEB00_0002, 0xE8BD_8FF0, 0xE333_006D, 0xE12F_FF1E, 0xE2A0_0000,
            0xE12F_FF1E,
        ]),
    ];
    let mut rng = Rng(0x1357_2468_ACE0_BDF1);
    let mut bad = Vec::new();
    let mut checked = 0usize;
    for (name, code) in &programs {
        for _ in 0..24 {
            let mut start = [0u32; 16];
            for v in start.iter_mut().take(13) {
                *v = if rng.below(3) == 0 { [0u32, 1, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF][rng.below(5) as usize] } else { rng.next() as u32 };
            }
            start[9] = FUZZ_GUEST;
            start[13] = FUZZ_GUEST + 0x7F00;
            start[14] = RETURN_PC;
            let flags = [rng.below(2) == 1, rng.below(2) == 1, rng.below(2) == 1, rng.below(2) == 1];
            let mut host = vec![0u8; 0x8000];
            let Some((got, want, _)) = run_program(code, &start, flags, &mut host) else {
                continue;
            };
            checked += 1;
            if got[0] != want[0] && bad.iter().filter(|b: &&String| b.starts_with(name)).count() < 2 {
                bad.push(format!("{name}: r2={:#x} r3={:#x} flags_in={flags:?}: native r0={:#x}, reference r0={:#x}", start[2], start[3], got[0], want[0]));
            }
        }
    }
    eprintln!("exec_tests: {checked} flag-across-call runs checked");
    assert!(bad.is_empty(), "flags across calls differ:\n{}", bad.join("\n"));
}

/// Programs that the random-program test found to differ, cut down to a few
/// instructions. Both are emitter flag liveness bugs in `emitter/mod.rs`.
#[test]
fn translated_flag_liveness_regressions() {
    let _exclusive = exclusive();
    let programs: [(&str, Vec<u32>); 2] = [
        // f0: push {r4-r11, lr}; bl f1; pop {r4-r11, pc}
        // f1: push {r4-r7, lr}; mvncss r0, #0xe10; rscs r2, r7, r0, ror r7; ldr r2, [r9, #0x978];
        //     teq r5, r3, lsr r9; adc r0, r0, #0; pop {r4-r7, pc}
        // The shift amount of the TEQ is r9 & 0xFF = 0, so TEQ keeps the C of RSCS. The block
        // liveness treated "may write C" as "kills C", dropped the RSCS flags before the load
        // and the ADC read a stale C.
        ("register-shifted TEQ keeps C", vec![
            0xE92D_4FF0, 0xEB00_0000, 0xE8BD_8FF0, 0xE92D_40F0, 0x23F7_0EE1, 0xE0F7_2770, 0xE599_2978, 0xE135_0933,
            0xE2A0_0000, 0xE8BD_80F0,
        ]),
        // f0: push {r4-r11, lr}; bl f1; eorvc r5, r5, r8, lsr r8; bl f2; pop {r4-r11, pc}
        // f1 (inlined leaf): adds r12, r8, r5, ror r8; bx lr
        // f2: push {r4-r7, lr}; andle r3, r5, r7, lsl r3; pop {r4-r7, pc}
        // The flags of the inlined leaf live only in w24 after it, but the next block counted
        // them as clean, so the call to f2 did not store them and f2 read stale flags.
        ("flags of an inlined leaf into a callee", vec![
            0xE92D_4FF0, 0xEB00_0002, 0x7025_5838, 0xEB00_0002, 0xE8BD_8FF0, 0xE098_C875, 0xE12F_FF1E, 0xE92D_40F0,
            0xD005_3317, 0xE8BD_80F0,
        ]),
    ];
    let mut rng = Rng(0x0123_4567_89AB_CDEF);
    let (mut checked, mut bad) = (0usize, Vec::new());
    for (name, code) in &programs {
        for _ in 0..60 {
            let mut start = [0u32; 16];
            for v in start.iter_mut().take(13) {
                *v = if rng.below(4) == 0 { [0u32, 1, 31, 32, 0x8000_0000, 0xFFFF_FFFF][rng.below(6) as usize] } else { rng.next() as u32 };
            }
            start[9] = FUZZ_GUEST;
            start[13] = FUZZ_GUEST + 0x7F00;
            start[14] = RETURN_PC;
            let x = rng.next();
            let flags = [x & 1 != 0, x & 2 != 0, x & 4 != 0, x & 8 != 0];
            let mut host: Vec<u8> = (0..0x8000usize).map(|j| (x.rotate_left(j as u32 % 59) as u8) ^ (j as u8).wrapping_mul(13)).collect();
            let Some((got, want, mem_ok)) = run_program(code, &start, flags, &mut host) else {
                continue;
            };
            checked += 1;
            if (got != want || !mem_ok) && bad.iter().filter(|b: &&String| b.starts_with(name)).count() < 2 {
                let d: Vec<String> =
                    (0..15).filter(|&i| got[i] != want[i]).map(|i| format!("r{i} native {:#x} reference {:#x}", got[i], want[i])).collect();
                bad.push(format!("{name}: start {start:08x?} flags {flags:?}: {} memory same {mem_ok}", d.join(", ")));
            }
        }
    }
    assert!(checked > 100, "too few runs");
    assert!(bad.is_empty(), "flag liveness regressions differ:\n{}", bad.join("\n"));
}

/// Runs each program from 60 random starts and returns the differences found (at most two each).
fn regression_differences(programs: &[(&str, Vec<u32>)]) -> (usize, Vec<String>) {
    let mut rng = Rng(0x0123_4567_89AB_CDEF);
    let (mut checked, mut bad) = (0usize, Vec::new());
    for (name, code) in programs {
        for _ in 0..60 {
            let mut start = [0u32; 16];
            for v in start.iter_mut().take(13) {
                *v = if rng.below(4) == 0 { [0u32, 1, 31, 32, 0x8000_0000, 0xFFFF_FFFF][rng.below(6) as usize] } else { rng.next() as u32 };
            }
            start[9] = FUZZ_GUEST;
            start[13] = FUZZ_GUEST + 0x7F00;
            start[14] = RETURN_PC;
            let x = rng.next();
            let flags = [x & 1 != 0, x & 2 != 0, x & 4 != 0, x & 8 != 0];
            let mut host: Vec<u8> = (0..0x8000usize).map(|j| (x.rotate_left(j as u32 % 59) as u8) ^ (j as u8).wrapping_mul(13)).collect();
            let Some((got, want, mem_ok)) = run_program(code, &start, flags, &mut host) else {
                continue;
            };
            checked += 1;
            if (got != want || !mem_ok) && bad.iter().filter(|b: &&String| b.starts_with(name)).count() < 2 {
                let d: Vec<String> =
                    (0..15).filter(|&i| got[i] != want[i]).map(|i| format!("r{i} native {:#x} reference {:#x}", got[i], want[i])).collect();
                bad.push(format!("{name}: start {start:08x?} flags {flags:?}: {} memory and VFP same {mem_ok}", d.join(", ")));
            }
        }
    }
    (checked, bad)
}

#[test]
fn translated_slow_path_regressions() {
    let _exclusive = exclusive();
    let programs: [(&str, Vec<u32>); 1] = [
        // f0: push {r4-r11, lr}; add r11, r9, #0x4000; bl f1; mov r0, r5; mov r3, r8; pop {r4-r11, pc}
        // f1: ldmda r11, {r5, r8}; bne +2; umlals r5, r8, r6, r1; bpl +1; mvn r2, r5, ror #9;
        //     ldmda r11, {r4}; andspl r6, r6, r2, lsl #4; nop; ldrsh r12, [r11], #24; nop; bx lr
        // Both LDMs cross a page and take the slow path, which passes the register list in w2;
        // the read-only leaf kept r8 in w2, and the csw wrapper flushed the list into r8.
        ("an LDM slow path and a guest register in w2", vec![
            0xE92D_4FF0, 0xE289_B901, 0xEB00_0002, 0xE1A0_0005, 0xE1A0_3008, 0xE8BD_8FF0, 0xE81B_0120, 0x1A00_0001,
            0xE0B8_5196, 0x5A00_0000, 0xE1E7_24E5, 0xE81B_0010, 0x5016_6202, 0xE1A0_0000, 0xE0DB_C1F8, 0xE1A0_0000,
            0xE12F_FF1E,
        ]),
    ];
    let (checked, bad) = regression_differences(&programs);
    assert!(checked > 40, "too few runs");
    assert!(bad.is_empty(), "slow path regressions differ:\n{}", bad.join("\n"));
}

#[test]
fn translated_same_condition_tail_cache_regression() {
    let _exclusive = exclusive();
    let programs: [(&str, Vec<u32>); 1] = [
        // push {r4-r11, lr}; add r11, r9, #0x4000; ldr r12, [r11, #12]!; stmdahi r11!, {r2, r3, r6};
        // bhi +1; nop; ldmdb r11!, {r1, r5}; pop {r4-r11, pc}
        // The STMDAHI runs only on the taken BHI edge, but the block's read cache (r11 after
        // the LDR) was handed to the joining block, so the LDMDB read from the old r11.
        ("a conditional STM writeback before a same-condition branch", vec![
            0xE92D_4FF0, 0xE289_B901, 0xE5BB_C00C, 0x882B_004C, 0x8A00_0000, 0xE1A0_0000, 0xE93B_0022, 0xE8BD_8FF0,
        ]),
    ];
    let (checked, bad) = regression_differences(&programs);
    assert!(checked > 40, "too few runs");
    assert!(bad.is_empty(), "same-condition tail cache regression differs:\n{}", bad.join("\n"));
}

#[test]
fn translated_jump_table_dirty_regression() {
    let _exclusive = exclusive();
    let programs: [(&str, Vec<u32>); 1] = [
        // f0: push {r4-r11, lr}; bl f1; mvns r0, r4, lsr #6; add r0, r0, #1; add r0, r0, #2;
        //     and r12, r8, #1; add pc, pc, r12, lsl #2; nop; b c0; b c1; c0: nop; b end; c1: nop;
        //     end: blne f1; pop {r4-r11, pc}
        // f1: push {r4, lr}; strh r0, [r9, #0xb6]; pop {r4, pc}
        // The call-site dirty dataflow (BS3) did not follow the jump table's SwitchCase edges,
        // so r0 looked clean at BLNE: not stored for f1, then reloaded stale after it.
        ("a register written before a jump table and read by a later callee", vec![
            0xE92D_4FF0, 0xEB00_000C, 0xE1F3_0324, 0xE280_0001, 0xE280_0002, 0xE208_C001, 0xE08F_F10C, 0xE320_F000,
            0xEA00_0000, 0xEA00_0001, 0xE320_F000, 0xEA00_0000, 0xE320_F000, 0x1B00_0000, 0xE8BD_8FF0, 0xE92D_4010,
            0xE1C9_0BB6, 0xE8BD_8010,
        ]),
    ];
    let (checked, bad) = regression_differences(&programs);
    assert!(checked > 40, "too few runs");
    assert!(bad.is_empty(), "jump table dirty regression differs:\n{}", bad.join("\n"));
}

/// SM3DL's string equality at 0x292308 (`#1` in the profile, the one function the game
/// build turns into an 8-byte SWAR scan, BO1), an ldrb copy of it and a strlen loop, on
/// strings that end anywhere around 8-byte words and 4 KiB pages, equal or differing.
#[test]
fn translated_string_loops_match_the_interpreter() {
    let _exclusive = exclusive();
    const CALLER: &[u32] = &[0xE92D_4FF0, 0xEB00_0001, 0xE350_0000, 0xE8BD_8FF0];
    let programs: [(&str, Vec<u32>); 3] = [
        // ldrsb r3, [r1], #1; ldrsb r2, [r0], #1; cmp r2, r3; bne ne; loop: cmp r2, #0; beq eq;
        // ldrsb r2, [r0], #1; ldrsb r3, [r1], #1; cmp r2, r3; beq loop; ne: mov r0, #0; bx lr;
        // eq: mov r0, #1; bx lr
        // Each is called from `push {r4-r11, lr}; bl f; cmp r0, #0; pop {r4-r11, pc}`, as the game
        // calls it (the compare after the call leaves the loop's flags dead, which BO1 needs).
        ("string equality (0x292308)", [CALLER, &[
            0xE0D1_30D1, 0xE0D0_20D1, 0xE152_0003, 0x1A00_0005, 0xE352_0000, 0x0A00_0005, 0xE0D0_20D1, 0xE0D1_30D1,
            0xE152_0003, 0x0AFF_FFF9, 0xE3A0_0000, 0xE12F_FF1E, 0xE3A0_0001, 0xE12F_FF1E,
        ]].concat()),
        // The same with ldrb (unsigned bytes).
        ("string equality, ldrb", [CALLER, &[
            0xE4D1_3001, 0xE4D0_2001, 0xE152_0003, 0x1A00_0005, 0xE352_0000, 0x0A00_0005, 0xE4D0_2001, 0xE4D1_3001,
            0xE152_0003, 0x0AFF_FFF9, 0xE3A0_0000, 0xE12F_FF1E, 0xE3A0_0001, 0xE12F_FF1E,
        ]].concat()),
        // mov r2, r0; loop: ldrb r1, [r2], #1; cmp r1, #0; bne loop; sub r0, r2, r0; sub r0, r0, #1; bx lr
        ("strlen", [CALLER, &[0xE1A0_2000, 0xE4D2_1001, 0xE351_0000, 0x1AFF_FFFC, 0xE042_0000, 0xE240_0001, 0xE12F_FF1E]].concat()),
    ];
    let mut rng = Rng(0x5EED_57A1_C0DE_0001);
    let (mut checked, mut bad) = (0usize, Vec::new());
    for (name, code) in &programs {
        for _ in 0..600 {
            // Two strings in the 32 KiB region: the second a copy of the first, maybe changed
            // at one byte or ending earlier; both placed at any alignment, often just before a
            // 4 KiB page boundary.
            let mut host: Vec<u8> = (0..0x8000).map(|_| 1 + rng.below(255) as u8).collect();
            let len = [0usize, 1, 7, 8, 9, 15, 16, 31, 64, 200][rng.below(10) as usize] + rng.below(8) as usize;
            let place = |rng: &mut Rng| -> usize {
                let page = 1 + rng.below(6) as usize;
                if rng.below(2) == 0 { page * 4096 - rng.below(len as u32 + 24) as usize } else { 0x800 + rng.below(0x5000) as usize }
            };
            let (a, b) = (place(&mut rng), place(&mut rng));
            if a.abs_diff(b) <= len + 1 {
                continue;
            }
            for i in 0..len {
                host[a + i] = 1 + rng.below(255) as u8;
                host[b + i] = host[a + i];
            }
            host[a + len] = 0;
            host[b + len] = 0;
            match rng.below(3) {
                0 if len > 0 => host[b + rng.below(len as u32) as usize] ^= 1 + rng.below(255) as u8, // differ
                1 if len > 0 => host[b + rng.below(len as u32) as usize] = 0,                         // end earlier
                _ => {}
            }
            let mut start = [0u32; 16];
            start[0] = FUZZ_GUEST + a as u32;
            start[1] = FUZZ_GUEST + b as u32;
            start[2] = rng.next() as u32;
            start[3] = rng.next() as u32;
            start[9] = FUZZ_GUEST;
            start[13] = FUZZ_GUEST + 0x7F00;
            start[14] = RETURN_PC;
            let flags = [rng.below(2) == 1, rng.below(2) == 1, rng.below(2) == 1, rng.below(2) == 1];
            let Some((got, want, mem_ok)) = run_program(code, &start, flags, &mut host) else {
                continue;
            };
            checked += 1;
            if (got != want || !mem_ok) && bad.iter().filter(|x: &&String| x.starts_with(name)).count() < 3 {
                let d: Vec<String> =
                    (0..15).filter(|&i| got[i] != want[i]).map(|i| format!("r{i} native {:#x} reference {:#x}", got[i], want[i])).collect();
                bad.push(format!("{name}: a={a:#x} b={b:#x} len={len}: {}", d.join(", ")));
            }
        }
    }
    eprintln!("exec_tests: {checked} string-loop runs checked");
    assert!(checked > 1200, "too few string runs");
    assert!(bad.is_empty(), "string loops differ:\n{}", bad.join("\n"));
}

#[test]
fn translated_vstm_page_cross_regression() {
    let _exclusive = exclusive();
    // f0: push {r4-r11, lr}; add r11, r9, #0x4000; bl f1; pop {r4-r11, pc}
    // f1: 3 nops; add r2, r2, r1; add r3, r3, r2; add r4, r4, r3; add r12, r12, r4;
    //     stmdb r11!, {r0}; vstmia r11, {s6-s9}; 6 nops; bx lr
    // The VSTM crosses a page: its slow path calls the two-page helper, which uses x15/x16
    // for the second page. The leaf (too long to inline) reads no memory, so the planner
    // had put r12 in one of them. The nops keep it out of the caller.
    let nop = 0xE320_F000;
    let programs: [(&str, Vec<u32>); 1] = [("a VSTM across a page in a leaf without reads", vec![
        0xE92D_4FF0, 0xE289_B901, 0xEB00_0000, 0xE8BD_8FF0, nop, nop, nop, 0xE082_2001, 0xE083_3002, 0xE084_4003,
        0xE08C_C004, 0xE92B_0001, 0xEC8B_3A04, nop, nop, nop, nop, nop, nop, 0xE12F_FF1E,
    ])];
    let (checked, bad) = regression_differences(&programs);
    assert!(checked > 40, "too few runs");
    assert!(bad.is_empty(), "VSTM page-cross regressions differ:\n{}", bad.join("\n"));
}

#[test]
fn translated_media_at_a_block_end_regression() {
    let _exclusive = exclusive();
    // push {r4-r11, lr}; mov r10, #2; <op> r1, r8, r9; loop: subs r10, r10, #1; bne loop; pop {r4-r11, pc}
    // The loop target ends the block at the media op. Its bits 15-12 are Ra = 15 (none), and the
    // block-terminal dispatch took it for `ldr pc, [...]`: a load from r1 - (r8 << r9) into pc.
    let program = |op: u32| vec![0xE92D_4FF0, 0xE3A0_A002, op, 0xE25A_A001, 0x1AFF_FFFD, 0xE8BD_8FF0];
    let programs: [(&str, Vec<u32>); 3] = [
        ("smuad at a block end", program(0xE701_F918)),
        ("smmul at a block end", program(0xE751_F918)),
        ("usad8 at a block end", program(0xE781_F918)),
    ];
    let (checked, bad) = regression_differences(&programs);
    assert!(checked > 150, "too few runs ({checked}): a media op went wild or to the runtime");
    assert!(bad.is_empty(), "media ops at a block end differ:\n{}", bad.join("\n"));
}

#[test]
fn translated_blx_to_thumb_at_a_block_end_compiles() {
    let _exclusive = exclusive();
    // push {r4-r11, lr}; blx thumb; pop {r4-r11, pc}; thumb: (Thumb code, not translated)
    // The BLX (cond 0xF) ends its block with only a resume edge. The terminal emitter looked
    // for a fall-through edge and panicked, which stopped mixed ARM/Thumb titles from
    // translating at all. It now leaves the BLX to the runtime.
    let code = [0xE92D_4FF0, 0xFA00_0000, 0xE8BD_8FF0, 0x4770_2001];
    let mut host = vec![0u8; 0x8000];
    let start = [0u32, 0, 0, 0, 0, 0, 0, 0, 0, FUZZ_GUEST, 0, 0, 0, FUZZ_GUEST + 0x7F00, RETURN_PC, 0];
    // The run itself goes to the runtime (stubbed) at the BLX: only the translation matters.
    let _ = run_program(&code, &start, [false; 4], &mut host);
}

/// BLX <imm> to Thumb code: guest lr becomes the next ARM instruction and the code leaves
/// with a branch to the Thumb target with bit 0 set (the runtime runs Thumb code, and its
/// return to lr resumes the caller). Both halfword positions of the target (H = 0, 1).
#[test]
fn translated_blx_to_thumb_sets_lr_and_branches_to_the_odd_target() {
    use starboard_ctr_discover::discover::discover_program;
    let _exclusive = exclusive();
    for (blx, target) in [(0xFA00_0000u32, PROGRAM_BASE + 0xC), (0xFB00_0000, PROGRAM_BASE + 0xE)] {
        // push {r4-r11, lr}; blx thumb; pop {r4-r11, pc}; thumb: movs r0, #1; bx lr
        let code = [0xE92D_4FF0, blx, 0xE8BD_8FF0, 0x4770_2001, 0x4770_2001];
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut exheader = vec![0u8; 0x400];
        exheader[0x10..0x14].copy_from_slice(&PROGRAM_BASE.to_le_bytes());
        exheader[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
        exheader[0x18..0x1C].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
        let (program, _) = discover_program(&bytes, &exheader, "title").unwrap();
        let funcs = crate::ir::build_ir_from_program(&program, &bytes, None, &HashSet::new());
        let Some(mut m) = Machine::new_with_code(&funcs, true, Some((PROGRAM_BASE, &bytes))) else { return };
        let (mut code_page, mut code_pages) = (vec![0u8; 4096], Vec::new());
        code_page[..bytes.len()].copy_from_slice(&bytes);
        m.map_read_only(PROGRAM_BASE, &mut code_page, &mut code_pages);
        let mut host = vec![0u8; 0x8000];
        let mut pages = Vec::new();
        m.map_region(FUZZ_GUEST, &mut host, &mut pages);
        let mut start = [0u32; 16];
        start[9] = FUZZ_GUEST;
        start[13] = FUZZ_GUEST + 0x7F00;
        m.set_start(&start, [false; 4], &[0u32; 32]);
        m.run(PROGRAM_BASE, FZ);
        REGION_LEN.store(0, Ordering::Relaxed);
        let lr = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 64)[14] };
        assert_eq!(m.last_flow & 0xFF, 1, "{blx:08x}: not a branch flow ({:#x})", m.last_flow);
        assert_eq!((m.last_flow >> 32) as u32, target | 1, "{blx:08x}: Thumb target");
        assert_eq!(lr, PROGRAM_BASE + 8, "{blx:08x}: guest lr");
        // The pushed frame is below the stack pointer the run started with.
        assert_eq!(u32::from_le_bytes(host[0x7F00 - 4..0x7F00].try_into().unwrap()), 0x00C0_FFEE, "{blx:08x}: pushed lr");
    }
}

/// An UNPREDICTABLE instruction goes to the runtime only when its condition holds: in the
/// middle of a block (STRB with an r15 writeback base) and at a block end (LDM pc! with pc
/// in the list, a terminal), a failed condition skips it natively and the code goes on.
#[test]
fn translated_unpredictable_with_a_failed_condition_is_skipped() {
    let _exclusive = exclusive();
    let programs: [&[u32]; 2] = [
        // push; cmp r0, #0; strbne r1, [pc, #4]!; add r1, r1, #1; pop
        &[0xE92D_4FF0, 0xE350_0000, 0x15EF_1004, 0xE281_1001, 0xE8BD_8FF0],
        // push; cmp r0, #0; ldmne pc!, {r2, pc}; add r1, r1, #1; pop
        &[0xE92D_4FF0, 0xE350_0000, 0x18BF_8004, 0xE281_1001, 0xE8BD_8FF0],
    ];
    for code in programs {
        for r0 in [0u32, 1] {
            let mut host = vec![0u8; 0x8000];
            let mut start = [0u32; 16];
            start[0] = r0;
            start[1] = 0x1234;
            start[9] = FUZZ_GUEST;
            start[13] = FUZZ_GUEST + 0x7F00;
            start[14] = RETURN_PC;
            if r0 == 0 {
                let misc_before = MISC_CALLS.load(Ordering::Relaxed);
                let run = run_program(code, &start, [false; 4], &mut host);
                let (got, want, mem_ok) = run.unwrap_or_else(|| panic!("{code:08x?}: the skipped instruction left native code"));
                assert!(got == want && mem_ok && got[1] == 0x1235, "{code:08x?}: native {got:08x?}, reference {want:08x?}");
                assert_eq!(MISC_CALLS.load(Ordering::Relaxed), misc_before, "{code:08x?}: the runtime ran an instruction whose condition failed");
            } else {
                // The reference model has no such instruction: run the native code alone.
                assert!(asks_the_runtime(code, &start, &mut host), "{code:08x?}: the runtime was not asked to run it");
            }
        }
    }
}

/// A tool, not a check: `MIN_CODE=<comma-separated hex words> cargo test -- --ignored
/// minimize_a_failing_program --nocapture` replaces instructions of a program that
/// differs from the interpreter with NOPs while it still differs, and prints what is left.
#[test]
#[ignore = "a tool: set MIN_CODE"]
fn minimize_a_failing_program() {
    let _exclusive = exclusive();
    let Ok(text) = std::env::var("MIN_CODE") else { return };
    let mut code: Vec<u32> = text.split(',').map(|w| u32::from_str_radix(w.trim().trim_start_matches("0x"), 16).unwrap()).collect();
    let count = |code: &[u32], show: bool| -> (usize, usize) {
        let mut rng = Rng(0x0123_4567_89AB_CDEF);
        let (mut n, mut bad) = (0, 0);
        for _ in 0..40 {
            let mut start = [0u32; 16];
            for v in start.iter_mut().take(13) {
                *v = if rng.below(4) == 0 { [0u32, 1, 31, 32, 0x8000_0000, 0xFFFF_FFFF][rng.below(6) as usize] } else { rng.next() as u32 };
            }
            start[9] = FUZZ_GUEST;
            start[13] = FUZZ_GUEST + 0x7F00;
            start[14] = RETURN_PC;
            let x = rng.next();
            let flags = [x & 1 != 0, x & 2 != 0, x & 4 != 0, x & 8 != 0];
            let mut host: Vec<u8> = (0..0x8000usize).map(|j| (x.rotate_left(j as u32 % 59) as u8) ^ (j as u8).wrapping_mul(13)).collect();
            if let Some((got, want, mem_ok)) = run_program(code, &start, flags, &mut host) {
                n += 1;
                if got != want || !mem_ok {
                    bad += 1;
                    if show && bad <= 3 {
                        let d: Vec<String> = (0..15).filter(|&i| got[i] != want[i]).map(|i| format!("r{i} got {:08x} want {:08x}", got[i], want[i])).collect();
                        eprintln!("  start {:08x?} flags {flags:?} mem_ok {mem_ok}: {}", &start[..13], d.join(", "));
                    }
                }
            }
        }
        (n, bad)
    };
    eprintln!("MIN start {:?}", count(&code, false));
    let keep = |w: u32| (w & 0x0F00_0000) == 0x0B00_0000 || w == 0xE12F_FF1E || (w & 0xFFFF_0000) == 0xE92D_0000 || (w & 0xFFFF_0000) == 0xE8BD_0000 || (w & 0x0E00_0000) == 0x0A00_0000 || (w & 0x0FFF_FFF0) == 0x008F_F100;
    loop {
        let mut changed = false;
        for i in 0..code.len() {
            if keep(code[i]) || code[i] == 0xE320_F000 || code.get(i + 1).is_some_and(|&w| (w & 0x0FFF_FFF0) == 0x008F_F100) {
                continue; // also the bound of a jump table index
            }
            let old = code[i];
            code[i] = 0xE320_F000; // nop (not `mov r0, r0`, which reads and writes r0)
            let (n, bad) = count(&code, false);
            if n > 10 && bad > 0 {
                changed = true;
            } else {
                code[i] = old;
            }
        }
        if !changed {
            break;
        }
    }
    eprintln!("MIN result {:?} code {:08x?}", count(&code, true), code);
}

/// CR-1 + CR-2 differential execution test: exercises dead unpromoted `state.r` store elision
/// and consecutive `is_post_inc` `wcache` reuse/seeding across mid-page, exact 4 KiB page-end,
/// and page-crossing boundaries.
#[test]
fn translated_coalesced_init_dead_stores_and_postinc_wcache() {
    let _exclusive = exclusive();
    let code: [u32; 26] = [
        0xE92D_4FF0, // push {r4-r11, lr} (forces r12 unpromoted while r4-r11 are busy)
        0xE084_4005, // add r4, r4, r5
        0xE086_6007, // add r6, r6, r7
        0xE088_8009, // add r8, r8, r9
        0xE08A_A00B, // add r10, r10, r11
        0xE084_4006, // add r4, r4, r6
        0xE088_800A, // add r8, r8, r10
        0xE085_5007, // add r5, r5, r7
        0xE089_900B, // add r9, r9, r11
        0xE081_1002, // add r1, r1, r2
        0xE083_3001, // add r3, r3, r1
        // Post-inc init-store run 1 (16 bytes, multiple writes to unpromoted r12; ARMv6K ALU ops)
        0xE480_C004, // str r12, [r0], #4
        0xE3A0_C02E, // mov r12, #0x2E
        0xE38C_CC0F, // orr r12, r12, #0x0F00
        0xE480_C004, // str r12, [r0], #4
        0xE3A0_C000, // mov r12, #0
        0xE480_C004, // str r12, [r0], #4
        0xE28C_C055, // add r12, r12, #0x55
        0xE480_C004, // str r12, [r0], #4
        // Break init run with flag-setting op
        0xE292_2001, // adds r2, r2, #1
        // Post-inc init-store run 2 (12 bytes, reuses wcache seeded by run 1)
        0xE480_C004, // str r12, [r0], #4
        0xE3A0_C0CD, // mov r12, #0xCD
        0xE38C_CCAB, // orr r12, r12, #0xAB00
        0xE480_C004, // str r12, [r0], #4
        0xE480_1004, // str r1, [r0], #4
        0xE8BD_8FF0, // pop {r4-r11, pc}
    ];
    for &offset in &[0x100u32, 0xFE8, 0xFF0, 0xFF8, 0xFFC] {
        let mut host = vec![0xAAu8; 0x8000];
        let mut start = [0u32; 16];
        start[0] = FUZZ_GUEST + offset;
        start[1] = 0x1122_3344;
        start[2] = 0x5566_7788;
        start[3] = 0x99AA_BBCC;
        start[12] = 0xDEAD_BEEF;
        start[13] = FUZZ_GUEST + 0x7F00;
        start[14] = RETURN_PC;
        let (got, want, mem_ok) = run_program(&code, &start, [false; 4], &mut host)
            .unwrap_or_else(|| panic!("offset=0x{offset:x}: run left native code"));
        assert!(
            got == want && mem_ok,
            "offset=0x{offset:x}: native {got:08x?} != reference {want:08x?}, mem_ok={mem_ok}"
        );
    }
}

/// CX-1 + CX-4 differential execution test: exercises anchored `PUSH + SUB sp` (`sub_sp_imm = 48`
/// folded bias and `sub_sp_imm = 304 > 256` add-bias) across mid-page, exact 4 KiB page-boundary,
/// and page-straddling stack pointers (testing both fast and cold slow paths), plus `WZR`
/// forwarding into `MOVEQ` (`csel`) and `MOV` (`str wzr`).
#[test]
fn translated_cx_sp_anchor_and_wzr_csel() {
    let _exclusive = exclusive();
    // Case A: sub_sp_imm = 304 (0x130 > 256, exercises add-bias + cold slow-path SP reconstruction).
    let code_large: [u32; 22] = [
        0xE92D_40F0, // push {r4-r7, lr} (20 B)
        0xE24D_DF4C, // sub sp, sp, #304 (0x130)
        0xE58D_0000, // str r0, [sp, #0]
        0xE58D_1008, // str r1, [sp, #8]
        0xE58D_2120, // str r2, [sp, #288]
        0xE084_4005, // add r4, r4, r5
        0xE086_6007, // add r6, r6, r7
        0xE088_8009, // add r8, r8, r9
        0xE08A_A00B, // add r10, r10, r11
        0xE3A0_2000, // mov r2, #0
        0xE350_0000, // cmp r0, #0
        0x01A0_4002, // moveq r4, r2
        0xE1A0_3002, // mov r3, r2
        0xE59D_5000, // ldr r5, [sp, #0]
        0xE59D_6008, // ldr r6, [sp, #8]
        0xE59D_7120, // ldr r7, [sp, #288]
        0xE080_0004, // add r0, r0, r4
        0xE080_0005, // add r0, r0, r5
        0xE080_0006, // add r0, r0, r6
        0xE080_0007, // add r0, r0, r7
        0xE28D_DF4C, // add sp, sp, #304
        0xE8BD_80F0, // pop {r4-r7, pc}
    ];
    // Case B: sub_sp_imm = 48 (0x30 <= 256, exercises folded `off_bias` path!).
    let code_small: [u32; 14] = [
        0xE92D_40F0, // push {r4-r7, lr} (20 B)
        0xE24D_D030, // sub sp, sp, #48
        0xE58D_0000, // str r0, [sp, #0]
        0xE58D_1004, // str r1, [sp, #4]
        0xE58D_202C, // str r2, [sp, #44]
        0xE59D_4000, // ldr r4, [sp, #0]
        0xE59D_5004, // ldr r5, [sp, #4]
        0xE59D_602C, // ldr r6, [sp, #44]
        0xE080_0004, // add r0, r0, r4
        0xE080_0005, // add r0, r0, r5
        0xE080_0006, // add r0, r0, r6
        0xE28D_D030, // add sp, sp, #48
        0xE8BD_80F0, // pop {r4-r7, pc}
        0xE1A0_0000, // nop (padding)
    ];
    for (label, code, sp_offsets) in [
        ("large_304", code_large.as_slice(), &[0x4000u32, 0x4008, 0x4014, 0x4130, 0x4144, 0x4148][..]),
        ("small_48", &code_small[..13], &[0x4000u32, 0x4008, 0x4014, 0x4030, 0x4044, 0x4048][..]),
    ] {
        for &r0_val in &[0u32, 0x1357_9BDF] {
            for &sp_off in sp_offsets {
                let mut host = vec![0x5Au8; 0x8000];
                let mut start = [0u32; 16];
                start[0] = r0_val;
                start[1] = 0x2468_ACE0;
                start[2] = 0xCAFE_BABE;
                start[3] = 0xDEAD_BEEF;
                start[4] = 0x1111_2222;
                start[5] = 0x3333_4444;
                start[6] = 0x5555_6666;
                start[7] = 0x7777_8888;
                start[9] = FUZZ_GUEST;
                start[13] = FUZZ_GUEST + sp_off;
                start[14] = RETURN_PC;
                let (got, want, mem_ok) = run_program(code, &start, [false; 4], &mut host)
                    .unwrap_or_else(|| panic!("{label} sp_off=0x{sp_off:x}: run left native code"));
                assert!(
                    got == want && mem_ok,
                    "{label} r0=0x{r0_val:x} sp_off=0x{sp_off:x}: native {got:08x?} != reference {want:08x?}, mem_ok={mem_ok}"
                );
            }
        }
    }
}

/// CY-1 differential execution test: exercises indirect-call preservation (`0x2FF0 / 0xFFFF_0000`)
/// alongside `indirect_reject_entries` (`OwnerEntry == entry ^ 1`), both for a rejected leaf
/// (no `extra_entries`) and a rejected non-leaf with resume entries (`main_entry_resume_lbl`),
/// invoked via both `BLX` (fast-indirect reject -> `sm3dl_afast_run_loop` `w0 = 1`) and direct `BL`.
#[test]
fn translated_cy1_indirect_preserved_and_rejected_callee() {
    use crate::ir::{EdgeKind, IrBlock, IrEdge, IrFunction, IrInsn};
    let _exclusive = exclusive();

    let caller_pc = PROGRAM_BASE;
    let good_pc = PROGRAM_BASE + 0x100;
    let bad_leaf_pc = PROGRAM_BASE + 0x200;
    let bad_res_pc = PROGRAM_BASE + 0x300;

    let bl_off = |from: u32, to: u32| -> u32 {
        let imm24 = ((to.wrapping_sub(from + 8)) >> 2) & 0x00FF_FFFF;
        0xEB00_0000 | imm24
    };
    let b_off = |cond: u32, from: u32, to: u32| -> u32 {
        let imm24 = ((to.wrapping_sub(from + 8)) >> 2) & 0x00FF_FFFF;
        (cond << 28) | 0x0A00_0000 | imm24
    };

    let caller_b0 = caller_pc;
    let caller_ind = caller_pc + 0x1C;
    let caller_ind_res = caller_pc + 0x20;
    let caller_dir0 = caller_pc + 0x24;
    let caller_dir1 = caller_pc + 0x28;
    let caller_done = caller_pc + 0x2C;

    let f_caller = IrFunction {
        entry: caller_pc,
        name: "caller".into(),
        symbol: "caller".into(),
        direct_calls: vec![(caller_dir0, bad_leaf_pc), (caller_dir1, bad_res_pc)],
        dispatch_entries: vec![caller_pc, caller_ind_res, caller_dir1, caller_done],
        resume_entries: vec![caller_ind_res, caller_dir1, caller_done],
        can_be_indirect_target: true,
        blocks: vec![
            IrBlock {
                pc: caller_b0,
                end_pc: caller_ind,
                insns: vec![
                    IrInsn { pc: caller_pc + 0x00, raw: 0xE92D_40F0 }, // push {r4-r7, lr}
                    IrInsn { pc: caller_pc + 0x04, raw: 0xE3A0_4064 }, // mov r4, #100
                    IrInsn { pc: caller_pc + 0x08, raw: 0xE3A0_50C8 }, // mov r5, #200
                    IrInsn { pc: caller_pc + 0x0C, raw: 0xE3A0_6F4B }, // mov r6, #300
                    IrInsn { pc: caller_pc + 0x10, raw: 0xE3A0_7F64 }, // mov r7, #400
                    IrInsn { pc: caller_pc + 0x14, raw: 0xE351_0000 }, // cmp r1, #0
                    IrInsn { pc: caller_pc + 0x18, raw: b_off(1, caller_pc + 0x18, caller_dir0) }, // bne direct_calls
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::Branch, site: caller_pc + 0x18, target: Some(caller_dir0), has_cond: true },
                    IrEdge { kind: EdgeKind::Fallthrough, site: caller_pc + 0x18, target: Some(caller_ind), has_cond: true },
                ],
            },
            IrBlock {
                pc: caller_ind,
                end_pc: caller_ind_res,
                insns: vec![IrInsn { pc: caller_ind, raw: 0xE12F_FF30 }], // blx r0
                successors: vec![
                    IrEdge { kind: EdgeKind::IndirectCall, site: caller_ind, target: None, has_cond: false },
                    IrEdge { kind: EdgeKind::Resume, site: caller_ind, target: Some(caller_ind_res), has_cond: false },
                ],
            },
            IrBlock {
                pc: caller_ind_res,
                end_pc: caller_dir0,
                insns: vec![IrInsn { pc: caller_ind_res, raw: b_off(0xE, caller_ind_res, caller_done) }],
                successors: vec![IrEdge { kind: EdgeKind::Branch, site: caller_ind_res, target: Some(caller_done), has_cond: false }],
            },
            IrBlock {
                pc: caller_dir0,
                end_pc: caller_dir1,
                insns: vec![IrInsn { pc: caller_dir0, raw: bl_off(caller_dir0, bad_leaf_pc) }],
                successors: vec![
                    IrEdge { kind: EdgeKind::DirectCall, site: caller_dir0, target: Some(bad_leaf_pc), has_cond: false },
                    IrEdge { kind: EdgeKind::Resume, site: caller_dir0, target: Some(caller_dir1), has_cond: false },
                ],
            },
            IrBlock {
                pc: caller_dir1,
                end_pc: caller_done,
                insns: vec![IrInsn { pc: caller_dir1, raw: bl_off(caller_dir1, bad_res_pc) }],
                successors: vec![
                    IrEdge { kind: EdgeKind::DirectCall, site: caller_dir1, target: Some(bad_res_pc), has_cond: false },
                    IrEdge { kind: EdgeKind::Resume, site: caller_dir1, target: Some(caller_done), has_cond: false },
                ],
            },
            IrBlock {
                pc: caller_done,
                end_pc: caller_done + 0x10,
                insns: vec![
                    IrInsn { pc: caller_done + 0x00, raw: 0xE084_0005 }, // add r0, r4, r5
                    IrInsn { pc: caller_done + 0x04, raw: 0xE080_0006 }, // add r0, r0, r6
                    IrInsn { pc: caller_done + 0x08, raw: 0xE080_0007 }, // add r0, r0, r7
                    IrInsn { pc: caller_done + 0x0C, raw: 0xE8BD_80F0 }, // pop {r4-r7, pc}
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: caller_done + 0x0C, target: None, has_cond: false }],
            },
        ],
    };

    // good_callee: push {r4, r5, lr}; mov r4, #255; mov r5, #238; pop {r4, r5, pc} (AAPCS-clean!)
    let f_good = IrFunction {
        entry: good_pc,
        name: "good_callee".into(),
        symbol: "good_callee".into(),
        direct_calls: vec![],
        dispatch_entries: vec![good_pc],
        resume_entries: vec![],
        can_be_indirect_target: true,
        blocks: vec![IrBlock {
            pc: good_pc,
            end_pc: good_pc + 0x10,
            insns: vec![
                IrInsn { pc: good_pc + 0x00, raw: 0xE92D_4030 }, // push {r4, r5, lr}
                IrInsn { pc: good_pc + 0x04, raw: 0xE3A0_40FF }, // mov r4, #255
                IrInsn { pc: good_pc + 0x08, raw: 0xE3A0_50EE }, // mov r5, #238
                IrInsn { pc: good_pc + 0x0C, raw: 0xE8BD_8030 }, // pop {r4, r5, pc}
            ],
            successors: vec![IrEdge { kind: EdgeKind::Return, site: good_pc + 0x0C, target: None, has_cond: false }],
        }],
    };

    // bad_leaf: add r4, r4, #7; bx lr (clobbers r4, NO extra_entries!)
    let f_bad_leaf = IrFunction {
        entry: bad_leaf_pc,
        name: "bad_leaf".into(),
        symbol: "bad_leaf".into(),
        direct_calls: vec![],
        dispatch_entries: vec![bad_leaf_pc],
        resume_entries: vec![],
        can_be_indirect_target: true,
        blocks: vec![IrBlock {
            pc: bad_leaf_pc,
            end_pc: bad_leaf_pc + 0x08,
            insns: vec![
                IrInsn { pc: bad_leaf_pc + 0x00, raw: 0xE284_4007 }, // add r4, r4, #7
                IrInsn { pc: bad_leaf_pc + 0x04, raw: 0xE12F_FF1E }, // bx lr
            ],
            successors: vec![IrEdge { kind: EdgeKind::Return, site: bad_leaf_pc + 0x04, target: None, has_cond: false }],
        }],
    };

    // bad_with_resume: push {lr}; bl good_callee; add r4, r4, #11; pop {pc}
    // Has resume entry (`bad_res_pc + 8`) AND clobbers r4 -> exercises `main_entry_resume_lbl`!
    let bad_res_b1 = bad_res_pc + 0x08;
    let f_bad_res = IrFunction {
        entry: bad_res_pc,
        name: "bad_with_resume".into(),
        symbol: "bad_with_resume".into(),
        direct_calls: vec![(bad_res_pc + 0x04, good_pc)],
        dispatch_entries: vec![bad_res_pc, bad_res_b1],
        resume_entries: vec![bad_res_b1],
        can_be_indirect_target: true,
        blocks: vec![
            IrBlock {
                pc: bad_res_pc,
                end_pc: bad_res_b1,
                insns: vec![
                    IrInsn { pc: bad_res_pc + 0x00, raw: 0xE92D_4000 }, // push {lr}
                    IrInsn { pc: bad_res_pc + 0x04, raw: bl_off(bad_res_pc + 0x04, good_pc) },
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::DirectCall, site: bad_res_pc + 0x04, target: Some(good_pc), has_cond: false },
                    IrEdge { kind: EdgeKind::Resume, site: bad_res_pc + 0x04, target: Some(bad_res_b1), has_cond: false },
                ],
            },
            IrBlock {
                pc: bad_res_b1,
                end_pc: bad_res_b1 + 0x08,
                insns: vec![
                    IrInsn { pc: bad_res_b1 + 0x00, raw: 0xE284_400B }, // add r4, r4, #11
                    IrInsn { pc: bad_res_b1 + 0x04, raw: 0xE8BD_8000 }, // pop {pc}
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: bad_res_b1 + 0x04, target: None, has_cond: false }],
            },
        ],
    };

    let funcs = vec![f_caller, f_good, f_bad_leaf, f_bad_res];
    let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
    let pinfo = compute_asm_program_info_with_ext(&funcs, &HashSet::new(), &HashMap::new(), fn_entries);
    assert_eq!(pinfo.indirect_preserved_gprs, 0x2FF0);
    assert_eq!(pinfo.indirect_preserved_vfp, 0xFFFF_0000);
    assert!(pinfo.indirect_reject_entries.contains(&bad_leaf_pc));
    assert!(pinfo.indirect_reject_entries.contains(&bad_res_pc));
    assert!(!pinfo.indirect_reject_entries.contains(&good_pc));
    assert!(!pinfo.indirect_reject_entries.contains(&caller_pc));

    let Some(mut m) = Machine::new_with_code(&funcs, true, Some((PROGRAM_BASE, &[]))) else { return };
    let mut host = vec![0u8; 0x8000];
    let mut pages = Vec::new();
    m.map_region(FUZZ_GUEST, &mut host, &mut pages);

    for (label, target, use_direct, want_r0) in [
        ("blx_good", good_pc, 0u32, 1000u32),
        ("blx_bad_leaf", bad_leaf_pc, 0u32, 1007u32),
        ("blx_bad_resume", bad_res_pc, 0u32, 1011u32),
        ("direct_bad_both", 0u32, 1u32, 1018u32),
    ] {
        let mut start = [0u32; 16];
        start[0] = target;
        start[1] = use_direct;
        start[4] = 0xAAAA_AAAA;
        start[5] = 0xBBBB_BBBB;
        start[6] = 0xCCCC_CCCC;
        start[7] = 0xDDDD_DDDD;
        start[13] = FUZZ_GUEST + 0x7F00;
        start[14] = RETURN_PC;
        m.set_start(&start, [false; 4], &[0u32; 32]);
        let finished = m.run(caller_pc, FZ);
        assert!(finished, "{label}: run did not finish natively (last_flow={:#x})", m.last_flow);
        let got = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 16) };
        assert!(matches!(m.last_flow & 0xFF, 0 | 1), "{label}: expected Returned/Branch flow, got {:#x}", m.last_flow);
        assert_eq!((m.last_flow >> 32) as u32, RETURN_PC, "{label}: wrong return pc");
        assert_eq!(got[0], want_r0, "{label}: r0 mismatch (got={}, want={})", got[0], want_r0);
        assert_eq!(got[4], 0xAAAA_AAAA, "{label}: caller must restore r4");
        assert_eq!(got[5], 0xBBBB_BBBB, "{label}: caller must restore r5");
        assert_eq!(got[6], 0xCCCC_CCCC, "{label}: caller must restore r6");
        assert_eq!(got[7], 0xDDDD_DDDD, "{label}: caller must restore r7");
        assert_eq!(got[13], FUZZ_GUEST + 0x7F00, "{label}: sp unbalanced");
    }
    REGION_LEN.store(0, Ordering::Relaxed);
}

/// CZ-1: Verify fast indirect tail dispatch (`LDR{cond} pc, [rn, #imm]` and writeback `[rn, #imm]!`)
/// and indirect call dispatch (`MOV lr, pc; LDR pc, [rn, #imm]` with `IndirectCall` + `Resume`),
/// including `rcache` hit before `LDR pc`, predicated taken/fallthrough paths, and rejected targets.
#[test]
fn translated_cz1_ldr_pc_indirect_tail_and_call() {
    let _g = exclusive();

    let tail_pc = PROGRAM_BASE;           // 0x0010_0000: vtable tail call via LDR pc, [r12, #4] (hits rcache!)
    let cond_tail_pc = PROGRAM_BASE + 0x20; // 0x0010_0020: CMP r1, #0; LDREQ pc, [r12, #4]; MOV r0, #77; BX lr
    let wb_tail_pc = PROGRAM_BASE + 0x40;   // 0x0010_0040: LDR pc, [r12, #8]! (writeback updates r12)
    let ind_call_pc = PROGRAM_BASE + 0x60;  // 0x0010_0060: PUSH {r4, lr}; MOV r4, #300; MOV lr, pc; LDR pc, [r12, #4]; ADD r0, r0, r4; POP {r4, pc}
    let good_fn_pc = PROGRAM_BASE + 0xA0;   // 0x0010_00A0: ADD r0, r0, #55; BX lr
    let wb_fn_pc = PROGRAM_BASE + 0xC0;     // 0x0010_00C0: ADD r0, r12, #1; BX lr (observes written-back r12!)
    let bad_fn_pc = PROGRAM_BASE + 0xE0;    // 0x0010_00E0: ADD r4, r4, #9; ADD r0, r4, #1; BX lr (clobbers r4 -> indirect_reject_entries!)

    // tail_pc: ldr r1, [r12, #0]; add r0, r0, r1; ldr pc, [r12, #4]
    let f_tail = IrFunction {
        entry: tail_pc,
        name: "cz1_tail".into(),
        symbol: "cz1_tail".into(),
        direct_calls: vec![],
        dispatch_entries: vec![tail_pc],
        resume_entries: vec![],
        can_be_indirect_target: true,
        blocks: vec![IrBlock {
            pc: tail_pc,
            end_pc: tail_pc + 0x0C,
            insns: vec![
                IrInsn { pc: tail_pc + 0x00, raw: 0xE59C_1000 }, // ldr r1, [r12, #0]
                IrInsn { pc: tail_pc + 0x04, raw: 0xE080_0001 }, // add r0, r0, r1
                IrInsn { pc: tail_pc + 0x08, raw: 0xE59C_F004 }, // ldr pc, [r12, #4]
            ],
            successors: vec![IrEdge {
                kind: EdgeKind::IndirectBranch,
                site: tail_pc + 0x08,
                target: None,
                has_cond: false,
            }],
        }],
    };

    // cond_tail_pc: cmp r1, #0; ldreq pc, [r12, #4] | ft: mov r0, #77; bx lr
    let cond_ft = cond_tail_pc + 0x08;
    let f_cond_tail = IrFunction {
        entry: cond_tail_pc,
        name: "cz1_cond_tail".into(),
        symbol: "cz1_cond_tail".into(),
        direct_calls: vec![],
        dispatch_entries: vec![cond_tail_pc],
        resume_entries: vec![],
        can_be_indirect_target: true,
        blocks: vec![
            IrBlock {
                pc: cond_tail_pc,
                end_pc: cond_ft,
                insns: vec![
                    IrInsn { pc: cond_tail_pc + 0x00, raw: 0xE351_0000 }, // cmp r1, #0
                    IrInsn { pc: cond_tail_pc + 0x04, raw: 0x059C_F004 }, // ldreq pc, [r12, #4]
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::IndirectBranch, site: cond_tail_pc + 0x04, target: None, has_cond: true },
                    IrEdge { kind: EdgeKind::Fallthrough, site: cond_tail_pc + 0x04, target: Some(cond_ft), has_cond: true },
                ],
            },
            IrBlock {
                pc: cond_ft,
                end_pc: cond_ft + 0x08,
                insns: vec![
                    IrInsn { pc: cond_ft + 0x00, raw: 0xE3A0_004D }, // mov r0, #77
                    IrInsn { pc: cond_ft + 0x04, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: cond_ft + 0x04, target: None, has_cond: false }],
            },
        ],
    };

    // wb_tail_pc: ldr pc, [r12, #8]!
    let f_wb_tail = IrFunction {
        entry: wb_tail_pc,
        name: "cz1_wb_tail".into(),
        symbol: "cz1_wb_tail".into(),
        direct_calls: vec![],
        dispatch_entries: vec![wb_tail_pc],
        resume_entries: vec![],
        can_be_indirect_target: true,
        blocks: vec![IrBlock {
            pc: wb_tail_pc,
            end_pc: wb_tail_pc + 0x04,
            insns: vec![
                IrInsn { pc: wb_tail_pc + 0x00, raw: 0xE5BC_F008 }, // ldr pc, [r12, #8]!
            ],
            successors: vec![IrEdge {
                kind: EdgeKind::IndirectBranch,
                site: wb_tail_pc,
                target: None,
                has_cond: false,
            }],
        }],
    };

    // ind_call_pc: push {r4, lr}; mov r4, #300; mov lr, pc; ldr pc, [r12, #4] | resume: add r0, r0, r4; pop {r4, pc}
    let ind_res = ind_call_pc + 0x10;
    let f_ind_call = IrFunction {
        entry: ind_call_pc,
        name: "cz1_ind_call".into(),
        symbol: "cz1_ind_call".into(),
        direct_calls: vec![],
        dispatch_entries: vec![ind_call_pc, ind_res],
        resume_entries: vec![ind_res],
        can_be_indirect_target: true,
        blocks: vec![
            IrBlock {
                pc: ind_call_pc,
                end_pc: ind_res,
                insns: vec![
                    IrInsn { pc: ind_call_pc + 0x00, raw: 0xE92D_4010 }, // push {r4, lr}
                    IrInsn { pc: ind_call_pc + 0x04, raw: 0xE3A0_4F4B }, // mov r4, #300 (0x4B ror 30 = 0x12C)
                    IrInsn { pc: ind_call_pc + 0x08, raw: 0xE1A0_E00F }, // mov lr, pc (-> ind_call_pc + 0x10)
                    IrInsn { pc: ind_call_pc + 0x0C, raw: 0xE59C_F004 }, // ldr pc, [r12, #4]
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::IndirectCall, site: ind_call_pc + 0x0C, target: None, has_cond: false },
                    IrEdge { kind: EdgeKind::Resume, site: ind_call_pc + 0x0C, target: Some(ind_res), has_cond: false },
                ],
            },
            IrBlock {
                pc: ind_res,
                end_pc: ind_res + 0x08,
                insns: vec![
                    IrInsn { pc: ind_res + 0x00, raw: 0xE080_0004 }, // add r0, r0, r4
                    IrInsn { pc: ind_res + 0x04, raw: 0xE8BD_8010 }, // pop {r4, pc}
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: ind_res + 0x04, target: None, has_cond: false }],
            },
        ],
    };

    let f_good = IrFunction {
        entry: good_fn_pc,
        name: "cz1_good".into(),
        symbol: "cz1_good".into(),
        direct_calls: vec![],
        dispatch_entries: vec![good_fn_pc],
        resume_entries: vec![],
        can_be_indirect_target: true,
        blocks: vec![IrBlock {
            pc: good_fn_pc,
            end_pc: good_fn_pc + 0x08,
            insns: vec![
                IrInsn { pc: good_fn_pc + 0x00, raw: 0xE280_0037 }, // add r0, r0, #55
                IrInsn { pc: good_fn_pc + 0x04, raw: 0xE12F_FF1E }, // bx lr
            ],
            successors: vec![IrEdge { kind: EdgeKind::Return, site: good_fn_pc + 0x04, target: None, has_cond: false }],
        }],
    };

    let f_wb_fn = IrFunction {
        entry: wb_fn_pc,
        name: "cz1_wb_fn".into(),
        symbol: "cz1_wb_fn".into(),
        direct_calls: vec![],
        dispatch_entries: vec![wb_fn_pc],
        resume_entries: vec![],
        can_be_indirect_target: true,
        blocks: vec![IrBlock {
            pc: wb_fn_pc,
            end_pc: wb_fn_pc + 0x08,
            insns: vec![
                IrInsn { pc: wb_fn_pc + 0x00, raw: 0xE28C_0001 }, // add r0, r12, #1
                IrInsn { pc: wb_fn_pc + 0x04, raw: 0xE12F_FF1E }, // bx lr
            ],
            successors: vec![IrEdge { kind: EdgeKind::Return, site: wb_fn_pc + 0x04, target: None, has_cond: false }],
        }],
    };

    let f_bad = IrFunction {
        entry: bad_fn_pc,
        name: "cz1_bad".into(),
        symbol: "cz1_bad".into(),
        direct_calls: vec![],
        dispatch_entries: vec![bad_fn_pc],
        resume_entries: vec![],
        can_be_indirect_target: true,
        blocks: vec![IrBlock {
            pc: bad_fn_pc,
            end_pc: bad_fn_pc + 0x0C,
            insns: vec![
                IrInsn { pc: bad_fn_pc + 0x00, raw: 0xE284_4009 }, // add r4, r4, #9
                IrInsn { pc: bad_fn_pc + 0x04, raw: 0xE284_0001 }, // add r0, r4, #1
                IrInsn { pc: bad_fn_pc + 0x08, raw: 0xE12F_FF1E }, // bx lr
            ],
            successors: vec![IrEdge { kind: EdgeKind::Return, site: bad_fn_pc + 0x08, target: None, has_cond: false }],
        }],
    };

    let funcs = vec![f_tail, f_cond_tail, f_wb_tail, f_ind_call, f_good, f_wb_fn, f_bad];
    let Some(mut m) = Machine::new_with_code(&funcs, true, Some((PROGRAM_BASE, &[]))) else { return };
    let mut host = vec![0u8; 0x8000];
    let mut pages = Vec::new();
    m.map_region(FUZZ_GUEST, &mut host, &mut pages);

    // Write vtable at FUZZ_GUEST + 0x100: [0]=10 (data), [4]=good_fn_pc, [8]=wb_fn_pc, [12]=bad_fn_pc
    let vtab_good = FUZZ_GUEST + 0x100;
    let vtab_bad = FUZZ_GUEST + 0x108; // [vtab_bad + 4] = bad_fn_pc
    host[0x100..0x104].copy_from_slice(&10u32.to_le_bytes());
    host[0x104..0x108].copy_from_slice(&good_fn_pc.to_le_bytes());
    host[0x108..0x10C].copy_from_slice(&wb_fn_pc.to_le_bytes());
    host[0x10C..0x110].copy_from_slice(&bad_fn_pc.to_le_bytes());

    let cases: &[(&str, u32, u32, u32, u32, u32, u32)] = &[
        ("tail_good_cold", tail_pc, 100, 0, vtab_good, 165, 0x1234),
        ("tail_good_warm", tail_pc, 200, 0, vtab_good, 265, 0x1234),
        ("cond_tail_taken", cond_tail_pc, 45, 0, vtab_good, 100, 0x1234),
        ("cond_tail_skip", cond_tail_pc, 45, 1, vtab_good, 77, 0x1234),
        ("wb_tail", wb_tail_pc, 0, 0, vtab_good, vtab_good + 9, 0x1234),
        ("ind_call_good", ind_call_pc, 45, 0, vtab_good, 400, 0x1234),
        ("ind_call_bad_rejected", ind_call_pc, 0, 0, vtab_bad, 619, 0x1234),
    ];
    for &(label, entry, r0, r1, r12, want_r0, want_r4) in cases {
        let mut start = [0u32; 16];
        start[0] = r0;
        start[1] = r1;
        start[4] = want_r4;
        start[12] = r12;
        start[13] = FUZZ_GUEST + 0x7F00;
        start[14] = RETURN_PC;
        m.set_start(&start, [false; 4], &[0u32; 32]);
        let finished = m.run(entry, FZ);
        assert!(finished, "{label}: run did not finish natively (last_flow={:#x})", m.last_flow);
        let got = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 16) };
        assert_eq!((m.last_flow >> 32) as u32, RETURN_PC, "{label}: wrong return pc");
        assert_eq!(got[0], want_r0, "{label}: r0 mismatch (got={}, want={})", got[0], want_r0);
        assert_eq!(got[4], want_r4, "{label}: r4 mismatch (got={:#x}, want={:#x})", got[4], want_r4);
        assert_eq!(got[13], FUZZ_GUEST + 0x7F00, "{label}: sp unbalanced");
    }
    REGION_LEN.store(0, Ordering::Relaxed);
}

/// DA-4: Verify (a) multi-compare + trailing-op + fused predicated `VCMP+VMRS` short-circuit
/// chains (`try_emit_short_circuit_cmp_branch` and `try_emit_cond_run`), (b) HW NZCV preservation
/// across flag-free fast-path `LDRB`/`STRB`/`VABS.F32` on BOTH hot and cold (FZ=0) paths, and
/// (c) write-free call loop omitting speculative post-call `ldur x3, [x22, #-0x20]`.
#[test]
fn translated_da4_short_circuit_cold_nzcv_and_x3() {
    let _g = exclusive();

    // 1. DA-4a: Multi-compare + TSTEQ + trailing STREQ + BNE short-circuit chain
    //    entry: cmp r0, #0; ldreq r1, [r4, #0]; cmpeq r1, #0; ldreq r2, [r4, #4];
    //           tsteq r2, #1; streq r3, [r4, #8]; bne early
    //    ft:    mov r0, #11; bx lr
    //    early: mov r0, #22; bx lr
    let sc_pc = PROGRAM_BASE;
    let sc_ft = sc_pc + 0x1C;
    let sc_early = sc_pc + 0x24;
    let f_sc = IrFunction {
        entry: sc_pc,
        name: "da4_sc".into(),
        symbol: "da4_sc".into(),
        direct_calls: vec![],
        dispatch_entries: vec![sc_pc],
        resume_entries: vec![],
        can_be_indirect_target: true,
        blocks: vec![
            IrBlock {
                pc: sc_pc,
                end_pc: sc_ft,
                insns: vec![
                    IrInsn { pc: sc_pc + 0x00, raw: 0xE350_0000 }, // cmp r0, #0
                    IrInsn { pc: sc_pc + 0x04, raw: 0x0594_1000 }, // ldreq r1, [r4, #0]
                    IrInsn { pc: sc_pc + 0x08, raw: 0x0351_0000 }, // cmpeq r1, #0
                    IrInsn { pc: sc_pc + 0x0C, raw: 0x0594_2004 }, // ldreq r2, [r4, #4]
                    IrInsn { pc: sc_pc + 0x10, raw: 0x0312_0001 }, // tsteq r2, #1
                    IrInsn { pc: sc_pc + 0x14, raw: 0x0584_3008 }, // streq r3, [r4, #8]
                    IrInsn { pc: sc_pc + 0x18, raw: 0x1A00_0001 }, // bne sc_early (+8+4=+12 -> +0x24)
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::Branch, site: sc_pc + 0x18, target: Some(sc_early), has_cond: true },
                    IrEdge { kind: EdgeKind::Fallthrough, site: sc_pc + 0x18, target: Some(sc_ft), has_cond: true },
                ],
            },
            IrBlock {
                pc: sc_ft,
                end_pc: sc_early,
                insns: vec![
                    IrInsn { pc: sc_ft + 0x00, raw: 0xE3A0_000B }, // mov r0, #11
                    IrInsn { pc: sc_ft + 0x04, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: sc_ft + 0x04, target: None, has_cond: false }],
            },
            IrBlock {
                pc: sc_early,
                end_pc: sc_early + 0x08,
                insns: vec![
                    IrInsn { pc: sc_early + 0x00, raw: 0xE3A0_0016 }, // mov r0, #22
                    IrInsn { pc: sc_early + 0x04, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: sc_early + 0x04, target: None, has_cond: false }],
            },
        ],
    };

    // 2. DA-4a: Predicated fused `VLDREQ + VCMPEQ.F32 + VMRSEQ + BNE` (exact `#2 0x00338D80` pattern!)
    let vc_pc = PROGRAM_BASE + 0x40;
    let vc_ft = vc_pc + 0x18;
    let vc_ne = vc_pc + 0x20;
    let f_vc = IrFunction {
        entry: vc_pc,
        name: "da4_vcmp".into(),
        symbol: "da4_vcmp".into(),
        direct_calls: vec![],
        dispatch_entries: vec![vc_pc],
        resume_entries: vec![],
        can_be_indirect_target: true,
        blocks: vec![
            IrBlock {
                pc: vc_pc,
                end_pc: vc_ft,
                insns: vec![
                    IrInsn { pc: vc_pc + 0x00, raw: 0xEEB4_0A60 }, // vcmp.f32 s0, s1
                    IrInsn { pc: vc_pc + 0x04, raw: 0xEEF1_FA10 }, // vmrs APSR_nzcv, fpscr
                    IrInsn { pc: vc_pc + 0x08, raw: 0x0DD4_0A00 }, // vldreq s1, [r4, #0]
                    IrInsn { pc: vc_pc + 0x0C, raw: 0x0EB4_0A60 }, // vcmpeq.f32 s0, s1
                    IrInsn { pc: vc_pc + 0x10, raw: 0x0EF1_FA10 }, // vmrseq APSR_nzcv, fpscr
                    IrInsn { pc: vc_pc + 0x14, raw: 0x1A00_0001 }, // bne vc_ne
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::Branch, site: vc_pc + 0x14, target: Some(vc_ne), has_cond: true },
                    IrEdge { kind: EdgeKind::Fallthrough, site: vc_pc + 0x14, target: Some(vc_ft), has_cond: true },
                ],
            },
            IrBlock {
                pc: vc_ft,
                end_pc: vc_ne,
                insns: vec![
                    IrInsn { pc: vc_ft + 0x00, raw: 0xE3A0_0063 }, // mov r0, #99
                    IrInsn { pc: vc_ft + 0x04, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: vc_ft + 0x04, target: None, has_cond: false }],
            },
            IrBlock {
                pc: vc_ne,
                end_pc: vc_ne + 0x08,
                insns: vec![
                    IrInsn { pc: vc_ne + 0x00, raw: 0xE3A0_002A }, // mov r0, #42
                    IrInsn { pc: vc_ne + 0x04, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: vc_ne + 0x04, target: None, has_cond: false }],
            },
        ],
    };

    // 3. DA-4b: HW NZCV preserved across flag-free LDRB + STRB + VABS.F32 (hot AND cold FZ=0!)
    let nz_pc = PROGRAM_BASE + 0x80;
    let nz_ft = nz_pc + 0x14;
    let nz_gt = nz_pc + 0x1C;
    let f_nz = IrFunction {
        entry: nz_pc,
        name: "da4_nzcv".into(),
        symbol: "da4_nzcv".into(),
        direct_calls: vec![],
        dispatch_entries: vec![nz_pc],
        resume_entries: vec![],
        can_be_indirect_target: true,
        blocks: vec![
            IrBlock {
                pc: nz_pc,
                end_pc: nz_ft,
                insns: vec![
                    IrInsn { pc: nz_pc + 0x00, raw: 0xE150_0001 }, // cmp r0, r1
                    IrInsn { pc: nz_pc + 0x04, raw: 0xE5D4_2000 }, // ldrb r2, [r4, #0]
                    IrInsn { pc: nz_pc + 0x08, raw: 0xE5C4_2001 }, // strb r2, [r4, #1]
                    IrInsn { pc: nz_pc + 0x0C, raw: 0xEEB0_0AC0 }, // vabs.f32 s0, s0
                    IrInsn { pc: nz_pc + 0x10, raw: 0xCA00_0001 }, // bgt nz_gt
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::Branch, site: nz_pc + 0x10, target: Some(nz_gt), has_cond: true },
                    IrEdge { kind: EdgeKind::Fallthrough, site: nz_pc + 0x10, target: Some(nz_ft), has_cond: true },
                ],
            },
            IrBlock {
                pc: nz_ft,
                end_pc: nz_gt,
                insns: vec![
                    IrInsn { pc: nz_ft + 0x00, raw: 0xE3A0_0000 }, // mov r0, #0
                    IrInsn { pc: nz_ft + 0x04, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: nz_ft + 0x04, target: None, has_cond: false }],
            },
            IrBlock {
                pc: nz_gt,
                end_pc: nz_gt + 0x08,
                insns: vec![
                    IrInsn { pc: nz_gt + 0x00, raw: 0xE3A0_0001 }, // mov r0, #1
                    IrInsn { pc: nz_gt + 0x04, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: nz_gt + 0x04, target: None, has_cond: false }],
            },
        ],
    };

    // 4. DA-4c: Write-free call loop + post-loop write (verifies post-loop write works accurately)
    let lp_pc = PROGRAM_BASE + 0xC0;
    let lp_hdr = lp_pc + 0x04;
    let lp_res = lp_pc + 0x08;
    let lp_exit = lp_pc + 0x10;
    let leaf_pc = PROGRAM_BASE + 0x100;
    let f_lp = IrFunction {
        entry: lp_pc,
        name: "da4_loop".into(),
        symbol: "da4_loop".into(),
        direct_calls: vec![(lp_hdr, leaf_pc)],
        dispatch_entries: vec![lp_pc, lp_res],
        resume_entries: vec![lp_res],
        can_be_indirect_target: true,
        blocks: vec![
            IrBlock {
                pc: lp_pc,
                end_pc: lp_hdr,
                insns: vec![IrInsn { pc: lp_pc, raw: 0xE92D_4010 }], // push {r4, lr}
                successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: lp_pc, target: Some(lp_hdr), has_cond: false }],
            },
            IrBlock {
                pc: lp_hdr,
                end_pc: lp_res,
                insns: vec![IrInsn { pc: lp_hdr, raw: 0xEB00_000D }], // bl leaf_pc (+0xC4 + 8 + 0x34 = +0x100)
                successors: vec![
                    IrEdge { kind: EdgeKind::DirectCall, site: lp_hdr, target: Some(leaf_pc), has_cond: false },
                    IrEdge { kind: EdgeKind::Resume, site: lp_hdr, target: Some(lp_res), has_cond: false },
                ],
            },
            IrBlock {
                pc: lp_res,
                end_pc: lp_exit,
                insns: vec![
                    IrInsn { pc: lp_res + 0x00, raw: 0xE251_1001 }, // subs r1, r1, #1
                    IrInsn { pc: lp_res + 0x04, raw: 0x1AFF_FFFC }, // bne lp_hdr (+0xCC + 8 - 16 = +0xC4)
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::Branch, site: lp_res + 0x04, target: Some(lp_hdr), has_cond: true },
                    IrEdge { kind: EdgeKind::Fallthrough, site: lp_res + 0x04, target: Some(lp_exit), has_cond: true },
                ],
            },
            IrBlock {
                pc: lp_exit,
                end_pc: lp_exit + 0x08,
                insns: vec![
                    IrInsn { pc: lp_exit + 0x00, raw: 0xE584_0000 }, // str r0, [r4, #0]
                    IrInsn { pc: lp_exit + 0x04, raw: 0xE8BD_8010 }, // pop {r4, pc}
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: lp_exit + 0x04, target: None, has_cond: false }],
            },
        ],
    };
    let f_leaf = IrFunction {
        entry: leaf_pc,
        name: "da4_leaf".into(),
        symbol: "da4_leaf".into(),
        direct_calls: vec![],
        dispatch_entries: vec![leaf_pc],
        resume_entries: vec![],
        can_be_indirect_target: true,
        blocks: vec![IrBlock {
            pc: leaf_pc,
            end_pc: leaf_pc + 0x08,
            insns: vec![
                IrInsn { pc: leaf_pc + 0x00, raw: 0xE280_0003 }, // add r0, r0, #3
                IrInsn { pc: leaf_pc + 0x04, raw: 0xE12F_FF1E }, // bx lr
            ],
            successors: vec![IrEdge { kind: EdgeKind::Return, site: leaf_pc + 0x04, target: None, has_cond: false }],
        }],
    };

    let funcs = vec![f_sc, f_vc, f_nz, f_lp, f_leaf];
    let Some(mut m) = Machine::new_with_code(&funcs, true, Some((PROGRAM_BASE, &[]))) else { return };
    let mut host = vec![0u8; 0x8000];
    let mut pages = Vec::new();
    m.map_region(FUZZ_GUEST, &mut host, &mut pages);
    let buf = FUZZ_GUEST + 0x200;

    // 1. Test DA-4a multi-compare + trailing STREQ
    for (label, r0, w0, w1, want_r0, want_stored) in [
        ("sc_fail1", 1u32, 0u32, 0u32, 22u32, 0xAAAA_AAAAu32),
        ("sc_fail2", 0u32, 5u32, 0u32, 22u32, 0xAAAA_AAAAu32),
        ("sc_fail3", 0u32, 0u32, 3u32, 22u32, 0xAAAA_AAAAu32),
        ("sc_pass", 0u32, 0u32, 2u32, 11u32, 0x1234_5678u32),
    ] {
        host[0x200..0x204].copy_from_slice(&w0.to_le_bytes());
        host[0x204..0x208].copy_from_slice(&w1.to_le_bytes());
        host[0x208..0x20C].copy_from_slice(&0xAAAA_AAAAu32.to_le_bytes());
        let mut start = [0u32; 16];
        start[0] = r0;
        start[3] = 0x1234_5678;
        start[4] = buf;
        start[13] = FUZZ_GUEST + 0x7F00;
        start[14] = RETURN_PC;
        m.set_start(&start, [false; 4], &[0u32; 32]);
        assert!(m.run(sc_pc, FZ), "{label}: failed natively");
        let got = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 16) };
        let stored = u32::from_le_bytes(host[0x208..0x20C].try_into().unwrap());
        assert_eq!(got[0], want_r0, "{label}: r0 mismatch");
        assert_eq!(stored, want_stored, "{label}: trailing STREQ mismatch");
    }

    // 2. Test DA-4a fused predicated VLDREQ + VCMPEQ + VMRSEQ + BNE
    for (label, s0, s1, mem_f, want_r0) in [
        ("vc_ne1", 1.0f32, 2.0f32, 1.0f32, 42u32),
        ("vc_ne2", 1.0f32, 1.0f32, 3.0f32, 42u32),
        ("vc_eq", 1.5f32, 1.5f32, 1.5f32, 99u32),
    ] {
        host[0x200..0x204].copy_from_slice(&mem_f.to_bits().to_le_bytes());
        let mut start = [0u32; 16];
        start[4] = buf;
        start[13] = FUZZ_GUEST + 0x7F00;
        start[14] = RETURN_PC;
        let mut vfp = [0u32; 32];
        vfp[0] = s0.to_bits();
        vfp[1] = s1.to_bits();
        m.set_start(&start, [false; 4], &vfp);
        assert!(m.run(vc_pc, FZ), "{label}: failed natively");
        let got = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 16) };
        assert_eq!(got[0], want_r0, "{label}: r0 mismatch");
    }

    // 3. Test DA-4b HW NZCV preservation on BOTH hot (FZ=1) and cold (FZ=0) VABS.F32 + LDRB + STRB
    for fpscr_mode in [FZ, 0u32] {
        for (label, a, b, want_r0) in [
            ("gt_pos", 10i32 as u32, 5i32 as u32, 1u32),
            ("eq", 5u32, 5u32, 0u32),
            ("lt_neg", (-3i32) as u32, 2i32 as u32, 0u32),
            ("ovf_gt", 0x7FFF_FFFFu32, 0x8000_0000u32, 1u32),
            ("ovf_lt", 0x8000_0000u32, 0x7FFF_FFFFu32, 0u32),
        ] {
            host[0x200] = 0x5A;
            host[0x201] = 0x00;
            let mut start = [0u32; 16];
            start[0] = a;
            start[1] = b;
            start[4] = buf;
            start[13] = FUZZ_GUEST + 0x7F00;
            start[14] = RETURN_PC;
            let mut vfp = [0u32; 32];
            vfp[0] = (-2.5f32).to_bits();
            m.set_start(&start, [false; 4], &vfp);
            assert!(m.run(nz_pc, fpscr_mode), "{label} fpscr={fpscr_mode:#x}: failed");
            let got = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 16) };
            assert_eq!(got[0], want_r0, "{label} fpscr={fpscr_mode:#x}: BGT mismatch");
            assert_eq!(host[0x201], 0x5A, "{label} fpscr={fpscr_mode:#x}: STRB mismatch");
        }
    }

    // 4. Test DA-4c write-free call loop + post-loop write
    {
        host[0x200..0x204].copy_from_slice(&0u32.to_le_bytes());
        let mut start = [0u32; 16];
        start[0] = 10;
        start[1] = 5;
        start[4] = buf;
        start[13] = FUZZ_GUEST + 0x7F00;
        start[14] = RETURN_PC;
        m.set_start(&start, [false; 4], &[0u32; 32]);
        assert!(m.run(lp_pc, FZ), "da4_loop: failed natively");
        let stored = u32::from_le_bytes(host[0x200..0x204].try_into().unwrap());
        assert_eq!(stored, 25, "da4_loop: post-loop store mismatch (10 + 5*3)");
    }

    REGION_LEN.store(0, Ordering::Relaxed);
}

/// DA-5a + DA-5b differential execution test:
/// - DA-5a: `VCMP + VMRS; VLDREQ + VCMPEQ + VMRSEQ; BNE` hits `try_emit_short_circuit_cmp_branch`
///   with zero `mrs x24, NZCV` across hot (`FZ=1`), cold (`FZ=0`), and NaN inputs.
/// - DA-5b: Flag-free page-bounds checks preserve all 4 HW NZCV flags (`N,Z,C,V`) across
///   `LDR`/`LDRH`/`LDRD`/`STR`/`STRH`/`STRD`, RMW `wcache` seed, positive/negative-delta
///   `rcache`/`wcache` hits, and register-indexed cached reads/writes on BOTH hot hits and
///   page-boundary / cross-page cold misses!
#[test]
fn translated_da5_flag_free_bounds_and_vcmp_sc() {
    let _exclusive = exclusive();
    const FZ: u32 = 1 << 24;

    let vc_pc = 0x001B_0000u32;
    let vc_eq = vc_pc + 0x18;
    let vc_ne = vc_pc + 0x20;
    let f_vc = IrFunction {
        entry: vc_pc,
        name: "da5_vcmp_sc".into(),
        symbol: "da5_vcmp_sc".into(),
        direct_calls: vec![],
        dispatch_entries: vec![vc_pc],
        resume_entries: vec![],
        can_be_indirect_target: true,
        blocks: vec![
            IrBlock {
                pc: vc_pc,
                end_pc: vc_eq,
                insns: vec![
                    IrInsn { pc: vc_pc + 0x00, raw: 0xEEB4_0A60 }, // vcmp.f32 s0, s1
                    IrInsn { pc: vc_pc + 0x04, raw: 0xEEF1_FA10 }, // vmrs APSR_nzcv, FPSCR
                    IrInsn { pc: vc_pc + 0x08, raw: 0x0DD4_0A00 }, // vldreq s1, [r4, #0]
                    IrInsn { pc: vc_pc + 0x0C, raw: 0x0EB4_0A60 }, // vcmpeq.f32 s0, s1
                    IrInsn { pc: vc_pc + 0x10, raw: 0x0EF1_FA10 }, // vmrseq APSR_nzcv, FPSCR
                    IrInsn { pc: vc_pc + 0x14, raw: 0x1A00_0001 }, // bne vc_ne
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::Branch, site: vc_pc + 0x14, target: Some(vc_ne), has_cond: true },
                    IrEdge { kind: EdgeKind::Fallthrough, site: vc_pc + 0x14, target: Some(vc_eq), has_cond: false },
                ],
            },
            IrBlock {
                pc: vc_eq,
                end_pc: vc_ne,
                insns: vec![
                    IrInsn { pc: vc_eq + 0x00, raw: 0xE3A0_0063 }, // mov r0, #99
                    IrInsn { pc: vc_eq + 0x04, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: vc_eq + 0x04, target: None, has_cond: false }],
            },
            IrBlock {
                pc: vc_ne,
                end_pc: vc_ne + 0x08,
                insns: vec![
                    IrInsn { pc: vc_ne + 0x00, raw: 0xE3A0_002A }, // mov r0, #42
                    IrInsn { pc: vc_ne + 0x04, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: vc_ne + 0x04, target: None, has_cond: false }],
            },
        ],
    };

    // Compile f_vc alone and assert ZERO `mrs x24, NZCV` (`0xD53B_4218`) in its object!
    {
        let funcs = vec![f_vc.clone()];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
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
        let (elf, _) = compile_shard_to_elf(0, &funcs, &[0], &ctx, true, None).unwrap();
        let words: Vec<u32> = elf
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mrs24 = words.iter().filter(|&&w| w == 0xD53B_4218).count();
        assert_eq!(mrs24, 0, "DA-5a: expected 0 `mrs x24, NZCV` in fused VLDREQ+VCMPEQ+VMRSEQ+BNE, got {mrs24}");
    }

    // 2. DA-5b: Straight-line function exercising uncached 16/32/64-bit loads/stores,
    //    positive & negative delta rcache/wcache hits, and register-indexed cached read/write,
    //    ALL sitting between `CMP r0, r1` and `ADDGT`/`ADDHI`/`ADDVS`.
    let mem_code: [u32; 22] = [
        0xE594_6004, // ldr r6, [r4, #4]      (seeds rcache (r4, +4))
        0xE585_6008, // str r6, [r5, #8]      (seeds wcache (r5, +8))
        0xE150_0001, // cmp r0, r1
        0xE594_7004, // ldr r7, [r4, #4]      (rcache delta=0, size=4)
        0xE594_8008, // ldr r8, [r4, #8]      (rcache delta=+4, size=4)
        0xE594_9000, // ldr r9, [r4, #0]      (rcache delta=-4, size=4)
        0xE585_7008, // str r7, [r5, #8]      (wcache delta=0, size=4)
        0xE585_800C, // str r8, [r5, #12]     (wcache delta=+4, size=4)
        0xE585_9004, // str r9, [r5, #4]      (wcache delta=-4, size=4)
        0xE1D4_A0B0, // ldrh r10, [r4, #0]    (rcache delta=-4, size=2)
        0xE1C5_A0B0, // strh r10, [r5, #0]    (wcache delta=-8, size=2)
        0xE592_B000, // ldr r11, [r2, #0]     (emit_fast_read size=4)
        0xE583_B000, // str r11, [r3, #0]     (emit_fast_write size=4)
        0xE1C2_00D0, // ldrd r0, r1, [r2, #0] (emit_fast_read64 / pair)
        0xE1C3_00F0, // strd r0, r1, [r3, #0] (emit_fast_write64)
        0xE792_B00C, // ldr r11, [r2, r12]    (try_emit_cached_reg_read size=4)
        0xE783_B00C, // str r11, [r3, r12]    (try_emit_cached_reg_write size=4)
        0xE3A0_0000, // mov r0, #0
        0xC280_0001, // addgt r0, r0, #1      (Z==0 && N==V)
        0x8280_0002, // addhi r0, r0, #2      (C==1 && Z==0)
        0x6280_0004, // addvs r0, r0, #4      (V==1)
        0xE12F_FF1E, // bx lr
    ];

    let Some(mut m) = Machine::new_with_code(&[f_vc], true, Some((PROGRAM_BASE, &[]))) else { return };
    let mut host = vec![0u8; 0x8000];
    let mut pages = Vec::new();
    m.map_region(FUZZ_GUEST, &mut host, &mut pages);
    // Execute f_vc on FZ=1 native paths (incl. NaN and -0.0 == +0.0) and verify cold guard on subnorm/FZ=0:
    for (label, s0, s1, mem_f, want_r0) in [
        ("ne1", 1.0f32, 2.0f32, 1.0f32, 42u32),
        ("ne2", 1.0f32, 1.0f32, 3.0f32, 42u32),
        ("eq", 1.5f32, 1.5f32, 1.5f32, 99u32),
        ("neg_zero", -0.0f32, 0.0f32, -0.0f32, 99u32),
        ("nan1", f32::NAN, 1.0f32, 1.0f32, 42u32),
        ("nan2", 1.0f32, 1.0f32, f32::NAN, 42u32),
    ] {
        host[0x200..0x204].copy_from_slice(&mem_f.to_bits().to_le_bytes());
        let mut start = [0u32; 16];
        start[4] = FUZZ_GUEST + 0x200;
        start[13] = FUZZ_GUEST + 0x7F00;
        start[14] = RETURN_PC;
        let mut vfp = [0u32; 32];
        vfp[0] = s0.to_bits();
        vfp[1] = s1.to_bits();
        m.set_start(&start, [false; 4], &vfp);
        assert!(m.run(vc_pc, FZ), "da5_vcmp_sc {label}: left native path");
        let got = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 16) };
        assert_eq!(got[0], want_r0, "da5_vcmp_sc {label}: mismatch");
    }
    // Cold VFP guard (different subnormals flushed to 0 under FZ=1, or non-FZ mode) routes to slow stub cleanly:
    for (label, fpscr_mode, s0, s1) in [
        ("subnorm_cold", FZ, f32::from_bits(1), f32::from_bits(2)),
        ("non_fz_cold", 0u32, 1.5f32, 1.5f32),
    ] {
        host[0x200..0x204].copy_from_slice(&1.5f32.to_bits().to_le_bytes());
        let mut start = [0u32; 16];
        start[4] = FUZZ_GUEST + 0x200;
        start[13] = FUZZ_GUEST + 0x7F00;
        start[14] = RETURN_PC;
        let mut vfp = [0u32; 32];
        vfp[0] = s0.to_bits();
        vfp[1] = s1.to_bits();
        m.set_start(&start, [false; 4], &vfp);
        assert!(!m.run(vc_pc, fpscr_mode), "da5_vcmp_sc {label}: expected vfp_slow guard");
    }
    REGION_LEN.store(0, Ordering::Relaxed);

    for &(r4_off, r5_off, r2_off, r3_off, r12_idx) in &[
        (0x0200u32, 0x0400u32, 0x0600u32, 0x0800u32, 0x0008u32), // all hot hits
        (0x0FF8, 0x1FF8, 0x2FFC, 0x3FFC, 0x0008),                // rcache +4 miss, wcache +4 miss, ldrd/strd cross-page
        (0x0FFC, 0x1FFC, 0x2FF8, 0x3FFC, 0x000C),                // rcache delta=-4 underflow miss, wcache delta=-8 underflow miss, reg miss
        (0x0FF4, 0x1FF4, 0x2FFC, 0x3FF8, 0x0010),                // mixed boundary hits + reg-indexed cross-page misses
    ] {
        for &(a, b) in &[
            (10u32, 5u32),
            (5u32, 5u32),
            (3u32, 10u32),
            (0x7FFF_FFFF, 0x8000_0000),
            (0x8000_0000, 0x7FFF_FFFF),
            (0xFFFF_FFFE, 0x0000_0001),
        ] {
            let mut host = (0..0x8000u32).map(|i| (i.wrapping_mul(37) ^ 0xA5) as u8).collect::<Vec<u8>>();
            let mut start = [0u32; 16];
            start[0] = a;
            start[1] = b;
            start[2] = FUZZ_GUEST + r2_off;
            start[3] = FUZZ_GUEST + r3_off;
            start[4] = FUZZ_GUEST + r4_off;
            start[5] = FUZZ_GUEST + r5_off;
            start[12] = r12_idx;
            start[13] = FUZZ_GUEST + 0x7F00;
            start[14] = RETURN_PC;
            let (got, want, mem_ok) = run_program(&mem_code, &start, [false; 4], &mut host)
                .unwrap_or_else(|| panic!("da5 mem ({r4_off:#x},{r5_off:#x},{r2_off:#x},{r3_off:#x}) a={a:#x} b={b:#x}: left native"));
            assert!(
                got == want && mem_ok,
                "da5 mem ({r4_off:#x},{r5_off:#x},{r2_off:#x},{r3_off:#x}) a={a:#x} b={b:#x}: got={got:08x?} want={want:08x?} mem_ok={mem_ok}"
            );
        }
    }
}

/// DA-7: Verify (a) parallelized 2-way `gSm3dlAotFastEntryCache` tag probe across way-0 hit,
/// way-1 hit (same hash bucket), 3rd-way miss/eviction, and indirect tail-jump, (b) `#1 streq`
/// deferred post-inc on byte-0 mismatch + stream seeding + SWAR + page-boundary cold paths, and
/// (c) predicated single GPR/extra/VFP loads & stores preserving HW NZCV across `begin_cond`/`end_cond`.
#[test]
fn translated_da7_indirect_probe_streq_and_pred_mem_nzcv() {
    let _g = exclusive();

    // 1. DA-7a: Indirect call + tail-jump with 3 targets hashing to the exact same 2-way bucket!
    // Bucket hash = ((pc ^ (pc >> 11)) >> 2) & 0x7FF; +0x2004 preserves bucket index identically.
    let call_pc = PROGRAM_BASE + 0x0040;
    let call_res = call_pc + 0x10;
    let tail_pc = PROGRAM_BASE + 0x0080;
    let tgt0_pc = PROGRAM_BASE + 0x0100;
    let tgt1_pc = PROGRAM_BASE + 0x2104;
    let tgt2_pc = PROGRAM_BASE + 0x4108;
    assert_eq!(
        ((tgt0_pc ^ (tgt0_pc >> 11)) >> 2) & 0x7FF,
        ((tgt1_pc ^ (tgt1_pc >> 11)) >> 2) & 0x7FF
    );
    assert_eq!(
        ((tgt0_pc ^ (tgt0_pc >> 11)) >> 2) & 0x7FF,
        ((tgt2_pc ^ (tgt2_pc >> 11)) >> 2) & 0x7FF
    );

    let f_call = IrFunction {
        entry: call_pc,
        name: "da7_ind_call".into(),
        symbol: "da7_ind_call".into(),
        direct_calls: vec![],
        dispatch_entries: vec![call_pc, call_res],
        resume_entries: vec![call_res],
        can_be_indirect_target: true,
        blocks: vec![
            IrBlock {
                pc: call_pc,
                end_pc: call_res,
                insns: vec![
                    IrInsn { pc: call_pc + 0x00, raw: 0xE92D_4010 }, // push {r4, lr}
                    IrInsn { pc: call_pc + 0x04, raw: 0xE1A0_4002 }, // mov r4, r2
                    IrInsn { pc: call_pc + 0x08, raw: 0xE1A0_E00F }, // mov lr, pc
                    IrInsn { pc: call_pc + 0x0C, raw: 0xE1A0_F001 }, // mov pc, r1 (indirect call)
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::IndirectCall, site: call_pc + 0x0C, target: None, has_cond: false },
                    IrEdge { kind: EdgeKind::Resume, site: call_pc + 0x0C, target: Some(call_res), has_cond: false },
                ],
            },
            IrBlock {
                pc: call_res,
                end_pc: call_res + 0x08,
                insns: vec![
                    IrInsn { pc: call_res + 0x00, raw: 0xE080_0004 }, // add r0, r0, r4
                    IrInsn { pc: call_res + 0x04, raw: 0xE8BD_8010 }, // pop {r4, pc}
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: call_res + 0x04, target: None, has_cond: false }],
            },
        ],
    };
    let f_tail = IrFunction {
        entry: tail_pc,
        name: "da7_ind_tail".into(),
        symbol: "da7_ind_tail".into(),
        direct_calls: vec![],
        dispatch_entries: vec![tail_pc],
        resume_entries: vec![],
        can_be_indirect_target: true,
        blocks: vec![IrBlock {
            pc: tail_pc,
            end_pc: tail_pc + 0x08,
            insns: vec![
                IrInsn { pc: tail_pc + 0x00, raw: 0xE280_000A }, // add r0, r0, #10
                IrInsn { pc: tail_pc + 0x04, raw: 0xE12F_FF11 }, // bx r1 (indirect tail)
            ],
            successors: vec![IrEdge { kind: EdgeKind::IndirectBranch, site: tail_pc + 0x04, target: None, has_cond: false }],
        }],
    };
    let mk_leaf = |entry: u32, name: &str, imm: u32| IrFunction {
        entry,
        name: name.into(),
        symbol: name.into(),
        direct_calls: vec![],
        dispatch_entries: vec![entry],
        resume_entries: vec![],
        can_be_indirect_target: true,
        blocks: vec![IrBlock {
            pc: entry,
            end_pc: entry + 0x08,
            insns: vec![
                IrInsn { pc: entry + 0x00, raw: 0xE280_0000 | imm }, // add r0, r0, #imm
                IrInsn { pc: entry + 0x04, raw: 0xE12F_FF1E },       // bx lr
            ],
            successors: vec![IrEdge { kind: EdgeKind::Return, site: entry + 0x04, target: None, has_cond: false }],
        }],
    };

    // 2. DA-7b: Exact SM3DL `#1 0x00292308` (`streq`) CFG with deferred post-inc on `r0`.
    let sq_pc = PROGRAM_BASE + 0x0200;
    let sq_b1 = sq_pc + 0x10;
    let sq_b2 = sq_pc + 0x18;
    let sq_mm = sq_pc + 0x28;
    let sq_eq = sq_pc + 0x30;
    let f_streq = IrFunction {
        entry: sq_pc,
        name: "da7_streq".into(),
        symbol: "da7_streq".into(),
        direct_calls: vec![],
        dispatch_entries: vec![sq_pc, sq_b1, sq_b2, sq_mm, sq_eq],
        resume_entries: vec![sq_b1, sq_b2, sq_mm, sq_eq],
        can_be_indirect_target: true,
        blocks: vec![
            IrBlock {
                pc: sq_pc,
                end_pc: sq_b1,
                insns: vec![
                    IrInsn { pc: sq_pc + 0x00, raw: 0xE4D1_3001 }, // ldrsb r3, [r1], #1 (actually unsigned ldrb? use ldrsb: 0xE0D1_30D1)
                    IrInsn { pc: sq_pc + 0x04, raw: 0xE4D0_2001 }, // ldrb r2, [r0], #1
                    IrInsn { pc: sq_pc + 0x08, raw: 0xE152_0003 }, // cmp r2, r3
                    IrInsn { pc: sq_pc + 0x0C, raw: 0x1A00_0005 }, // bne sq_mm (+20)
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::Branch, site: sq_pc + 0x0C, target: Some(sq_mm), has_cond: true },
                    IrEdge { kind: EdgeKind::Fallthrough, site: sq_pc + 0x0C, target: Some(sq_b1), has_cond: true },
                ],
            },
            IrBlock {
                pc: sq_b1,
                end_pc: sq_b2,
                insns: vec![
                    IrInsn { pc: sq_b1 + 0x00, raw: 0xE352_0000 }, // cmp r2, #0
                    IrInsn { pc: sq_b1 + 0x04, raw: 0x0A00_0005 }, // beq sq_eq (+20 -> sq_b1+4+8+20 = sq_eq)
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::Branch, site: sq_b1 + 0x04, target: Some(sq_eq), has_cond: true },
                    IrEdge { kind: EdgeKind::Fallthrough, site: sq_b1 + 0x04, target: Some(sq_b2), has_cond: true },
                ],
            },
            IrBlock {
                pc: sq_b2,
                end_pc: sq_mm,
                insns: vec![
                    IrInsn { pc: sq_b2 + 0x00, raw: 0xE4D0_2001 }, // ldrb r2, [r0], #1
                    IrInsn { pc: sq_b2 + 0x04, raw: 0xE4D1_3001 }, // ldrb r3, [r1], #1
                    IrInsn { pc: sq_b2 + 0x08, raw: 0xE152_0003 }, // cmp r2, r3
                    IrInsn { pc: sq_b2 + 0x0C, raw: 0x0AFF_FFF9 }, // beq sq_b1 (sq_b2+0x0C+8-28 = sq_b1)
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::Branch, site: sq_b2 + 0x0C, target: Some(sq_b1), has_cond: true },
                    IrEdge { kind: EdgeKind::Fallthrough, site: sq_b2 + 0x0C, target: Some(sq_mm), has_cond: true },
                ],
            },
            IrBlock {
                pc: sq_mm,
                end_pc: sq_eq,
                insns: vec![
                    IrInsn { pc: sq_mm + 0x00, raw: 0xE3A0_0000 }, // mov r0, #0
                    IrInsn { pc: sq_mm + 0x04, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: sq_mm + 0x04, target: None, has_cond: false }],
            },
            IrBlock {
                pc: sq_eq,
                end_pc: sq_eq + 0x08,
                insns: vec![
                    IrInsn { pc: sq_eq + 0x00, raw: 0xE3A0_0001 }, // mov r0, #1
                    IrInsn { pc: sq_eq + 0x04, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: sq_eq + 0x04, target: None, has_cond: false }],
            },
        ],
    };

    // 3. DA-7c: Predicated LDRGT (rcache hit + miss), STRGT, LDRHGT, VLDRGT preserving HW NZCV across `BLE`.
    let pm_pc = PROGRAM_BASE + 0x0300;
    let pm_gt = pm_pc + 0x20;
    let pm_le = pm_pc + 0x28;
    let f_pred_mem = IrFunction {
        entry: pm_pc,
        name: "da7_pred_mem".into(),
        symbol: "da7_pred_mem".into(),
        direct_calls: vec![],
        dispatch_entries: vec![pm_pc],
        resume_entries: vec![],
        can_be_indirect_target: true,
        blocks: vec![
            IrBlock {
                pc: pm_pc,
                end_pc: pm_gt,
                insns: vec![
                    IrInsn { pc: pm_pc + 0x00, raw: 0xE596_C034 }, // ldr r12, [r6, #52] (seeds rcache)
                    IrInsn { pc: pm_pc + 0x04, raw: 0xE35C_0000 }, // cmp r12, #0
                    IrInsn { pc: pm_pc + 0x08, raw: 0xC596_3028 }, // ldrgt r3, [r6, #40] (rcache delta=-12)
                    IrInsn { pc: pm_pc + 0x0C, raw: 0xC585_3004 }, // strgt r3, [r5, #4]  (fast_write)
                    IrInsn { pc: pm_pc + 0x10, raw: 0xC1D6_22BC }, // ldrhgt r2, [r6, #44] (rcache extra)
                    IrInsn { pc: pm_pc + 0x14, raw: 0xCD96_0A0C }, // vldrgt s0, [r6, #48] (vfp load)
                    IrInsn { pc: pm_pc + 0x18, raw: 0xE1A0_0009 }, // mov r0, r9
                    IrInsn { pc: pm_pc + 0x1C, raw: 0xDA00_0001 }, // ble pm_le (+4 -> pm_pc+0x1C+8+4 = pm_le)
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::Branch, site: pm_pc + 0x1C, target: Some(pm_le), has_cond: true },
                    IrEdge { kind: EdgeKind::Fallthrough, site: pm_pc + 0x1C, target: Some(pm_gt), has_cond: true },
                ],
            },
            IrBlock {
                pc: pm_gt,
                end_pc: pm_le,
                insns: vec![
                    IrInsn { pc: pm_gt + 0x00, raw: 0xE080_0003 }, // add r0, r0, r3
                    IrInsn { pc: pm_gt + 0x04, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: pm_gt + 0x04, target: None, has_cond: false }],
            },
            IrBlock {
                pc: pm_le,
                end_pc: pm_le + 0x08,
                insns: vec![
                    IrInsn { pc: pm_le + 0x00, raw: 0xE280_0063 }, // add r0, r0, #99
                    IrInsn { pc: pm_le + 0x04, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: pm_le + 0x04, target: None, has_cond: false }],
            },
        ],
    };

    // Compile f_pred_mem alone and assert ZERO `eor w9, w24, w24, lsl #3` (`0x4A18_0F09`) w24 GT/LE unpacks!
    {
        let funcs = vec![f_pred_mem.clone()];
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(&funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(&funcs, &ext_set, &ext_access, fn_entries.clone());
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
        let (elf, _) = compile_shard_to_elf(0, &funcs, &[0], &ctx, true, None).unwrap();
        let words: Vec<u32> = elf
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let eor_w24 = words.iter().filter(|&&w| w == 0x4A18_0F09).count();
        assert_eq!(eor_w24, 0, "DA-7c: expected 0 packed-w24 LE/GT unpacks in f_pred_mem, got {eor_w24}");
    }

    let funcs = vec![
        f_call,
        f_tail,
        mk_leaf(tgt0_pc, "da7_t0", 11),
        mk_leaf(tgt1_pc, "da7_t1", 22),
        mk_leaf(tgt2_pc, "da7_t2", 33),
        f_streq,
    ];
    let Some(mut m) = Machine::new_with_code(&funcs, true, Some((PROGRAM_BASE, &[]))) else { return };
    let mut host = vec![0u8; 0x8000];
    let mut pages = Vec::new();
    m.map_region(FUZZ_GUEST, &mut host, &mut pages);

    // Run DA-7a: populate way-0 (tgt0), then way-1 (tgt1) in same bucket, hit BOTH warm ways
    // via both indirect call and indirect tail, then miss/evict with tgt2 and re-hit!
    for &(label, entry, tgt, r0, r2, want_r0) in &[
        ("call_t0_cold", call_pc, tgt0_pc, 100u32, 5u32, 116u32),
        ("call_t0_way0", call_pc, tgt0_pc, 200, 7, 218),
        ("call_t1_cold", call_pc, tgt1_pc, 100, 5, 127),
        ("call_t1_way1", call_pc, tgt1_pc, 200, 7, 229),
        ("call_t0_way0_still", call_pc, tgt0_pc, 300, 9, 320),
        ("tail_t0_way0", tail_pc, tgt0_pc, 50, 0, 71),
        ("tail_t1_way1", tail_pc, tgt1_pc, 50, 0, 82),
        ("call_t2_evict", call_pc, tgt2_pc, 100, 5, 138),
        ("tail_t2_warm", tail_pc, tgt2_pc, 50, 0, 93),
    ] {
        let mut start = [0u32; 16];
        start[0] = r0;
        start[1] = tgt;
        start[2] = r2;
        start[13] = FUZZ_GUEST + 0x7F00;
        start[14] = RETURN_PC;
        m.set_start(&start, [false; 4], &[0u32; 32]);
        assert!(m.run(entry, FZ), "da7a {label}: left native");
        let got = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 16) };
        assert_eq!(got[0], want_r0, "da7a {label}: r0 mismatch");
    }

    // Run DA-7b: streq across mismatch, empty, short match, long SWAR match, and 4 KiB page crosses!
    for &(label, off0, s0, off1, s1, want_r0) in &[
        ("b0_mm", 0x0100usize, b"alpha\0".as_slice(), 0x0200usize, b"beta\0".as_slice(), 0u32),
        ("b0_nul", 0x0100, b"\0", 0x0200, b"\0", 1),
        ("short_mm", 0x0100, b"ab\0", 0x0200, b"ac\0", 0),
        ("short_eq", 0x0100, b"hello\0", 0x0200, b"hello\0", 1),
        ("swar_eq", 0x0100, b"starboard_3ds_switch_aot_verify_0123456\0", 0x0200, b"starboard_3ds_switch_aot_verify_0123456\0", 1),
        ("swar_mm", 0x0100, b"starboard_3ds_switch_aot_verify_0123456\0", 0x0200, b"starboard_3ds_switch_aot_verify_0123457\0", 0),
        ("page_cross_b0_eq", 0x0FFF, b"abcdefghij\0", 0x1FFF, b"abcdefghij\0", 1),
        ("page_cross_b0_mm", 0x0FFF, b"xbcd\0", 0x1FFF, b"ybcd\0", 0),
        ("page_cross_swar", 0x0FF9, b"0123456789abcdef\0", 0x1FFB, b"0123456789abcdef\0", 1),
    ] {
        host[off0..off0 + s0.len()].copy_from_slice(s0);
        host[off1..off1 + s1.len()].copy_from_slice(s1);
        let mut start = [0u32; 16];
        start[0] = FUZZ_GUEST + off0 as u32;
        start[1] = FUZZ_GUEST + off1 as u32;
        start[13] = FUZZ_GUEST + 0x7F00;
        start[14] = RETURN_PC;
        m.set_start(&start, [false; 4], &[0u32; 32]);
        assert!(m.run(sq_pc, FZ), "da7b {label}: left native");
        let got = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 16) };
        assert_eq!(got[0], want_r0, "da7b {label}: r0 mismatch");
    }
    REGION_LEN.store(0, Ordering::Relaxed);
    drop(m);

    // Run DA-7c in a standalone Machine (all regs return-live) across mid-page & cross-page cold stubs!
    let Some(mut m) = Machine::new_with_code(&[f_pred_mem], true, Some((PROGRAM_BASE, &[]))) else { return };
    let mut pages = Vec::new();
    m.map_region(FUZZ_GUEST, &mut host, &mut pages);
    for &(label, r6_off, r5_off, r12_val, want_gt) in &[
        ("mid_pos", 0x0300usize, 0x0500usize, 5i32 as u32, true),
        ("mid_zero", 0x0300, 0x0500, 0u32, false),
        ("mid_neg", 0x0300, 0x0500, (-7i32) as u32, false),
        ("mid_imax", 0x0300, 0x0500, i32::MAX as u32, true),
        ("mid_imin", 0x0300, 0x0500, i32::MIN as u32, false),
        // Cross-page: [r6+40]=0x0FF8, [r6+44]=0x0FFC, [r6+48]=0x1000, [r6+52]=0x1004 (rcache misses into .cold!)
        // and [r5+4]=0x1FFE (cross-page store into .cold!)
        ("cross_pos", 0x0FD0, 0x1FFA, 42u32, true),
        ("cross_neg", 0x0FD0, 0x1FFA, (-1i32) as u32, false),
    ] {
        host[r6_off + 40..r6_off + 44].copy_from_slice(&0x1122_3344u32.to_le_bytes());
        host[r6_off + 44..r6_off + 46].copy_from_slice(&0x5566u16.to_le_bytes());
        host[r6_off + 48..r6_off + 52].copy_from_slice(&3.5f32.to_bits().to_le_bytes());
        host[r6_off + 52..r6_off + 56].copy_from_slice(&r12_val.to_le_bytes());
        host[r5_off + 4..r5_off + 8].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        let mut start = [0u32; 16];
        start[2] = 0xAAAA;
        start[3] = 0xBBBB;
        start[5] = FUZZ_GUEST + r5_off as u32;
        start[6] = FUZZ_GUEST + r6_off as u32;
        start[9] = 1000;
        start[13] = FUZZ_GUEST + 0x7F00;
        start[14] = RETURN_PC;
        let mut vfp = [0u32; 32];
        vfp[0] = 9.0f32.to_bits();
        m.set_start(&start, [false; 4], &vfp);
        assert!(m.run(pm_pc, FZ), "da7c {label}: left native");
        let got = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 16) };
        let stored = u32::from_le_bytes(host[r5_off + 4..r5_off + 8].try_into().unwrap());
        if want_gt {
            assert_eq!(got[0], 1000u32.wrapping_add(0x1122_3344), "da7c {label}: r0");
            assert_eq!(got[2], 0x5566, "da7c {label}: r2");
            assert_eq!(got[3], 0x1122_3344, "da7c {label}: r3");
            assert_eq!(stored, 0x1122_3344, "da7c {label}: [r5+4]");
            assert_eq!(m.s(0), 3.5f32.to_bits(), "da7c {label}: s0");
        } else {
            assert_eq!(got[0], 1099, "da7c {label}: r0");
            assert_eq!(got[2], 0xAAAA, "da7c {label}: r2");
            assert_eq!(got[3], 0xBBBB, "da7c {label}: r3");
            assert_eq!(stored, 0xDEAD_BEEF, "da7c {label}: [r5+4]");
            assert_eq!(m.s(0), 9.0f32.to_bits(), "da7c {label}: s0");
        }
    }
    REGION_LEN.store(0, Ordering::Relaxed);
}

#[test]
fn test_nested_wcache_outer_loop_with_inner_stream_write_loop() {
    // Regression test: an outer loop holding a loop-carried `wcache` on `sp` encloses an inner
    // natural loop whose sole store is a post-increment `STR rt, [r2], #4` matching
    // `stream_write_headers`. The inner store must NOT emit the streaming-write path using the
    // outer loop's `wcache` registers (which would overwrite `[sp]` instead of `[r2]`).
    let b0 = PROGRAM_BASE;
    let b1 = b0 + 0x0C;
    let b2 = b1 + 0x10;
    let b3 = b2 + 0x10;
    let b4 = b3 + 0x10;
    let func = IrFunction {
        entry: b0,
        name: "nested_wcache_sw".into(),
        symbol: "nested_wcache_sw".into(),
        direct_calls: vec![],
        dispatch_entries: vec![b0],
        resume_entries: vec![],
        can_be_indirect_target: true,
        blocks: vec![
            IrBlock {
                pc: b0,
                end_pc: b1,
                insns: vec![
                    IrInsn { pc: b0 + 0x00, raw: 0xE24D_D008 }, // sub sp, sp, #8
                    IrInsn { pc: b0 + 0x04, raw: 0xE58D_0000 }, // str r0, [sp, #0]
                    IrInsn { pc: b0 + 0x08, raw: 0xE58D_3004 }, // str r3, [sp, #4]
                ],
                successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: b0 + 0x08, target: Some(b1), has_cond: false }],
            },
            IrBlock {
                pc: b1,
                end_pc: b2,
                insns: vec![
                    IrInsn { pc: b1 + 0x00, raw: 0xE59D_1000 }, // ldr r1, [sp, #0]
                    IrInsn { pc: b1 + 0x04, raw: 0xE491_5004 }, // ldr r5, [r1], #4
                    IrInsn { pc: b1 + 0x08, raw: 0xE58D_1000 }, // str r1, [sp, #0]
                    IrInsn { pc: b1 + 0x0C, raw: 0xE3A0_6002 }, // mov r6, #2
                ],
                successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: b1 + 0x0C, target: Some(b2), has_cond: false }],
            },
            IrBlock {
                pc: b2,
                end_pc: b3,
                insns: vec![
                    IrInsn { pc: b2 + 0x00, raw: 0xE085_7006 }, // add r7, r5, r6
                    IrInsn { pc: b2 + 0x04, raw: 0xE482_7004 }, // str r7, [r2], #4
                    IrInsn { pc: b2 + 0x08, raw: 0xE256_6001 }, // subs r6, r6, #1
                    IrInsn { pc: b2 + 0x0C, raw: 0x1AFF_FFFB }, // bne b2
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::Branch, site: b2 + 0x0C, target: Some(b2), has_cond: true },
                    IrEdge { kind: EdgeKind::Fallthrough, site: b2 + 0x0C, target: Some(b3), has_cond: true },
                ],
            },
            IrBlock {
                pc: b3,
                end_pc: b4,
                insns: vec![
                    IrInsn { pc: b3 + 0x00, raw: 0xE59D_3004 }, // ldr r3, [sp, #4]
                    IrInsn { pc: b3 + 0x04, raw: 0xE253_3001 }, // subs r3, r3, #1
                    IrInsn { pc: b3 + 0x08, raw: 0xE58D_3004 }, // str r3, [sp, #4]
                    IrInsn { pc: b3 + 0x0C, raw: 0x1AFF_FFF3 }, // bne b1
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::Branch, site: b3 + 0x0C, target: Some(b1), has_cond: true },
                    IrEdge { kind: EdgeKind::Fallthrough, site: b3 + 0x0C, target: Some(b4), has_cond: true },
                ],
            },
            IrBlock {
                pc: b4,
                end_pc: b4 + 0x0C,
                insns: vec![
                    IrInsn { pc: b4 + 0x00, raw: 0xE59D_0000 }, // ldr r0, [sp, #0]
                    IrInsn { pc: b4 + 0x04, raw: 0xE28D_D008 }, // add sp, sp, #8
                    IrInsn { pc: b4 + 0x08, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: b4 + 0x08, target: None, has_cond: false }],
            },
        ],
    };

    let Some(mut m) = Machine::new_with_code(&[func], true, Some((PROGRAM_BASE, &[]))) else { return };
    let mut host = vec![0u8; 0x8000];
    let mut pages = Vec::new();
    m.map_region(FUZZ_GUEST, &mut host, &mut pages);

    let in_off = 0x0100usize;
    let out_off = 0x1200usize;
    let inputs = [0x1000u32, 0x2000u32, 0x3000u32];
    for (i, &w) in inputs.iter().enumerate() {
        host[in_off + i * 4..in_off + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    let mut start = [0u32; 16];
    start[0] = FUZZ_GUEST + in_off as u32;
    start[2] = FUZZ_GUEST + out_off as u32;
    start[3] = inputs.len() as u32;
    start[13] = FUZZ_GUEST + 0x7F00;
    start[14] = RETURN_PC;
    m.set_start(&start, [false; 4], &[0u32; 32]);
    assert!(m.run(b0, FZ), "nested_wcache_sw: left native");
    let got = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 16) };
    assert_eq!(got[0], FUZZ_GUEST + (in_off + inputs.len() * 4) as u32, "final [sp,#0] pointer corrupted");
    assert_eq!(got[2], FUZZ_GUEST + (out_off + inputs.len() * 8) as u32, "final r2 output pointer mismatch");
    let expected = [0x1002u32, 0x1001, 0x2002, 0x2001, 0x3002, 0x3001];
    for (i, &want) in expected.iter().enumerate() {
        let actual = u32::from_le_bytes(host[out_off + i * 4..out_off + i * 4 + 4].try_into().unwrap());
        assert_eq!(actual, want, "output word {i} mismatch");
    }
    REGION_LEN.store(0, Ordering::Relaxed);
}

#[test]
fn translated_libgcc_strided_add_pc_div_and_mod() {
    use std::collections::HashSet;
    use starboard_ctr_discover::{discover_program_with_options, DiscoverOptions};
    use crate::ir::build_ir_from_program;

    // Build real GCC libgcc ARMv6K __aeabi_uidiv (3-insn stride via addne pc, pc, r3, lsl #2),
    // __aeabi_idiv (3-insn stride via addne pc, pc, r2, lsl #2), and 2-insn LSL #3 modulo,
    // run them through full discovery -> IR -> A64 codegen, and execute natively.
    let mut words: Vec<u32> = Vec::new();
    // 1. __aeabi_uidiv at PROGRAM_BASE (exact GCC libgcc ARM_DIV_BODY sequence)
    let uidiv_entry = PROGRAM_BASE;
    words.push(0xE251_2001); // 0: subs r2, r1, #1
    words.push(0x012F_FF1E); // 1: bxeq lr (r1 == 1)
    let blo_div0_patch = words.len();
    words.push(0);           // 2: blo div0 (r1 == 0)
    words.push(0xE150_0001); // 3: cmp r0, r1
    let bls_small_patch = words.len();
    words.push(0);           // 4: bls small (r0 <= r1)
    words.push(0xE111_0002); // 5: tst r1, r2
    let beq_pow2_patch = words.len();
    words.push(0);           // 6: beq pow2 (power-of-2 divisor)
    let uidiv_body_entry = PROGRAM_BASE + (words.len() as u32) * 4;
    words.push(0xE16F_3F10); // 7: clz r3, r0
    words.push(0xE16F_2F11); // 8: clz r2, r1
    words.push(0xE042_3003); // 9: sub r3, r2, r3
    words.push(0xE273_301F); // 10: rsbs r3, r3, #31
    words.push(0x1083_3083); // 11: addne r3, r3, r3, lsl #1
    words.push(0xE3A0_2000); // 12: mov r2, #0
    words.push(0x108F_F103); // 13: addne pc, pc, r3, lsl #2
    words.push(0xE320_F000); // 14: nop
    for step in 0..32u32 {
        let sh = 31 - step;
        words.push(0xE150_0001 | (sh << 7)); // cmp r0, r1, lsl #sh
        words.push(0xE0A2_2002);             // adc r2, r2, r2
        words.push(0x2040_0001 | (sh << 7)); // subhs r0, r0, r1, lsl #sh
    }
    words.push(0xE1A0_0002); // mov r0, r2
    words.push(0xE12F_FF1E); // bx lr
    let small_idx = words.len();
    words.push(0x03A0_0001); // moveq r0, #1
    words.push(0x13A0_0000); // movne r0, #0
    words.push(0xE12F_FF1E); // bx lr
    let pow2_idx = words.len();
    words.push(0xE16F_2F11); // clz r2, r1
    words.push(0xE262_201F); // rsb r2, r2, #31
    words.push(0xE1A0_0230); // lsr r0, r0, r2
    words.push(0xE12F_FF1E); // bx lr
    let div0_idx = words.len();
    words.push(0xE350_0000); // cmp r0, #0
    words.push(0x13E0_0000); // mvnne r0, #0
    words.push(0xE12F_FF1E); // bx lr

    let patch_b = |words: &mut [u32], site: usize, cond: u32, target: usize| {
        let disp = ((target as isize) - ((site as isize) + 2)) as i32;
        words[site] = (cond << 28) | 0x0A00_0000 | ((disp as u32) & 0x00FF_FFFF);
    };
    patch_b(&mut words, blo_div0_patch, 3, div0_idx);
    patch_b(&mut words, bls_small_patch, 9, small_idx);
    patch_b(&mut words, beq_pow2_patch, 0, pow2_idx);

    // 2. __aeabi_idiv (signed, using r2 as index register: addne pc, pc, r2, lsl #2)
    let idiv_entry = PROGRAM_BASE + (words.len() as u32) * 4;
    words.push(0xE351_0000); // cmp r1, #0
    let idiv_div0_patch = words.len();
    words.push(0);           // beq idiv_div0
    words.push(0xE020_C001); // eor r12, r0, r1
    words.push(0x4261_1000); // rsbmi r1, r1, #0 (wait: flags from cmp r1, #0 -> N=1 if r1<0)
    words.push(0xE251_2001); // subs r2, r1, #1
    let idiv_one_patch = words.len();
    words.push(0);           // beq idiv_one
    words.push(0xE1B0_3000); // movs r3, r0
    words.push(0x4260_3000); // rsbmi r3, r0, #0
    words.push(0xE153_0001); // cmp r3, r1
    let idiv_small_patch = words.len();
    words.push(0);           // bls idiv_small
    words.push(0xE111_0002); // tst r1, r2
    let idiv_pow2_patch = words.len();
    words.push(0);           // beq idiv_pow2
    words.push(0xE16F_2F13); // clz r2, r3
    words.push(0xE16F_0F11); // clz r0, r1
    words.push(0xE040_2002); // sub r2, r0, r2
    words.push(0xE272_201F); // rsbs r2, r2, #31
    words.push(0x1082_2082); // addne r2, r2, r2, lsl #1
    words.push(0xE3A0_0000); // mov r0, #0
    words.push(0x108F_F102); // addne pc, pc, r2, lsl #2
    words.push(0xE320_F000); // nop
    for step in 0..32u32 {
        let sh = 31 - step;
        words.push(0xE153_0001 | (sh << 7)); // cmp r3, r1, lsl #sh
        words.push(0xE0A0_0000);             // adc r0, r0, r0
        words.push(0x2043_3001 | (sh << 7)); // subhs r3, r3, r1, lsl #sh
    }
    words.push(0xE35C_0000); // cmp r12, #0
    words.push(0x4260_0000); // rsbmi r0, r0, #0
    words.push(0xE12F_FF1E); // bx lr
    let idiv_one_idx = words.len();
    words.push(0xE13C_0000); // teq r12, r0
    words.push(0x4260_0000); // rsbmi r0, r0, #0
    words.push(0xE12F_FF1E); // bx lr
    let idiv_small_idx = words.len();
    words.push(0x33A0_0000); // movlo r0, #0
    words.push(0x01A0_0FCC); // asreq r0, r12, #31
    words.push(0x0380_0001); // orreq r0, r0, #1
    words.push(0xE12F_FF1E); // bx lr
    let idiv_pow2_idx = words.len();
    words.push(0xE16F_2F11); // clz r2, r1
    words.push(0xE262_201F); // rsb r2, r2, #31
    words.push(0xE35C_0000); // cmp r12, #0
    words.push(0xE1A0_0233); // lsr r0, r3, r2
    words.push(0x4260_0000); // rsbmi r0, r0, #0
    words.push(0xE12F_FF1E); // bx lr
    let idiv_div0_idx = words.len();
    words.push(0xE3A0_0000); // mov r0, #0
    words.push(0xE12F_FF1E); // bx lr
    patch_b(&mut words, idiv_div0_patch, 0, idiv_div0_idx);
    patch_b(&mut words, idiv_one_patch, 0, idiv_one_idx);
    patch_b(&mut words, idiv_small_patch, 9, idiv_small_idx);
    patch_b(&mut words, idiv_pow2_patch, 0, idiv_pow2_idx);

    // 3. Unsigned modulo (2-insn LSL #3 strided unroll, r0 > r1 >= 2)
    let umod_entry = PROGRAM_BASE + (words.len() as u32) * 4;
    words.push(0xE16F_3F10); // clz r3, r0
    words.push(0xE16F_2F11); // clz r2, r1
    words.push(0xE042_3003); // sub r3, r2, r3
    words.push(0xE273_301F); // rsbs r3, r3, #31
    words.push(0x108F_F183); // addne pc, pc, r3, lsl #3
    words.push(0xE320_F000); // nop
    for step in 0..32u32 {
        let sh = 31 - step;
        words.push(0xE150_0001 | (sh << 7)); // cmp r0, r1, lsl #sh
        words.push(0x2040_0001 | (sh << 7)); // subhs r0, r0, r1, lsl #sh
    }
    words.push(0xE12F_FF1E); // bx lr

    let text_bytes = words.len() * 4;
    let text_pages = text_bytes.div_ceil(0x1000);
    let ro_addr = PROGRAM_BASE + (text_pages as u32) * 0x1000;
    let mut code = vec![0u8; (text_pages + 1) * 0x1000];
    for (i, w) in words.iter().enumerate() {
        code[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    let ro_off = (ro_addr - PROGRAM_BASE) as usize;
    code[ro_off..ro_off + 4].copy_from_slice(&idiv_entry.to_le_bytes());
    code[ro_off + 4..ro_off + 8].copy_from_slice(&umod_entry.to_le_bytes());
    code[ro_off + 8..ro_off + 12].copy_from_slice(&uidiv_body_entry.to_le_bytes());

    let mut ex = vec![0u8; 0x800];
    ex[0x10..0x14].copy_from_slice(&PROGRAM_BASE.to_le_bytes());
    ex[0x14..0x18].copy_from_slice(&(text_pages as u32).to_le_bytes());
    ex[0x18..0x1C].copy_from_slice(&(text_bytes as u32).to_le_bytes());
    ex[0x20..0x24].copy_from_slice(&ro_addr.to_le_bytes());
    ex[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
    ex[0x28..0x2C].copy_from_slice(&12u32.to_le_bytes());
    ex[0x30..0x34].copy_from_slice(&(ro_addr + 0x1000).to_le_bytes());
    ex[0x34..0x38].copy_from_slice(&0u32.to_le_bytes());
    ex[0x38..0x3C].copy_from_slice(&0u32.to_le_bytes());

    let (prog, _) = discover_program_with_options(&code, &ex, "ctr", DiscoverOptions::for_aot()).unwrap();
    let funcs = build_ir_from_program(&prog, &code, None, &HashSet::new());
    assert!(funcs.iter().any(|f| f.entry == uidiv_entry), "uidiv compiled");
    assert!(funcs.iter().any(|f| f.entry == idiv_entry), "idiv compiled");
    assert!(funcs.iter().any(|f| f.entry == umod_entry), "umod compiled");

    let Some(mut m) = Machine::new_with_code(&funcs, true, Some((PROGRAM_BASE, &code))) else { return };

    // Test __aeabi_uidiv across r3 = 0, 1, 7 (exact 0x09141954 / 13 hardware case!), 15, 31, and edge cases.
    let uidiv_cases: &[(u32, u32)] = &[
        (0xFFFF_FFFF, 3),        // clz(a)=0, clz(b)=30 -> shift=30 -> r3=1
        (0x8000_0001, 1),        // b == 1
        (0x8000_0003, 3),        // r3 = 1
        (0x8000_0001, 2),        // pow2
        (0x0914_1954, 13),       // clz=4, 28 -> shift=24 -> r3=7 (step 7!)
        (0xFFFF_FFFD, 3),        // r3 = 1
        (0x0003_4567, 3),        // clz=14, 30 -> shift=16 -> r3=15
        (15, 11),                // clz=28, 28 -> shift=0 -> r3=31
        (0x8000_0001, 0x8000_0000), // clz=0, 0 -> shift=0 -> r3=31
        (0xC000_0005, 5),        // clz=0, 29 -> shift=29 -> r3=2
        (0xFFFF_FFFF, 0x0000_0003),
        (100, 100),              // a == b
        (5, 13),                 // a < b
        (0x1234_5678, 16),       // pow2
        (0x0001_0003, 0x0000_0003), // clz=15, 30 -> shift=15 -> r3=16
        (0x8000_0005, 0x0000_0003), // clz=0, 30 -> shift=30 -> r3=1
    ];
    for &(a, b) in uidiv_cases {
        let mut start = [0u32; 16];
        start[0] = a;
        start[1] = b;
        start[13] = FUZZ_GUEST + 0x7F00;
        start[14] = RETURN_PC;
        m.set_start(&start, [false; 4], &[0u32; 32]);
        assert!(m.run(uidiv_entry, FZ), "uidiv(0x{a:08X}, 0x{b:08X}): left native");
        let got = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 16) };
        assert_eq!(got[0], a / b, "uidiv(0x{a:08X}, 0x{b:08X}) quotient mismatch");
    }
    // Explicitly test r3 == 0 (Z=1, addne NOT taken -> falls through nop to step 0!) on BOTH
    // the 3-insn LSL #2 division body (`uidiv_body_entry`) and 2-insn LSL #3 modulo (`umod_entry`).
    for &(a, b) in &[
        (0x8000_0001u32, 1u32), // clz=0, 31 -> shift=31 -> r3=0 (Z=1 fallthrough through nop!)
        (0x8000_0005, 3),       // r3=1
        (0x0914_1954, 13),      // r3=7 (exact faulting step 7!)
        (0x0003_4567, 3),       // r3=15
        (15, 11),               // r3=31
    ] {
        let mut start = [0u32; 16];
        start[0] = a;
        start[1] = b;
        start[13] = FUZZ_GUEST + 0x7F00;
        start[14] = RETURN_PC;
        m.set_start(&start, [false; 4], &[0u32; 32]);
        assert!(m.run(uidiv_body_entry, FZ), "uidiv_body(0x{a:08X}, 0x{b:08X}): left native");
        let got = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 16) };
        assert_eq!(got[0], a / b, "uidiv_body(0x{a:08X}, 0x{b:08X}) quotient mismatch");

        m.set_start(&start, [false; 4], &[0u32; 32]);
        assert!(m.run(umod_entry, FZ), "umod(0x{a:08X}, 0x{b:08X}): left native");
        let got = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 16) };
        assert_eq!(got[0], a % b, "umod(0x{a:08X}, 0x{b:08X}) remainder mismatch");
    }

    // Test signed __aeabi_idiv across signs and shift steps.
    let idiv_cases: &[(i32, i32)] = &[
        (0x0914_1954, 13),
        (0x0914_1954, -13),
        (-0x0914_1954, 13),
        (-0x0914_1954, -13),
        (0x7FFF_FFFF, 3),
        (-0x7FFF_FFFF, 3),
        (0x0003_4567, -5),
        (-15, 11),
        (15, -11),
        (42, 1),
        (42, -1),
        (-42, -42),
        (5, -13),
        (-1024, 16),
    ];
    for &(a, b) in idiv_cases {
        let mut start = [0u32; 16];
        start[0] = a as u32;
        start[1] = b as u32;
        start[13] = FUZZ_GUEST + 0x7F00;
        start[14] = RETURN_PC;
        m.set_start(&start, [false; 4], &[0u32; 32]);
        assert!(m.run(idiv_entry, FZ), "idiv({a}, {b}): left native");
        let got = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 16) };
        assert_eq!(got[0] as i32, a / b, "idiv({a}, {b}) quotient mismatch");
    }
}

/// Phase 1 (Rank 5) differential execution test:
/// Function A computes NZCV flags (`SUBS`/`ADDS`), live GPRs, and live VFP, then falls
/// straight through (`EdgeKind::Fallthrough` to external `fn_b.entry`) into Function B,
/// which consumes all 4 CPSR flags (`ADC`, `ADDLT`, `ADDVS`, `ADDNE`) and returns.
/// Verifies BOTH direct `b sm3dl_afast_...` tail-call emission AND bit-exact execution
/// across all flag combinations (N/Z/C/V) vs expected ARM32 semantics!
#[test]
fn translated_phase1_external_fallthrough_tail_call_preserves_flags_and_regs() {
    let _guard = exclusive();
    let fa_pc = PROGRAM_BASE;
    let fb_pc = PROGRAM_BASE + 0x10;

    // fn_a (0x100000):
    //   0x00: vadd.f32 s0, s0, s1
    //   0x04: mov r4, r2
    //   0x08: add r5, r2, #3
    //   0x0C: subs r0, r0, r1       (sets N, Z, C, V -> live across external fallthrough!)
    //   (falls straight through to fb_pc = 0x100010!)
    let fn_a = IrFunction {
        name: "fn_r5_ft_a".into(),
        entry: fa_pc,
        symbol: "fn_r5_ft_a".into(),
        blocks: vec![IrBlock {
            pc: fa_pc,
            end_pc: fb_pc,
            insns: vec![
                IrInsn { pc: fa_pc + 0x00, raw: 0xEE30_0A00 | (1 << 0) }, // vadd.f32 s0, s0, s2? Wait: s1 is M=1 -> (1<<5):
                IrInsn { pc: fa_pc + 0x04, raw: 0xE1A0_4002 },            // mov r4, r2
                IrInsn { pc: fa_pc + 0x08, raw: 0xE282_5003 },            // add r5, r2, #3
                IrInsn { pc: fa_pc + 0x0C, raw: 0xE050_0001 },            // subs r0, r0, r1
            ],
            successors: vec![IrEdge {
                kind: EdgeKind::Fallthrough,
                site: fa_pc + 0x0C,
                target: Some(fb_pc),
                has_cond: false,
            }],
        }],
        resume_entries: vec![fa_pc],
        dispatch_entries: vec![fa_pc],
        direct_calls: vec![],
        can_be_indirect_target: true,
    };
    // Fix s1 encoding cleanly: vadd.f32 s0, s0, s1 => Vd=0, Vn=0, Vm=0, M=1 (bit 5) => 0xEE30_0A20
    let mut fn_a = fn_a;
    fn_a.blocks[0].insns[0].raw = 0xEE30_0A20;

    // fn_b (0x100010):
    //   0x10: adc r3, r4, r5       (reads C!)
    //   0x14: addlt r3, r3, #100   (reads N != V!)
    //   0x18: addvs r3, r3, #1000  (reads V == 1!)
    //   0x1C: addeq r3, r3, #10000 (reads Z == 1!) -> use #0x400 (1024, imm8 rot)
    //   0x20: addmi r3, r3, #0x800 (reads N == 1!)
    //   0x24: add r0, r0, r3
    //   0x28: bx lr
    let fn_b = IrFunction {
        name: "fn_r5_ft_b".into(),
        entry: fb_pc,
        symbol: "fn_r5_ft_b".into(),
        blocks: vec![IrBlock {
            pc: fb_pc,
            end_pc: fb_pc + 0x1C,
            insns: vec![
                IrInsn { pc: fb_pc + 0x00, raw: 0xE0A4_3005 }, // adc r3, r4, r5
                IrInsn { pc: fb_pc + 0x04, raw: 0xB283_3064 }, // addlt r3, r3, #100
                IrInsn { pc: fb_pc + 0x08, raw: 0x6283_3F7D }, // addvs r3, r3, #500 (0x7D ror 30 = 500)
                IrInsn { pc: fb_pc + 0x0C, raw: 0x0283_3B01 }, // addeq r3, r3, #1024 (1 ror 22)
                IrInsn { pc: fb_pc + 0x10, raw: 0x4283_3B02 }, // addmi r3, r3, #2048 (2 ror 22)
                IrInsn { pc: fb_pc + 0x14, raw: 0xE080_0003 }, // add r0, r0, r3
                IrInsn { pc: fb_pc + 0x18, raw: 0xE12F_FF1E }, // bx lr
            ],
            successors: vec![IrEdge {
                kind: EdgeKind::Return,
                site: fb_pc + 0x18,
                target: None,
                has_cond: false,
            }],
        }],
        resume_entries: vec![fb_pc],
        dispatch_entries: vec![fb_pc],
        direct_calls: vec![],
        can_be_indirect_target: true,
    };

    let funcs = vec![fn_a, fn_b];
    // Verify fn_a emits a direct AArch64 `b` tail-call to `sm3dl_afast_00100010` (no dispatch bounce).
    {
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
        let (unit, _) = compile_shard_to_unit(0, &funcs, &[0, 1], 0, &ctx, true, None).unwrap();
        let text = &unit.sections.iter().find(|s| s.name == ".text").unwrap().data;
        let sym_a = unit.symbols.iter().find(|s| s.name == "sm3dl_afast_00100000").unwrap();
        let sym_b = unit.symbols.iter().find(|s| s.name == "sm3dl_afast_00100010").unwrap();
        let a_words = &text[sym_a.value as usize..(sym_a.value + sym_a.size) as usize];
        let mut found_direct_b_to_b = false;
        for (i, c) in a_words.chunks_exact(4).enumerate() {
            let w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            if (w & 0xFC00_0000) == 0x1400_0000 {
                let mut imm26 = (w & 0x03FF_FFFF) as i32;
                if (imm26 & 0x0200_0000) != 0 {
                    imm26 |= !0x03FF_FFFF;
                }
                let tgt = (sym_a.value as i64) + ((i as i64) * 4) + ((imm26 as i64) * 4);
                if tgt as u64 == sym_b.value {
                    found_direct_b_to_b = true;
                }
            }
        }
        assert!(
            found_direct_b_to_b,
            "Rank 5: external fallthrough must emit direct AArch64 `b` tail-call to fn_b"
        );
    }

    let Some(mut m) = Machine::new(&funcs, true) else { return };
    // Cover all combinations of (N, Z, C, V) produced by `subs r0, r0, r1`:
    let cases: &[(u32, u32, u32)] = &[
        (10, 10, 5),                   // Z=1, C=1, N=0, V=0
        (20, 5, 7),                    // Z=0, C=1, N=0, V=0
        (5, 20, 11),                   // Z=0, C=0, N=1, V=0
        (0x8000_0000, 1, 13),          // Z=0, C=1, N=0, V=1 (signed underflow: LT=1, VS=1!)
        (0x7FFF_FFFF, 0xFFFF_FFFF, 3), // Z=0, C=0, N=1, V=1 (signed overflow: LT=0, VS=1, MI=1!)
    ];
    for &(a, b, r2_in) in cases {
        let mut r = [0u32; 16];
        r[0] = a;
        r[1] = b;
        r[2] = r2_in;
        r[13] = FUZZ_GUEST + 0x7F00;
        r[14] = 0x00C0_FFEE;
        let mut s = [0u32; 32];
        s[0] = 1.5f32.to_bits();
        s[1] = 2.25f32.to_bits();
        m.set_start(&r, [false; 4], &s);
        assert!(m.run(fa_pc, FZ), "fallthrough case ({a:#x}, {b:#x}): left native");

        // Exact ARM32 reference computation:
        let diff = a.wrapping_sub(b);
        let n = (diff >> 31) != 0;
        let z = diff == 0;
        let c = a >= b;
        let v = (((a ^ b) & (a ^ diff)) >> 31) != 0;
        let mut r3 = r2_in.wrapping_add(r2_in.wrapping_add(3)).wrapping_add(u32::from(c));
        if n != v { r3 = r3.wrapping_add(100); }
        if v { r3 = r3.wrapping_add(500); }
        if z { r3 = r3.wrapping_add(1024); }
        if n { r3 = r3.wrapping_add(2048); }
        let want_r0 = diff.wrapping_add(r3);
        let got = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 16) };
        assert_eq!(got[0], want_r0, "fallthrough r0 mismatch for ({a:#x}, {b:#x})");
        assert_eq!(got[3], r3, "fallthrough r3 mismatch for ({a:#x}, {b:#x})");
        assert_eq!(got[4], r2_in, "fallthrough r4 mismatch");
        assert_eq!(got[5], r2_in.wrapping_add(3), "fallthrough r5 mismatch");
        assert_eq!(m.s(0), 3.75f32.to_bits(), "fallthrough VFP s0 mismatch");
    }
}

/// Phase 1 (Rank 2A) differential execution test:
/// Exercises multi-store blocks with sunk `stur x3, [x22, #-32]` across:
/// 1. All-fast-path stores to 3 distinct pages (verifying exact bytes, `mRangeGeneration`,
///    and monotonic per-page `WriteGeneration` stamps),
/// 2. Store 1 fast-path -> Store 2 slow-path (slow_write page), verifying Store 1's bump
///    is committed via `.cold` `stur x3` BEFORE Store 2's C++ slow-path helper increments it,
/// 3. Store 1 fast-path -> `LDREX` -> `STREX` -> Store 2, verifying `LDREX`/`STREX` observes
///    the exact up-to-date `mRangeGeneration` and writes cleanly!
#[test]
fn translated_phase1_rank2a_multi_store_fast_slow_and_ldrex() {
    let _guard = exclusive();
    let f_multi_pc = PROGRAM_BASE;
    let f_excl_pc = PROGRAM_BASE + 0x100;

    // f_multi: 3 consecutive distinct-base stores (Rank 2A sinks S1 & S2 hot `stur x3`!)
    let f_multi = IrFunction {
        name: "fn_r2a_exec_multi".into(),
        entry: f_multi_pc,
        symbol: "fn_r2a_exec_multi".into(),
        blocks: vec![
            IrBlock {
                pc: f_multi_pc,
                end_pc: f_multi_pc + 8,
                insns: vec![
                    IrInsn { pc: f_multi_pc, raw: 0xE350_0000 },     // cmp r0, #0
                    IrInsn { pc: f_multi_pc + 4, raw: 0x0A00_0002 }, // beq ret
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::Branch, site: f_multi_pc + 4, target: Some(f_multi_pc + 0x14), has_cond: true },
                    IrEdge { kind: EdgeKind::Fallthrough, site: f_multi_pc + 4, target: Some(f_multi_pc + 8), has_cond: false },
                ],
            },
            IrBlock {
                pc: f_multi_pc + 8,
                end_pc: f_multi_pc + 0x14,
                insns: vec![
                    IrInsn { pc: f_multi_pc + 0x08, raw: 0xE580_4000 }, // str r4, [r0]
                    IrInsn { pc: f_multi_pc + 0x0C, raw: 0xE581_5000 }, // str r5, [r1]
                    IrInsn { pc: f_multi_pc + 0x10, raw: 0xE582_6000 }, // str r6, [r2]
                ],
                successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: f_multi_pc + 0x10, target: Some(f_multi_pc + 0x14), has_cond: false }],
            },
            IrBlock {
                pc: f_multi_pc + 0x14,
                end_pc: f_multi_pc + 0x18,
                insns: vec![IrInsn { pc: f_multi_pc + 0x14, raw: 0xE12F_FF1E }], // bx lr
                successors: vec![IrEdge { kind: EdgeKind::Return, site: f_multi_pc + 0x14, target: None, has_cond: false }],
            },
        ],
        resume_entries: vec![f_multi_pc],
        dispatch_entries: vec![f_multi_pc],
        direct_calls: vec![],
        can_be_indirect_target: true,
    };

    // f_excl: STR r4, [r0]; LDREX r7, [r1]; STREX r8, r5, [r1]; STR r6, [r2]; BX lr
    let f_excl = IrFunction {
        name: "fn_r2a_exec_excl".into(),
        entry: f_excl_pc,
        symbol: "fn_r2a_exec_excl".into(),
        blocks: vec![
            IrBlock {
                pc: f_excl_pc,
                end_pc: f_excl_pc + 8,
                insns: vec![
                    IrInsn { pc: f_excl_pc, raw: 0xE350_0000 },     // cmp r0, #0
                    IrInsn { pc: f_excl_pc + 4, raw: 0x0A00_0003 }, // beq ret
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::Branch, site: f_excl_pc + 4, target: Some(f_excl_pc + 0x18), has_cond: true },
                    IrEdge { kind: EdgeKind::Fallthrough, site: f_excl_pc + 4, target: Some(f_excl_pc + 8), has_cond: false },
                ],
            },
            IrBlock {
                pc: f_excl_pc + 8,
                end_pc: f_excl_pc + 0x18,
                insns: vec![
                    IrInsn { pc: f_excl_pc + 0x08, raw: 0xE580_4000 }, // str r4, [r0]
                    IrInsn { pc: f_excl_pc + 0x0C, raw: 0xE191_7F9F }, // ldrex r7, [r1]
                    IrInsn { pc: f_excl_pc + 0x10, raw: 0xE181_8F95 }, // strex r8, r5, [r1]
                    IrInsn { pc: f_excl_pc + 0x14, raw: 0xE582_6000 }, // str r6, [r2]
                ],
                successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: f_excl_pc + 0x14, target: Some(f_excl_pc + 0x18), has_cond: false }],
            },
            IrBlock {
                pc: f_excl_pc + 0x18,
                end_pc: f_excl_pc + 0x1C,
                insns: vec![IrInsn { pc: f_excl_pc + 0x18, raw: 0xE12F_FF1E }], // bx lr
                successors: vec![IrEdge { kind: EdgeKind::Return, site: f_excl_pc + 0x18, target: None, has_cond: false }],
            },
        ],
        resume_entries: vec![f_excl_pc],
        dispatch_entries: vec![f_excl_pc],
        direct_calls: vec![],
        can_be_indirect_target: true,
    };

    let funcs = vec![f_multi, f_excl];
    let Some(mut m) = Machine::new(&funcs, true) else { return };
    let guest_base = FUZZ_GUEST;
    let mut mem = vec![0u8; 4 * 4096];
    let mut pages = Vec::new();
    let gen_idx = (OFF_MEM_RANGE_GEN / 8) as usize;

    // Case 1: All 3 pages fast-writable!
    m.map_region(guest_base, &mut mem, &mut pages);
    m.memory[gen_idx] = 100;
    let mut r = [0u32; 16];
    r[0] = guest_base + 0x0010;
    r[1] = guest_base + 0x1020;
    r[2] = guest_base + 0x2030;
    r[4] = 0x1111_2222;
    r[5] = 0x3333_4444;
    r[6] = 0x5555_6666;
    r[13] = guest_base + 0x3F00;
    r[14] = 0x00C0_FFEE;
    m.set_start(&r, [false; 4], &[0u32; 32]);
    assert!(m.run(f_multi_pc, FZ), "Rank 2A case 1 left native");
    assert_eq!(u32::from_le_bytes(mem[0x0010..0x0014].try_into().unwrap()), 0x1111_2222);
    assert_eq!(u32::from_le_bytes(mem[0x1020..0x1024].try_into().unwrap()), 0x3333_4444);
    assert_eq!(u32::from_le_bytes(mem[0x2030..0x2034].try_into().unwrap()), 0x5555_6666);
    assert_eq!(m.memory[gen_idx], 103, "Rank 2A: mRangeGeneration must advance by exactly +3");
    let p0 = ((guest_base >> 12) as usize) & 0xFF;
    assert_eq!(pages[p0][2], 101, "page 0 WriteGen must be 101");
    assert_eq!(pages[p0 + 1][2], 102, "page 1 WriteGen must be 102");
    assert_eq!(pages[p0 + 2][2], 103, "page 2 WriteGen must be 103");

    // Case 2: Page 1 marked slow_write (bit 1) -> Store 1 runs fast (sunk stur x3),
    // Store 2 hits `.cold` slow path (MUST flush Store 1's 201 before calling write32_stub -> 202!),
    // Store 3 runs fast (203)!
    mem.fill(0);
    m.map_region(guest_base, &mut mem, &mut pages);
    m.set_slow_pages(guest_base, &mut mem, &mut pages, 0, 1 << 1);
    m.memory[gen_idx] = 200;
    m.set_start(&r, [false; 4], &[0u32; 32]);
    assert!(m.run(f_multi_pc, FZ), "Rank 2A case 2 left native");
    assert_eq!(u32::from_le_bytes(mem[0x0010..0x0014].try_into().unwrap()), 0x1111_2222);
    assert_eq!(u32::from_le_bytes(mem[0x1020..0x1024].try_into().unwrap()), 0x3333_4444);
    assert_eq!(u32::from_le_bytes(mem[0x2030..0x2034].try_into().unwrap()), 0x5555_6666);
    assert_eq!(
        m.memory[gen_idx], 203,
        "Rank 2A: Store 1 fast + Store 2 cold slow-path + Store 3 fast must yield 203 (not lost 202!)"
    );
    assert_eq!(pages[p0][2], 201, "page 0 WriteGen must be 201");
    assert_eq!(pages[p0 + 2][2], 203, "page 2 WriteGen must be 203");

    // Case 3: STR -> LDREX -> STREX -> STR (all fast pages).
    mem.fill(0);
    mem[0x1020..0x1024].copy_from_slice(&0xABCD_EF01u32.to_le_bytes());
    m.map_region(guest_base, &mut mem, &mut pages);
    m.memory[gen_idx] = 300;
    m.set_start(&r, [false; 4], &[0u32; 32]);
    assert!(m.run(f_excl_pc, FZ), "Rank 2A case 3 (LDREX/STREX) left native");
    let got = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 16) };
    assert_eq!(got[7], 0xABCD_EF01, "LDREX must read initial value");
    assert_eq!(got[8], 0, "STREX must succeed (status == 0) with valid generation token");
    assert_eq!(u32::from_le_bytes(mem[0x0010..0x0014].try_into().unwrap()), 0x1111_2222);
    assert_eq!(u32::from_le_bytes(mem[0x1020..0x1024].try_into().unwrap()), 0x3333_4444);
    assert_eq!(u32::from_le_bytes(mem[0x2030..0x2034].try_into().unwrap()), 0x5555_6666);
    assert!(m.memory[gen_idx] >= 303, "mRangeGeneration must reflect STR + STREX + STR");
}

/// Phase 1 (Rank 1) differential execution test:
/// Multi-function chunked hot/cold shard (`indices.len() > 1` -> `hot_cold.enabled = true`)
/// exercising: (a) an `omit_fp_lr` leaf taking a `.cold` slow-write & slow-read path,
/// (b) a framed function with low-use inlined `csw` AND a second with 4-use wrapped `csw`
/// hitting slow reads on every single base, and (c) resuming into a mid-function resume entry
/// via the chunked cold `emit_pc_switch` jump table (`WordLabelDiff` from `.cold` to `.hot`)!
#[test]
fn translated_phase1_chunked_hot_cold_multi_fn_and_omit_fp_lr_cold() {
    let _guard = exclusive();
    let f_omit_pc = PROGRAM_BASE;
    let f_csw_pc = PROGRAM_BASE + 0x100;
    let f_res_pc = PROGRAM_BASE + 0x200;

    // 1. omit_fp_lr leaf doing slow-read + slow-write (exercises local stp/ldp x29,x30 in cold chunk!).
    let f_omit = IrFunction {
        name: "fn_r1_exec_omit".into(),
        entry: f_omit_pc,
        symbol: "fn_r1_exec_omit".into(),
        blocks: vec![
            IrBlock {
                pc: f_omit_pc,
                end_pc: f_omit_pc + 8,
                insns: vec![
                    IrInsn { pc: f_omit_pc, raw: 0xE350_0000 },     // cmp r0, #0
                    IrInsn { pc: f_omit_pc + 4, raw: 0x0A00_0002 }, // beq ret
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::Branch, site: f_omit_pc + 4, target: Some(f_omit_pc + 0x14), has_cond: true },
                    IrEdge { kind: EdgeKind::Fallthrough, site: f_omit_pc + 4, target: Some(f_omit_pc + 8), has_cond: false },
                ],
            },
            IrBlock {
                pc: f_omit_pc + 8,
                end_pc: f_omit_pc + 0x14,
                insns: vec![
                    IrInsn { pc: f_omit_pc + 0x08, raw: 0xE590_2000 }, // ldr r2, [r0]
                    IrInsn { pc: f_omit_pc + 0x0C, raw: 0xE282_202A }, // add r2, r2, #42
                    IrInsn { pc: f_omit_pc + 0x10, raw: 0xE581_2000 }, // str r2, [r1]
                ],
                successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: f_omit_pc + 0x10, target: Some(f_omit_pc + 0x14), has_cond: false }],
            },
            IrBlock {
                pc: f_omit_pc + 0x14,
                end_pc: f_omit_pc + 0x18,
                insns: vec![IrInsn { pc: f_omit_pc + 0x14, raw: 0xE12F_FF1E }], // bx lr
                successors: vec![IrEdge { kind: EdgeKind::Return, site: f_omit_pc + 0x14, target: None, has_cond: false }],
            },
        ],
        resume_entries: vec![f_omit_pc],
        dispatch_entries: vec![f_omit_pc],
        direct_calls: vec![],
        can_be_indirect_target: true,
    };

    // 2. High-pressure 4-LDR framed leaf exercising break-even wrapped `sm3dl_csw_*` on slow reads.
    let f_csw = IrFunction {
        name: "fn_r1_exec_csw".into(),
        entry: f_csw_pc,
        symbol: "fn_r1_exec_csw".into(),
        blocks: vec![
            IrBlock {
                pc: f_csw_pc,
                end_pc: f_csw_pc + 8,
                insns: vec![
                    IrInsn { pc: f_csw_pc, raw: 0xE350_0000 },     // cmp r0, #0
                    IrInsn { pc: f_csw_pc + 4, raw: 0x0A00_000E }, // beq ret (+0x40)
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::Branch, site: f_csw_pc + 4, target: Some(f_csw_pc + 0x44), has_cond: true },
                    IrEdge { kind: EdgeKind::Fallthrough, site: f_csw_pc + 4, target: Some(f_csw_pc + 8), has_cond: false },
                ],
            },
            IrBlock {
                pc: f_csw_pc + 8,
                end_pc: f_csw_pc + 0x44,
                insns: vec![
                    IrInsn { pc: f_csw_pc + 0x08, raw: 0xE590_4000 }, // ldr r4, [r0]
                    IrInsn { pc: f_csw_pc + 0x0C, raw: 0xE591_5000 }, // ldr r5, [r1]
                    IrInsn { pc: f_csw_pc + 0x10, raw: 0xE592_6000 }, // ldr r6, [r2]
                    IrInsn { pc: f_csw_pc + 0x14, raw: 0xE593_7000 }, // ldr r7, [r3]
                    IrInsn { pc: f_csw_pc + 0x18, raw: 0xE084_4005 }, // add r4, r4, r5
                    IrInsn { pc: f_csw_pc + 0x1C, raw: 0xE086_6007 }, // add r6, r6, r7
                    IrInsn { pc: f_csw_pc + 0x20, raw: 0xE088_8004 }, // add r8, r8, r4
                    IrInsn { pc: f_csw_pc + 0x24, raw: 0xE089_9006 }, // add r9, r9, r6
                    IrInsn { pc: f_csw_pc + 0x28, raw: 0xE088_8009 }, // add r8, r8, r9
                    IrInsn { pc: f_csw_pc + 0x2C, raw: 0xE08A_A008 }, // add r10, r10, r8
                    IrInsn { pc: f_csw_pc + 0x30, raw: 0xEE30_0A20 }, // vadd.f32 s0, s0, s1
                    IrInsn { pc: f_csw_pc + 0x34, raw: 0xEE30_0A20 }, // vadd.f32 s0, s0, s1
                    IrInsn { pc: f_csw_pc + 0x38, raw: 0xE080_000A }, // add r0, r0, r10
                    IrInsn { pc: f_csw_pc + 0x3C, raw: 0xE080_0004 }, // add r0, r0, r4
                    IrInsn { pc: f_csw_pc + 0x40, raw: 0xE080_0006 }, // add r0, r0, r6
                ],
                successors: vec![IrEdge { kind: EdgeKind::Fallthrough, site: f_csw_pc + 0x40, target: Some(f_csw_pc + 0x44), has_cond: false }],
            },
            IrBlock {
                pc: f_csw_pc + 0x44,
                end_pc: f_csw_pc + 0x48,
                insns: vec![IrInsn { pc: f_csw_pc + 0x44, raw: 0xE12F_FF1E }], // bx lr
                successors: vec![IrEdge { kind: EdgeKind::Return, site: f_csw_pc + 0x44, target: None, has_cond: false }],
            },
        ],
        resume_entries: vec![f_csw_pc],
        dispatch_entries: vec![f_csw_pc],
        direct_calls: vec![],
        can_be_indirect_target: true,
    };

    // 3. Multi-block function with 6 resume entries (triggers binary-search WordLabelDiff table in cold chunk!).
    let mut res_blocks = Vec::new();
    let mut res_entries = Vec::new();
    for k in 0..6u32 {
        let bpc = f_res_pc + k * 8;
        res_entries.push(bpc);
        let next = bpc + 8;
        let is_last = k == 5;
        res_blocks.push(IrBlock {
            pc: bpc,
            end_pc: next,
            insns: if is_last {
                vec![
                    IrInsn { pc: bpc, raw: 0xE280_0001 + k },
                    IrInsn { pc: bpc + 4, raw: 0xE12F_FF1E },
                ]
            } else {
                vec![
                    IrInsn { pc: bpc, raw: 0xE280_0001 + k },
                    IrInsn { pc: bpc + 4, raw: 0xEAFF_FFFF }, // b next (pc+8-4 = bpc+8)
                ]
            },
            successors: if is_last {
                vec![IrEdge { kind: EdgeKind::Return, site: bpc + 4, target: None, has_cond: false }]
            } else {
                vec![IrEdge { kind: EdgeKind::Branch, site: bpc + 4, target: Some(next), has_cond: false }]
            },
        });
    }
    let f_res = IrFunction {
        name: "fn_r1_exec_resume".into(),
        entry: f_res_pc,
        symbol: "fn_r1_exec_resume".into(),
        blocks: res_blocks,
        resume_entries: res_entries.clone(),
        dispatch_entries: res_entries,
        direct_calls: vec![],
        can_be_indirect_target: true,
    };

    let funcs = vec![f_omit, f_csw, f_res];
    let Some(mut m) = Machine::new(&funcs, true) else { return };
    let guest_base = FUZZ_GUEST;
    let mut mem = vec![0u8; 4 * 4096];
    let mut pages = Vec::new();

    // Mark ALL pages slow_read + slow_write so EVERY load/store executes the cold chunk stubs!
    mem[0x0010..0x0014].copy_from_slice(&100u32.to_le_bytes());
    mem[0x1010..0x1014].copy_from_slice(&200u32.to_le_bytes());
    mem[0x2010..0x2014].copy_from_slice(&300u32.to_le_bytes());
    mem[0x3010..0x3014].copy_from_slice(&400u32.to_le_bytes());
    m.map_region(guest_base, &mut mem, &mut pages);
    m.set_slow_pages(guest_base, &mut mem, &mut pages, 0xF, 0xF);

    // Run f_omit (omit_fp_lr cold stub).
    let mut r = [0u32; 16];
    r[0] = guest_base + 0x0010;
    r[1] = guest_base + 0x1020;
    r[13] = guest_base + 0x3F00;
    r[14] = 0x00C0_FFEE;
    m.set_start(&r, [false; 4], &[0u32; 32]);
    assert!(m.run(f_omit_pc, FZ), "f_omit cold slow path left native");
    assert_eq!(u32::from_le_bytes(mem[0x1020..0x1024].try_into().unwrap()), 142);

    // Run f_csw (wrapped csw cold stub across 4 slow reads + live caller-saved GPRs & VFP).
    let mut r2 = [0u32; 16];
    r2[0] = guest_base + 0x0010;
    r2[1] = guest_base + 0x1010;
    r2[2] = guest_base + 0x2010;
    r2[3] = guest_base + 0x3010;
    r2[8] = 7;
    r2[9] = 11;
    r2[10] = 13;
    r2[13] = guest_base + 0x3F00;
    r2[14] = 0x00C0_FFEE;
    let mut s2 = [0u32; 32];
    s2[0] = 1.0f32.to_bits();
    s2[1] = 2.5f32.to_bits();
    m.set_start(&r2, [false; 4], &s2);
    assert!(m.run(f_csw_pc, FZ), "f_csw cold slow path left native");
    let got2 = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 16) };
    // r4=100+200=300, r6=300+400=700, r8=7+300=307, r9=11+700=711, r8=307+711=1018,
    // r10=13+1018=1031, r0=(guest_base+0x10)+1031+300+700
    assert_eq!(got2[0], (guest_base + 0x0010).wrapping_add(1031 + 300 + 700));
    assert_eq!(m.s(0), 6.0f32.to_bits(), "f_csw VFP s0 must survive 4 cold csw slow reads");

    // Run f_res with block budget = 1 so EVERY block bounces through the chunked cold
    // binary-search `emit_pc_switch` (`WordLabelDiff` cold -> hot)!
    let mut r3 = [0u32; 16];
    r3[0] = 10;
    r3[13] = guest_base + 0x3F00;
    r3[14] = 0x00C0_FFEE;
    m.set_start(&r3, [false; 4], &[0u32; 32]);
    assert!(m.run_with_budget(f_res_pc, FZ, 1), "f_res chunked cold resume switch failed");
    let got3 = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 16) };
    // 10 + 1 + 2 + 3 + 4 + 5 + 6 = 31
    assert_eq!(got3[0], 31, "f_res chunked cold resume switch result mismatch");
}

#[test]
fn translated_abi_v4_random_programs_match_an_arm_interpreter() {
    let _exclusive = exclusive();
    V4_STUB_MODE_LIVE.store(0, Ordering::Relaxed);
    use starboard_ctr_discover::discover::discover_program;
    let mut rng = Rng(std::env::var("FUZZ_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(0xA4B4_C4D4_1234_5678));
    let (mut checked, mut programs, mut bad) = (0usize, 0usize, Vec::<String>::new());
    let mut checked_f64 = 0usize;
    let mut checked_slow = 0usize;
    let accesses_before = REGION_ACCESSES.load(Ordering::Relaxed);
    let (mut skipped_model, mut skipped_runtime) = (0usize, 0usize);
    let empty_ext = HashSet::new();
    for _ in 0..std::env::var("FUZZ_N").ok().and_then(|v| v.parse().ok()).unwrap_or(160) {
        let code = random_program(&mut rng);
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut exheader = vec![0u8; 0x400];
        exheader[0x10..0x14].copy_from_slice(&PROGRAM_BASE.to_le_bytes());
        exheader[0x14..0x18].copy_from_slice(&((bytes.len() as u32).div_ceil(4096)).to_le_bytes());
        exheader[0x18..0x1C].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
        let Ok((program, _)) = discover_program(&bytes, &exheader, "title") else {
            continue;
        };
        let funcs = crate::ir::build_ir_from_program(&program, &bytes, None, &empty_ext);
        if !funcs.iter().any(|f| f.entry == PROGRAM_BASE) || bytes.len() > 4096 {
            continue;
        }
        let Some(mut m) = Machine::new_with_code_and_abi(&funcs, true, Some((PROGRAM_BASE, &bytes)), 4, &empty_ext, false) else {
            return;
        };
        programs += 1;
        let mut host = vec![0u8; 0x8000];
        let mut pages = Vec::new();
        m.map_region(FUZZ_GUEST, &mut host, &mut pages);
        let (mut code_page, mut code_pages) = (vec![0u8; 4096], Vec::new());
        code_page[..bytes.len()].copy_from_slice(&bytes);
        m.map_read_only(PROGRAM_BASE, &mut code_page, &mut code_pages);
        for run in 0..6 {
            let x = rng.next();
            for (j, byte) in host.iter_mut().enumerate() {
                *byte = (x.rotate_left(j as u32 % 59) as u8) ^ (j as u8).wrapping_mul(13);
            }
            let mut r = [0u32; 16];
            for (j, v) in r.iter_mut().enumerate().take(13) {
                *v = match (rng.next() % 4, j) {
                    (0, _) => [0, 1, 31, 32, 0x8000_0000, 0xFFFF_FFFF][rng.below(6) as usize],
                    _ => rng.next() as u32,
                };
            }
            r[9] = FUZZ_GUEST;
            r[13] = FUZZ_GUEST + 0x7F00;
            r[14] = RETURN_PC;
            let mut flags = [x & 1 != 0, x & 2 != 0, x & 4 != 0, x & 8 != 0];
            let start = r;
            let start_flags = flags;
            let mut vfp = start_vfp(&mut rng);
            let start_s = vfp.s;
            let mut want_mem = host.clone();
            let ok = interpret(&code, &mut r, &mut flags, &mut fuzz_guest(&mut want_mem, &bytes), &mut vfp);
            if ok.is_none() {
                skipped_model += 1;
                continue;
            }
            m.set_start(&start, start_flags, &start_s);
            let (slow_read, slow_write) = if rng.below(3) == 0 {
                let w = 1 + rng.below(255);
                (w & rng.below(256), w)
            } else {
                (0, 0)
            };
            m.set_slow_pages(FUZZ_GUEST, &mut host, &mut pages, slow_read, slow_write);
            let misc_before = MISC_CALLS.load(Ordering::Relaxed);
            let wild_before = wild_mark();
            let budget = if run % 2 == 1 { 1 + rng.below(5) } else { 1_000_000 };
            let fast = m.run_with_budget(PROGRAM_BASE, FZ, budget);
            if let Some(wild) = went_wild(wild_before) {
                if bad.len() < 6 {
                    bad.push(format!(
                        "v4 program {programs} run {run} code {code:08x?}: native code accessed {wild:#010x}, outside the region"
                    ));
                }
                continue;
            }
            if !fast || MISC_CALLS.load(Ordering::Relaxed) != misc_before {
                skipped_runtime += 1;
                continue;
            }
            checked += 1;
            checked_slow += usize::from(slow_write != 0);
            checked_f64 += usize::from(
                code.iter().any(|&w| w & 0x0C00_0F00 == 0x0C00_0B00 && !matches!(w, 0xED2D_8B04 | 0xECBD_8B04)),
            );
            let got: [u32; 15] = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 15) }.try_into().unwrap();
            let vfp_diff = m.vfp_differences(&vfp);
            if (got[..] != r[..15] || host != want_mem || !vfp_diff.is_empty()) && bad.len() < 6 {
                let first_diff = host.iter().zip(&want_mem).position(|(a, b)| a != b);
                bad.push(format!(
                    "v4 program {programs} run {run} code {code:08x?}\n  start {start:08x?} flags {start_flags:?} slow r{slow_read:02x} w{slow_write:02x}\n  native    {got:08x?}\n  reference {:08x?} memory differs at {first_diff:?} vfp {vfp_diff}",
                    &r[..15]
                ));
            }
        }
    }
    REGION_LEN.store(0, Ordering::Relaxed);
    eprintln!(
        "exec_tests (ABI-v4): {checked} random-program runs checked over {programs} programs ({checked_f64} f64, {checked_slow} slow pages, {} runtime mem accesses; skipped: {skipped_model} model, {skipped_runtime} runtime)",
        REGION_ACCESSES.load(Ordering::Relaxed) - accesses_before
    );
    assert!(bad.is_empty(), "ABI-v4 translated random programs differ from interpreter:\n{}", bad.join("\n"));
    assert!(programs > 100 && checked > programs * 3, "too few ABI-v4 random programs ran");
}

#[test]
fn translated_abi_v4_rank3_flat_read_boundaries_and_nzcv() {
    let _exclusive = exclusive();
    V4_STUB_MODE_LIVE.store(0, Ordering::Relaxed);

    // Function 1: Tests 1/2/4/8-byte reads + HW NZCV preservation across CMP; LDR*; B.cond!
    // Inputs: r0 = ptr, r1 = cmp_lhs, r2 = cmp_rhs.
    // Outputs: r3 = byte, r4 = half, r5 = word, r6/r7 = dword, r8 = (cmp_lhs < cmp_rhs ? 1 : 0)
    // checked AFTER every load without re-comparing!
    let f1_pc = 0x0019_0000u32;
    let f1 = IrFunction {
        name: "fn_v4_r3_loads_nzcv".into(),
        symbol: "ExecuteFunction_00190000".into(),
        entry: f1_pc,
        blocks: vec![
            IrBlock {
                pc: f1_pc,
                end_pc: f1_pc + 0x1C,
                insns: vec![
                    IrInsn { pc: f1_pc + 0x00, raw: 0xE151_0002 }, // cmp r1, r2
                    IrInsn { pc: f1_pc + 0x04, raw: 0xE5D0_3000 }, // ldrb r3, [r0, #0]
                    IrInsn { pc: f1_pc + 0x08, raw: 0xE1D0_40B0 }, // ldrh r4, [r0, #0]
                    IrInsn { pc: f1_pc + 0x0C, raw: 0xE590_5000 }, // ldr r5, [r0, #0]
                    IrInsn { pc: f1_pc + 0x10, raw: 0xE1C0_60D0 }, // ldrd r6, r7, [r0, #0]
                    IrInsn { pc: f1_pc + 0x14, raw: 0xE3A0_8000 }, // mov r8, #0
                    IrInsn { pc: f1_pc + 0x18, raw: 0xBA00_0000 }, // blt +0 (f1_pc + 0x20)
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::Branch, site: f1_pc + 0x18, target: Some(f1_pc + 0x20), has_cond: true },
                    IrEdge { kind: EdgeKind::Fallthrough, site: f1_pc + 0x18, target: Some(f1_pc + 0x1C), has_cond: true },
                ],
            },
            IrBlock {
                pc: f1_pc + 0x1C,
                end_pc: f1_pc + 0x20,
                insns: vec![IrInsn { pc: f1_pc + 0x1C, raw: 0xE12F_FF1E }], // bx lr
                successors: vec![IrEdge { kind: EdgeKind::Return, site: f1_pc + 0x1C, target: None, has_cond: false }],
            },
            IrBlock {
                pc: f1_pc + 0x20,
                end_pc: f1_pc + 0x28,
                insns: vec![
                    IrInsn { pc: f1_pc + 0x20, raw: 0xE3A0_8001 }, // mov r8, #1
                    IrInsn { pc: f1_pc + 0x24, raw: 0xE12F_FF1E }, // bx lr
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: f1_pc + 0x24, target: None, has_cond: false }],
            },
        ],
        dispatch_entries: vec![f1_pc],
        resume_entries: vec![],
        direct_calls: vec![],
        can_be_indirect_target: true,
    };

    // Function 2: LDMIA + VLDMIA (POP / VPOP style) on boundary page (0x0FFFF000 stack top!).
    let f2_pc = 0x0019_0100u32;
    let f2 = leaf(
        f2_pc,
        &[
            0xE890_00F0, // ldmia r0, {r4, r5, r6, r7} (16 bytes)
            0xEC91_0A04, // vldmia r1, {s0-s3} (16 bytes)
        ],
    );

    let funcs = vec![f1, f2];
    let empty_ext = HashSet::new();
    let Some(mut m) = Machine::new_with_code_and_abi(&funcs, true, None, 4, &empty_ext, false) else {
        return;
    };

    // Map 2-page primary stack ending at 0x0FFF_FFFF (page 0x0FFFE = interior `biased`,
    // page 0x0FFFF = boundary `biased | 1`, page 0x10000 = unmapped sentinel `1`).
    let stack_base = 0x0FFE_0000u32 + 0x1E000; // 0x0FFE_E000? Wait: 0x0FFE0000 + 0x1E000 = 0x0FFE_E000? No: 0x0FFE_0000 + 0x1E000 = 0x0FFF_E000!
    assert_eq!(stack_base, 0x0FFF_E000);
    let mut stack_mem = vec![0u8; 0x2000];
    for (i, b) in stack_mem.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(37)) ^ (i >> 4) ^ 0x5A) as u8;
    }
    let mut stack_pages = Vec::new();
    m.map_region(stack_base, &mut stack_mem, &mut stack_pages);

    // Verify exact Rank 3 flat table tagging!
    assert_eq!(m.flat[0x0FFFE] & 1, 0, "interior page 0x0FFFE000 must have bit 0 == 0");
    assert!(m.flat[0x0FFFE] > 1);
    assert_eq!(m.flat[0x0FFFF] & 1, 1, "boundary page 0x0FFFF000 must have bit 0 == 1");
    assert!(m.flat[0x0FFFF] > 1, "boundary page 0x0FFFF000 must not be sentinel 1");
    assert_eq!(m.flat[0x10000], 1, "unmapped page 0x10000000 must be sentinel 1");

    // Map 1-page TLS at 0x1E80_0000 (isolated 1-page region -> bit 0 == 1!).
    let tls_base = 0x1E80_0000u32;
    let mut tls_mem = vec![0u8; 0x1000];
    for (i, b) in tls_mem.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(19)) ^ 0xA3) as u8;
    }
    let mut tls_pages = Vec::new();
    m.map_read_only(tls_base, &mut tls_mem, &mut tls_pages);
    assert_eq!(m.flat[(tls_base >> 12) as usize] & 1, 1, "1-page TLS must be tagged boundary (bit 0 == 1)");

    let read_le = |buf: &[u8], off: usize, n: usize| -> u64 {
        let mut v = 0u64;
        for i in 0..n {
            v |= (buf[off + i] as u64) << (8 * i);
        }
        v
    };

    // Test interior aligned, boundary valid page (0x0FFFF000, 0x0FFFFF80, 0x0FFFFF83 unaligned,
    // 0x0FFFFFF8), and 1-page TLS (0x1E800000, 0x1E800FF8): ALL must hit zero-frame leaf fast
    // paths with ZERO C++ runtime calls (`REGION_ACCESSES` unchanged) AND exact HW NZCV preservation!
    let zero_cpp_cases: &[(u32, &[u8], usize, u32, u32, u32)] = &[
        (0x0FFF_E010, &stack_mem, 0x0010, 5, 10, 1),          // interior aligned, 5 < 10 -> 1
        (0x0FFF_F000, &stack_mem, 0x1000, 3, 9, 1),           // boundary page start (bit-0 tagged!)
        (0x0FFF_FF80, &stack_mem, 0x1F80, 9, 3, 0),           // boundary page near top
        (0x0FFF_FF83, &stack_mem, 0x1F83, 1, 2, 1),           // boundary page unaligned
        (0x0FFF_FFF8, &stack_mem, 0x1FF8, 2, 2, 0),           // boundary page last 8 bytes (off = 0xFF8!)
        (0x1E80_0000, &tls_mem, 0x0000, 0x8000_0000, 0, 1),   // 1-page TLS start
        (0x1E80_0FF8, &tls_mem, 0x0FF8, 0, 0x8000_0000, 0),   // 1-page TLS last 8 bytes
    ];
    let acc_before = REGION_ACCESSES.load(Ordering::Relaxed);
    for &(addr, buf, off, lhs, rhs, want_lt) in zero_cpp_cases {
        let mut r = [0u32; 16];
        r[0] = addr;
        r[1] = lhs;
        r[2] = rhs;
        r[14] = 0x00C0_FFEE;
        m.set_start(&r, [false; 4], &[0u32; 32]);
        assert!(m.run(f1_pc, FZ), "v4 Rank 3 load at {addr:#x} left native");
        let got = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 16) };
        assert_eq!(got[3], read_le(buf, off, 1) as u32, "ldrb mismatch at {addr:#x}");
        assert_eq!(got[4], read_le(buf, off, 2) as u32, "ldrh mismatch at {addr:#x}");
        assert_eq!(got[5], read_le(buf, off, 4) as u32, "ldr mismatch at {addr:#x}");
        let want64 = read_le(buf, off, 8);
        assert_eq!(got[6], want64 as u32, "ldrd lo mismatch at {addr:#x}");
        assert_eq!(got[7], (want64 >> 32) as u32, "ldrd hi mismatch at {addr:#x}");
        assert_eq!(got[8], want_lt, "HW NZCV not preserved across loads at {addr:#x}");
    }
    assert_eq!(
        REGION_ACCESSES.load(Ordering::Relaxed),
        acc_before,
        "All interior AND single-page boundary reads (including 0x0FFFF000 & TLS) must hit zero-frame leaf fast path with 0 C++ calls!"
    );

    // Test LDMIA + VLDMIA on boundary page 0x0FFFF000 (zero C++ calls via p0_only fast path!)
    // AND straddling interior->boundary at 0x0FFFEFF8 (zero C++ calls via two-page leaf!).
    for &(gpr_addr, gpr_off, vfp_addr, vfp_off) in &[
        (0x0FFF_FFF0u32, 0x1FF0usize, 0x0FFF_FFE0u32, 0x1FE0usize),
        (0x0FFF_EFF8u32, 0x0FF8usize, 0x0FFF_EFFCu32, 0x0FFCusize),
    ] {
        let mut r = [0u32; 16];
        r[0] = gpr_addr;
        r[1] = vfp_addr;
        r[14] = 0x00C0_FFEE;
        m.set_start(&r, [false; 4], &[0u32; 32]);
        assert!(m.run(f2_pc, FZ));
        let got = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 16) };
        for k in 0..4 {
            assert_eq!(got[4 + k], read_le(&stack_mem, gpr_off + k * 4, 4) as u32, "ldmia r{} at {gpr_addr:#x}", 4 + k);
            assert_eq!(m.s(k), read_le(&stack_mem, vfp_off + k * 4, 4) as u32, "vldmia s{k} at {vfp_addr:#x}");
        }
    }
    assert_eq!(
        REGION_ACCESSES.load(Ordering::Relaxed),
        acc_before,
        "Boundary LDMIA/VLDMIA (0x0FFFF000) & interior straddle must stay in zero-frame leaf helpers"
    );

    // Test interior->interior cross-page straddle (0x0FFFEFFC, 0x0FFFEFFF) where rcache-reused
    // loads cross from page 0x0FFFE into 0x0FFFF: exact values + HW NZCV preservation!
    for &(addr, off, lhs, rhs, want_lt) in &[
        (0x0FFF_EFFCu32, 0x0FFCusize, 10u32, 5u32, 0u32),
        (0x0FFF_EFFFu32, 0x0FFFusize, 0xFFFF_FFFEu32, 1u32, 1u32),
    ] {
        let mut r = [0u32; 16];
        r[0] = addr;
        r[1] = lhs;
        r[2] = rhs;
        r[14] = 0x00C0_FFEE;
        m.set_start(&r, [false; 4], &[0u32; 32]);
        assert!(m.run(f1_pc, FZ), "v4 Rank 3 cross-page load at {addr:#x} left native");
        let got = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 16) };
        assert_eq!(got[3], read_le(&stack_mem, off, 1) as u32);
        assert_eq!(got[4], read_le(&stack_mem, off, 2) as u32);
        assert_eq!(got[5], read_le(&stack_mem, off, 4) as u32);
        let want64 = read_le(&stack_mem, off, 8);
        assert_eq!(got[6], want64 as u32);
        assert_eq!(got[7], (want64 >> 32) as u32);
        assert_eq!(got[8], want_lt, "HW NZCV not preserved across cross-page loads at {addr:#x}");
    }

    // Test sentinel `1` unmapped address (0x1000_0000) MUST route cleanly to C++ slow path!
    let wild_before = REGION_WILD.load(Ordering::Relaxed);
    let mut r_unmap = [0u32; 16];
    r_unmap[0] = 0x1000_0000;
    r_unmap[1] = 1;
    r_unmap[2] = 2;
    r_unmap[14] = 0x00C0_FFEE;
    m.set_start(&r_unmap, [false; 4], &[0u32; 32]);
    let _ = m.run(f1_pc, FZ);
    assert!(
        REGION_WILD.load(Ordering::Relaxed) > wild_before,
        "Unmapped sentinel `1` at 0x1000_0000 must take slow path"
    );
    assert_eq!(REGION_WILD_ADDRESS.load(Ordering::Relaxed) as u32, 0x1000_0000);
    REGION_LEN.store(0, Ordering::Relaxed);
}

#[test]
fn translated_abi_v4_rank4_runstate_vfp_aliasing_calls_hooks_and_run_loop() {
    let _exclusive = exclusive();
    V4_STUB_MODE_LIVE.store(1, Ordering::Relaxed);
    V4_EXT_CALLS.store(0, Ordering::Relaxed);
    V4_HOOK_CALLS.store(0, Ordering::Relaxed);

    let ext_pc = 0x0026_0000u32;
    let main_pc = 0x001A_0000u32;
    let child_pc = 0x001A_0200u32;
    let alias_pc = 0x001A_0400u32;
    let bl_off = |from: u32, to: u32| -> u32 {
        let disp = ((to as i64 - (from as i64 + 8)) >> 2) as u32;
        0xEB00_0000 | (disp & 0x00FF_FFFF)
    };

    // Function 1 (main): Deep non-leaf promoting x20 & x23 across BL child, BL external,
    // QADD (PreservedCpsr at +232), MRC TPIDRURW (+72), LDREX/STREX, VFP slow (exec_vfp),
    // and misc (exec_misc). Each BL terminates its IrBlock properly and lr is pushed/popped.
    let f_main = IrFunction {
        name: "fn_v4_r4_main".into(),
        symbol: "ExecuteFunction_001A0000".into(),
        entry: main_pc,
        blocks: vec![
            IrBlock {
                pc: main_pc,
                end_pc: main_pc + 0x28,
                insns: vec![
                    IrInsn { pc: main_pc + 0x00, raw: 0xE92D_4000 }, // push {lr}
                    IrInsn { pc: main_pc + 0x04, raw: 0xE593_4000 }, // ldr r4, [r3, #0]
                    IrInsn { pc: main_pc + 0x08, raw: 0xE593_5004 }, // ldr r5, [r3, #4]
                    IrInsn { pc: main_pc + 0x0C, raw: 0xE593_6008 }, // ldr r6, [r3, #8]
                    IrInsn { pc: main_pc + 0x10, raw: 0xE593_700C }, // ldr r7, [r3, #12]
                    IrInsn { pc: main_pc + 0x14, raw: 0xE593_8010 }, // ldr r8, [r3, #16]
                    IrInsn { pc: main_pc + 0x18, raw: 0xE593_9014 }, // ldr r9, [r3, #20]
                    IrInsn { pc: main_pc + 0x1C, raw: 0xE593_A018 }, // ldr r10, [r3, #24]
                    IrInsn { pc: main_pc + 0x20, raw: 0xE593_B01C }, // ldr r11, [r3, #28]
                    IrInsn { pc: main_pc + 0x24, raw: bl_off(main_pc + 0x24, child_pc) },
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::DirectCall, site: main_pc + 0x24, target: Some(child_pc), has_cond: false },
                    IrEdge { kind: EdgeKind::Resume, site: main_pc + 0x24, target: Some(main_pc + 0x28), has_cond: false },
                ],
            },
            IrBlock {
                pc: main_pc + 0x28,
                end_pc: main_pc + 0x2C,
                insns: vec![
                    IrInsn { pc: main_pc + 0x28, raw: bl_off(main_pc + 0x28, ext_pc) }, // sm3dl_asm_v4_call_external (+7 to r0)
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::DirectCall, site: main_pc + 0x28, target: Some(ext_pc), has_cond: false },
                    IrEdge { kind: EdgeKind::Resume, site: main_pc + 0x28, target: Some(main_pc + 0x2C), has_cond: false },
                ],
            },
            IrBlock {
                pc: main_pc + 0x2C,
                end_pc: main_pc + 0x64,
                insns: vec![
                    // Saturating QADD r12, r4, r4 (sets Q bit in PreservedCpsr at [x21, #232] when r4=0x60000000)
                    IrInsn { pc: main_pc + 0x2C, raw: 0xE104_C054 }, // qadd r12, r4, r4
                    // MRC p15, 0, r2, c13, c0, 3 (TPIDRURO at [x21, #72])
                    IrInsn { pc: main_pc + 0x30, raw: 0xEE1D_2F70 },
                    // LDREX r1, [r3] ; STREX r1, r0, [r3] (tests [x21, #204..217] exclusive monitor)
                    IrInsn { pc: main_pc + 0x34, raw: 0xE193_1F9F }, // ldrex r1, [r3]
                    IrInsn { pc: main_pc + 0x38, raw: 0xE183_1F90 }, // strex r1, r0, [r3]
                    // Misc helper call (MRS r1, CPSR -> sm3dl_asm_v4_exec_misc sets r1=0x12345678)
                    IrInsn { pc: main_pc + 0x3C, raw: 0xE10F_1000 },
                    // Combine promoted r5..r11 + tpidr(r2) into r0
                    IrInsn { pc: main_pc + 0x40, raw: 0xE080_0005 }, // add r0, r0, r5
                    IrInsn { pc: main_pc + 0x44, raw: 0xE080_0006 }, // add r0, r0, r6
                    IrInsn { pc: main_pc + 0x48, raw: 0xE080_0007 }, // add r0, r0, r7
                    IrInsn { pc: main_pc + 0x4C, raw: 0xE080_0008 }, // add r0, r0, r8
                    IrInsn { pc: main_pc + 0x50, raw: 0xE080_0009 }, // add r0, r0, r9
                    IrInsn { pc: main_pc + 0x54, raw: 0xE080_000A }, // add r0, r0, r10
                    IrInsn { pc: main_pc + 0x58, raw: 0xE080_000B }, // add r0, r0, r11
                    IrInsn { pc: main_pc + 0x5C, raw: 0xE080_0002 }, // add r0, r0, r2 (tpidrurw)
                    IrInsn { pc: main_pc + 0x60, raw: 0xE8BD_8000 }, // pop {pc}
                ],
                successors: vec![IrEdge { kind: EdgeKind::Return, site: main_pc + 0x60, target: None, has_cond: false }],
            },
        ],
        dispatch_entries: vec![main_pc],
        resume_entries: vec![main_pc + 0x28, main_pc + 0x2C],
        direct_calls: vec![(main_pc + 0x24, child_pc), (main_pc + 0x28, ext_pc)],
        can_be_indirect_target: true,
    };

    // Function 2 (child): Also uses r4..r11 (promotes x20/x23!) and pushes/pops + triggers VFP slow path!
    let f_child = leaf(
        child_pc,
        &[
            0xE92D_0FF0, // push {r4-r11}
            0xE3A0_4001, // mov r4, #1
            0xE3A0_5002, // mov r5, #2
            0xE3A0_6003, // mov r6, #3
            0xE3A0_7004, // mov r7, #4
            0xE3A0_8005, // mov r8, #5
            0xE3A0_9006, // mov r9, #6
            0xE3A0_A007, // mov r10, #7
            0xE3A0_B008, // mov r11, #8
            0xE080_0004, // add r0, r0, r4
            0xE080_000B, // add r0, r0, r11
            // Non-native VFP op -> routes to sm3dl_asm_v4_exec_vfp (adds +100 to r0 in live stub)
            0xEEB2_0A40, // vcvtb.f32.f16 s0, s0 (routes to sm3dl_asm_v4_exec_vfp!)
            0xE8BD_0FF0, // pop {r4-r11}
        ],
    );

    // Function 3 (alias): `recent_vfp` aliasing torture test via [x21, #76..203]!
    // Loads s0, s1 from memory (`recent_vfp`), then overwrites s0 via `VMOV s0, r0` (STR W [x21,#76]),
    // adds s2 = s0 + s1, then overwrites d0=(s0,s1) via `VMOV d0, r1, r2` (STP W [x21,#76]),
    // adds s3 = s0 + s1, then copies d0 = d2 via `VMOV.F64 d0, d2` (STUR X [x21,#76]),
    // adds s4 = s0 + s1, and stores s2, s3, s4 to [r3, #0..12].
    let f_alias = leaf(
        alias_pc,
        &[
            0xED93_0A00, // vldr s0, [r3, #0]
            0xED93_0A01, // vldr s1, [r3, #4]  (wait: s1 is D=1,Vd=0 -> 0xEDD3_0A01)
            0xEE00_0A10, // vmov s0, r0        (STR W [x21, #76] -> MUST invalidate recent_vfp[0]!)
            0xEE30_1A20, // vadd.f32 s2, s0, s1 (s0=r0, s1=[r3+4])
            0xEC42_1B10, // vmov d0, r1, r2    (STP W [x21, #76] -> MUST invalidate recent_vfp[0..1]!)
            0xEE70_1A20, // vadd.f32 s3, s0, s1 (s0=r1, s1=r2)
            0xEEB0_0B42, // vmov.f64 d0, d2    (STUR X [x21, #76] -> MUST invalidate recent_vfp[0..1]!)
            0xEE30_2A20, // vadd.f32 s4, s0, s1 (s0=s4_in? no d2 = (s4, s5)!)
            0xED83_1A04, // vstr s2, [r3, #16]
            0xEDC3_1A05, // vstr s3, [r3, #20]
            0xED83_2A06, // vstr s4, [r3, #24]
        ],
    );
    // Fix encoding of `vldr s1, [r3, #4]` (D=1 -> bit 22 = 1 -> 0xEDD3_0A01) and `vmov.f64 d0, d2` (d2=s4,s5).
    let mut f_alias = f_alias;
    f_alias.blocks[0].insns[1].raw = 0xEDD3_0A01; // vldr s1, [r3, #4]
    f_alias.blocks[0].insns[6].raw = 0xEEB0_0B43; // vmov.f64 d0, d3 (d3 = (s6, s7))

    let funcs = vec![f_main, f_child, f_alias];
    let mut ext_set = HashSet::new();
    ext_set.insert(ext_pc);
    let Some(mut m) = Machine::new_with_code_and_abi(&funcs, true, None, 4, &ext_set, false) else {
        V4_STUB_MODE_LIVE.store(0, Ordering::Relaxed);
        return;
    };

    let base = 0x0800_0000u32;
    let mut mem = vec![0u8; 0x4000];
    let mut pages = Vec::new();
    m.map_region(base, &mut mem, &mut pages);

    // Populate [r3, #0..32] for f_main: r4=0x60000000 (triggers QADD saturation!), r5..r11 = 10..70
    let vals: [u32; 8] = [0x6000_0000, 10, 20, 30, 40, 50, 60, 70];
    for (i, &v) in vals.iter().enumerate() {
        mem[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let run_state_addr = m.state.as_ptr() as u64;
    let tpidr_val = 0x0000_1111u32;
    m.guest_words()[(OFF_GUEST_TPIDR / 4) as usize] = tpidr_val;
    m.guest_words()[(OFF_V4_STATE_PRESERVED_CPSR / 4) as usize] = 0;

    // 1. Run f_main via direct fast-ABI call (checks x20/x23 preservation + all Rank 4 paths).
    let mut r = [0u32; 16];
    r[0] = 5;
    r[3] = base;
    r[13] = base + 0x3F00;
    r[14] = 0x00C0_FFEE;
    m.set_start(&r, [false; 4], &[0u32; 32]);
    assert!(m.run(main_pc, FZ));
    let got = unsafe { std::slice::from_raw_parts(m.state.as_ptr() as *const u32, 64) };
    // Expected r0: 5 + (1 + 8 + 100 from child) + (7 from ext) + (10+20+30+40+50+60+70=280) + tpidr(0x1111)
    let want_r0 = 5u32 + 109 + 7 + 280 + tpidr_val;
    assert_eq!(got[0], want_r0, "f_main v4 Rank 4 r0 mismatch");
    assert_eq!(got[1], 0x1234_5678, "sm3dl_asm_v4_exec_misc must update r1");
    assert_eq!(got[12], 0x7FFF_FFFF, "QADD must saturate to 0x7FFFFFFF");
    assert_eq!(
        got[(OFF_V4_STATE_PRESERVED_CPSR / 4) as usize] & (1 << 27),
        1 << 27,
        "QADD must set Q bit in v4 PreservedCpsr at [x21, #232]"
    );
    assert_eq!(V4_EXT_CALLS.load(Ordering::Relaxed), 1, "sm3dl_asm_v4_call_external must fire once");
    assert_eq!(V4_EXT_LAST_TARGET.load(Ordering::Relaxed) as u32, ext_pc);
    assert_eq!(V4_LAST_RUN_STATE.load(Ordering::Relaxed), run_state_addr, "v4 stubs must receive exact RunState*");
    assert_eq!(V4_LAST_VFP_MODE.load(Ordering::Relaxed), 2, "sm3dl_asm_v4_exec_vfp must pass vfp_mode=2");
    // STREX succeeded (wrote pre-add r0 = 5+109+7 = 121 into [base])!
    assert_eq!(u32::from_le_bytes(mem[0..4].try_into().unwrap()), 121, "STREX must commit 121 to [r3]");

    // 2. Run `recent_vfp` aliasing torture test (f_alias).
    mem[0..4].copy_from_slice(&100.0f32.to_bits().to_le_bytes()); // initial s0 = 100.0
    mem[4..8].copy_from_slice(&2.0f32.to_bits().to_le_bytes());   // initial s1 = 2.0
    let mut ra = [0u32; 16];
    ra[0] = 5.0f32.to_bits();  // VMOV s0, r0 -> s0 = 5.0 -> s2 = 5.0 + 2.0 = 7.0
    ra[1] = 10.0f32.to_bits(); // VMOV d0, r1, r2 -> s0 = 10.0, s1 = 20.0 -> s3 = 30.0
    ra[2] = 20.0f32.to_bits();
    ra[3] = base;
    ra[13] = base + 0x3F00;
    ra[14] = 0x00C0_FFEE;
    let mut sa = [0u32; 32];
    sa[6] = 40.0f32.to_bits(); // d3 = (40.0, 50.0) -> VMOV.F64 d0, d3 -> s4 = 90.0
    sa[7] = 50.0f32.to_bits();
    m.set_start(&ra, [false; 4], &sa);
    assert!(m.run(alias_pc, FZ));
    let out_s2 = f32::from_bits(u32::from_le_bytes(mem[16..20].try_into().unwrap()));
    let out_s3 = f32::from_bits(u32::from_le_bytes(mem[20..24].try_into().unwrap()));
    let out_s4 = f32::from_bits(u32::from_le_bytes(mem[24..28].try_into().unwrap()));
    assert_eq!(out_s2, 7.0, "recent_vfp stale after STR W [x21,#76] (VMOV s0, r0)!");
    assert_eq!(out_s3, 30.0, "recent_vfp stale after STP W [x21,#76] (VMOV d0, r1, r2)!");
    assert_eq!(out_s4, 90.0, "recent_vfp stale after STUR X [x21,#76] (VMOV.F64 d0, d3)!");

    // 3. Live execution of `sm3dl_afast_run_loop` and `sm3dl_afast_call_one` in ABI-v4
    // verifying caller `x20` and `x23` remain untouched!
    let run_loop_fn = *m.exports.get("sm3dl_afast_run_loop").expect("missing sm3dl_afast_run_loop");
    let call_one_fn = *m.exports.get("sm3dl_afast_call_one").expect("missing sm3dl_afast_call_one");
    let alias_host = *m.exports.get(&format!("sm3dl_afast_{alias_pc:08x}")).unwrap();
    #[repr(C)]
    struct TestDispatchEntry {
        pc: u32,
        owner: u32,
        execute: u64,
    }
    let init_ent = TestDispatchEntry { pc: alias_pc, owner: alias_pc, execute: alias_host };
    let blocks_rem = (OFF_CTX_BLOCKS_REM / 4) as usize;
    unsafe { std::slice::from_raw_parts_mut(m.ctx.as_mut_ptr() as *mut u32, 64)[blocks_rem] = 1000 };
    m.set_start(&ra, [false; 4], &sa);
    let mut c_args = CAbiCallArgs {
        target: run_loop_fn,
        x0: 0,
        x1: 0,
        x2: m.state.as_ptr() as u64,
        x3: alias_pc as u64,
        x4: 0x00C0_FFEE,
        x5: &init_ent as *const TestDispatchEntry as u64,
        fpcr: FZ as u64,
        poison_x20: V4_POISON_X20,
        poison_x23: V4_POISON_X23,
        out_x0: 0,
        out_x1: 0,
        out_x20: 0,
        out_x23: 0,
    };
    unsafe { sm3dl_v4_c_abi_call(&mut c_args) };
    assert_eq!(c_args.out_x20, V4_POISON_X20, "v4 sm3dl_afast_run_loop clobbered caller x20");
    assert_eq!(c_args.out_x23, V4_POISON_X23, "v4 sm3dl_afast_run_loop clobbered caller x23");
    assert_eq!(c_args.out_x0 & 0xFF, 0, "v4 run_loop must return Returned kind");
    assert_eq!((c_args.out_x0 >> 32) as u32, 0x00C0_FFEE, "v4 run_loop must stop at stopPc");
    assert_eq!(
        unsafe { std::slice::from_raw_parts(m.ctx.as_ptr() as *const u32, 64)[blocks_rem] },
        999,
        "v4 run_loop must write back decremented BlocksRemaining via [x21, #240]"
    );

    unsafe { std::slice::from_raw_parts_mut(m.ctx.as_mut_ptr() as *mut u32, 64)[blocks_rem] = 500 };
    m.set_start(&ra, [false; 4], &sa);
    let mut co_args = CAbiCallArgs {
        target: call_one_fn,
        x0: 0,
        x1: 0,
        x2: m.state.as_ptr() as u64,
        x3: alias_pc as u64,
        x4: &init_ent as *const TestDispatchEntry as u64,
        x5: 0,
        fpcr: FZ as u64,
        poison_x20: V4_POISON_X20,
        poison_x23: V4_POISON_X23,
        out_x0: 0,
        out_x1: 0,
        out_x20: 0,
        out_x23: 0,
    };
    unsafe { sm3dl_v4_c_abi_call(&mut co_args) };
    assert_eq!(co_args.out_x20, V4_POISON_X20, "v4 sm3dl_afast_call_one clobbered caller x20");
    assert_eq!(co_args.out_x23, V4_POISON_X23, "v4 sm3dl_afast_call_one clobbered caller x23");
    assert_eq!(co_args.out_x0 & 0xFF, 0);
    assert_eq!((co_args.out_x0 >> 32) as u32, 0x00C0_FFEE);
    assert_eq!(
        unsafe { std::slice::from_raw_parts(m.ctx.as_ptr() as *const u32, 64)[blocks_rem] },
        499,
        "v4 call_one must write back BlocksRemaining"
    );

    // 4. Block entry hooks in ABI-v4 (`sm3dl_asm_v4_run_block_hook(x0=RunState*, w1=pc)`).
    // Test BOTH frameless-leaf hook (`f_hook_leaf`) AND non-leaf/multi-block hook (`f_hook_loop`)!
    let hook_pc = 0x001B_0000u32;
    let f_hook_leaf = leaf(hook_pc, &[0xE280_002A]); // add r0, r0, #42
    let hook_loop_pc = 0x001B_0100u32;
    let f_hook_loop = looped(hook_loop_pc, 0xE281_1001); // add r1, r1, #1; subs r0, r0, #1; bne
    let Some(mut mh) = Machine::new_with_code_and_abi(&[f_hook_leaf, f_hook_loop], true, None, 4, &HashSet::new(), true) else {
        V4_STUB_MODE_LIVE.store(0, Ordering::Relaxed);
        return;
    };
    let hook_target = *mh
        .exports
        .iter()
        .find(|(k, _)| k.contains("ExecuteFunction_001B0000"))
        .expect("missing frameless hook function export")
        .1;
    let hook_loop_target = *mh
        .exports
        .iter()
        .find(|(k, _)| k.contains("ExecuteFunction_001B0100"))
        .expect("missing multi-block hook function export")
        .1;
    let mut gate = vec![0u64; 64];
    for &gpc in &[hook_pc, hook_loop_pc] {
        let (word_off, bit_pos) = crate::abi::bit_index_for_pc(gpc);
        gate[(word_off / 8) as usize] |= 1u64 << bit_pos;
    }
    mh.ctx[(OFF_CTX_BLOCK_GATE / 8) as usize] = gate.as_ptr() as u64;
    unsafe { std::slice::from_raw_parts_mut(mh.ctx.as_mut_ptr() as *mut u32, 64)[blocks_rem] = 100 };
    let mut rh = [0u32; 16];
    rh[0] = 100;
    rh[14] = 0x00C0_FFEE;
    mh.set_start(&rh, [false; 4], &[0u32; 32]);
    V4_HOOK_CALLS.store(0, Ordering::Relaxed);
    let mut hk_args = CAbiCallArgs {
        target: hook_target,
        x0: 0,
        x1: mh.ctx.as_ptr() as u64,
        x2: mh.state.as_ptr() as u64,
        x3: hook_pc as u64,
        x4: 0,
        x5: 0,
        fpcr: FZ as u64,
        poison_x20: V4_POISON_X20,
        poison_x23: V4_POISON_X23,
        out_x0: 0,
        out_x1: 0,
        out_x20: 0,
        out_x23: 0,
    };
    unsafe { sm3dl_v4_c_abi_call(&mut hk_args) };
    assert_eq!(hk_args.out_x20, V4_POISON_X20, "v4 frameless block-hook fn clobbered caller x20");
    assert_eq!(hk_args.out_x23, V4_POISON_X23, "v4 frameless block-hook fn clobbered caller x23");
    assert_eq!(V4_HOOK_CALLS.load(Ordering::Relaxed), 1, "sm3dl_asm_v4_run_block_hook must fire once for leaf");
    assert_eq!(V4_HOOK_LAST_PC.load(Ordering::Relaxed) as u32, hook_pc);
    assert_eq!(V4_LAST_RUN_STATE.load(Ordering::Relaxed), mh.state.as_ptr() as u64);
    let goth = unsafe { std::slice::from_raw_parts(mh.state.as_ptr() as *const u32, 16) };
    assert_eq!(goth[0], 142, "v4 frameless block hook must preserve guest regs");

    // Multi-block loop hook (3 iterations -> fires 3 times on hook_loop_pc!).
    rh[0] = 3;
    rh[1] = 10;
    mh.set_start(&rh, [false; 4], &[0u32; 32]);
    V4_HOOK_CALLS.store(0, Ordering::Relaxed);
    let mut hk2_args = CAbiCallArgs {
        target: hook_loop_target,
        x0: 0,
        x1: mh.ctx.as_ptr() as u64,
        x2: mh.state.as_ptr() as u64,
        x3: hook_loop_pc as u64,
        x4: 0,
        x5: 0,
        fpcr: FZ as u64,
        poison_x20: V4_POISON_X20,
        poison_x23: V4_POISON_X23,
        out_x0: 0,
        out_x1: 0,
        out_x20: 0,
        out_x23: 0,
    };
    unsafe { sm3dl_v4_c_abi_call(&mut hk2_args) };
    assert_eq!(hk2_args.out_x20, V4_POISON_X20, "v4 multi-block hook fn clobbered caller x20");
    assert_eq!(hk2_args.out_x23, V4_POISON_X23, "v4 multi-block hook fn clobbered caller x23");
    assert_eq!(V4_HOOK_CALLS.load(Ordering::Relaxed), 3, "sm3dl_asm_v4_run_block_hook must fire 3 times in loop");
    assert_eq!(V4_HOOK_LAST_PC.load(Ordering::Relaxed) as u32, hook_loop_pc);
    assert_eq!(V4_LAST_RUN_STATE.load(Ordering::Relaxed), mh.state.as_ptr() as u64);
    let goth2 = unsafe { std::slice::from_raw_parts(mh.state.as_ptr() as *const u32, 16) };
    assert_eq!(goth2[0], 0);
    assert_eq!(goth2[1], 13, "v4 multi-block hook must preserve loop state");

    V4_STUB_MODE_LIVE.store(0, Ordering::Relaxed);
    REGION_LEN.store(0, Ordering::Relaxed);
}
