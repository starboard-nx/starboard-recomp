# starboard-recomp Architecture

Rust workspace implementing Starboard's ARM32-to-AArch64 static recompiler, binary discovery, Switch ELF dynamic plugin linker, and zero-dependency end-user PC setup tool.

## Workspace Crates

| Crate | Responsibility |
| --- | --- |
| `crates/starboard_arm32` | ARMv6K / ARM32 and VFPv2/VFPv3 instruction decoder and SHA-256 helpers |
| `crates/starboard_ctr_discover` | 3DS `code.bin` / ExHeader function discovery, jump-table resolution, and symbol/entry classification |
| `crates/starboard_arm32_to_a64` | ARM32-to-AArch64 static code generator (VFP, direct/indirect branch dispatch, ABI v2 stubs) |
| `crates/starboard_a64_elf` | Pure-Rust AArch64 shared object (`.so`) emitter producing `*_title_aot.so` directly without an external linker |
| `crates/starboard_kit_tools` | End-user PC setup CLI (`*-switch-setup`), `.3ds`/`.cci`/`.cia`/`.cxi` extraction, optional BPS1/IPS/IPS32 dual-payload code patching (`ips.rs` + `zip_read.rs` + `sevenz_read.rs`), runtime fingerprinting (`fingerprint.rs`), and shader precompilation driver |

## Verification

```bash
cargo test --workspace
```

Note: `crates/starboard_kit_tools/src/fingerprint.rs` mirrors `starboard-ctr/kit/runtime-fingerprint.py` byte-for-byte. Any change to `RUNTIME_FINGERPRINT_ROOTS` must stay in sync across both files.
