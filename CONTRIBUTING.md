# Contributing to Starboard

Thank you for helping improve **[Starboard](https://github.com/starboard-nx)**.

## Architecture Overview

Starboard is organised into three layers:

1. **[`starboard-recomp`](https://github.com/starboard-nx/starboard-recomp):** Pure-Rust (`std`-only) ARM32 to AArch64 static recompiler, 3DS binary discovery, Switch `ET_DYN` plugin linker, and end-user Switch SD setup CLI (`starboard-kit-tools`, `sm3dl-aot-gen`, `sm3dl-switch-setup`).
2. **[`starboard-ctr`](https://github.com/starboard-nx/starboard-ctr):** Shared C++20 3DS-on-Switch runtime: CTR OS/FS/HID/DSP HLE, PICA200 frontend, [`deko3d`](https://github.com/devkitPro/deko3d) / OpenGL / Vulkan backends, on-console [`uam`](https://github.com/devkitPro/uam) shader compiler, [Azahar](https://github.com/azahar-emu/azahar) audio/PICA core, Switch ELF plugin loader, in-console HTTPS updater, and shared build kit (`kit/`).
3. **Per-game port repos** (e.g. [`sm3dl-switch`](https://github.com/starboard-nx/sm3dl-switch)): Thin title repositories pinning `starboard-recomp` and `starboard-ctr`, holding title-specific metadata (`kit/starboard-game.json`, `kit/supported.json`), layout/interpolation hooks, default configs, and release packaging.

Please open PRs in the lowest layer that makes sense so every Starboard title benefits automatically.

---

## Strict No-Game-Assets & Legal Policy

Starboard repositories contain no game files and no proprietary SDK code. Pull requests and issues MUST NEVER contain or link to:

- Copyrighted game dumps (`.3ds`, `.cci`, `.cia`, `.cxi`, `.ncch`), extracted `code.bin`, `exheader.bin`, `romfs.bin`, `exefs/`, or compiled title plugins (`*_title_aot.so`).
- Decryption keys, title keys, prodkeys, Nintendo SDK headers, or copyrighted textures, models, audio, or shaders extracted from games.
- Non-public console/workstation paths, SD card volume labels, or personal credentials.

Every end user provides their own legally dumped, decrypted copy locally on their own machine.

---

## Coding & Verification Standards

### `starboard-recomp` (Rust)
- **Zero external crates (`std`-only):** Do not add `[dependencies]` to `Cargo.toml` unless explicitly approved; zero external dependencies keeps builds instant, auditable, and static musl/Windows/macOS releases trivial.
- **No monorepo path escapes:** Never reference `../../..` outside the Rust workspace; title config comes from `starboard-game.json` (`--game-config` or `STARBOARD_GAME_CONFIG`).
- **Required checks:**
  ```bash
  cargo test --release
  ```
  Plus for any AOT codegen change: run the deterministic audio-hash gate and an alternating multi-run benchmark on native ARM64 (Apple Silicon Hypervisor or Switch hardware).

### `starboard-ctr` (C++20 + Kit)
- **Zero hardcoded title paths:** All Switch SD paths must flow through `StarboardCtr::GetTitleHooks().Identity` (runtime) or `Fast::Deko3d::SwitchPath(...)` (renderer backends).
- **Fault-safety:** Code running inside crash handlers (`sm3dl_hang_watchdog.cpp`) or early constructors (`sm3dl_switch_guard_alloc.cpp`) must never heap-allocate.
- **Kit portability:**
  - `kit/*.sh` and `kit/ui.sh` must remain pure Bash 3.2 compatible with minimal POSIX `PATH` (no `tput`, GNU-only flags, or external binaries inside `ui.sh`).
  - `kit/build.ps1` must remain 100% pure ASCII and Windows PowerShell 5.1 compatible (`-LiteralPath` on every `Test-Path`/`Resolve-Path`, zero `New-Item`).
- **Required checks:**
  ```bash
  python3 kit/test_kit.py
  bash port/host-tests.sh
  ```

### Per-Game Port Repos (`sm3dl-switch`, etc.)
- Keep game-specific logic isolated to `kit/starboard-game.json`, `kit/config-defaults/`, and `StarboardCtr::TitleHooks`.
- Never embed or upload game files or screenshots containing copyrighted title logos in Git.

---

## Licensing

Respect the license headers and third-party notices in `LICENSES/` and `SOURCE_OFFER.md`. Combined Switch releases that statically link third-party components (such as the GPL [Azahar](https://github.com/azahar-emu/azahar) audio/PICA core, or [UAM](https://github.com/devkitPro/uam) under zlib and MIT) must continue to ship matching `LICENSES/` and `SOURCE_OFFER.md` notices.
