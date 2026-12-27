<p align="center">
  <img src="docs/img/banner.svg" alt="starboard-recomp" width="100%" />
</p>

# starboard-recomp

Static ARM32-to-AArch64 recompiler and packaging tools for Nintendo Switch ports in [Starboard](https://github.com/starboard-nx).

## Crates

| Crate | Description |
| --- | --- |
| `starboard_arm32` | ARMv6K / ARM32 and VFPv2 instruction decoder |
| `starboard_ctr_discover` | 3DS ExHeader parser, CFG discovery, and jump-table recovery |
| `starboard_arm32_to_a64` | ARM32-to-AArch64 code generator and optimiser |
| `starboard_a64_elf` | AArch64 assembler, ELF64 object emitter, and Switch module linker |
| `starboard_kit_tools` | Title extractor, optional BPS1/IPS/IPS32 code patcher, icon/packaging helpers, multi-core shader pack orchestration, and end-user setup CLI |

## Building

```bash
cargo test --release
cargo build --release
```

To build a title-specific setup binary:

```bash
STARBOARD_GAME_CONFIG=/path/to/starboard-game.json \
  cargo build --release --bin sm3dl-switch-setup
```

<p align="center">
  <img src="https://raw.githubusercontent.com/starboard-nx/.github/main/assets/starboard-nx-divider.svg" alt="" width="100%" />
</p>

> [!IMPORTANT]
> Contains no game files, assets, firmware, keys, or decryption tools. Encrypted images are rejected.
> Not affiliated with Nintendo. Nintendo 3DS and Nintendo Switch are trademarks of Nintendo.

Licensed under [GPL-3.0-or-later](LICENSE) (see [LICENSES/README.md](LICENSES/README.md)).

> [!NOTE]
> Developed with assistance from Claude and Gemini.

<p align="center">
  <img src="https://raw.githubusercontent.com/starboard-nx/.github/main/assets/starboard-nx-footer.svg" alt="" width="100%" />
</p>
